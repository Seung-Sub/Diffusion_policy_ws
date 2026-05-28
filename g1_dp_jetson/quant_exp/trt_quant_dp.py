"""trt_quant_dp.py — TRT engine 기반 Diffusion Policy 백엔드 (DPBackend Protocol).

전략 (검증된 사실 기반):
  - base ckpt 로 FP32 policy 로드 → encoder + normalizer + DDIM scheduler 보존
  - policy.model (= ConditionalUnet1D / TransformerForDiffusion) 만 TRTDiffusionWrapper 로
    swap. forward 는 zero-copy (data_ptr) + execute_async_v2 + current CUDA stream.
  - DDIM Python loop 그대로: policy.predict_action 흐름이 model 호출 패턴만 바뀜.

Binding 규약 (trt_export_quant.py 의 export 와 일치):
  - sample   : (1, horizon, action_dim) FLOAT32   [B=1 static]
  - timestep : ()                       INT32     [scalar]
  - cond     : (1, To*F)/(1, To, F)     FLOAT32   [UNet/DiT]
  - noise_pred (output): (1, horizon, action_dim) FLOAT32

원본 `g1_dp_jetson/backends/trt_dp.py` 의 design 의도를 따르되 별도 quant_exp/ 안에 구현 —
backends/ 본체 미접촉.
"""
from __future__ import annotations
import os
import sys
import time
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn


def _print_flush(msg: str) -> None:
    print(msg, flush=True)
    sys.stdout.flush()


# ---------------------------------------------------------------------------
# TRT engine wrapper (nn.Module 처럼 보이지만 forward 는 engine 호출)
# ---------------------------------------------------------------------------

class TRTDiffusionWrapper(nn.Module):
    """policy.model 의 자리에 들어가는 TRT 백엔드 모듈.
    UNet:  forward(traj, t, local_cond=None, global_cond=cond)
    DiT:   forward(traj, t, cond)
    둘 다 (sample, timestep, cond) → noise_pred 의 단일 engine 호출.
    """
    def __init__(self, engine_path: str, is_dit: bool, device: str = "cuda"):
        super().__init__()
        import tensorrt as trt   # 도커 안 (l4t-pytorch) 에서 import 가능
        self._trt = trt

        self.is_dit = is_dit
        self.device = torch.device(device)

        # 명시적 plugin registry 초기화 — INT8 engine deserialize 시 필요.
        logger = trt.Logger(trt.Logger.WARNING)
        trt.init_libnvinfer_plugins(logger, "")
        runtime = trt.Runtime(logger)
        with open(engine_path, "rb") as f:
            self.engine = runtime.deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise RuntimeError(f"Failed to load engine {engine_path}")
        self.ctx = self.engine.create_execution_context()

        # binding 순서 파악 (trtexec 로 빌드한 engine 은 export 순서 유지)
        self.in_indices: Dict[str, int] = {}
        self.out_index: Optional[int] = None
        for i in range(self.engine.num_bindings):
            name = self.engine.get_binding_name(i)
            if self.engine.binding_is_input(i):
                self.in_indices[name] = i
            else:
                self.out_index = i
                self.out_name = name
        assert "sample" in self.in_indices and "timestep" in self.in_indices \
               and "cond" in self.in_indices, \
               f"engine binding names mismatch: {list(self.in_indices.keys())}"
        # output shape (engine 빌드 시 B=1 static)
        out_shape = tuple(self.engine.get_binding_shape(self.out_index))
        self.out_shape = out_shape
        _print_flush(f"[TRTDiffusionWrapper] loaded {engine_path} "
                     f"({os.path.getsize(engine_path)/(1024**2):.1f} MB) "
                     f"is_dit={is_dit} out_shape={out_shape}")

    def _extract_cond(self, args, kwargs) -> torch.Tensor:
        if self.is_dit:
            # DiT 호출: model(traj, t, cond) → cond 는 args[0]
            if args:
                return args[0]
            return kwargs["cond"]
        # UNet 호출: model(traj, t, local_cond=None, global_cond=cond)
        return kwargs["global_cond"]

    def forward(self, sample, timestep, *args, **kwargs):
        dev = self.device
        sample = sample.to(dev, dtype=torch.float32).contiguous()
        if isinstance(timestep, torch.Tensor):
            ts = timestep.to(dev, dtype=torch.int32).contiguous()
            if ts.dim() > 0:
                ts = ts.reshape(())
        else:
            ts = torch.tensor(int(timestep), dtype=torch.int32, device=dev)
        cond = self._extract_cond(args, kwargs)
        cond = cond.to(dev, dtype=torch.float32).contiguous()
        output = torch.empty(self.out_shape, dtype=torch.float32, device=dev).contiguous()

        # bindings 배열 (index 순서) — execute_async_v2 가 받는 형식.
        bindings = [0] * self.engine.num_bindings
        bindings[self.in_indices["sample"]]   = sample.data_ptr()
        bindings[self.in_indices["timestep"]] = ts.data_ptr()
        bindings[self.in_indices["cond"]]     = cond.data_ptr()
        bindings[self.out_index]              = output.data_ptr()

        stream_handle = torch.cuda.current_stream(dev).cuda_stream
        ok = self.ctx.execute_async_v2(bindings, stream_handle)
        if not ok:
            raise RuntimeError("TRT execute_async_v2 returned False")
        # synchronize 는 latency 측정 단에서 호출 — 여기서는 호출자 책임.
        return output


# ---------------------------------------------------------------------------
# TRT runtime backend (DPBackend Protocol)
# ---------------------------------------------------------------------------

class TRTRuntimeBackend:
    state_dim: int = 28
    n_obs_steps: int = 0
    n_action_steps: int = 0
    obs_hw: Tuple[int, int] = (0, 0)

    def __init__(self, base_ckpt: str, engine_dir: str, is_dit: bool,
                 device: str = "cuda", num_inference_steps: int = 8,
                 use_ema_override: Optional[bool] = None,
                 warmup_iters: int = 3):
        self.base_ckpt = base_ckpt
        self.engine_dir = engine_dir
        self.is_dit = is_dit
        self.device = device
        self.num_inference_steps = int(num_inference_steps)
        self._use_ema_override = use_ema_override
        self.warmup_iters = max(1, int(warmup_iters))
        self._warmed_up = False
        self._load()

    def _load_fp32_policy(self):
        import dill, hydra
        with open(self.base_ckpt, "rb") as f:
            payload = torch.load(f, pickle_module=dill, map_location="cpu")
        cfg = payload["cfg"]
        cls = hydra.utils.get_class(cfg._target_)
        workspace = cls(cfg)
        workspace.load_payload(payload, exclude_keys=None, include_keys=None)
        use_ema = bool(getattr(cfg.training, "use_ema", False))
        if self._use_ema_override is not None:
            use_ema = bool(self._use_ema_override)
        policy = workspace.model
        if use_ema and hasattr(workspace, "ema_model") and workspace.ema_model is not None:
            policy = workspace.ema_model
        return policy, cfg

    def _load(self):
        t0 = time.perf_counter()
        policy, cfg = self._load_fp32_policy()
        self.cfg = cfg
        self._device_t = torch.device(self.device)
        self.n_obs_steps = int(cfg.n_obs_steps)
        self.n_action_steps = int(cfg.n_action_steps)
        try:
            cs = list(cfg.shape_meta["obs"]["camera_0"]["shape"])
            self.obs_hw = (int(cs[1]), int(cs[2]))
        except Exception:
            self.obs_hw = (0, 0)

        # Move policy.encoder + normalizer to device (FP32)
        policy.eval().to(self._device_t)

        # Swap policy.model with TRT engine
        engine_path = os.path.join(self.engine_dir, "diffusion.engine")
        wrap = TRTDiffusionWrapper(engine_path, self.is_dit, self.device)
        policy.model = wrap
        try:
            prev = getattr(policy, "num_inference_steps", None)
            policy.num_inference_steps = self.num_inference_steps
            _print_flush(f"[TRTRuntimeBackend] num_inference_steps {prev} → {self.num_inference_steps}")
        except Exception as e:
            _print_flush(f"[TRTRuntimeBackend] step override 실패: {e}")
        self.policy = policy
        _print_flush(f"[TRTRuntimeBackend] loaded base={os.path.basename(self.base_ckpt)} "
                     f"engine={engine_path} ({time.perf_counter()-t0:.1f}s)")

    def warmup(self) -> None:
        if self._warmed_up or self.obs_hw == (0, 0):
            return
        dev = self._device_t
        To = self.n_obs_steps
        H, W = self.obs_hw
        obs: Dict[str, torch.Tensor] = {
            "state": torch.zeros(1, To, self.state_dim, dtype=torch.float32, device=dev),
        }
        try:
            cam_keys = [k for k in self.cfg.shape_meta["obs"].keys() if k.startswith("camera_")]
        except Exception:
            cam_keys = ["camera_0", "camera_1", "camera_2"]
        for k in cam_keys:
            obs[k] = torch.zeros(1, To, 3, H, W, dtype=torch.float32, device=dev)
        times = []
        for _ in range(self.warmup_iters):
            t0 = time.perf_counter()
            with torch.no_grad():
                self.policy.predict_action(obs)
            if torch.cuda.is_available():
                torch.cuda.synchronize(dev)
            times.append((time.perf_counter() - t0) * 1000)
        _print_flush(f"[TRTRuntimeBackend] warmup ({self.warmup_iters} iters) "
                     f"first={times[0]:.0f}ms last={times[-1]:.0f}ms")
        self._warmed_up = True

    def predict(self, obs: Dict[str, torch.Tensor]) -> np.ndarray:
        dev = self._device_t
        obs_dev = {k: (v if v.device == dev else v.to(dev)) for k, v in obs.items()}
        with torch.no_grad():
            result = self.policy.predict_action(obs_dev)
        action = result["action"].detach().cpu().numpy()
        if action.ndim == 3:
            action = action[0]
        return action.astype(np.float32, copy=False)
