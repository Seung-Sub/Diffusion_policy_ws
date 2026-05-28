"""PyTorch 기반 Diffusion Policy 백엔드.

기존 데스크탑 `worker_deploy_dp.init_dp_policy` + `policy.predict_action` 패턴을
재사용하되, `DPBackend` 인터페이스에 맞춰 캡슐화. 학습 ckpt (workspace) 의 cfg
에서 메타 데이터 추출.

ckpt 로딩 절차 (real-stanford/diffusion_policy 의 base_workspace 패턴):
    payload = torch.load(ckpt, pickle_module=dill, map_location='cpu')
    cls = hydra.utils.get_class(payload['cfg']._target_)
    workspace = cls(payload['cfg'])
    workspace.load_payload(payload, ...)
    policy = workspace.ema_model if use_ema else workspace.model
    policy.eval().to(device)

추론:
    result = policy.predict_action({key: (1,To,*) tensor})
    action = result['action'][0].cpu().numpy()   # (n_action_steps, 28)

DDIM step 수: 학습 num_train_timesteps=100 → 추론 set_timesteps(N) 으로 subsample.
canonical DP 실로봇 배포는 8(real_hybrid)~16(eval_real_robot.py:104). 기본 8.
"""
from __future__ import annotations
import sys
import time
from typing import Dict, Tuple

import numpy as np
import torch


def _print_flush(msg: str) -> None:
    """subprocess 안 안전 로깅 — logging_mp 의 QueueHandler 가 mp.Queue.put_nowait
    안에서 block 될 수 있어 stdout 직접 flush 한다.
    """
    print(msg, flush=True)
    sys.stdout.flush()


class PyTorchDPBackend:
    """`DPBackend` Protocol 구현 (PyTorch + dill + hydra)."""

    # 클래스 기본값 — 인스턴스 _load 가 ckpt cfg 에서 실값으로 덮어쓴다.
    state_dim: int = 28
    n_obs_steps: int = 0
    n_action_steps: int = 0
    obs_hw: Tuple[int, int] = (0, 0)

    def __init__(self,
                 ckpt_path: str,
                 device: str = "cuda",
                 num_inference_steps: int = 8,
                 use_ema_override: bool = None,
                 warmup_iters: int = 5):
        """Args:
            ckpt_path: workspace 의 .ckpt 경로 (예: data/outputs/.../checkpoints/latest.ckpt).
            device:    'cuda' / 'cuda:0' / 'cpu'.
            num_inference_steps: DDIM 추론 step 수 (학습 100 → subsample). 기본 8.
            use_ema_override: None=cfg.training.use_ema 따르기, True/False=강제.
            warmup_iters: warmup() 에서 zero-obs predict 반복 횟수. Jetson Orin NX
                실측: 1회만 하면 5번째까지도 timing 안정화 안 됨. 5회 권장 (마지막
                ~0.5ms 이내 안정화). cuDNN/TRT lazy compile + memory pool fixed.
        """
        self.ckpt_path = ckpt_path
        self.device = device
        self.num_inference_steps = int(num_inference_steps)
        self._use_ema_override = use_ema_override
        self.warmup_iters = max(1, int(warmup_iters))
        self._warmed_up = False   # warmup 중복 호출 방지 (entry 가 미리 부르고 + thread 도 또 부름)

        # 메타 (load 시 채워짐).
        self.n_obs_steps: int = 0
        self.n_action_steps: int = 0
        self.obs_hw: Tuple[int, int] = (0, 0)
        self.cfg = None
        self.policy = None
        self._device_t = None

        self._load()

    # ----- 로딩 ----------------------------------------------------------------
    def _load(self) -> None:
        import dill
        import hydra

        t0 = time.perf_counter()
        with open(self.ckpt_path, "rb") as f:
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

        self._device_t = torch.device(self.device)
        policy.eval().to(self._device_t)
        if hasattr(policy, "reset"):
            policy.reset()

        # DDIM step 수 override.
        try:
            prev = getattr(policy, "num_inference_steps", None)
            policy.num_inference_steps = self.num_inference_steps
            _print_flush(f"[PyTorchDP] num_inference_steps {prev} → {self.num_inference_steps}")
        except Exception as e:
            _print_flush(f"[PyTorchDP] num_inference_steps override 실패 (무시): {e}")

        # 메타 추출.
        self.cfg = cfg
        self.policy = policy
        self.n_obs_steps = int(cfg.n_obs_steps)
        self.n_action_steps = int(cfg.n_action_steps)
        try:
            cs = list(cfg.shape_meta["obs"]["camera_0"]["shape"])
            self.obs_hw = (int(cs[1]), int(cs[2]))  # (H, W) — shape_meta = (C,H,W)
        except Exception as e:
            _print_flush(f"[PyTorchDP] shape_meta camera_0 추출 실패: {e}. obs_hw 미설정.")
            self.obs_hw = (0, 0)

        _print_flush(
            f"[PyTorchDP] loaded {self.ckpt_path}  use_ema={use_ema}  "
            f"n_obs_steps={self.n_obs_steps}  n_action_steps={self.n_action_steps}  "
            f"obs_hw={self.obs_hw}  num_inference_steps={self.num_inference_steps}  "
            f"device={self.device}  ({(time.perf_counter()-t0):.1f}s)"
        )

    # ----- 인터페이스 ---------------------------------------------------------
    def warmup(self) -> None:
        """zero obs 로 predict_action N회 반복 — cold-start + CUDA 컴파일 안정화.

        Jetson Orin NX 실측 (DiT, DDIM-8): warmup 1회만 하면 첫 실추론이 ~50ms
        초과 가능. 5회 후 mean 181ms / std 0.5ms 로 안정. 마지막 2회 timing 만
        로깅해 안정 여부 빠르게 확인.
        """
        if self._warmed_up:
            _print_flush("[PyTorchDP] warmup skipped (already done)")
            return
        if self.policy is None or self.obs_hw == (0, 0):
            _print_flush("[PyTorchDP] warmup skipped (policy=None or obs_hw 미상)")
            return
        To = self.n_obs_steps
        H, W = self.obs_hw
        dev = self._device_t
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
        for i in range(self.warmup_iters):
            t0 = time.perf_counter()
            with torch.no_grad():
                self.policy.predict_action(obs)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000)
        _print_flush(f"[PyTorchDP] warmup ({self.warmup_iters} iters) "
                    f"first={times[0]:.0f}ms last={times[-1]:.0f}ms "
                    f"final_stable={times[-1] - times[-2]:+.1f}ms")
        self._warmed_up = True

    def predict(self, obs: Dict[str, torch.Tensor]) -> np.ndarray:
        """obs(device tensor dict) → action chunk (T, 28) np.ndarray CPU."""
        dev = self._device_t
        obs_dev = {k: (v if v.device == dev else v.to(dev)) for k, v in obs.items()}
        with torch.no_grad():
            result = self.policy.predict_action(obs_dev)
        action = result["action"].detach().cpu().numpy()
        if action.ndim == 3:
            action = action[0]   # (1, T, 28) → (T, 28)
        return action.astype(np.float32, copy=False)
