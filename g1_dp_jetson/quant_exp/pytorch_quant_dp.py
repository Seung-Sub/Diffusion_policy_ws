"""PyTorch 양자화-인식 Diffusion Policy 백엔드 (DPBackend Protocol 호환).

`g1_dp_jetson/backends/pytorch_dp.py` 의 FP32 백엔드와 *같은 인터페이스* 를 따르되
quant_kind 인자로 FP32 / PTQ / AgileDP 3가지를 한 클래스에서 처리한다.
원본 `backends/` 와 `jetson_deploy.py` 미접촉 — `quant_exp/` 안에만 한정.

로딩 절차 (사실 검증된 데스크탑 절차를 그대로 사용; Jetson 도커 안에서도 동일하게 통과):
  * FP32:  base_ckpt → workspace → ema_model.
  * PTQ:   base_ckpt → workspace → ema_model.model 을 QuantModel(in-place refactor) 로
           감싼 뒤, PTQ state_dict 의 'net.' prefix 만 strip 해 policy.model 에 로드.
           set_quant_state(True, True).
  * Agile: base_ckpt → workspace → ema_model. policy.model 을 NetWrapper 로 감싸
           QuantModelLoRATaDA_org(NetWrapper(dm)) 로 교체. set_quant_state(True, True)
           후 dummy predict_action 1회 → 각 QuantModuleLoRATaDA_org 의 weight/act
           quantizer delta 가 per-channel shape 으로 lazy 초기화. 그 다음 Agile
           state_dict 를 policy.load_state_dict 로 로드.

또한 `QuantModelLoRATaDA_org.forward` 가 원본은 `forward(self, x, t, global_cond=None,
**kw)` 라 DiT 의 positional `cond` 호출에서 cond 가 global_cond 슬롯에 잘못 바인딩되는
버그가 있음. 이 모듈 import 시 *프로세스 한정* monkey-patch 로 `*args/**kwargs` 패스스루
forward 로 교체 — UNet kwargs / DiT positional 둘 다 안전. quant_model.py 본체 미접촉.
"""
from __future__ import annotations
import sys
import time
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn


# ----- DPBackend 인터페이스에 필요한 quant 옵션 -----------------------------
# 학습/저장에 쓰인 값과 일치해야 state_dict shape 정합 (검증됨).
W_PARAMS = {"n_bits": 8, "symmetric": False, "channel_wise": True,  "scale_method": "max"}
A_PARAMS = {"n_bits": 8, "symmetric": False, "channel_wise": False, "scale_method": "max"}


def _print_flush(msg: str) -> None:
    print(msg, flush=True)
    sys.stdout.flush()


def _ensure_loratada_adapted_forward() -> None:
    """`QuantModelLoRATaDA_org.forward` 를 *args/**kwargs 패스스루로 monkey-patch.
       UNet (kwargs global_cond) / DiT (positional cond) 모두 안전. 본 프로세스에만 효력.
       quant_model.py 본체 파일은 *수정하지 않음*."""
    from quant.quant_model import QuantModelLoRATaDA_org
    if getattr(QuantModelLoRATaDA_org, "_patched_for_quant_exp", False):
        return

    def adapted_forward(self, x, t, *args, **kwargs):
        t_long = t.to(dtype=torch.long).reshape(-1)
        den = max(self.num_steps - 1, 1)
        self._t_norm = (t_long.to(torch.float32) / float(den)).unsqueeze(1)
        try:
            return self.model(x, t, *args, **kwargs)
        finally:
            self._t_norm = None

    QuantModelLoRATaDA_org.forward = adapted_forward
    QuantModelLoRATaDA_org._patched_for_quant_exp = True


class _NetWrapper(nn.Module):
    """Agile 저장 시 outer wrap 재현 — state_dict 키가 `model.model.net.*` 가 되도록
       `self.net = <diffusion_model>` 패턴의 단순 래퍼."""
    def __init__(self, net: nn.Module):
        super().__init__()
        self.net = net

    def forward(self, *args, **kwargs):
        return self.net(*args, **kwargs)


class PyTorchQuantDPBackend:
    """`backends/__init__.py` 의 DPBackend Protocol 구현 (FP32/PTQ/AgileDP 통합).

    Attributes (DPBackend):
        state_dim, n_obs_steps, n_action_steps, obs_hw
    """
    state_dim: int = 28
    n_obs_steps: int = 0
    n_action_steps: int = 0
    obs_hw: Tuple[int, int] = (0, 0)

    def __init__(self,
                 base_ckpt: str,
                 quant_kind: str = "fp32",
                 quant_ckpt: Optional[str] = None,
                 device: str = "cuda",
                 num_inference_steps: int = 8,
                 use_ema_override: Optional[bool] = None,
                 warmup_iters: int = 3):
        """Args:
            base_ckpt:           학습 FP32 workspace .ckpt 경로 (예: /workspace/ckpts/*.ckpt).
            quant_kind:          'fp32' | 'ptq' | 'agile'.
            quant_ckpt:          PTQ/AgileDP state_dict .pth 경로 (quant_kind != 'fp32' 일 때 필수).
            device:              'cuda' / 'cuda:0' / 'cpu'.
            num_inference_steps: DDIM 추론 step (학습 100 → subsample).
            use_ema_override:    None=cfg.training.use_ema 따르기. True/False=강제.
            warmup_iters:        warmup() 의 zero-obs predict 반복 — Jetson Orin 첫 추론 안정화.
        """
        assert quant_kind in ("fp32", "ptq", "agile"), f"unknown quant_kind: {quant_kind}"
        if quant_kind != "fp32" and not quant_ckpt:
            raise ValueError(f"quant_kind={quant_kind} 는 quant_ckpt 필수.")

        self.base_ckpt = base_ckpt
        self.quant_kind = quant_kind
        self.quant_ckpt = quant_ckpt
        self.device = device
        self.num_inference_steps = int(num_inference_steps)
        self._use_ema_override = use_ema_override
        self.warmup_iters = max(1, int(warmup_iters))
        self._warmed_up = False

        self.cfg = None
        self.policy = None
        self._device_t: Optional[torch.device] = None
        self._qm = None  # QuantModel or QuantModelLoRATaDA_org instance

        self._load()

    # ----- internal: workspace → policy ---------------------------------------
    def _load_fp32_policy(self):
        import dill
        import hydra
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

    # ----- main load dispatch -------------------------------------------------
    def _load(self):
        t0 = time.perf_counter()
        policy, cfg = self._load_fp32_policy()
        self.cfg = cfg
        self._device_t = torch.device(self.device)
        # 메타 추출 (모든 quant_kind 공통)
        self.n_obs_steps = int(cfg.n_obs_steps)
        self.n_action_steps = int(cfg.n_action_steps)
        try:
            cs = list(cfg.shape_meta["obs"]["camera_0"]["shape"])
            self.obs_hw = (int(cs[1]), int(cs[2]))
        except Exception as e:
            _print_flush(f"[PyTorchQuantDP] shape_meta camera_0 추출 실패: {e}")
            self.obs_hw = (0, 0)

        if self.quant_kind == "fp32":
            policy.eval().to(self._device_t)
        elif self.quant_kind == "ptq":
            from quant.quant_model import QuantModel
            qm = QuantModel(policy.model, W_PARAMS, A_PARAMS, need_init=False)
            self._qm = qm
            sd = torch.load(self.quant_ckpt, map_location="cpu")
            # PTQ state_dict 키는 'net.' prefix 로 시작 — strip 후 policy.model 에 직접 load
            sd_strip = {(k[4:] if k.startswith("net.") else k): v for k, v in sd.items()}
            miss, unexp = policy.model.load_state_dict(sd_strip, strict=False)
            if miss or unexp:
                _print_flush(f"[PyTorchQuantDP/ptq] WARN miss={len(miss)} unexp={len(unexp)}")
            qm.set_quant_state(weight_quant=True, act_quant=True)
            policy.eval().to(self._device_t)
        elif self.quant_kind == "agile":
            _ensure_loratada_adapted_forward()
            from quant.quant_model import QuantModelLoRATaDA_org
            original_dm = policy.model
            wrapped = _NetWrapper(original_dm)
            # num_steps=100 = num_train_timesteps (학습 시점). _t_norm = t / 99.
            qw = QuantModelLoRATaDA_org(wrapped, W_PARAMS, A_PARAMS, num_steps=100)
            policy.model = qw
            policy.to(self._device_t)
            qw.set_quant_state(weight_quant=True, act_quant=True)
            self._qm = qw
            # dummy predict_action 1회 → 각 QuantModuleLoRATaDA_org 의 weight_quantizer
            # delta 가 (C,1,1)/(C,1) per-channel shape 으로 lazy 초기화 (UniformAffineQuantizer
            # init_quantization_scale). 그 다음 state_dict 로 실값 덮어쓰기.
            # NOTE: self.policy 는 _load 끝에서야 할당되므로 *로컬 policy* 를 인자로 전달.
            self._dummy_predict_for_init(policy)
            sd_ag = torch.load(self.quant_ckpt, map_location="cpu")
            miss, unexp = policy.load_state_dict(sd_ag, strict=False)
            if miss or unexp:
                _print_flush(f"[PyTorchQuantDP/agile] WARN miss={len(miss)} unexp={len(unexp)}")
            policy.to(self._device_t)  # 로드 후 새로 생성된 param 까지 cuda 보장
            policy.eval()

        # DDIM step override (모든 quant_kind 공통)
        try:
            prev = getattr(policy, "num_inference_steps", None)
            policy.num_inference_steps = self.num_inference_steps
            _print_flush(f"[PyTorchQuantDP/{self.quant_kind}] num_inference_steps {prev} → {self.num_inference_steps}")
        except Exception as e:
            _print_flush(f"[PyTorchQuantDP/{self.quant_kind}] num_inference_steps override 실패: {e}")

        self.policy = policy
        _print_flush(
            f"[PyTorchQuantDP] loaded kind={self.quant_kind} "
            f"base={self.base_ckpt.split('/')[-1]} "
            f"quant_ckpt={(self.quant_ckpt or '-').split('/')[-1]} "
            f"n_obs={self.n_obs_steps} n_act={self.n_action_steps} obs_hw={self.obs_hw} "
            f"({time.perf_counter()-t0:.1f}s)"
        )

    # ----- internal: AgileDP quantizer lazy 초기화 ---------------------------
    def _dummy_predict_for_init(self, policy) -> None:
        """zero obs 로 predict_action 1회 — AgileDP 의 UniformAffineQuantizer 가
        forward 안에서 per-channel shape delta/zero_point 를 만들도록 trigger.
        Args:
            policy: 로컬 policy 객체 (self.policy 는 _load 끝에서야 할당되므로 인자로 받음)."""
        if self.obs_hw == (0, 0):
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
        with torch.no_grad():
            policy.predict_action(obs)

    # ----- DPBackend interface ------------------------------------------------
    def warmup(self) -> None:
        if self._warmed_up:
            return
        if self.policy is None or self.obs_hw == (0, 0):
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
        for _ in range(self.warmup_iters):
            t0 = time.perf_counter()
            with torch.no_grad():
                self.policy.predict_action(obs)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000)
        _print_flush(f"[PyTorchQuantDP/{self.quant_kind}] warmup ({self.warmup_iters} iters) "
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
