"""TensorRT 백엔드 (Phase 4 작업 — 현재 스켈레톤).

설계:
- Diffusion Policy 는 (vision encoder × C 카메라) + (UNet noise predictor) + (DDIM
  scheduler) 로 구성. UNet 이 추론 비용의 대부분.
- ONNX export 시 분리:
    encoder.engine   : N 카메라 입력 (각각 (B,To,C,H,W) 또는 (B,C,H,W)) → 특징
    unet.engine      : (sample, t, cond_features) → noise prediction
- DDIM scheduler 은 Python (numpy) 으로 유지 — 100→8 step subsample 후 N step 반복:
    sample_t-1 = scheduler.step(sample_t, noise_pred, t)
- Phase 4 에서 채워야 할 것:
  * `_run_encoder()` / `_run_unet()` 의 TRT engine 실행 코드 (CUDA buffer alloc + bind)
  * DDIM scheduler 호출 흐름
  * 출력 action 정규화 inverse (학습 cfg 의 normalizer)
"""
from __future__ import annotations
from typing import Dict, Tuple

import numpy as np
import torch
import logging_mp

logger = logging_mp.getLogger(__name__)


class TRTDPBackend:
    """DPBackend Protocol 구현 (TensorRT). 현재 스켈레톤 — predict 는 NotImplementedError.

    `backends/trt_export.py` 가 학습 .ckpt → ONNX → .engine 변환을 담당.
    런타임에서는 변환된 engine + 메타(state_dim/n_obs_steps/n_action_steps/obs_hw)
    를 메타 json 으로 함께 저장 후 로드.
    """

    state_dim: int = 28
    n_obs_steps: int = 0
    n_action_steps: int = 0
    obs_hw: Tuple[int, int] = (0, 0)

    def __init__(self,
                 engine_path: str,
                 meta_path: str = None,
                 device: int = 0):
        """Args:
            engine_path: 디렉토리 (예: /workspace/ckpts/trt/dp/) — 안에
                `encoder.engine`, `unet.engine`, `meta.json` 위치 가정.
            meta_path: meta.json override. None 이면 engine_path/meta.json.
            device: GPU index.
        """
        self.engine_path = engine_path
        self.meta_path = meta_path or f"{engine_path}/meta.json"
        self.device = int(device)

        # TODO Phase 4:
        #   - tensorrt.Runtime() + tensorrt.Logger
        #   - engine = runtime.deserialize_cuda_engine(open(.engine,'rb').read())
        #   - context = engine.create_execution_context()
        #   - CUDA buffers (pycuda or torch device tensor) per binding
        self._encoder_engine = None
        self._encoder_ctx = None
        self._unet_engine = None
        self._unet_ctx = None

        self._load_meta()

    def _load_meta(self) -> None:
        """meta.json (학습 cfg 에서 추출) — n_obs_steps / n_action_steps / obs_hw /
        state_dim / camera_keys / scheduler params(num_train_timesteps, set_timesteps_N,
        prediction_type=epsilon|sample, normalizer stats).
        """
        import json
        import os
        if not os.path.exists(self.meta_path):
            raise FileNotFoundError(f"TRT meta.json 없음: {self.meta_path}")
        with open(self.meta_path) as f:
            meta = json.load(f)
        self.n_obs_steps = int(meta["n_obs_steps"])
        self.n_action_steps = int(meta["n_action_steps"])
        self.obs_hw = (int(meta["obs_hw"][0]), int(meta["obs_hw"][1]))
        self.state_dim = int(meta.get("state_dim", 28))
        self.camera_keys = list(meta.get("camera_keys", ["camera_0", "camera_1", "camera_2"]))
        self._meta = meta
        logger.info(f"[TRT] meta loaded: n_obs={self.n_obs_steps} n_act={self.n_action_steps} "
                    f"obs_hw={self.obs_hw} cams={self.camera_keys}")

    # ----- DPBackend interface ----------------------------------------------
    def warmup(self) -> None:
        """zero obs 로 predict 1회. TRT 첫 실행 비용 제거."""
        if self.n_obs_steps == 0:
            return
        H, W = self.obs_hw
        dev = torch.device(f"cuda:{self.device}")
        obs = {"state": torch.zeros(1, self.n_obs_steps, self.state_dim, device=dev)}
        for k in self.camera_keys:
            obs[k] = torch.zeros(1, self.n_obs_steps, 3, H, W, device=dev)
        try:
            self.predict(obs)
            logger.info("[TRT] warmup done")
        except NotImplementedError:
            logger.warning("[TRT] warmup skipped — predict 미구현")

    def predict(self, obs: Dict[str, torch.Tensor]) -> np.ndarray:
        """Phase 4 구현 대상.

        흐름:
            1) 각 camera key 의 (1,To,3,H,W) tensor → encoder TRT 실행 → feat (1,To,F)
            2) state (1,To,28) 와 concat → cond (1,To,F+28)
            3) DDIM scheduler.set_timesteps(N), sample ~ randn(1, horizon, action_dim)
            4) for t in scheduler.timesteps:
                   noise_pred = unet TRT (sample, t, cond)
                   sample = scheduler.step(noise_pred, t, sample).prev_sample
            5) action_pred = sample, action = action_pred[:, start:end, :]
               (n_action_steps 슬라이스)
            6) normalizer inverse → (1, n_action_steps, 28) np.float32
            7) return [0] → (n_action_steps, 28)
        """
        raise NotImplementedError(
            "TRTDPBackend.predict 는 Phase 4 에서 구현됨. 현재는 --backend pytorch 사용."
        )
