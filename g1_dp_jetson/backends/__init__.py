"""DP 추론 백엔드 추상화.

PyTorch / TensorRT 양쪽이 동일 시그니처를 따른다. `jetson_deploy.py` 가 `--backend`
인자로 둘 중 하나를 선택해 단일 추론 호출 인터페이스로 사용한다.

학습 측 cfg (workspace ckpt) 의 메타 (state_dim, n_obs_steps, n_action_steps, obs_hw)
는 백엔드 로딩 시 결정되어 인스턴스 속성으로 노출 — 호출자는 이 값을 보고 obs 히스토리
deque 크기와 이미지 resize 타깃을 잡는다.
"""
from __future__ import annotations
from typing import Dict, Protocol, Tuple

import numpy as np
import torch


class DPBackend(Protocol):
    """Diffusion Policy 추론 백엔드 추상 인터페이스.

    Attributes:
        state_dim:        DP state 차원. 본 프로젝트는 28D
                          (left_arm7+right_arm7+left_hand7+right_hand7, DEX3).
        n_obs_steps:      과거 obs 누적 스텝 수 To (학습 cfg.n_obs_steps).
        n_action_steps:   chunk 길이 (학습 cfg.n_action_steps, 보통 8).
        obs_hw:           모델이 기대하는 이미지 (H, W). 라이브 프레임 resize 기준.

    Notes:
        - obs 입력 dict 키는 `state` 와 `camera_0`, `camera_1`, ... (shape_meta 와 일치).
        - 단일 task — language conditioning 없음.
    """
    state_dim: int
    n_obs_steps: int
    n_action_steps: int
    obs_hw: Tuple[int, int]

    def warmup(self) -> None:
        """첫 실추론 cold-start (CUDA 커널 컴파일 / TRT 엔진 워밍업) 제거용 dummy 추론.

        구현은 backend 별로 다름. 호출 실패해도 무시 가능하지만, 학습 ckpt 의 cfg
        파라미터가 비정상이면 여기서 빠르게 잡힌다.
        """
        ...

    def predict(self, obs: Dict[str, torch.Tensor]) -> np.ndarray:
        """단발 추론.

        Args:
            obs: {
                'state':    torch.Tensor (1, To, 28) float32 on device,
                'camera_0': torch.Tensor (1, To, 3, H, W) float32 [0,1] on device,
                'camera_1': ...,
                'camera_2': ...,
            }

        Returns:
            action chunk (n_action_steps, 28) float32 numpy on CPU.
            첫 차원은 *시간*. 28D 레이아웃 = [left_arm7, right_arm7, left_hand7,
            right_hand7].
        """
        ...
