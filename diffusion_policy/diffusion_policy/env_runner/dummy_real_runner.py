"""DummyRealRunner — env_runner stub for real-robot DP training.

The base train_diffusion_unet/transformer_hybrid_workspace.py requires an
``env_runner`` instance derived from BaseImageRunner. Sim-based runners
(robomimic_image_runner) need MuJoCo and dataset_path that match. For real
robots we have no in-process simulator, so this runner simply no-ops:
``run(policy)`` returns an empty dict. Set ``training.rollout_every`` to a
large number to effectively skip rollouts (or leave default since it's a
no-op anyway).
"""
import torch
from diffusion_policy.env_runner.base_image_runner import BaseImageRunner


class DummyRealRunner(BaseImageRunner):
    def __init__(self, output_dir, **kwargs):
        super().__init__(output_dir)

    def run(self, policy) -> dict:
        return {}
