"""DP workspace .ckpt → ONNX → TensorRT .engine 변환 도구 (Phase 4).

설계:
  ckpt → workspace → policy (ema_model)
       → vision encoder (학습 cfg.shape_meta camera_0 의 encoder 모듈) → ONNX → TRT
       → UNet (policy.model 의 noise predictor) → ONNX → TRT
       → meta.json (n_obs_steps, n_action_steps, obs_hw, normalizer stats, ...)

CLI (Phase 4 채울 예정):
    python3 backends/trt_export.py \\
        --ckpt /workspace/ckpts/latest.ckpt \\
        --out-dir /workspace/ckpts/trt/dp/ \\
        --fp16
"""
from __future__ import annotations
import argparse


def _parse_args(argv=None):
    p = argparse.ArgumentParser(description="DP ckpt → TRT engines 변환 (Phase 4 작업).")
    p.add_argument("--ckpt", required=True, help="workspace .ckpt 경로.")
    p.add_argument("--out-dir", required=True, help="결과 .engine + meta.json 출력 디렉토리.")
    p.add_argument("--fp16", action="store_true", help="TensorRT FP16 빌더 플래그.")
    p.add_argument("--workspace-bytes", type=int, default=2 * (1 << 30),
                   help="TRT builder workspace size (bytes). 기본 2GB.")
    p.add_argument("--device", default="cuda", help="ONNX export 시 PyTorch 모델 위치.")
    return p.parse_args(argv)


def _load_policy(ckpt_path: str, device: str):
    """PyTorch DP backend 의 _load 와 동일 절차로 policy(workspace.ema_model) 반환."""
    from backends.pytorch_dp import PyTorchDPBackend
    b = PyTorchDPBackend(ckpt_path=ckpt_path, device=device, num_inference_steps=8)
    return b.policy, b.cfg


def export_vision_encoder(policy, cfg, out_path: str) -> None:
    """Phase 4: policy 의 카메라 인코더 (ResNet 등) → ONNX.

    학습 측 base_image_policy / vision_encoder 의 forward 시그니처에 맞게
    dummy input 만들고 torch.onnx.export. opset 17 권장.
    """
    raise NotImplementedError("vision encoder ONNX export — Phase 4")


def export_unet(policy, cfg, out_path: str) -> None:
    """Phase 4: UNet noise predictor → ONNX.

    DDIM step 의 unet forward (sample, t, cond) — sample dtype float32, t scalar,
    cond (B, To, F). dynamic_axes 로 batch 차원 가변.
    """
    raise NotImplementedError("UNet ONNX export — Phase 4")


def onnx_to_engine(onnx_path: str, engine_path: str,
                   fp16: bool = True, workspace_bytes: int = 2 * (1 << 30)) -> None:
    """Phase 4: trtexec 또는 tensorrt.Builder API 로 ONNX → engine.

    Jetson Orin NX 에 이미 trtexec 가 있으므로 subprocess 호출이 가장 단순:
        trtexec --onnx=... --saveEngine=... --fp16 --memPoolSize=workspace:2048
    """
    raise NotImplementedError("ONNX → TRT engine — Phase 4")


def write_meta(cfg, out_dir: str) -> None:
    """학습 cfg 에서 n_obs_steps / n_action_steps / shape_meta / scheduler 추출 후
    meta.json 저장. TRT 런타임 (TRTDPBackend._load_meta) 가 읽어 사용.
    """
    raise NotImplementedError("meta.json 기록 — Phase 4")


def main(argv=None) -> int:
    args = _parse_args(argv)
    print(f"[trt_export] 미구현 — Phase 4 작업. 인자만 파싱: {vars(args)}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
