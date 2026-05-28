"""measure_all_jetson.py — Jetson 도커 안에서 6 조합 latency + 파라미터 size 측정.

Phase 1 (현재): PyTorch 백엔드 기준 baseline. (TRT 백엔드 측정은 trt_quant_dp.py 가
빌드된 engine 으로 별도 entry 에서 수행 — Phase 5.)

측정 지표:
  1) Inference latency: `backend.predict(obs)` (= policy.predict_action) 의 DDIM 전체
     denoising 시간. warmup 후 N회(기본 10) — mean ± std (ms).
  2) Denoising-model 파라미터 size: policy.model 만의 합산 — *양자화 인식형*
     (QuantModule 류 안의 weight 는 1 byte/elem int8 배포 가정, 그 외 native dtype).
결과는 stdout + /workspace/logs/quant_bench/pytorch_baseline_jetson.{csv,md} 로 저장.

원본 `jetson_deploy.py` / `backends/` 미접촉.

실행:
    docker run --rm --runtime nvidia --network host --privileged -v /dev:/dev \
        -v /home/unitree/g1_dp_jetson_ws:/workspace \
        -e PYTHONPATH=/workspace/g1_dp_jetson:/workspace/diffusion_policy \
        -e WANDB_MODE=offline -w /workspace/g1_dp_jetson \
        g1-dp-jetson:latest \
        python3 -m quant_exp.measure_all_jetson --n-runs 10 --n-warmup 2
"""
from __future__ import annotations
import argparse
import csv
import os
import statistics
import sys
import time

import torch

# /workspace/diffusion_policy 가 PYTHONPATH 에 있어 quant.* 가 import 가능해야 함.
from quant_exp.pytorch_quant_dp import PyTorchQuantDPBackend


# 컨테이너 내부 경로 (jetson docker mount 기준).
CASES = {
    "unet": {
        "base":  "/workspace/ckpts/g1_yellow_drink_unet_ep390_heldout0.01831.ckpt",
        "ptq":   "/workspace/diffusion_policy/quant/PTQ_data/unet_ep390/quantw8a8_naiveq_unet.pth",
        "agile": "/workspace/diffusion_policy/quant/agiledp_data/unet_ep390/best_unet.pth",
        "num_steps": 8,
    },
    "dit": {
        "base":  "/workspace/ckpts/g1_yellow_drink_dit_ep390_heldout0.02599.ckpt",
        "ptq":   "/workspace/diffusion_policy/quant/PTQ_data/dit_ep390/quantw8a8_naiveq.pth",
        "agile": "/workspace/diffusion_policy/quant/agiledp_data/dit_ep390/best.pth",
        "num_steps": 16,
    },
}


def _build_synth_obs(backend, device):
    To = backend.n_obs_steps
    H, W = backend.obs_hw
    obs = {"state": torch.zeros(1, To, 28, device=device)}
    try:
        cam_keys = [k for k in backend.cfg.shape_meta["obs"].keys() if k.startswith("camera_")]
    except Exception:
        cam_keys = ["camera_0", "camera_1", "camera_2"]
    for ck in cam_keys:
        obs[ck] = torch.zeros(1, To, 3, H, W, device=device)
    return obs


def measure_latency(backend, n_runs: int, n_warmup: int, device: str):
    """backend.predict(obs) 의 latency. 합성 obs (영행렬) — latency 는 obs 통계 거의 무관."""
    obs = _build_synth_obs(backend, device)
    for _ in range(n_warmup):
        backend.predict(obs)
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        backend.predict(obs)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000.0)
    return {
        "mean_ms": statistics.mean(times),
        "std_ms":  statistics.stdev(times) if len(times) > 1 else 0.0,
        "min_ms":  min(times),
        "max_ms":  max(times),
        "all_ms":  times,
    }


def measure_param_size(backend, quantized: bool):
    """policy.model (denoising network) 만의 *파라미터* size.
    quantized=False: 모든 param native dtype (대개 fp32 4byte).
    quantized=True: `weight_quantizer` 를 가진 모듈의 `weight` 는 1byte (int8 배포 가정).
                    그 외 (bias/norm/embedding/quantizer.delta/zero_point/delta0/t_scaler/lora) 은 native.
    """
    model = backend.policy.model

    quant_w_ids = set()
    if quantized:
        for m in model.modules():
            if hasattr(m, "weight_quantizer") and getattr(m, "weight_quantizer") is not None:
                w = getattr(m, "weight", None)
                if isinstance(w, torch.Tensor):
                    quant_w_ids.add(id(w))

    total_bytes = 0
    total_params = 0
    qw_params = 0
    fp_params = 0
    for p in model.parameters():
        n = p.numel()
        total_params += n
        if id(p) in quant_w_ids:
            total_bytes += n * 1
            qw_params += n
        else:
            total_bytes += n * p.element_size()
            fp_params += n

    return {
        "total_params": total_params,
        "total_bytes":  total_bytes,
        "total_mb":     total_bytes / (1024.0 ** 2),
        "qw_params":    qw_params,
        "fp_params":    fp_params,
        "fp32_ref_mb":  (total_params * 4) / (1024.0 ** 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-runs",   type=int, default=10)
    ap.add_argument("--n-warmup", type=int, default=2)
    ap.add_argument("--device",   default="cuda")
    ap.add_argument("--models",   nargs="+", default=["unet", "dit"])
    ap.add_argument("--versions", nargs="+", default=["fp32", "ptq", "agile"])
    ap.add_argument("--out-dir",  default="/workspace/logs/quant_bench")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    results = []
    for model_type in args.models:
        for version in args.versions:
            print(f"\n========== {model_type.upper()} / {version.upper()} ==========", flush=True)
            case = CASES[model_type]
            quant_ckpt = case[version] if version != "fp32" else None
            try:
                backend = PyTorchQuantDPBackend(
                    base_ckpt=case["base"],
                    quant_kind=version,
                    quant_ckpt=quant_ckpt,
                    device=args.device,
                    num_inference_steps=case["num_steps"],
                    warmup_iters=3,
                )
                backend.warmup()
                lat = measure_latency(backend, n_runs=args.n_runs,
                                      n_warmup=args.n_warmup, device=args.device)
                sz = measure_param_size(backend, quantized=(version != "fp32"))
            except Exception as e:
                print(f"  [FAIL] {type(e).__name__}: {e}", flush=True)
                results.append({"model": model_type, "version": version,
                                "ok": False, "err": f"{type(e).__name__}: {str(e)[:150]}"})
                torch.cuda.empty_cache()
                continue

            ratio = (sz["fp32_ref_mb"] / sz["total_mb"]) if sz["total_mb"] > 0 else 0.0
            print(f"  latency: {lat['mean_ms']:7.2f} ± {lat['std_ms']:5.2f} ms  "
                  f"(min {lat['min_ms']:.2f} / max {lat['max_ms']:.2f}, n={args.n_runs})", flush=True)
            print(f"  params : total {sz['total_params']:>12,d}    "
                  f"quant_w {sz['qw_params']:>12,d}   fp_other {sz['fp_params']:>10,d}", flush=True)
            print(f"  size   : {sz['total_mb']:7.2f} MB  (FP32 등가 {sz['fp32_ref_mb']:7.2f} MB → {ratio:.2f}x)", flush=True)

            results.append({
                "model": model_type, "version": version, "ok": True,
                "steps":    case["num_steps"],
                "lat_mean": lat["mean_ms"], "lat_std": lat["std_ms"],
                "lat_min":  lat["min_ms"],  "lat_max": lat["max_ms"],
                "params":   sz["total_params"],
                "qw_params": sz["qw_params"], "fp_params": sz["fp_params"],
                "size_mb":  sz["total_mb"], "fp32_ref_mb": sz["fp32_ref_mb"],
            })
            del backend
            torch.cuda.empty_cache()

    # ===== save CSV + MD =====
    csv_path = os.path.join(args.out_dir, "pytorch_baseline_jetson.csv")
    md_path  = os.path.join(args.out_dir, "pytorch_baseline_jetson.md")

    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model","version","steps","lat_mean_ms","lat_std_ms","lat_min_ms","lat_max_ms",
                    "params","qw_params","fp_params","size_mb","fp32_ref_mb","compress_ratio","ok","err"])
        for r in results:
            if not r.get("ok"):
                w.writerow([r["model"], r["version"], "", "","","","", "","","", "","","", False, r.get("err","")])
            else:
                ratio = r["fp32_ref_mb"] / r["size_mb"] if r["size_mb"] > 0 else 0.0
                w.writerow([r["model"], r["version"], r["steps"],
                            f"{r['lat_mean']:.2f}", f"{r['lat_std']:.2f}",
                            f"{r['lat_min']:.2f}",  f"{r['lat_max']:.2f}",
                            r["params"], r["qw_params"], r["fp_params"],
                            f"{r['size_mb']:.2f}", f"{r['fp32_ref_mb']:.2f}", f"{ratio:.2f}",
                            True, ""])

    with open(md_path, "w") as f:
        f.write("# Jetson PyTorch Baseline Measurement\n\n")
        f.write("DPBackend=`PyTorchQuantDPBackend` on Jetson Orin NX (JetPack 5.1.1, TRT 8.5.2.2).\n")
        f.write(f"latency = mean ± std over **{args.n_runs}** runs (warmup={args.n_warmup}).\n")
        f.write("size = denoising-model params only, quant-aware (QuantModule weight = 1 byte/elem).\n\n")
        f.write("| Model | Version | Steps | Latency (ms) | Params | Size (MB) | vs FP32 |\n")
        f.write("|---|---|---|---|---|---|---|\n")
        for r in results:
            if not r.get("ok"):
                f.write(f"| {r['model']} | {r['version']} | FAIL | {r.get('err','')[:60]} | — | — | — |\n")
            else:
                ratio = r["fp32_ref_mb"] / r["size_mb"] if r["size_mb"] > 0 else 0.0
                f.write(f"| {r['model']} | {r['version']} | {r['steps']} | "
                        f"{r['lat_mean']:.1f} ± {r['lat_std']:.1f} | "
                        f"{r['params']:,} | {r['size_mb']:.2f} | {ratio:.2f}× |\n")
        f.write("\n> Note: PyTorch baseline. Quantized 가 FP32 보다 느린 건 fake-quant 시뮬레이션 비용.\n"
                "> 진짜 가속은 TRT int8 빌드 후 측정 — quant_exp/trt_*.py 참고.\n")

    print(f"\n결과 저장: {csv_path}\n          {md_path}", flush=True)

    # ===== summary table =====
    print("\n\n" + "=" * 96, flush=True)
    print("SUMMARY  (PyTorch baseline on Jetson Orin NX; latency = full predict_action with DDIM)", flush=True)
    print("=" * 96, flush=True)
    header = f"{'Model':<6}{'Version':<8}{'Steps':<7}{'Latency (ms)':<24}{'Params':<14}{'Size (MB)':<12}{'vs FP32':<10}"
    print(header, flush=True); print("-" * len(header), flush=True)
    for r in results:
        if not r.get("ok"):
            print(f"{r['model']:<6}{r['version']:<8}FAIL: {r.get('err','')[:50]}", flush=True)
            continue
        lat_str = f"{r['lat_mean']:.1f} ± {r['lat_std']:.1f}"
        ratio = (r["fp32_ref_mb"] / r["size_mb"]) if r["size_mb"] > 0 else 0.0
        print(f"{r['model']:<6}{r['version']:<8}{r['steps']:<7}{lat_str:<24}"
              f"{r['params']:<14,}{r['size_mb']:<12.2f}{ratio:<10.2f}", flush=True)


if __name__ == "__main__":
    main()
