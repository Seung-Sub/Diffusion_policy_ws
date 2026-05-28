"""measure_all_trt_jetson.py — TRT INT8 engine 4 조합 latency 측정 (Jetson).

대상: PTQ + AgileDP × UNet/DiT.
지표:
  - Inference latency: TRTRuntimeBackend.predict(obs) = encoder(PyTorch) + DDIM Python loop +
    diffusion engine N step. warmup 후 N회 mean ± std (ms). PyTorch baseline 과 동일 측정법.
  - TRT engine 파일 사이즈 (디스크 기준 MB) — Quant 후 deploy 사이즈의 참고치.

결과:
  - stdout summary table
  - /workspace/logs/quant_bench/trt_int8_jetson.csv / .md

실행:
    docker run --rm --runtime nvidia --network host --privileged -v /dev:/dev \
      -v /home/unitree/g1_dp_jetson_ws:/workspace \
      -e PYTHONPATH=/workspace/g1_dp_jetson:/workspace/diffusion_policy \
      -e PATH=/usr/src/tensorrt/bin:... \
      -w /workspace/g1_dp_jetson g1-dp-jetson:latest \
      python3 -m quant_exp.measure_all_trt_jetson --n-runs 10 --n-warmup 2
"""
from __future__ import annotations
import argparse, csv, os, statistics, sys, time
import torch

from quant_exp.trt_quant_dp import TRTRuntimeBackend


CASES = {
    "unet": {
        "base":  "/workspace/ckpts/g1_yellow_drink_unet_ep390_heldout0.01831.ckpt",
        "ptq":   "/workspace/ckpts/trt/unet_ptq",
        "agile": "/workspace/ckpts/trt/unet_agile",
        "is_dit": False,
        "num_steps": 8,
    },
    "dit": {
        "base":  "/workspace/ckpts/g1_yellow_drink_dit_ep390_heldout0.02599.ckpt",
        "ptq":   "/workspace/ckpts/trt/dit_ptq",
        "agile": "/workspace/ckpts/trt/dit_agile",
        "is_dit": True,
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


def measure_latency(backend, n_runs, n_warmup, device):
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
        "mean": statistics.mean(times),
        "std":  statistics.stdev(times) if len(times) > 1 else 0.0,
        "min":  min(times),
        "max":  max(times),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-runs",   type=int, default=10)
    ap.add_argument("--n-warmup", type=int, default=2)
    ap.add_argument("--device",   default="cuda")
    ap.add_argument("--models",   nargs="+", default=["unet", "dit"])
    ap.add_argument("--versions", nargs="+", default=["ptq", "agile"])
    ap.add_argument("--out-dir",  default="/workspace/logs/quant_bench")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    results = []
    for model_type in args.models:
        for version in args.versions:
            print(f"\n========== {model_type.upper()} / {version.upper()} (TRT INT8) ==========",
                  flush=True)
            case = CASES[model_type]
            engine_dir = case[version]
            engine_path = os.path.join(engine_dir, "diffusion.engine")
            if not os.path.exists(engine_path):
                print(f"  [SKIP] engine 없음: {engine_path}", flush=True)
                results.append({"model": model_type, "version": version,
                                "ok": False, "err": "engine missing"})
                continue
            engine_mb = os.path.getsize(engine_path) / (1024**2)
            try:
                backend = TRTRuntimeBackend(
                    base_ckpt=case["base"], engine_dir=engine_dir,
                    is_dit=case["is_dit"], device=args.device,
                    num_inference_steps=case["num_steps"], warmup_iters=3,
                )
                backend.warmup()
                lat = measure_latency(backend, args.n_runs, args.n_warmup, args.device)
            except Exception as e:
                print(f"  [FAIL] {type(e).__name__}: {e}", flush=True)
                results.append({"model": model_type, "version": version, "ok": False,
                                "err": f"{type(e).__name__}: {str(e)[:200]}"})
                torch.cuda.empty_cache()
                continue

            print(f"  latency: {lat['mean']:7.2f} ± {lat['std']:5.2f} ms  "
                  f"(min {lat['min']:.2f} / max {lat['max']:.2f}, n={args.n_runs})", flush=True)
            print(f"  engine : {engine_mb:.2f} MB", flush=True)
            results.append({
                "model": model_type, "version": version, "ok": True,
                "steps":    case["num_steps"],
                "lat_mean": lat["mean"], "lat_std": lat["std"],
                "lat_min":  lat["min"],  "lat_max": lat["max"],
                "engine_mb": engine_mb,
            })
            del backend
            torch.cuda.empty_cache()

    csv_path = os.path.join(args.out_dir, "trt_int8_jetson.csv")
    md_path  = os.path.join(args.out_dir, "trt_int8_jetson.md")
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model","version","steps","lat_mean_ms","lat_std_ms","lat_min_ms","lat_max_ms",
                    "engine_mb","ok","err"])
        for r in results:
            if not r.get("ok"):
                w.writerow([r["model"], r["version"], "", "","","","", "", False, r.get("err","")])
            else:
                w.writerow([r["model"], r["version"], r["steps"],
                            f"{r['lat_mean']:.2f}", f"{r['lat_std']:.2f}",
                            f"{r['lat_min']:.2f}",  f"{r['lat_max']:.2f}",
                            f"{r['engine_mb']:.2f}", True, ""])

    with open(md_path, "w") as f:
        f.write("# Jetson TRT INT8 Measurement\n\n")
        f.write("DPBackend = `TRTRuntimeBackend` on Jetson Orin NX (JetPack 5.1.1, TRT 8.5.2.2).\n")
        f.write(f"Latency = mean ± std over **{args.n_runs}** runs (warmup={args.n_warmup}).\n")
        f.write("Pipeline = encoder(PyTorch FP32) + DDIM Python loop + diffusion engine (TRT INT8 explicit precision).\n\n")
        f.write("| Model | Version | Steps | Latency (ms) | Engine (MB) |\n")
        f.write("|---|---|---|---|---|\n")
        for r in results:
            if not r.get("ok"):
                f.write(f"| {r['model']} | {r['version']} | FAIL | {r.get('err','')[:80]} | — |\n")
            else:
                f.write(f"| {r['model']} | {r['version']} | {r['steps']} | "
                        f"{r['lat_mean']:.1f} ± {r['lat_std']:.1f} | "
                        f"{r['engine_mb']:.2f} |\n")
        f.write("\n> Symmetric INT8 (zp=0) via deploy-time variance: weight δ=max|w|/127, "
                "activation δ=max(zp,255−zp)*δ_asym/127. AgileDP TaDA scale = t_middle 의 fixed baking. "
                "DiT attention 은 FP32 fallback.\n")

    print(f"\n결과 저장: {csv_path}\n          {md_path}", flush=True)

    print("\n\n" + "=" * 78, flush=True)
    print("SUMMARY  (TRT INT8 on Jetson Orin NX)", flush=True)
    print("=" * 78, flush=True)
    header = f"{'Model':<6}{'Version':<8}{'Steps':<7}{'Latency (ms)':<22}{'Engine (MB)':<14}"
    print(header, flush=True); print("-" * len(header), flush=True)
    for r in results:
        if not r.get("ok"):
            print(f"{r['model']:<6}{r['version']:<8}FAIL: {r.get('err','')[:50]}", flush=True)
            continue
        lat_str = f"{r['lat_mean']:.1f} ± {r['lat_std']:.1f}"
        print(f"{r['model']:<6}{r['version']:<8}{r['steps']:<7}{lat_str:<22}"
              f"{r['engine_mb']:<14.2f}", flush=True)


if __name__ == "__main__":
    main()
