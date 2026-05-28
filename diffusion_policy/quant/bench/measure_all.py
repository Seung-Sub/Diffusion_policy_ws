"""measure_all.py — FP32 / PTQ / AgileDP × U-Net / DiT  (총 6 조합) 측정.

측정 지표:
  1) Inference latency: policy.predict_action(obs) 의 *DDIM 전체 denoising* latency.
     warmup 후 N회 반복 (기본 10) → mean ± std (ms).
  2) Denoising-model parameter size: policy.model 만의 파라미터 size (bytes).
     *양자화 인식형* — QuantModule 안에 들어간 weight 는 1 byte/elem (int8 배포 가정),
     그 외 (bias, norm, embedding, t_scaler MLP, loraA/B, delta/zero_point/delta0 등)
     는 native dtype (대개 fp32). VRAM 측정 아님.

원본 DP 파이프라인은 한 줄도 수정하지 않음 — 모든 변경/로딩 절차는 본 스크립트
프로세스 안에서만 효력.

실행 예:
  cd /home/kist/diffusion_policy
  PYTHONPATH=/home/kist/diffusion_policy:/home/kist/G1_Teleop_Datacollection \
    python -m quant.bench.measure_all --n-runs 10 --n-warmup 2

NOTE:
  - cuda device 가용 가정. CPU에서 돌리려면 --device cpu.
  - 합성 obs(영행렬)를 사용 — latency는 입력 통계에 거의 무관.
"""
from __future__ import annotations
import argparse
import statistics
import sys
import time

import torch
import torch.nn as nn

import hydra
import dill


# ---------------------------------------------------------------------------
# Constants — quant 파라미터는 학습/저장 시 사용한 값과 동일해야 shape 호환
# ---------------------------------------------------------------------------
W_PARAMS = {"n_bits": 8, "symmetric": False, "channel_wise": True,  "scale_method": "max"}
A_PARAMS = {"n_bits": 8, "symmetric": False, "channel_wise": False, "scale_method": "max"}

# 모델별 체크포인트 경로 (READ-ONLY 참조) + 배포에 쓰던 inference step
CASES = {
    "unet": {
        "fp32":  "/home/kist/G1_Teleop_Datacollection/checkpoints/g1_yellow_drink_unet_ep390_heldout0.01831.ckpt",
        "ptq":   "/home/kist/diffusion_policy/quant/PTQ_data/unet_ep390/quantw8a8_naiveq_unet.pth",
        "agile": "/home/kist/diffusion_policy/quant/agiledp_data/unet_ep390/best_unet.pth",
        "num_steps": 8,
        "is_dit": False,
    },
    "dit": {
        "fp32":  "/home/kist/G1_Teleop_Datacollection/checkpoints/g1_yellow_drink_dit_ep390_heldout0.02599.ckpt",
        "ptq":   "/home/kist/diffusion_policy/quant/PTQ_data/dit_ep390/quantw8a8_naiveq.pth",
        "agile": "/home/kist/diffusion_policy/quant/agiledp_data/dit_ep390/best.pth",
        "num_steps": 16,
        "is_dit": True,
    },
}


# ---------------------------------------------------------------------------
# AgileDP 로딩에 필요한 보조 클래스/패치 — quant/ 외부 production 미접촉
# ---------------------------------------------------------------------------

class _NetWrapper(nn.Module):
    """저장 시점의 outer wrapping 재현 — Agile state_dict 가 'model.model.net.*' 키를
    갖도록 `self.net = <diffusion model>` 패턴을 갖는 단순 래퍼."""
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, *args, **kwargs):
        return self.net(*args, **kwargs)


def _install_loratada_adapted_forward():
    """QuantModelLoRATaDA_org.forward 를 *args/**kwargs 패스스루로 monkey-patch.
       UNet kwargs / DiT positional cond 둘 다 안전. _t_norm 설정 동작은 유지.
       (production quant_model.py 파일은 미접촉.)
    """
    from quant.quant_model import QuantModelLoRATaDA_org
    if getattr(QuantModelLoRATaDA_org, "_patched_for_bench", False):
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
    QuantModelLoRATaDA_org._patched_for_bench = True


# ---------------------------------------------------------------------------
# 로딩
# ---------------------------------------------------------------------------

def _load_fp32_policy(base_ckpt_path: str):
    """FP32 base ckpt → DiffusionXImagePolicy (ema_model 우선)."""
    payload = torch.load(open(base_ckpt_path, "rb"),
                         pickle_module=dill, map_location="cpu", weights_only=False)
    cfg = payload["cfg"]
    cls = hydra.utils.get_class(cfg._target_)
    ws = cls(cfg)
    ws.load_payload(payload, exclude_keys=None, include_keys=None)
    policy = ws.ema_model if (hasattr(ws, "ema_model") and ws.ema_model is not None) else ws.model
    return policy, cfg


def load_policy(version: str, model_type: str, device: str):
    """6 조합 중 하나를 통일 인터페이스로 로드.
    Returns: (policy, cfg, quant_wrapper_or_None).
    """
    case = CASES[model_type]
    policy, cfg = _load_fp32_policy(case["fp32"])

    if version == "fp32":
        policy.to(device).eval()
        policy.num_inference_steps = case["num_steps"]
        return policy, cfg, None

    if version == "ptq":
        from quant.quant_model import QuantModel
        # QuantModel(policy.model, ...) 는 in-place refactor — qm.model is policy.model
        qm = QuantModel(policy.model, W_PARAMS, A_PARAMS, need_init=False)
        sd = torch.load(case["ptq"], map_location="cpu", weights_only=False)
        # 'net.' prefix strip 후 policy.model 에 직접 load
        sd_stripped = {(k[4:] if k.startswith("net.") else k): v for k, v in sd.items()}
        miss, unexp = policy.model.load_state_dict(sd_stripped, strict=False)
        if miss or unexp:
            print(f"  [PTQ load warn] miss={len(miss)} unexp={len(unexp)}", flush=True)
        qm.set_quant_state(weight_quant=True, act_quant=True)
        policy.to(device).eval()
        policy.num_inference_steps = case["num_steps"]
        return policy, cfg, qm

    if version == "agile":
        _install_loratada_adapted_forward()
        from quant.quant_model import QuantModelLoRATaDA_org
        original_dm = policy.model
        wrapped = _NetWrapper(original_dm)
        qw = QuantModelLoRATaDA_org(wrapped, W_PARAMS, A_PARAMS, num_steps=100)
        policy.model = qw
        policy.to(device)

        # quant 활성화 + dummy forward → quantizer.delta/zero_point per-channel lazy init
        qw.set_quant_state(weight_quant=True, act_quant=True)
        Da = 28
        x_dum = torch.zeros(1, 16, Da, device=device)
        t_dum = torch.tensor(50, device=device)
        with torch.no_grad():
            if case["is_dit"]:
                # DiT cond shape (B, T', C) — T'=n_obs_steps=2, C=robomimic feat
                qw(x_dum, t_dum, torch.zeros(1, 2, 220, device=device))
            else:
                # UNet global_cond shape (B, C)
                qw(x_dum, t_dum, local_cond=None,
                   global_cond=torch.zeros(1, 3128, device=device))

        sd = torch.load(case["agile"], map_location="cpu", weights_only=False)
        miss, unexp = policy.load_state_dict(sd, strict=False)
        if miss or unexp:
            print(f"  [Agile load warn] miss={len(miss)} unexp={len(unexp)}", flush=True)
        policy.to(device)  # load 후 새로 생성됐을 수 있는 param 도 cuda 보장
        policy.eval()
        policy.num_inference_steps = case["num_steps"]
        return policy, cfg, qw

    raise ValueError(f"unknown version: {version}")


# ---------------------------------------------------------------------------
# Latency 측정 (predict_action = DDIM N step + obs encoder)
# ---------------------------------------------------------------------------

def _build_synth_obs(cfg, device):
    To = int(cfg.n_obs_steps)
    H  = int(cfg.shape_meta['obs']['camera_0']['shape'][1])
    W  = int(cfg.shape_meta['obs']['camera_0']['shape'][2])
    obs = {"state": torch.zeros(1, To, 28, device=device)}
    for ck in ("camera_0", "camera_1", "camera_2"):
        obs[ck] = torch.zeros(1, To, 3, H, W, device=device)
    return obs


def measure_latency(policy, cfg, device: str, n_runs: int, n_warmup: int):
    obs = _build_synth_obs(cfg, device)
    with torch.no_grad():
        # warmup
        for _ in range(n_warmup):
            _ = policy.predict_action(obs)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        # 측정
        times_ms = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            _ = policy.predict_action(obs)
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            times_ms.append((time.perf_counter() - t0) * 1000.0)
    return {
        "mean_ms": statistics.mean(times_ms),
        "std_ms":  statistics.stdev(times_ms) if len(times_ms) > 1 else 0.0,
        "min_ms":  min(times_ms),
        "max_ms":  max(times_ms),
        "all_ms":  times_ms,
    }


# ---------------------------------------------------------------------------
# Param size 측정 (denoising 모델 = policy.model만)
# ---------------------------------------------------------------------------

def measure_param_size(policy, quantized: bool):
    """policy.model 만의 *파라미터* size 계산.

    quantized=False: 모든 param 을 native dtype (대개 fp32 = 4 byte/elem) 으로 카운트.
    quantized=True : `weight_quantizer` 속성을 가진 모듈(QuantModule 류) 안의 `weight`
                     텐서는 1 byte/elem (int8 배포 가정). 그 외 모든 param 은 native.
                     - bias, norm, embedding: native
                     - weight_quantizer/act_quantizer 의 delta/zero_point: native
                     - delta0 (buffer): 본 함수는 *parameters* 만 셈 → 자동 제외
                     - t_scaler, loraA, loraB: native (fp32) — 배포 시 dequant 보정용 잔존
    """
    model = policy.model

    # 1) "quantized weight" 로 간주할 텐서 ID 셋 구축
    quant_w_ids = set()
    if quantized:
        for m in model.modules():
            # QuantModule, QuantModuleLoRA, QuantModuleLoRATaDA, QuantModuleLoRATaDA_org 모두
            # weight_quantizer 속성을 갖는다 → 그 모듈의 .weight 가 양자화 대상.
            if hasattr(m, "weight_quantizer") and getattr(m, "weight_quantizer") is not None:
                w = getattr(m, "weight", None)
                if isinstance(w, torch.Tensor):
                    quant_w_ids.add(id(w))
            # QuantMultiheadAttention 의 in_proj_weight (만약 quantize 됐다면)
            ipw = getattr(m, "in_proj_weight", None)
            if isinstance(ipw, torch.Tensor) and hasattr(m, "weight_quantizer") and m.weight_quantizer is not None:
                quant_w_ids.add(id(ipw))

    # 2) param 순회
    total_bytes = 0
    total_params = 0
    qw_params = 0
    fp_params = 0
    qw_bytes = 0
    fp_bytes = 0
    for p in model.parameters():
        n = p.numel()
        total_params += n
        if id(p) in quant_w_ids:
            total_bytes += n * 1
            qw_params += n
            qw_bytes += n * 1
        else:
            total_bytes += n * p.element_size()
            fp_params += n
            fp_bytes += n * p.element_size()

    return {
        "total_params":   total_params,
        "total_bytes":    total_bytes,
        "total_mb":       total_bytes / (1024.0 ** 2),
        "qw_params":      qw_params,
        "qw_bytes":       qw_bytes,
        "fp_params":      fp_params,
        "fp_bytes":       fp_bytes,
        "fp32_ref_mb":    (total_params * 4) / (1024.0 ** 2),  # FP32 등가 (비교 기준)
    }


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-runs",   type=int, default=10, help="latency 측정 반복 (warmup 제외)")
    ap.add_argument("--n-warmup", type=int, default=2,  help="warmup 회수")
    ap.add_argument("--device",   default="cuda")
    ap.add_argument("--models",   nargs="+", default=["unet","dit"])
    ap.add_argument("--versions", nargs="+", default=["fp32","ptq","agile"])
    args = ap.parse_args()

    results = []
    for model_type in args.models:
        for version in args.versions:
            print(f"\n========== {model_type.upper()}  /  {version.upper()} ==========", flush=True)
            try:
                policy, cfg, qw = load_policy(version, model_type, args.device)
            except Exception as e:
                print(f"  [LOAD FAIL] {type(e).__name__}: {e}", flush=True)
                results.append({
                    "model": model_type, "version": version,
                    "ok": False, "err": f"{type(e).__name__}: {str(e)[:150]}",
                })
                torch.cuda.empty_cache()
                continue

            print(f"  num_inference_steps = {policy.num_inference_steps}", flush=True)
            try:
                lat = measure_latency(policy, cfg, args.device, args.n_runs, args.n_warmup)
                sz  = measure_param_size(policy, quantized=(version != "fp32"))
            except Exception as e:
                print(f"  [MEASURE FAIL] {type(e).__name__}: {e}", flush=True)
                results.append({
                    "model": model_type, "version": version,
                    "ok": False, "err": f"{type(e).__name__}: {str(e)[:150]}",
                })
                del policy, qw
                torch.cuda.empty_cache()
                continue

            print(f"  latency: {lat['mean_ms']:7.2f} ± {lat['std_ms']:5.2f} ms  "
                  f"(min {lat['min_ms']:.2f} / max {lat['max_ms']:.2f}, n={args.n_runs})", flush=True)
            print(f"  params : total {sz['total_params']:>12,d}    "
                  f"quant_w {sz['qw_params']:>12,d}   fp_other {sz['fp_params']:>10,d}", flush=True)
            print(f"  size   : {sz['total_mb']:7.2f} MB    "
                  f"(FP32 등가 {sz['fp32_ref_mb']:7.2f} MB → 압축률 "
                  f"{sz['fp32_ref_mb']/max(sz['total_mb'],1e-9):.2f}x)", flush=True)

            results.append({
                "model": model_type, "version": version, "ok": True,
                "steps":    policy.num_inference_steps,
                "lat_mean": lat["mean_ms"], "lat_std": lat["std_ms"],
                "lat_min":  lat["min_ms"],  "lat_max": lat["max_ms"],
                "params":   sz["total_params"],
                "qw_params": sz["qw_params"], "fp_params": sz["fp_params"],
                "size_mb":  sz["total_mb"],
                "fp32_ref_mb": sz["fp32_ref_mb"],
            })

            del policy, qw
            torch.cuda.empty_cache()

    # ===== Summary table =====
    print("\n\n" + "=" * 92)
    print("SUMMARY  (latency = full predict_action with DDIM N steps; size = denoising-model params only)")
    print("=" * 92)
    header = f"{'Model':<6}{'Version':<8}{'Steps':<7}{'Latency (ms)':<22}{'Params':<14}{'Size (MB)':<12}{'vs FP32':<10}"
    print(header); print("-" * len(header))
    for r in results:
        if not r.get("ok", False):
            print(f"{r['model']:<6}{r['version']:<8}{'FAIL':<7}{r.get('err',''):<22}")
            continue
        lat_str = f"{r['lat_mean']:.1f} ± {r['lat_std']:.1f}"
        compress = (r["fp32_ref_mb"] / r["size_mb"]) if r["size_mb"] > 0 else 0.0
        print(f"{r['model']:<6}{r['version']:<8}{r['steps']:<7}"
              f"{lat_str:<22}{r['params']:<14,}{r['size_mb']:<12.2f}{compress:<10.2f}")
    print("=" * 92)


if __name__ == "__main__":
    main()
