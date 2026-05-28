"""trt_export_quant.py — FP32/PTQ/AgileDP × U-Net/DiT 를 TRT engine 으로 빌드.

Phase 2 (skipped per user request): FP32 TRT 빌드 스킵.
Phase 3 (current): PTQ — fake_quantize_*_affine (symmetric INT8) ONNX QDQ → INT8 engine.
Phase 4 (TBD):     AgileDP — LoRA fold + QDQ → INT8 engine.

검증된 사실 (Jetson 도커 toy probe 실측):
  - PyTorch fake_quantize_per_channel_affine + _per_tensor_affine → ONNX export 시
    QuantizeLinear/DequantizeLinear 노드로 자동 생성 (opset 17).
  - TRT 8.5.2.2 (JetPack 5.1.1) 는 explicit precision INT8 에서 zero_point=0 (symmetric)
    만 허용. asymmetric (zp≠0) 은 ModelImporter 가 거부.
  - 따라서 우리 학습된 PTQ/AgileDP (asymmetric) 는 deploy-time symmetric 변환 필요.

설계:
  - Encoder(MultiImageObsEncoder / robomimic ObsEncoder)는 PyTorch 그대로 — quant 대상 아니라
    TRT 변환 우선순위 낮음. 본 스크립트는 *diffusion network 만* engine 화.
  - DDIM scheduler 는 Python (numpy/torch) 유지 — set_timesteps(N) 호출 후 N step 반복.
  - 출력 산출물 구조:
        <out>/<model>_<version>/
          ├── diffusion.onnx
          ├── diffusion.engine
          └── meta.json    (런타임 backend 가 읽을 메타: dims, scheduler, ...)

분리 export 의 장점:
  - PTQ/AgileDP 가 *diffusion network 안의* QuantModule 만 wrap → diffusion engine 만
    INT8 로 다시 만들면 됨 (encoder 는 항상 FP32). 결과적으로 6 조합이 (encoder×1 + diffusion×6).

CLI:
    # Phase 2 (FP32 만):
    python3 -m quant_exp.trt_export_quant --models unet dit --versions fp32
    # Phase 3-4 추가 후:
    python3 -m quant_exp.trt_export_quant --models unet dit --versions fp32 ptq agile

원본 backends/trt_export.py 와 backends/trt_dp.py 는 미접촉 (스켈레톤 그대로 유지).
"""
from __future__ import annotations
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional, Tuple

import torch
import torch.nn as nn


def _print_flush(msg: str) -> None:
    print(msg, flush=True)
    sys.stdout.flush()


# ---------------------------------------------------------------------------
# PTQ: 학습된 asymmetric QuantModule 의 quantizer 를 symmetric INT8 (zp=0) 로
# 재계산해서 fake_quantize_*_affine 기반 forward 로 swap (export-only).
#
# 변환 공식:
#   Weight (per-channel, axis=0):
#       δ_sym[c] = max(|w[c]|) / 127     (weight 텐서에서 직접 측정 — 학습된 weight 값 보존)
#       zp_sym   = 0  (int32)
#       signed int8 [-128, 127]
#   Activation (per-tensor):
#       원래 asymmetric range = [-zp*δ, (255-zp)*δ]
#       δ_sym = max(zp, 255-zp) * δ / 127
#       zp_sym = 0
#
# 학습된 weight value 는 *변경하지 않음* — scale 만 재계산. QuantModule 본체 코드도
# 미접촉 (forward 만 인스턴스 단위로 monkey-patch).
# ---------------------------------------------------------------------------

def _ptq_sym_scales_for_module(qm) -> tuple:
    """학습된 QuantModule 의 asymmetric weight/act quantizer 로부터 symmetric scale 재계산."""
    w = qm.weight.detach()
    C_out = w.shape[0]
    w_flat = w.reshape(C_out, -1)
    w_absmax = w_flat.abs().max(dim=1).values            # (C_out,)
    w_scale = (w_absmax / 127.0).clamp_min(1e-8).to(torch.float32)
    w_zp = torch.zeros(C_out, dtype=torch.int32, device=w.device)

    a_q = qm.act_quantizer
    a_scale_val = 0.01
    if a_q is not None and a_q.delta is not None:
        d = a_q.delta.detach()
        z = a_q.zero_point.detach()
        d_val = float(d.abs().max().item())
        z_val = float(z.round().item()) if z.numel() == 1 else float(z.round().abs().max().item())
        x_absmax = max(z_val, 255.0 - z_val) * d_val
        a_scale_val = max(x_absmax / 127.0, 1e-8)
    a_scale = torch.tensor(a_scale_val, dtype=torch.float32, device=w.device)
    return w_scale, w_zp, a_scale


# ---------------------------------------------------------------------------
# AgileDP: QuantModuleLoRATaDA_org → export-only forward
#
# 변환 사실 (quant_layer.py:1011-1057, _org forward 확인):
#   - LoRA fold: Linear  → w_eff = w + (loraB(loraA(I))).T
#                Conv1d  → w_eff = w + (loraB.weight.squeeze(-1) @ loraA.weight.reshape(r,-1)).reshape(out,in,k)
#   - TaDA 동적 act scale: forward 안에서 매번 aq.zero_point.zero_() → 학습된 zp 무시,
#     사실상 symmetric activation. effective act scale = delta0 / s_t,
#     where s_t = t_scaler(t/num_steps-1).
#   - Deploy baking: t_middle (기본 num_steps/2) 의 s_t 1회 계산해 fixed scale 사용.
#     → 추론 시 timestep 무관하게 같은 scale (1차 구현, TRT explicit precision 호환).
# ---------------------------------------------------------------------------

def _agile_fold_lora_weight(qm) -> torch.Tensor:
    """LoRA fold: w_eff = w + lora_B @ lora_A. Conv1d/Linear 각각 정확한 산술."""
    import torch.nn.functional as F
    w = qm.weight.detach()
    with torch.no_grad():
        if qm.fwd_func is F.conv1d:
            A = qm.loraA.weight                       # (r, in, k)
            B = qm.loraB.weight.squeeze(-1)           # (out, r)
            r, in_c, k = A.shape
            out_c = B.shape[0]
            lora_w = (B @ A.reshape(r, -1)).reshape(out_c, in_c, k)
        else:  # F.linear
            E = torch.eye(w.shape[1], device=w.device, dtype=w.dtype)
            lora_w = qm.loraB(qm.loraA(E)).T          # (out, in)
        w_eff = (w + lora_w).to(torch.float32)
    return w_eff


def _agile_fixed_taDA_scale(qm, t_middle: int, num_steps: int) -> float:
    """t=t_middle 의 TScaler 출력 s 로 effective act scale = delta0 / s 계산."""
    den = max(num_steps - 1, 1)
    t_norm = torch.tensor([[float(t_middle) / float(den)]],
                          dtype=torch.float32, device=qm.delta0.device)
    with torch.no_grad():
        s = float(qm.t_scaler(t_norm).item())
    delta0 = float(qm.delta0.item())
    return max(delta0 / max(s, 1e-8), 1e-8)


def _agile_sym_weight_scale(w_eff: torch.Tensor):
    """LoRA-folded weight 의 per-channel symmetric scale."""
    C_out = w_eff.shape[0]
    w_flat = w_eff.reshape(C_out, -1)
    w_absmax = w_flat.abs().max(dim=1).values
    w_scale = (w_absmax / 127.0).clamp_min(1e-8).to(torch.float32)
    w_zp = torch.zeros(C_out, dtype=torch.int32, device=w_eff.device)
    return w_scale, w_zp


def _patch_agile_for_export(policy_model: nn.Module, num_steps: int = 100,
                             t_middle: int = 50) -> dict:
    """AgileDP QuantModuleLoRATaDA_org / QuantModule 의 forward 를 export-only 로 swap.
    QuantMultiheadAttention 은 카운트만 (PTQ 와 동일 정책: attention 은 FP32 fallback)."""
    from quant.quant_layer import (
        QuantModule, QuantMultiheadAttention, QuantModuleLoRATaDA_org
    )

    counts = {"QuantModuleLoRATaDA_org": 0, "QuantModule": 0,
              "QuantMultiheadAttention": 0, "skipped": 0}

    for name, m in policy_model.named_modules():
        if isinstance(m, QuantModuleLoRATaDA_org):
            try:
                w_eff = _agile_fold_lora_weight(m)
                w_scale, w_zp = _agile_sym_weight_scale(w_eff)
                a_scale_val = _agile_fixed_taDA_scale(m, t_middle, num_steps)
                a_scale = torch.tensor(a_scale_val, dtype=torch.float32,
                                       device=m.delta0.device)
            except Exception as e:
                counts["skipped"] += 1
                _print_flush(f"  [skip] {name}: {type(e).__name__}: {e}")
                continue
            # IMPORTANT: register_buffer 로 큰 w_eff 를 등록하면 ONNX 가 attribute(inline) 로
            # export → 1.3GB 가 graph 본체에 박혀 external 변환 안 됨 → trtexec OOM.
            # 대신 self.weight.data 를 LoRA-folded 값으로 in-place 교체 → nn.Parameter 유지 →
            # ONNX initializer → external 변환 가능 (PTQ 와 동일 패턴).
            with torch.no_grad():
                if m.weight.shape != w_eff.shape:
                    raise RuntimeError(f"w_eff shape mismatch: {w_eff.shape} vs {m.weight.shape}")
                m.weight.data.copy_(w_eff.to(m.weight.dtype))
            m.register_buffer("_qdq_w_scale", w_scale, persistent=False)
            m.register_buffer("_qdq_w_zp",    w_zp,    persistent=False)
            m.register_buffer("_qdq_a_scale", a_scale, persistent=False)

            def forward_export(self, input):
                if self.use_act_quant:
                    input = torch.fake_quantize_per_tensor_affine(
                        input, float(self._qdq_a_scale.item()), 0, -128, 127)
                if self.use_weight_quant:
                    weight = torch.fake_quantize_per_channel_affine(
                        self.weight, self._qdq_w_scale, self._qdq_w_zp,
                        0, -128, 127)
                    bias = self.bias
                else:
                    weight = self.org_weight
                    bias = self.org_bias
                return self.fwd_func(input, weight, bias, **self.fwd_kwargs)

            m.forward = forward_export.__get__(m, type(m))
            counts["QuantModuleLoRATaDA_org"] += 1
        elif isinstance(m, QuantModule):
            # 8bit override 등으로 wrap된 plain QuantModule — PTQ 와 동일 처리
            try:
                w_s, w_z, a_s = _ptq_sym_scales_for_module(m)
            except Exception as e:
                counts["skipped"] += 1
                continue
            m.register_buffer("_qdq_w_scale", w_s, persistent=False)
            m.register_buffer("_qdq_w_zp",    w_z, persistent=False)
            m.register_buffer("_qdq_a_scale", a_s, persistent=False)
            def forward_export_qm(self, input):
                if self.use_act_quant:
                    input = torch.fake_quantize_per_tensor_affine(
                        input, float(self._qdq_a_scale.item()), 0, -128, 127)
                if self.use_weight_quant:
                    weight = torch.fake_quantize_per_channel_affine(
                        self.weight, self._qdq_w_scale, self._qdq_w_zp, 0, -128, 127)
                    bias = self.bias
                else:
                    weight = self.org_weight
                    bias = self.org_bias
                return self.fwd_func(input, weight, bias, **self.fwd_kwargs)
            m.forward = forward_export_qm.__get__(m, type(m))
            counts["QuantModule"] += 1
        elif isinstance(m, QuantMultiheadAttention):
            counts["QuantMultiheadAttention"] += 1
    return counts


def _patch_ptq_for_export(policy_model: nn.Module) -> dict:
    """PTQ QuantModule.forward 를 fake_quantize_*_affine symmetric INT8 export forward 로 swap.
    QuantMultiheadAttention 은 카운트만 (Phase 3 후속에서 DiT 시 처리)."""
    from quant.quant_layer import QuantModule, QuantMultiheadAttention

    counts = {"QuantModule": 0, "QuantMultiheadAttention": 0, "skipped": 0}

    for name, m in policy_model.named_modules():
        if isinstance(m, QuantModule):
            try:
                w_s, w_z, a_s = _ptq_sym_scales_for_module(m)
            except Exception as e:
                counts["skipped"] += 1
                _print_flush(f"  [skip] {name}: {type(e).__name__}: {e}")
                continue
            m.register_buffer("_qdq_w_scale", w_s, persistent=False)
            m.register_buffer("_qdq_w_zp",    w_z, persistent=False)
            m.register_buffer("_qdq_a_scale", a_s, persistent=False)

            def forward_export(self, input):
                if self.use_act_quant:
                    input = torch.fake_quantize_per_tensor_affine(
                        input, float(self._qdq_a_scale.item()), 0, -128, 127)
                if self.use_weight_quant:
                    weight = torch.fake_quantize_per_channel_affine(
                        self.weight, self._qdq_w_scale, self._qdq_w_zp, 0, -128, 127)
                    bias = self.bias
                else:
                    weight = self.org_weight
                    bias = self.org_bias
                return self.fwd_func(input, weight, bias, **self.fwd_kwargs)

            m.forward = forward_export.__get__(m, type(m))
            counts["QuantModule"] += 1
        elif isinstance(m, QuantMultiheadAttention):
            counts["QuantMultiheadAttention"] += 1
    return counts


# ---------------------------------------------------------------------------
# diffusion network 통일 wrapper (ONNX export 용)
# ---------------------------------------------------------------------------

class DiffusionWrapper(nn.Module):
    """diffusion network 의 forward 를 (sample, timestep, cond) → noise_pred 으로 통일.

    - UNet (ConditionalUnet1D): 원본 forward(sample, timestep, local_cond=None,
                                            global_cond=None). cond = global_cond (B, F_total).
    - DiT  (TransformerForDiffusion): 원본 forward(sample, timestep, cond).
                                       cond = (B, T', F).
    """
    def __init__(self, diffusion_model: nn.Module, is_dit: bool):
        super().__init__()
        self.model = diffusion_model
        self.is_dit = is_dit

    def forward(self, sample, timestep, cond):
        if self.is_dit:
            return self.model(sample, timestep, cond)
        return self.model(sample, timestep, local_cond=None, global_cond=cond)


# ---------------------------------------------------------------------------
# encoder 출력 차원/형상 측정 (cond_shape) — encoder 자체는 미 export 이지만
# diffusion 의 cond 입력 shape 결정에 필요.
# ---------------------------------------------------------------------------

def _resolve_dims(policy, cfg, is_dit: bool, device: str) -> dict:
    To = int(cfg.n_obs_steps)
    H = int(cfg.shape_meta["obs"]["camera_0"]["shape"][1])
    W = int(cfg.shape_meta["obs"]["camera_0"]["shape"][2])
    Da = int(cfg.shape_meta["action"]["shape"][0])
    horizon = int(cfg.horizon)
    state_dim = int(cfg.shape_meta["obs"]["state"]["shape"][0])
    cam_keys = sorted([k for k in cfg.shape_meta["obs"].keys() if k.startswith("camera_")])

    # encoder 한 번 실행 → F 측정. predict_action 흐름과 동일하게 B*To 로 flat.
    obs_flat = {"state": torch.zeros(1 * To, state_dim, device=device)}
    for k in cam_keys:
        obs_flat[k] = torch.zeros(1 * To, 3, H, W, device=device)
    with torch.no_grad():
        feats = policy.obs_encoder(obs_flat)   # (B*To, F)
    assert feats.ndim == 2 and feats.shape[0] == To, \
        f"encoder out 형상 예상과 다름: {tuple(feats.shape)} (expect (To, F) with B=1)"
    F = int(feats.shape[-1])
    _print_flush(f"  encoder out: (B*To={feats.shape[0]}, F={F})")

    if is_dit:
        cond_shape: Tuple[int, ...] = (1, To, F)   # (B, T', F)
    else:
        cond_shape = (1, To * F)                    # (B, To*F)

    return {
        "To": To, "H": H, "W": W, "Da": Da, "horizon": horizon,
        "state_dim": state_dim, "F": F, "cond_shape": cond_shape,
        "cam_keys": cam_keys,
    }


# ---------------------------------------------------------------------------
# diffusion → ONNX
# ---------------------------------------------------------------------------

def export_diffusion_onnx(policy, cfg, onnx_path: str, is_dit: bool,
                          device: str, dims: dict,
                          opset: int = 15) -> None:
    # opset 15: per-channel QDQ 지원 (opset 13+) + LayerNormalization op 미도입 (opset 17+).
    # → TRT 8.5.2.2 가 native 지원하는 primitive (ReduceMean/Sub/Mul/...) 로 LayerNorm 이 분해됨.
    wrapper = DiffusionWrapper(policy.model, is_dit).to(device).eval()

    sample = torch.zeros(1, dims["horizon"], dims["Da"], device=device)
    # DDIM 의 timestep 은 long. UNet/DiT 내부에서 .expand(B) 처리.
    timestep = torch.tensor(50, device=device, dtype=torch.long)
    cond = torch.zeros(*dims["cond_shape"], device=device)

    # smoke test — export 전 forward 정상 확인
    with torch.no_grad():
        out = wrapper(sample, timestep, cond)
    if out.shape != sample.shape:
        raise RuntimeError(
            f"diffusion output shape {tuple(out.shape)} != sample {tuple(sample.shape)}"
        )
    _print_flush(f"  smoke OK: noise_pred shape={tuple(out.shape)}")

    _print_flush(f"  exporting ONNX (opset={opset}) → {onnx_path}")
    t0 = time.perf_counter()
    torch.onnx.export(
        wrapper,
        (sample, timestep, cond),
        str(onnx_path),
        input_names=["sample", "timestep", "cond"],
        output_names=["noise_pred"],
        opset_version=opset,
        do_constant_folding=True,
    )
    sz_mb = os.path.getsize(onnx_path) / (1024**2)
    _print_flush(f"  ONNX export done in {time.perf_counter()-t0:.1f}s, {sz_mb:.1f} MB")

    # 대용량 모델은 external data 로 재저장: protobuf 2GB 한계 + trtexec OOM 회피.
    # UNet ckpt 가 1.3GB → 단일 ONNX 로는 trtexec 파싱 중 SIGKILL.
    if sz_mb > 256:  # 임계: 256MB 초과면 external 로 변환
        try:
            import onnx
            t1 = time.perf_counter()
            _print_flush(f"  ONNX {sz_mb:.0f}MB > 256MB → external data 로 재저장 (weight 분리)")
            m = onnx.load(str(onnx_path))
            # 동일 경로에 in-place 재저장 — external file 은 같은 디렉토리에 별도 .bin
            ext_loc = os.path.basename(str(onnx_path)) + ".weights"
            onnx.save(
                m, str(onnx_path),
                save_as_external_data=True,
                all_tensors_to_one_file=True,
                location=ext_loc,
                size_threshold=1024,
                convert_attribute=False,
            )
            new_sz = os.path.getsize(onnx_path) / (1024**2)
            ext_path = os.path.join(os.path.dirname(str(onnx_path)), ext_loc)
            ext_sz = os.path.getsize(ext_path) / (1024**2) if os.path.exists(ext_path) else 0
            _print_flush(f"  external 저장 완료 ({time.perf_counter()-t1:.1f}s): "
                         f"graph={new_sz:.1f}MB + weights={ext_sz:.1f}MB")
            # 메모리 해제 (1.3GB GraphProto 즉시 release)
            del m
            import gc; gc.collect()
        except Exception as e:
            _print_flush(f"  external 변환 실패 (계속 진행): {type(e).__name__}: {e}")


# ---------------------------------------------------------------------------
# trtexec build (subprocess)
# ---------------------------------------------------------------------------

def trtexec_build(onnx_path: str, engine_path: str,
                  fp16: bool = False, int8: bool = False,
                  workspace_mb: int = 2048,
                  trtexec_bin: Optional[str] = None,
                  verbose: bool = False,
                  log_path: Optional[str] = None) -> bool:
    if trtexec_bin is None:
        trtexec_bin = shutil.which("trtexec") or "/usr/src/tensorrt/bin/trtexec"
    if not os.path.exists(trtexec_bin) and shutil.which(trtexec_bin) is None:
        _print_flush(f"  ERROR: trtexec not found ({trtexec_bin})")
        return False

    cmd = [
        trtexec_bin,
        f"--onnx={onnx_path}",
        f"--saveEngine={engine_path}",
        f"--memPoolSize=workspace:{workspace_mb}",
    ]
    if fp16:
        cmd.append("--fp16")
    if int8:
        cmd.append("--int8")
    if verbose:
        cmd.append("--verbose")

    _print_flush(f"  trtexec: {' '.join(cmd[0:1] + ['...' if len(c)>60 else c for c in cmd[1:]])}")
    t0 = time.perf_counter()
    result = subprocess.run(cmd, capture_output=True, text=True)
    elapsed = time.perf_counter() - t0

    if log_path:
        with open(log_path, "w") as f:
            f.write("CMD: " + " ".join(cmd) + "\n")
            f.write("RETURNCODE: " + str(result.returncode) + "\n")
            f.write("STDOUT:\n" + result.stdout + "\n")
            f.write("STDERR:\n" + result.stderr + "\n")

    if result.returncode != 0:
        _print_flush(f"  trtexec FAIL in {elapsed:.1f}s (rc={result.returncode})")
        _print_flush(f"  --- stderr (last 30 lines) ---")
        for line in (result.stderr.strip().split("\n") or [""])[-30:]:
            _print_flush(f"    {line}")
        if log_path:
            _print_flush(f"  full log: {log_path}")
        return False

    sz_mb = os.path.getsize(engine_path) / (1024**2)
    _print_flush(f"  trtexec OK in {elapsed:.1f}s, engine {sz_mb:.1f} MB")
    return True


# ---------------------------------------------------------------------------
# meta.json — 런타임 backend 가 읽음
# ---------------------------------------------------------------------------

def write_meta(cfg, meta_path: str, version: str, is_dit: bool, dims: dict) -> None:
    sched = cfg.policy.noise_scheduler
    meta = {
        "model_type":          "dit" if is_dit else "unet",
        "version":             version,
        "state_dim":           dims["state_dim"],
        "action_dim":          dims["Da"],
        "horizon":             dims["horizon"],
        "n_obs_steps":         dims["To"],
        "n_action_steps":      int(cfg.n_action_steps),
        "obs_hw":              [dims["H"], dims["W"]],
        "camera_keys":         dims["cam_keys"],
        "F":                   dims["F"],
        "cond_shape":          list(dims["cond_shape"]),
        # scheduler (DDIM)
        "num_train_timesteps": int(sched.num_train_timesteps),
        "prediction_type":     str(sched.prediction_type),
        "beta_start":          float(sched.beta_start),
        "beta_end":            float(sched.beta_end),
        "beta_schedule":       str(sched.beta_schedule),
        "clip_sample":         bool(sched.clip_sample),
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    _print_flush(f"  meta.json saved → {meta_path}")


# ---------------------------------------------------------------------------
# build pipeline per (model, version)
# ---------------------------------------------------------------------------

CASES = {
    "unet": {
        "base":  "/workspace/ckpts/g1_yellow_drink_unet_ep390_heldout0.01831.ckpt",
        "ptq":   "/workspace/diffusion_policy/quant/PTQ_data/unet_ep390/quantw8a8_naiveq_unet.pth",
        "agile": "/workspace/diffusion_policy/quant/agiledp_data/unet_ep390/best_unet.pth",
        "is_dit": False,
    },
    "dit": {
        "base":  "/workspace/ckpts/g1_yellow_drink_dit_ep390_heldout0.02599.ckpt",
        "ptq":   "/workspace/diffusion_policy/quant/PTQ_data/dit_ep390/quantw8a8_naiveq.pth",
        "agile": "/workspace/diffusion_policy/quant/agiledp_data/dit_ep390/best.pth",
        "is_dit": True,
    },
}


def build_one(model_type: str, version: str, out_root: str,
              device: str, fp16: bool, workspace_mb: int) -> bool:
    case = CASES[model_type]
    is_dit = case["is_dit"]
    out_dir = Path(out_root) / f"{model_type}_{version}"
    out_dir.mkdir(parents=True, exist_ok=True)

    _print_flush(f"\n========== BUILD {model_type.upper()} / {version.upper()} → {out_dir} ==========")

    if version not in ("fp32", "ptq", "agile"):
        _print_flush(f"  unknown version '{version}'.")
        return False

    quant_ckpt = case.get(version) if version != "fp32" else None

    # Load policy via verified PyTorchQuantDPBackend
    from quant_exp.pytorch_quant_dp import PyTorchQuantDPBackend
    backend = PyTorchQuantDPBackend(
        base_ckpt=case["base"], quant_kind=version, quant_ckpt=quant_ckpt,
        device=device, num_inference_steps=8, warmup_iters=1,
    )
    policy, cfg = backend.policy, backend.cfg
    dims = _resolve_dims(policy, cfg, is_dit, device)
    _print_flush(
        f"  dims: To={dims['To']}  H×W={dims['H']}×{dims['W']}  "
        f"horizon={dims['horizon']}  Da={dims['Da']}  F={dims['F']}  cond_shape={dims['cond_shape']}"
    )

    # ---- PTQ / AgileDP: forward 를 symmetric INT8 fake_quantize 로 swap (per-instance) ----
    use_int8 = False
    if version == "ptq":
        counts = _patch_ptq_for_export(policy.model)
        _print_flush(f"  patched (PTQ export-mode): {counts}")
        if counts["QuantMultiheadAttention"] > 0 and is_dit:
            _print_flush(f"  WARN: DiT has {counts['QuantMultiheadAttention']} QuantMultiheadAttention "
                         f"— attention 은 FP32 fallback (PTQ 와 동일 정책).")
        use_int8 = True
    elif version == "agile":
        # AgileDP wrapper 가 policy.model = QuantModelLoRATaDA_org(NetWrapper(diffusion))
        # 구조 → quantmodule 탐색 root 가 policy.model.model.net 인 점에 유의.
        # 그러나 named_modules() 가 재귀 탐색이라 policy.model 에서도 모두 찾음.
        counts = _patch_agile_for_export(policy.model, num_steps=100, t_middle=50)
        _print_flush(f"  patched (AgileDP export-mode, t_middle=50/100): {counts}")
        if counts["QuantMultiheadAttention"] > 0 and is_dit:
            _print_flush(f"  WARN: DiT has {counts['QuantMultiheadAttention']} QuantMultiheadAttention "
                         f"— attention 은 FP32 fallback (PTQ 와 동일 정책).")
        use_int8 = True

    diffusion_onnx   = out_dir / "diffusion.onnx"
    diffusion_engine = out_dir / "diffusion.engine"
    trtlog           = out_dir / "diffusion.trtlog"
    meta_path        = out_dir / "meta.json"

    try:
        export_diffusion_onnx(policy, cfg, str(diffusion_onnx), is_dit, device, dims)
    except Exception as e:
        _print_flush(f"  ONNX export FAIL: {type(e).__name__}: {e}")
        del backend; torch.cuda.empty_cache()
        return False

    # ONNX QDQ 노드 카운트 (PTQ 의 경우 0이 아니어야 함). external data 는 로드 안 함.
    try:
        import onnx
        g = onnx.load(str(diffusion_onnx), load_external_data=False)
        op_counts = {}
        for n in g.graph.node:
            op_counts[n.op_type] = op_counts.get(n.op_type, 0) + 1
        n_q  = op_counts.get("QuantizeLinear", 0)
        n_dq = op_counts.get("DequantizeLinear", 0)
        _print_flush(f"  ONNX QDQ: Q={n_q}, DQ={n_dq} "
                     f"(Conv={op_counts.get('Conv',0)}, MatMul={op_counts.get('MatMul',0)}, "
                     f"Gemm={op_counts.get('Gemm',0)})")
        if version == "ptq" and (n_q == 0 or n_dq == 0):
            _print_flush(f"  ERROR: PTQ export 에 QDQ 노드 없음 → INT8 빌드 불가능. 코드 점검 필요.")
            del backend; torch.cuda.empty_cache()
            return False
        del g
    except Exception as e:
        _print_flush(f"  (onnx node count 검증 실패: {e} — 진행)")

    ok = trtexec_build(
        str(diffusion_onnx), str(diffusion_engine),
        fp16=fp16, int8=use_int8, workspace_mb=workspace_mb,
        log_path=str(trtlog),
    )
    if not ok:
        del backend; torch.cuda.empty_cache()
        return False

    write_meta(cfg, str(meta_path), version, is_dit, dims)
    _print_flush(f"  ALL DONE for {model_type}/{version}")

    del backend, policy
    torch.cuda.empty_cache()
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir",      default="/workspace/ckpts/trt")
    ap.add_argument("--device",       default="cuda")
    ap.add_argument("--fp16",         action="store_true", help="TRT FP16 활성")
    ap.add_argument("--workspace-mb", type=int, default=2048)
    ap.add_argument("--models",       nargs="+", default=["unet", "dit"])
    ap.add_argument("--versions",     nargs="+", default=["fp32"])
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    results = []
    for m in args.models:
        for v in args.versions:
            ok = build_one(m, v, args.out_dir, args.device, args.fp16, args.workspace_mb)
            results.append((m, v, ok))

    _print_flush("\n=========== BUILD SUMMARY ===========")
    for m, v, ok in results:
        _print_flush(f"  {m:6s} / {v:6s} : {'OK' if ok else 'FAIL'}")
    fail = [r for r in results if not r[2]]
    sys.exit(0 if not fail else 1)


if __name__ == "__main__":
    main()
