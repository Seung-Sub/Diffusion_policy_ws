"""collect_input_4_calib.py — DP eval 파이프라인 위에 *calibration 수집*만 얹는 진입점.

목적:
  기존 G1 DP 배포 파이프라인(`evaluate_dp.py` + `worker_deploy_dp.py` + `diffusion_policy/`)
  를 *한 줄도 수정하지 않고* 양자화 calibration 데이터(=모델 forward 직전의
  (sample, timestep, cond) 튜플)를 수집·저장한다.

작동 방식 (모두 본 프로세스 내부에서만 적용 — evaluate_dp 프로세스 무영향):
  1. `DP_Inference._init_policy` 를 *런타임에* wrap (monkey-patch). 워커 파일을
     수정하지 않고 정책 lazy-load 직후 `policy.model` 에 forward_pre_hook 을 등록.
  2. UI 에서 Deploy=True 토글 → 정책 로딩 → 패치된 `_init_policy` 가 후크 등록 →
     이후 매 DDIM denoising 스텝마다 `(s,t,c)` 가 `quant.calib.dp_globalvar`
     의 list 에 자동 누적.
  3. `--max-samples` 도달 또는 Ctrl+C 시 종료 → `finally` 블록에서 list 를
     `<output_dir>/DiffusionInput_calib.pth` 로 저장.

기존 버그 수정:
  - 저장/리셋 호출이 inference loop *시작 전* 에 있어 빈 리스트만 저장하던 문제 →
    `finally` 블록으로 이동 (수집 끝난 뒤).
  - `appendInput` 호출이 코드베이스 어디에도 없어 절대 채워지지 않던 문제 →
    forward_pre_hook 등록으로 자동 채움.

Workflow:
    Terminal 1:  conda activate teleop
                 python main.py --hand dex3 --camera realsense \\
                     --vr-input controller --waist fixed --head off --lower-body hoist
    Terminal 2:  conda activate umi
                 python -m quant.calib.collect_input_4_calib \\
                     --model-path checkpoints/...ckpt \\
                     --output_dir /tmp/dp_calib --max-samples 2000
"""
from __future__ import annotations
import argparse
import multiprocessing as mp
import sys
import time
import os
import torch
import logging_mp
try:
    logging_mp.basicConfig(level=logging_mp.INFO)
except RuntimeError:
    pass
from workers.worker_deploy_dp import DP_Inference
import quant.calib.dp_globalvar as globalvar


# SHM names must match main.py's SHM_CONFIG exactly (attach, not create).
# evaluate_dp.py 와 동일 — calibration 은 *같은 배포 파이프라인*에 얹는 게 목적.
SHM_NAMES = {
    "robot_obs_shm":        "robot_obs_shm",
    "robot_action_shm":     "robot_action_shm",
    "gr00t_shm":            "gr00t_shm",
    "record_mode_shm":      "record_mode_shm",
    "teleop_config_shm":    "teleop_config_shm",
    "workspace_mask_shm":   "workspace_mask_shm",
    "camera_shm":           "camera_shm",
    "rs_ego_shm":           "rs_ego_shm",
    "rs_wrist_l_shm":       "rs_wrist_l_shm",
    "rs_wrist_r_shm":       "rs_wrist_r_shm",
}


def _build_locks():
    return {
        "camera_lock":         mp.Lock(),
        "rs_ego_lock":         mp.Lock(),
        "rs_wrist_l_lock":     mp.Lock(),
        "rs_wrist_r_lock":     mp.Lock(),
        "robot_obs_lock":      mp.Lock(),
        "robot_action_lock":   mp.Lock(),
        "gr00t_lock":          mp.Lock(),
        "record_lock":         mp.Lock(),
        "workspace_mask_lock": mp.Lock(),
    }


def _parse_args():
    p = argparse.ArgumentParser(
        description="Collect Diffusion-model forward inputs for quantization calibration "
                    "via the existing G1 DP deploy pipeline (evaluate_dp.py 변종)."
    )
    p.add_argument("--mode", choices=["gr00t_rs_multi", "gr00t_zed", "gr00t"],
                   default="gr00t_rs_multi")
    p.add_argument("--model-path", required=True,
                   help="DP checkpoint(.ckpt) 경로.")
    p.add_argument("--action-method", choices=["base", "maf", "tem"], default="tem")
    p.add_argument("--decay",         type=float, default=0.3)
    p.add_argument("--window-size",   type=int,   default=5)
    p.add_argument("--num-inference-steps", dest="num_inference_steps", type=int, default=8,
                   help="DDIM step 수 (배포와 동일 분포로 calib 하려면 배포 step 과 맞추기 권장).")
    p.add_argument("--smooth-alpha", dest="smooth_alpha", type=float, default=1.0)
    p.add_argument("--smooth-alpha-hand", dest="smooth_alpha_hand", type=float, default=1.0)
    p.add_argument("--chunking-mode", dest="chunking_mode",
                   choices=["legacy", "soft_rtc"], default="legacy")
    p.add_argument("--exec-frac", dest="exec_frac", type=float, default=0.5)
    p.add_argument("--blend-curve", dest="blend_curve", choices=["exp", "linear"], default="exp")
    p.add_argument("--slow-hz", type=float, default=10.0)
    p.add_argument("--fast-hz", type=float, default=60.0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--binocular", dest="binocular", action="store_true", default=True)
    p.add_argument("--no-binocular", dest="binocular", action="store_false")
    p.add_argument("--masking", action="store_true")
    p.add_argument("--lag-compensate", dest="lag_compensate", action="store_true", default=True)
    p.add_argument("--no-lag-compensate", dest="lag_compensate", action="store_false")
    p.add_argument("--lag-log-every", type=int, default=50)
    p.add_argument("--obs-ts-policy", choices=["min", "max"], default="min")
    p.add_argument("--modality-json", dest="modality_json", default=None)
    p.add_argument("--output_dir", required=True,
                   help="DiffusionInput_calib.pth 가 저장될 디렉토리 (없으면 생성).")
    p.add_argument("--max-samples", dest="max_samples", type=int, default=2000,
                   help="forward 입력 캡처 한도. 도달 시 shutdown 트리거 → 정상 종료·저장. 기본 2000.")
    return p.parse_args()


def main():
    mp.set_start_method("spawn", force=True)
    args = _parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    globalvar.set_max_samples(args.max_samples)

    # ──────────────────────────────────────────────────────────────────────
    # Monkey-patch: DP_Inference._init_policy 를 wrap 해서 정책 lazy-load 직후
    # forward_pre_hook 을 자동 등록. *워커 파일 미접촉* — 본 프로세스의 클래스
    # 객체에만 효력 (evaluate_dp 프로세스 무영향).
    # 패치는 *DP_Inference 인스턴스화 이전*에 해야 슬로우 스레드의 첫 lazy load
    # 가 패치본을 잡는다 (인스턴스 __init__ 안에서 슬로우 스레드가 start 되므로).
    # ──────────────────────────────────────────────────────────────────────
    _orig_init_policy = DP_Inference._init_policy

    def _patched_init_policy(self):
        _orig_init_policy(self)
        try:
            handle = globalvar.register_calib_hook(self.policy.model)
            # handle 보관 (Ctrl+C 시점에 hook 정리하고 싶으면 self 에 매달아둠).
            self._calib_hook_handle = handle
            print(f"[calib] forward_pre_hook 등록: "
                  f"{type(self.policy.model).__name__}  "
                  f"(max_samples={args.max_samples})", flush=True)
        except Exception as e:
            print(f"[calib] hook 등록 실패: {e}", flush=True)

    DP_Inference._init_policy = _patched_init_policy

    # ──────────────────────────────────────────────────────────────────────
    # 여기서부터는 evaluate_dp.main() 과 동일한 DP 배포 (calibration 은 후크가 알아서).
    # ──────────────────────────────────────────────────────────────────────
    shared_event = {"shutdown": mp.Event()}
    shared_lock  = _build_locks()

    inf = DP_Inference(
        shm_name      =SHM_NAMES,
        shared_lock   =shared_lock,
        shared_event  =shared_event,
        mode          =args.mode,
        model_path    =args.model_path,
        action_method =args.action_method,
        decay         =args.decay,
        window_size   =args.window_size,
        slow_hz       =args.slow_hz,
        fast_hz       =args.fast_hz,
        device        =args.device,
        binocular     =args.binocular,
        masking       =args.masking,
        lag_compensate=args.lag_compensate,
        lag_log_every =args.lag_log_every,
        obs_ts_policy =args.obs_ts_policy,
        modality_json_path=args.modality_json,
        num_inference_steps=args.num_inference_steps,
        smooth_alpha=args.smooth_alpha,
        smooth_alpha_hand=args.smooth_alpha_hand,
        chunking_mode=args.chunking_mode,
        exec_frac=args.exec_frac,
        blend_curve=args.blend_curve,
    )

    print(f"[calib] Running. UI 에서 Deploy=True 토글하면 정책 로딩 + 후크 자동 등록.")
    print(f"[calib] 수집 대상: model.forward 직전 (sample, timestep, cond)")
    print(f"[calib] mode={args.mode} steps={args.num_inference_steps} "
          f"max_samples={args.max_samples} out_dir={args.output_dir}")
    try:
        while not shared_event["shutdown"].is_set():
            n = len(globalvar.getInputList())
            if globalvar.is_full():
                print(f"[calib] max-samples({args.max_samples}) 도달 → shutdown 트리거", flush=True)
                shared_event["shutdown"].set()
                break
            time.sleep(0.5)
    except KeyboardInterrupt:
        shared_event["shutdown"].set()
    finally:
        # 워커 정지 후 저장 (busy 상태에서 list 가 더 쌓이지 않도록).
        inf.stop()
        lst = globalvar.getInputList()
        if len(lst) == 0:
            print("[calib] 경고: 수집 0건 — Deploy=True 토글 안 됐거나 후크 미작동", flush=True)
        else:
            # 첫 튜플 shape 출력 (사용자가 DiffusionInputDataset 호환성 즉시 확인 가능).
            s0, t0, c0 = lst[0]
            def _shape(x):
                if x is None: return "None"
                if hasattr(x, "shape"): return tuple(x.shape)
                return type(x).__name__
            print(f"[calib] 수집 {len(lst)}건. 첫 튜플 shapes: "
                  f"sample={_shape(s0)}  timestep={_shape(t0)}  cond={_shape(c0)}")
            out = os.path.join(args.output_dir, "DiffusionInput_calib.pth")
            torch.save(lst, out)
            print(f"[calib] saved → {out}")
        globalvar.resetInput()
    sys.exit(0)


if __name__ == "__main__":
    main()
