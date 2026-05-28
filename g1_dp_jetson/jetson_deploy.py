"""g1_dp_jetson — Jetson 단독 Diffusion Policy deploy entry point.

데스크탑 `evaluate_dp.py + main.py` 2-터미널 SHM 구조를 단일 프로세스 + 멀티스레드로
통합. 데이터 수집 / VR teleop / GR00T / Inspire / IK 코드 경로 모두 제외.

스레드 구성:
  G1ControlThread      rt/lowstate sub + rt/lowcmd pub (G1_29_ArmController 내부 thread 활용)
  Dex3Thread           rt/dex3/{l,r}/{state,cmd} sub/pub (100Hz publish)
  CameraThread × 3     pyrealsense2 60Hz (ego/wrist_l/wrist_r) → FrameSnap
  DPInferenceThread    slow(10Hz) + fast(60Hz). SharedAction.update.

CLI 키 입력 (메인 스레드, line-buffered stdin):
  s  start deploy   (events.deploy_on.set)
  q  stop deploy    (events.deploy_on.clear)
  h  home recovery  (events.home_request.set — 3s cosine to default_dof_pos)
  e  emergency      (events.emergency.set — 즉시 damp 해제)
  r  print stats    (Hz/lag/GPU 등)
  x or Ctrl-C       shutdown

흐름:
  1. 백엔드 로딩 (PyTorch + ckpt) — 수십 초.
  2. G1 init: 사용자가 *물리* 리모컨 `start` → `A` 누름 (zero_torque → default_pos 대기).
  3. Dex3 init: state DDS 수신 대기 → 자동 진입.
  4. Camera × 3 시작 (USB RealSense).
  5. DP_SLOW + DP_FAST 시작.
  6. 사용자가 터미널에 `s` → deploy_on.set → 정책 추론 + 명령 발행 시작.
"""
from __future__ import annotations
import argparse
import os
import signal
import sys
import threading
import time
from typing import List

import yaml

# logging_mp alias 는 컨테이너 이미지 빌드 시 적용됨 (Dockerfile §3.5). 호스트 실행 시
# 누락된 경우 본 entry 가 한 번 더 보정 (안전망).
import logging_mp
if not hasattr(logging_mp, "get_logger") and hasattr(logging_mp, "getLogger"):
    logging_mp.get_logger = logging_mp.getLogger
if not hasattr(logging_mp, "basic_config") and hasattr(logging_mp, "basicConfig"):
    logging_mp.basic_config = logging_mp.basicConfig
try:
    logging_mp.basicConfig(level=logging_mp.INFO)
except RuntimeError:
    pass

import multiprocessing as mp
import threading

import numpy as np

from threads.shared_mp import MPSharedBundle
from threads.camera import CameraThread
from threads.g1_ctrl import G1ControlThread
from threads.dex3 import Dex3Thread
from threads.dp_inference_proc import run_dp_inference_subprocess

logger = logging_mp.getLogger("jetson_deploy")


# =============================================================================
# CLI
# =============================================================================

def _parse_args(argv=None):
    p = argparse.ArgumentParser(description="Jetson 단독 G1 Diffusion Policy deploy.")
    # 백엔드
    p.add_argument("--backend", choices=["pytorch", "trt"], default="pytorch",
                   help="DP 추론 백엔드. trt 는 Phase 4 작업 — 현재 미구현.")
    p.add_argument("--ckpt", help="(pytorch) workspace .ckpt 경로. 예: /workspace/ckpts/latest.ckpt")
    p.add_argument("--trt-engine", help="(trt) .engine 경로 (TBD).")
    p.add_argument("--device", default="cuda", help="torch device (cuda/cuda:0/cpu).")
    p.add_argument("--num-inference-steps", type=int, default=8,
                   help="DDIM 추론 step (학습 100 → subsample). 기본 8.")

    # 제어
    p.add_argument("--mode", default="teleop", choices=["teleop", "gr00t", "gr00t_zed"],
                   help="g1_control/joint_setting.yaml 의 kp/kd 프로파일.")
    p.add_argument("--slow-hz", type=float, default=10.0)
    p.add_argument("--fast-hz", type=float, default=60.0)
    p.add_argument("--cmd-hz", type=float, default=60.0,
                   help="G1 ctrl_arm 호출 주기. 보통 fast-hz 와 동일.")
    p.add_argument("--obs-hz", type=float, default=100.0,
                   help="G1 state → RobotState 갱신 주기. 데스크탑 300Hz → Jetson 100Hz "
                        "(DP 10Hz 추론엔 100Hz 충분, GIL 경합 1/3로 감소).")
    p.add_argument("--hand-hz", type=float, default=100.0,
                   help="DEX3 cmd publish 주기.")
    p.add_argument("--thumb-yaw", type=float, default=0.5,
                   help="DEX3 open/release pose 의 thumb0(yaw) 위치 (0..1). 데스크탑 controller-mode 동등.")
    p.add_argument("--thumb-bend", type=float, default=0.5,
                   help="DEX3 open/release pose 의 thumb1(bend) 위치 (0..1).")

    # 추론 옵션
    p.add_argument("--action-method", choices=["base", "maf", "tem"], default="tem")
    p.add_argument("--decay", type=float, default=0.3)
    p.add_argument("--window-size", type=int, default=5)
    # chunking-mode 기본 soft_rtc — Jetson 추론 시간(DiT 181ms±0.5ms)이 slow_hz=10
    # 의 100ms period 보다 길어 legacy 는 replan 시도가 누적됨. soft_rtc 는
    # receding horizon 으로 한 청크 일정 비율 소비 후에만 replan, 청크경계 blend.
    p.add_argument("--chunking-mode", choices=["legacy", "soft_rtc"], default="soft_rtc")
    # exec-frac 기본 0.2 — 폴링 모드 운영 시 실측 추론 263ms ≈ 16 fast samples
    # 소비 (p99 290ms ≈ 17). chunk 31 samples 에서 0.2 → thr=6 → 추론 종료시 잔량
    # 9 samples (150ms) 마진 (p99 8 samples ≈ 133ms). callback 모드 가정의 이전
    # 기본 0.4 는 추론 16 sample 소비 시 잔량 3 → stall.
    p.add_argument("--exec-frac", type=float, default=0.2)
    p.add_argument("--blend-curve", choices=["exp", "linear"], default="exp")
    p.add_argument("--smooth-alpha", type=float, default=1.0)
    p.add_argument("--smooth-alpha-hand", type=float, default=1.0)
    p.add_argument("--lag-compensate", dest="lag_compensate", action="store_true", default=True)
    p.add_argument("--no-lag-compensate", dest="lag_compensate", action="store_false")
    p.add_argument("--lag-log-every", type=int, default=50)
    p.add_argument("--obs-ts-policy", choices=["min", "max"], default="min")

    # 환경
    p.add_argument("--cameras-config", default="utils/cameras.yaml",
                   help="role↔serial 매핑 yaml.")
    p.add_argument("--network-interface", default=None,
                   help="DDS NIC 명 override. 미지정 시 utils/lan_config.yaml 값 사용.")

    # 진단
    p.add_argument("--monitor-hz", type=float, default=1.0,
                   help="런타임 모니터 출력 주기. 0 면 비활성. 1Hz 가 깔끔. 외부에서 "
                        "tail -F 로 받을 수 있게 [MON] prefix 로 출력.")

    # 흐름 옵션
    p.add_argument("--auto-deploy", action="store_true",
                   help="policy_ready 즉시 deploy_on. CLI 'q' 로만 정지.")
    p.add_argument("--dry-run", action="store_true",
                   help="모든 스레드 init + ready 까지만 (백엔드 로드 + G1/Dex3/카메라 등) — "
                        "deploy_on 안 set, 키 입력 안 받음. import + 워크플로 자체 검증용.")

    return p.parse_args(argv)


# =============================================================================
# Helpers
# =============================================================================

def _override_network_interface(nic: str) -> None:
    """utils/lan_config.yaml 의 network_interface 를 CLI 값으로 in-place 갱신.

    G1_29_ArmController 가 모듈 안에서 `open("utils/lan_config.yaml")` 하므로 파일 수정.
    Jetson 내 컨테이너 cwd 가 /workspace/g1_dp_jetson 이라 상대경로 OK.
    """
    path = "utils/lan_config.yaml"
    if not os.path.exists(path):
        logger.warning(f"--network-interface={nic} 지정됐지만 {path} 없음 — 무시")
        return
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    cfg["network_interface"] = str(nic)
    with open(path, "w") as f:
        yaml.safe_dump(cfg, f)
    logger.info(f"network_interface override → {nic} (written to {path})")


def _load_cameras(path: str) -> List[dict]:
    if not os.path.exists(path):
        logger.error(f"카메라 설정 파일 {path} 없음")
        return []
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    cams = cfg.get("cameras") or []
    # 필터: type=realsense + serial 있는 항목만
    cams = [c for c in cams if c.get("type") == "realsense" and c.get("serial")]
    return cams


def _proactive_camera_reset(serials: list, settle_s: float = 5.0) -> None:
    """모든 카메라 hardware_reset → USB 재 enumerate 대기. Phase 4 발견: 이전 deploy
    abort 시 RealSense (특히 D405) 가 degraded state 진입 — profile enumeration
    누락 / frame timeout 등. pipeline.start 또는 wait_for_frames 가 실패한 후
    reset 하는 것보다, 시작 시 *전부* reset 하는게 더 신뢰성 높음.
    """
    try:
        import pyrealsense2 as rs
        ctx = rs.context()
        target = set(str(s) for s in serials)
        found = 0
        for d in ctx.query_devices():
            sn = d.get_info(rs.camera_info.serial_number)
            if sn in target:
                try:
                    d.hardware_reset()
                    found += 1
                    logger.info(f"  hardware_reset sn={sn}")
                except Exception as e:
                    logger.warning(f"  reset sn={sn} 실패: {e}")
        logger.info(f"[cameras] proactive reset {found}/{len(target)} — settle {settle_s}s")
        time.sleep(settle_s)
    except Exception as e:
        logger.warning(f"[cameras] proactive reset 절차 실패: {e}")


def _backend_kwargs(args) -> dict:
    """DP 추론 subprocess 에 전달할 backend 생성자 인자.

    Subprocess 가 자체적으로 PyTorchDPBackend 인스턴스를 만든다 (main process 에선
    백엔드를 만들지 않음 — CUDA context 격리). 따라서 main 은 인자만 직렬화 가능한
    dict 로 준비한다.
    """
    if args.backend == "pytorch":
        if not args.ckpt:
            logger.error("--backend pytorch 면 --ckpt 가 필수")
            sys.exit(2)
        return {
            "ckpt_path": args.ckpt,
            "device": args.device,
            "num_inference_steps": args.num_inference_steps,
        }
    if args.backend == "trt":
        logger.error("--backend trt 는 Phase 4 작업, 아직 미구현. --backend pytorch 사용.")
        sys.exit(2)
    raise ValueError(f"unknown backend: {args.backend}")


# =============================================================================
# CLI 키 입력 스레드
# =============================================================================

def _monitor_thread(bundle,
                    cam_threads,
                    dp_proc,
                    monitor_hz: float,
                    freeze_timeout_s: float = 4.0) -> None:
    """1Hz 주기 진단 출력 — 외부에서 grep '\\[MON\\]' 로 추출하기 좋게.

    포맷:
      [MON] state arm_q=[...3대표...] hand_q=[L0,L3,R0,R3] dArm=X.XX rad dHand=X.XX rad
      [MON] cam ego=57.4Hz wrist_l=58.0Hz wrist_r=56.2Hz
      [MON] dp rtc=#N infer_avg=181ms lag_max=185ms deploy=on/off
    """
    if monitor_hz <= 0:
        return
    period = 1.0 / monitor_hz
    prev_counts = {"ego": 0, "wrist_l": 0, "wrist_r": 0}
    prev_t = time.perf_counter()
    # Watchdog: SharedAction.action_ts 가 freeze_timeout_s 동안 변하지 않으면 DP
    # subprocess 가 hang 한 것으로 판단 — emergency 자동 발동 + 안전 정지.
    last_action_ts = 0
    last_action_seen_t = time.time()
    freeze_alerted = False
    while not bundle.events.shutdown.is_set():
        time.sleep(period)
        now = time.perf_counter()
        dt = now - prev_t
        prev_t = now
        try:
            s = bundle.state.snapshot()
            a = bundle.action.snapshot()
            arm_q = s["arm_qpos"]
            hand_q = s["hand_qpos"]
            tgt_arm = a["target_arm"]
            tgt_hand = a["target_hand"]
            d_arm = float(np.linalg.norm(tgt_arm - arm_q)) if a["valid"] else 0.0
            d_hand = float(np.linalg.norm(tgt_hand - hand_q)) if a["valid"] else 0.0
            body_age_ms = (time.perf_counter_ns() - s["body_recv_ts"]) / 1e6 if s["body_recv_ts"] else -1
            hand_age_ms = (time.perf_counter_ns() - s["hand_recv_ts"]) / 1e6 if s["hand_recv_ts"] else -1
            # 대표 4개 관절만 (L shoulder pitch, L elbow, R shoulder pitch, R elbow)
            arm_repr = [round(float(arm_q[0]),3), round(float(arm_q[3]),3),
                        round(float(arm_q[7]),3), round(float(arm_q[10]),3)]
            tgt_repr = [round(float(tgt_arm[0]),3), round(float(tgt_arm[3]),3),
                        round(float(tgt_arm[7]),3), round(float(tgt_arm[10]),3)]
            print(f"[MON] state arm_q={arm_repr} → tgt={tgt_repr}  "
                  f"|Δ_arm|={d_arm:.3f} |Δ_hand|={d_hand:.3f}  "
                  f"obs_age body={body_age_ms:.0f}ms hand={hand_age_ms:.0f}ms  "
                  f"deploy={'ON' if bundle.events.deploy_on.is_set() else 'off'}  "
                  f"valid={a['valid']}", flush=True)
            # 카메라 Hz
            cam_hz = {}
            for ct in cam_threads:
                role = ct.snap.role
                c = ct.snap.count()
                cam_hz[role] = (c - prev_counts.get(role, 0)) / dt
                prev_counts[role] = c
            cam_str = " ".join(f"{r}={cam_hz.get(r,0):.1f}Hz" for r in ("ego","wrist_l","wrist_r"))
            print(f"[MON] cam {cam_str}", flush=True)
            # DP_SLOW / DP_FAST 별 heartbeat snapshot — 어느 thread 가 hang 인지
            # 분리 출력. emergency 이후엔 반복 noise 방지 위해 10초마다 1회만.
            try:
                st = bundle.stats.snapshot()
                now_ns = time.perf_counter_ns()
                slow_age_ms = (now_ns - st["slow_ts"]) / 1e6 if st["slow_ts"] else -1
                fast_age_ms = (now_ns - st["fast_ts"]) / 1e6 if st["fast_ts"] else -1
                em_set = bundle.events.emergency.is_set()
                should_print = (not em_set) or ((time.time() - last_action_seen_t) < 1.5) \
                               or ((now_ns / 1e9) % 10 < (period * 1.1))
                if should_print:
                    print(f"[MON] dp alive={dp_proc.is_alive()} pid={dp_proc.pid} "
                          f"slow_age={slow_age_ms:.0f}ms fast_age={fast_age_ms:.0f}ms "
                          f"slow_n={st['slow_n']} fast_n={st['fast_n']} "
                          f"stall_total={st['stall_total']} stall_w60={st['stall_w60']}"
                          f"{' EMERGENCY' if em_set else ''}",
                          flush=True)
            except Exception:
                st = None
                print(f"[MON] dp alive={dp_proc.is_alive()} pid={dp_proc.pid}", flush=True)
            # Watchdog: deploy_on 활성 + action_ts 변화 없으면 freeze 의심.
            cur_action_ts = a["action_ts"]
            if bundle.events.deploy_on.is_set():
                if cur_action_ts != last_action_ts:
                    last_action_ts = cur_action_ts
                    last_action_seen_t = time.time()
                    freeze_alerted = False
                else:
                    elapsed_freeze = time.time() - last_action_seen_t
                    if elapsed_freeze > freeze_timeout_s and not freeze_alerted:
                        # 에 SIGUSR1 보내 faulthandler 가 모든 thread stack 을 stderr
                        # 에 dump (SIGTERM 보내기 전에 진단 정보 확보).
                        which = "?"
                        if st is not None:
                            slow_stuck = (now_ns - st["slow_ts"]) / 1e9 > 1.0 if st["slow_ts"] else False
                            fast_stuck = (now_ns - st["fast_ts"]) / 1e9 > 1.0 if st["fast_ts"] else False
                            which = f"slow_stuck={slow_stuck} fast_stuck={fast_stuck}"
                        print(f"[MON] ⚠️ DP FREEZE 감지 — action_ts 가 {elapsed_freeze:.1f}s 동안 변화 없음. "
                              f"DP subprocess (PID={dp_proc.pid}, alive={dp_proc.is_alive()}) 이상. "
                              f"{which} → SIGUSR1 으로 thread stack dump + emergency 자동 발동.",
                              flush=True)
                        try:
                            import os, signal as _sig
                            os.kill(dp_proc.pid, _sig.SIGUSR1)
                        except Exception as _e:
                            print(f"[MON] SIGUSR1 보내기 실패: {_e}", flush=True)
                        bundle.events.request_emergency()
                        freeze_alerted = True
            else:
                # deploy off 면 watchdog 리셋
                last_action_ts = cur_action_ts
                last_action_seen_t = time.time()
                freeze_alerted = False
        except Exception as e:
            print(f"[MON] error: {e}", flush=True)


def _cli_input_loop(events) -> None:
    """blocking stdin readline — 사용자가 enter 친 줄 단위로 dispatch.

    s/q/h/e/r/x 인식. Ctrl-C 는 main thread 의 SIGINT 핸들러가 처리.
    """
    print("\n[CLI] 명령: s=start deploy, q=stop, h=home, e=emergency, r=stats, x=quit")
    print("[CLI] 라인 입력 후 Enter.")
    try:
        for line in sys.stdin:
            cmd = line.strip().lower()
            if cmd == "s":
                events.deploy_on.set()
                print("[CLI] deploy_on = True")
            elif cmd == "q":
                events.deploy_on.clear()
                print("[CLI] deploy_on = False")
            elif cmd == "h":
                events.home_request.set()
                print("[CLI] home_request → 3s ready-pose cosine")
            elif cmd == "e":
                events.request_emergency()
                print("[CLI] emergency set")
            elif cmd == "r":
                print(f"[CLI] events: deploy_on={events.deploy_on.is_set()} "
                      f"home={events.home_request.is_set()} "
                      f"emergency={events.emergency.is_set()} "
                      f"shutdown={events.shutdown.is_set()}")
            elif cmd == "x":
                events.request_shutdown()
                print("[CLI] shutdown")
                return
            elif cmd == "":
                continue
            else:
                print(f"[CLI] 알 수 없는 명령: '{cmd}'")
    except (KeyboardInterrupt, EOFError):
        events.request_shutdown()


# =============================================================================
# Main
# =============================================================================

def main(argv=None) -> int:
    args = _parse_args(argv)

    # subprocess 의 stdout 을 unbuffered 로 — DP subprocess 가 spawn 으로 새 Python
    # interpreter 를 띄울 때 이 env 가 상속됨. 그래서 subprocess 의 print/logger 가
    # 즉시 stdout 으로 흘러나옴 (block-buffered 회피).
    os.environ.setdefault("PYTHONUNBUFFERED", "1")

    # NIC override
    if args.network_interface:
        _override_network_interface(args.network_interface)

    # **Phase 4: DP 추론을 별도 subprocess 로 분리 (GIL 격리)**
    # 단일 process 안에선 G1 publish (250Hz) + Dex3 publish (100Hz) + camera capture
    # + DP 등 11+ 스레드가 GIL 경합 → DP 추론 단독측정 181ms → 실 deploy 3500ms.
    # mp.Process + shared_memory 로 DP 만 격리하면 자체 Python interpreter 사용 →
    # GIL 영향 X → 단독 측정 성능 회복 기대.
    # CUDA + fork() 는 위험 → 'spawn' start method 강제.
    ctx = mp.get_context("spawn")

    # 공유 상태 (mp.shared_memory 기반 — main 과 DP subprocess 모두 access)
    bundle = MPSharedBundle.create(ctx=ctx)
    shm_names = bundle.shm_names()
    locks_for_subproc = {
        "state": bundle.state_lock,
        "frames": bundle.frame_locks,
        "action": bundle.action_lock,
    }

    g1 = G1ControlThread(
        state=bundle.state, action=bundle.action, events=bundle.events,
        mode=args.mode, cmd_hz=args.cmd_hz, obs_hz=args.obs_hz,
    )
    dex3 = Dex3Thread(
        state=bundle.state, action=bundle.action, events=bundle.events,
        pub_hz=args.hand_hz, sub_hz=args.hand_hz,
        thumb_yaw=args.thumb_yaw, thumb_bend=args.thumb_bend,
    )

    cams_cfg = _load_cameras(args.cameras_config)
    # Proactive hardware_reset 전 카메라 (Phase 4 안정성): 한번 reset → settle.
    if cams_cfg:
        _proactive_camera_reset([c["serial"] for c in cams_cfg], settle_s=5.0)
    cam_threads: List[CameraThread] = []
    for c in cams_cfg:
        role = c["role"]
        snap = getattr(bundle.frames, role, None)
        if snap is None:
            logger.warning(f"카메라 role={role} 은 FrameSnapBundle 에 없음 (ego/wrist_l/wrist_r 중 하나만)")
            continue
        cam_threads.append(CameraThread(snap=snap, events=bundle.events, serial=c["serial"]))

    # DP subprocess 인자 준비 (모두 picklable)
    backend_kwargs = _backend_kwargs(args)
    inference_kwargs = {
        "slow_hz": args.slow_hz, "fast_hz": args.fast_hz,
        "action_method": args.action_method, "decay": args.decay, "window_size": args.window_size,
        "chunking_mode": args.chunking_mode, "exec_frac": args.exec_frac, "blend_curve": args.blend_curve,
        "smooth_alpha": args.smooth_alpha, "smooth_alpha_hand": args.smooth_alpha_hand,
        "lag_compensate": args.lag_compensate, "lag_log_every": args.lag_log_every,
        "obs_ts_policy": args.obs_ts_policy,
    }
    dp_proc = ctx.Process(
        target=run_dp_inference_subprocess,
        name="DP_INFERENCE",
        args=(backend_kwargs, inference_kwargs, shm_names, locks_for_subproc, bundle.events),
        daemon=False,   # main 종료 시 explicit join 필요
    )

    # SIGINT/SIGTERM 핸들러
    def _sig_handler(signum, frame):
        logger.warning(f"signal {signum} → shutdown")
        bundle.events.request_shutdown()
    signal.signal(signal.SIGINT, _sig_handler)
    signal.signal(signal.SIGTERM, _sig_handler)

    # 시작 순서: G1 (ChannelFactoryInitialize 가 여기서 일어남) → Dex3 → cameras → DP subprocess.
    logger.info("=== 1) G1ControlThread 시작 — 리모컨 start → A 시퀀스 대기 ===")
    g1.start()
    while not bundle.events.g1_ready.is_set():
        if bundle.events.shutdown.is_set() or bundle.events.emergency.is_set():
            logger.error("G1 ready 전 종료/emergency")
            return 1
        time.sleep(0.1)

    logger.info("=== 2) Dex3Thread 시작 — state DDS 수신 대기 ===")
    dex3.start()
    while not bundle.events.hand_ready.is_set():
        if bundle.events.shutdown.is_set() or bundle.events.emergency.is_set():
            logger.error("Dex3 ready 전 종료/emergency")
            return 1
        time.sleep(0.1)

    logger.info(f"=== 3) CameraThread × {len(cam_threads)} 시작 ===")
    for ct in cam_threads:
        ct.start()

    logger.info("=== 4) DP subprocess 시작 (별도 Python interpreter, CUDA 격리) ===")
    dp_proc.start()
    logger.info(f"     DP subprocess PID={dp_proc.pid}")
    while not bundle.events.policy_ready.is_set():
        if bundle.events.shutdown.is_set() or bundle.events.emergency.is_set():
            logger.error("DP ready 전 종료/emergency")
            return 1
        if not dp_proc.is_alive():
            logger.error("DP subprocess 가 ready 전에 죽었음 — 로그 확인 필요")
            return 1
        time.sleep(0.1)

    # 모니터 스레드 시작 (--monitor-hz 0 이면 미가동)
    if args.monitor_hz > 0:
        mon_t = threading.Thread(
            target=_monitor_thread,
            args=(bundle, cam_threads, dp_proc, args.monitor_hz),
            name="MONITOR", daemon=True,
        )
        mon_t.start()
        logger.info(f"[MON] monitor thread started ({args.monitor_hz} Hz)")

    logger.info("[ready] 모든 스레드/프로세스 ready. CLI 진입.")
    if args.dry_run:
        logger.info("--dry-run: 3초 대기 후 종료")
        time.sleep(3.0)
        bundle.events.request_shutdown()
    elif args.auto_deploy:
        logger.info("--auto-deploy: deploy_on 즉시 set. 'q' or Ctrl-C 로 정지.")
        bundle.events.deploy_on.set()
        _cli_input_loop(bundle.events)
    else:
        _cli_input_loop(bundle.events)

    # ----- shutdown 시퀀스 -----
    logger.info("Shutdown — stopping threads + DP subprocess ...")
    bundle.events.shutdown.set()
    # main process 의 thread 들 stop/join
    for t in [*cam_threads, dex3, g1]:
        try:
            t.stop()
        except Exception:
            pass
    for t in [*cam_threads, dex3, g1]:
        t.join(timeout=5.0)
    # DP subprocess join (events.shutdown 보고 자체 종료). swap thrashing 상태에선
    # SIGTERM 도 처리 못 할 수 있어 SIGKILL fallback 까지 단계적으로.
    try:
        dp_proc.join(timeout=5.0)
        if dp_proc.is_alive():
            logger.warning("DP subprocess 가 5s 안에 안 끝남 — SIGTERM")
            dp_proc.terminate()
            dp_proc.join(timeout=3.0)
        if dp_proc.is_alive():
            logger.warning("SIGTERM 후에도 안 끝남 — SIGKILL")
            try:
                dp_proc.kill()
            except Exception:
                pass
            dp_proc.join(timeout=2.0)
        if dp_proc.is_alive():
            logger.error(f"DP subprocess 가 SIGKILL 후에도 살아 있음 (PID={dp_proc.pid}) — "
                         f"수동 kill -9 필요할 수 있음")
    except Exception as e:
        logger.warning(f"DP subprocess join 실패: {e}")
    # SharedMemory unlink (main 이 owner)
    try:
        bundle.close()
    except Exception as e:
        logger.warning(f"shared memory close 실패: {e}")
    logger.info("All threads joined + DP subprocess exited. Bye.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
