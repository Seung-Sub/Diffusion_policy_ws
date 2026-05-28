"""DP 추론 시간 측정 — 폴링 방식 (callback 방식 vs 비교용).

벤치 callback 방식 결과:
  A. DP only                   :  180.8 ms
  B. + Camera×3 (60Hz)         :  204.7 ms  (1.13×)
  C. + G1 LowState callback    :  739.5 ms  (4.1×)   ← 데스크탑 폴링 패턴 X
  D. + Dex3 callback×2         : 5312.7 ms  (29.4×)  ← 치명적

본 폴링 버전:
  A. DP only                   (baseline, 동일)
  B. + Camera×3 (60Hz)         (동일)
  C. + G1 LowState POLLING(100Hz, 별도 스레드)
  D. + Dex3 left/right POLLING(100Hz, 별도 스레드)

모두 callback 인자 없이 Init() 한 뒤 Read() 폴링. 데스크탑
`g1_whole_control._subscribe_motor_state` 패턴 그대로.
"""
from __future__ import annotations
import argparse
import sys
import threading
import time

import numpy as np
import torch
import logging_mp

if not hasattr(logging_mp, "get_logger"): logging_mp.get_logger = logging_mp.getLogger
if not hasattr(logging_mp, "basic_config"): logging_mp.basic_config = logging_mp.basicConfig

from backends.pytorch_dp import PyTorchDPBackend
from threads.shared import FrameSnap, FrameSnapBundle, RobotState, SharedAction, ControlEvents
from threads.camera import CameraThread
from utils.rate import Rate

logger = logging_mp.getLogger("bench_poll")


def time_predict(backend: PyTorchDPBackend, n: int = 20, warmup: int = 5) -> dict:
    To = backend.n_obs_steps
    H, W = backend.obs_hw
    dev = torch.device("cuda")
    obs = {"state": torch.zeros(1, To, 28, device=dev)}
    cam_keys = [k for k in backend.cfg.shape_meta["obs"].keys() if k.startswith("camera_")]
    for k in cam_keys:
        obs[k] = torch.zeros(1, To, 3, H, W, device=dev)
    for _ in range(warmup):
        with torch.no_grad():
            backend.policy.predict_action(obs)
        torch.cuda.synchronize()
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        with torch.no_grad():
            backend.policy.predict_action(obs)
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000)
    ts = np.array(ts)
    return {"mean": float(ts.mean()), "std": float(ts.std()),
            "min": float(ts.min()), "max": float(ts.max()),
            "p50": float(np.percentile(ts, 50)), "p99": float(np.percentile(ts, 99))}


def print_result(label: str, r: dict) -> None:
    print(f"  [{label:55s}] mean={r['mean']:7.1f} std={r['std']:5.1f} "
          f"min={r['min']:7.1f} max={r['max']:7.1f} p50={r['p50']:7.1f} p99={r['p99']:7.1f}  (ms)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--network-interface", default="eth0")
    ap.add_argument("--n-iters", type=int, default=20)
    ap.add_argument("--poll-hz", type=float, default=100.0,
                    help="G1/Dex3 폴링 빈도. 데스크탑은 500. Jetson 권장 100.")
    ap.add_argument("--cameras-yaml", default="utils/cameras.yaml")
    args = ap.parse_args()

    logger.info(f"Loading DP backend ... (poll_hz={args.poll_hz})")
    backend = PyTorchDPBackend(ckpt_path=args.ckpt, device=args.device, num_inference_steps=8)

    # --- A ---
    print(f"\n=== A: DP only ===")
    print_result("A. DP only", time_predict(backend, args.n_iters))

    # --- B: cameras ---
    print(f"\n=== B: + Camera × 3 (60Hz) ===")
    import yaml
    cams_cfg = []
    try:
        with open(args.cameras_yaml) as f:
            cams_cfg = (yaml.safe_load(f) or {}).get("cameras", [])
        cams_cfg = [c for c in cams_cfg if c.get("type") == "realsense"]
    except Exception as e:
        print(f"  yaml load 실패: {e}")
    cam_threads = []
    bundle_frames = FrameSnapBundle()
    events = ControlEvents()
    for c in cams_cfg:
        snap = getattr(bundle_frames, c["role"], None)
        if snap is None:
            continue
        ct = CameraThread(snap=snap, events=events, serial=c["serial"])
        ct.start(); cam_threads.append(ct)
    if cam_threads:
        time.sleep(2.0)
        for ct in cam_threads:
            print(f"  cam {ct.snap.role}: count={ct.snap.count()}")
        print_result(f"B. + Camera×3", time_predict(backend, args.n_iters))

    # --- DDS init (한 번) ---
    from unitree_sdk2py.core.channel import (ChannelFactoryInitialize, ChannelSubscriber)
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_, HandState_
    ChannelFactoryInitialize(0, args.network_interface)

    # --- C: + G1 LowState POLLING ---
    print(f"\n=== C: + G1 LowState POLLING ({args.poll_hz}Hz) ===")
    g1_recv = [0]
    g1_stop = threading.Event()
    g1_sub = ChannelSubscriber("rt/lowstate", LowState_)
    g1_sub.Init()  # 콜백 없이 — 폴링 모드.
    def g1_poll():
        rate = Rate(args.poll_hz)
        while not g1_stop.is_set():
            m = g1_sub.Read()
            if m is not None:
                g1_recv[0] += 1
                # 35 motor 중 14 arm 만 dummy read (production 와 동일 부담)
                for i in range(35):
                    _ = m.motor_state[i].q
            rate.sleep()
    g1_thread = threading.Thread(target=g1_poll, name="bench_g1_poll", daemon=True)
    g1_thread.start()
    time.sleep(2.0)
    print(f"  g1 polled in 2s: {g1_recv[0]} (target ≈ {int(args.poll_hz*2)})")
    print_result(f"C. + G1 POLLING({int(args.poll_hz)}Hz)", time_predict(backend, args.n_iters))

    # --- D: + Dex3 left/right POLLING ---
    print(f"\n=== D: + Dex3 L/R POLLING ({args.poll_hz}Hz) ===")
    dex_stop = threading.Event()
    dex_recv = {"l": 0, "r": 0}
    dex_l = ChannelSubscriber("rt/dex3/left/state", HandState_)
    dex_l.Init()
    dex_r = ChannelSubscriber("rt/dex3/right/state", HandState_)
    dex_r.Init()
    def dex_poll():
        rate = Rate(args.poll_hz)
        while not dex_stop.is_set():
            m = dex_l.Read()
            if m is not None:
                dex_recv["l"] += 1
                for i in range(7):
                    _ = m.motor_state[i].q
            m = dex_r.Read()
            if m is not None:
                dex_recv["r"] += 1
                for i in range(7):
                    _ = m.motor_state[i].q
            rate.sleep()
    dex_thread = threading.Thread(target=dex_poll, name="bench_dex_poll", daemon=True)
    dex_thread.start()
    time.sleep(2.0)
    print(f"  dex3 polled in 2s: left={dex_recv['l']} right={dex_recv['r']} (target ≈ {int(args.poll_hz*2)} each)")
    print_result(f"D. + Dex3 POLLING({int(args.poll_hz)}Hz)", time_predict(backend, args.n_iters))

    # cleanup
    g1_stop.set(); dex_stop.set()
    events.shutdown.set()
    for ct in cam_threads: ct.stop()
    time.sleep(0.5)
    print("\n=== Done. ===")


if __name__ == "__main__":
    sys.exit(main())
