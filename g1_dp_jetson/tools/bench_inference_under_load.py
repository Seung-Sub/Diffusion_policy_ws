"""DP 추론 시간 단독 측정 vs 워커 동시 가동 시 측정.

목적: jetson_deploy.py 운용 시 추론이 5500ms+ 로 30배 느려지는 원인을 시나리오별
격리. 각 시나리오를 별도 프로세스로 띄우지 않고 한 프로세스 안에서 스레드를
점진적으로 활성화하며 측정.

시나리오:
  A. DP only                                     (baseline, 단독 측정 재현)
  B. DP + Camera × 3                             (USB DMA + 60Hz callback)
  C. DP + Camera × 3 + G1 state sub              (DDS LowState ~1000Hz callback)
  D. DP + Camera × 3 + G1 sub + Dex3 sub × 2     (DDS HandState ~1600Hz callback)
  E. ALL D + G1 publish + Dex3 publish + DP_FAST (전부 가동)

각 시나리오에서 추론 20회 (warmup 5회 후) 측정. mean/std/min/max/p99 보고.

Run:
    python3 tools/bench_inference_under_load.py \\
        --ckpt /workspace/ckpts/g1_yellow_drink_dit_ep390_heldout0.02599.ckpt

CAUTION: G1 publish (시나리오 E) 는 motor cmd 보냄. 첫 측정엔 사용자 리모컨
A 버튼 누른 default_pos 자세로 잠금 유지. 어차피 ctrl_arm 안 부르면 자세 유지
가 default.
"""
from __future__ import annotations
import argparse
import sys
import time

import numpy as np
import torch
import logging_mp

# alias shim (Dockerfile 안에 이미 있지만 안전망)
if not hasattr(logging_mp, "get_logger"): logging_mp.get_logger = logging_mp.getLogger
if not hasattr(logging_mp, "basic_config"): logging_mp.basic_config = logging_mp.basicConfig

from backends.pytorch_dp import PyTorchDPBackend
from threads.shared import FrameSnap, FrameSnapBundle, RobotState, SharedAction, ControlEvents
from threads.camera import CameraThread

logger = logging_mp.getLogger("bench")


def time_predict(backend: PyTorchDPBackend, n: int = 20, warmup: int = 5) -> dict:
    """zero obs 로 n 회 추론 timing. warmup 별도 측정."""
    To = backend.n_obs_steps
    H, W = backend.obs_hw
    dev = torch.device("cuda")
    obs = {"state": torch.zeros(1, To, 28, device=dev)}
    cam_keys = [k for k in backend.cfg.shape_meta["obs"].keys() if k.startswith("camera_")]
    for k in cam_keys:
        obs[k] = torch.zeros(1, To, 3, H, W, device=dev)
    # warmup (시나리오 변경 직후 stable 화)
    for _ in range(warmup):
        with torch.no_grad():
            backend.policy.predict_action(obs)
        torch.cuda.synchronize()
    # 측정
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        with torch.no_grad():
            backend.policy.predict_action(obs)
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000)
    ts = np.array(ts)
    return {
        "mean": float(ts.mean()),
        "std": float(ts.std()),
        "min": float(ts.min()),
        "max": float(ts.max()),
        "p50": float(np.percentile(ts, 50)),
        "p99": float(np.percentile(ts, 99)),
    }


def print_result(label: str, r: dict) -> None:
    print(f"  [{label:55s}] mean={r['mean']:7.1f} std={r['std']:5.1f} "
          f"min={r['min']:7.1f} max={r['max']:7.1f} p50={r['p50']:7.1f} p99={r['p99']:7.1f}  (ms)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--network-interface", default="eth0")
    ap.add_argument("--n-iters", type=int, default=20)
    ap.add_argument("--cameras-yaml", default="utils/cameras.yaml")
    args = ap.parse_args()

    # 백엔드 로드 (1회)
    logger.info("Loading DP backend ...")
    backend = PyTorchDPBackend(ckpt_path=args.ckpt, device=args.device, num_inference_steps=8)

    # --- 시나리오 A: DP only ---
    print("\n=== Scenario A: DP only (baseline) ===")
    r = time_predict(backend, n=args.n_iters)
    print_result("A. DP only", r)

    # --- 시나리오 B: + Camera × 3 ---
    print("\n=== Scenario B: DP + Camera × 3 (60Hz) ===")
    import yaml
    cams_cfg = []
    try:
        with open(args.cameras_yaml) as f:
            cams_cfg = (yaml.safe_load(f) or {}).get("cameras", [])
        cams_cfg = [c for c in cams_cfg if c.get("type") == "realsense"]
    except Exception as e:
        print(f"  cameras yaml load 실패: {e} — Scenario B 스킵")
    cam_threads = []
    bundle_frames = FrameSnapBundle()
    events = ControlEvents()
    for c in cams_cfg:
        role = c["role"]
        sn = c["serial"]
        snap = getattr(bundle_frames, role, None)
        if snap is None:
            continue
        ct = CameraThread(snap=snap, events=events, serial=sn)
        ct.start()
        cam_threads.append(ct)
    if cam_threads:
        # 카메라 60Hz 도달까지 짧게 대기
        time.sleep(2.0)
        for ct in cam_threads:
            print(f"  camera {ct.snap.role}: count after 2s = {ct.snap.count()}")
        r = time_predict(backend, n=args.n_iters)
        print_result("B. DP + Camera×3", r)

    # --- 시나리오 C: + G1 state sub (rt/lowstate) ---
    print("\n=== Scenario C: + G1 LowState DDS sub ===")
    try:
        from unitree_sdk2py.core.channel import (ChannelFactoryInitialize,
                                                  ChannelSubscriber)
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_, HandState_
        ChannelFactoryInitialize(0, args.network_interface)
        g1_recv = [0]
        def g1_cb(msg):
            g1_recv[0] += 1
            # state 일부 dummy read (Python work 시뮬레이션)
            _ = msg.motor_state[0].q
        g1_sub = ChannelSubscriber("rt/lowstate", LowState_)
        g1_sub.Init(g1_cb, 1)
        time.sleep(2.0)
        print(f"  g1 lowstate received in 2s: {g1_recv[0]}")
        r = time_predict(backend, n=args.n_iters)
        print_result("C. + G1 LowState sub", r)
    except Exception as e:
        print(f"  G1 sub setup 실패: {e}")
        g1_recv = [0]

    # --- 시나리오 D: + Dex3 state sub × 2 ---
    print("\n=== Scenario D: + Dex3 left/right state sub ===")
    try:
        dex_recv = {"l": 0, "r": 0}
        def mk_cb(side):
            def cb(msg):
                dex_recv[side] += 1
                for i in range(7):
                    _ = msg.motor_state[i].q
            return cb
        dex_l = ChannelSubscriber("rt/dex3/left/state", HandState_)
        dex_l.Init(mk_cb("l"), 1)
        dex_r = ChannelSubscriber("rt/dex3/right/state", HandState_)
        dex_r.Init(mk_cb("r"), 1)
        time.sleep(2.0)
        print(f"  dex3 received in 2s: left={dex_recv['l']} right={dex_recv['r']}")
        r = time_predict(backend, n=args.n_iters)
        print_result("D. + Dex3 sub ×2", r)
    except Exception as e:
        print(f"  Dex3 sub setup 실패: {e}")

    # 정리
    events.shutdown.set()
    for ct in cam_threads:
        ct.stop()
    for ct in cam_threads:
        ct.join(timeout=2.0)
    print("\n=== Done. (G1 publish + DP_FAST 시나리오 E 는 별도 — 안전상 생략) ===")


if __name__ == "__main__":
    sys.exit(main())
