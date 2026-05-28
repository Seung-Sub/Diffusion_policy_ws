"""DP 추론 subprocess entry — multiprocessing.Process target.

Phase 4 발견: 단일 process 안에서 G1 publish + Dex3 publish + camera + DP 등 11개
스레드가 GIL 경합 → DP 추론이 단독 측정의 ~20× 느려져 (181ms → ~3500ms) STALL 발생.
근본 해결: DP 만 별도 process 로 격리 (CUDA + 자체 Python GIL). 데스크탑 2-터미널
구조의 등가물.

Main process 와의 통신:
- shm_names + locks 로 MPSharedBundle.attach → state/frames/action 공유 메모리 view
- mp.Event 로 deploy_on / shutdown / emergency / policy_ready 동기화

Subprocess 안에서 `threads.dp_inference.DPInferenceThread` 를 재사용한다 (interface
호환). _slow_thread + _fast_thread 가 그 안에서 spawn 되며 GIL 은 이 subprocess
내부에 격리됨.
"""
from __future__ import annotations
import faulthandler
import signal
import sys
import time
from typing import Dict

# subprocess stdout/stderr 가 부모 process 의 pipe 를 상속하면 block-buffered 되어
# 로그가 즉시 안 보임. line-buffered 로 재설정 (PYTHONUNBUFFERED 환경변수는 부모가
# spawn 전에 set 하면 자동 적용 — jetson_deploy.py 에서 처리).
try:
    sys.stdout.reconfigure(line_buffering=True)
    sys.stderr.reconfigure(line_buffering=True)
except Exception:
    pass

# Hang 시 자동 thread stack dump — main watchdog 이 freeze 감지하면 SIGUSR1 을
# 보내 모든 thread 의 stack 을 stderr 로 출력 → 어느 thread 가 어디서 stuck 인지
# 사후 진단. faulthandler.enable() 은 SIGSEGV 등 fatal signal 자동 dump 도 활성화.
faulthandler.enable(all_threads=True)
try:
    faulthandler.register(signal.SIGUSR1, all_threads=True, chain=False)
except Exception:
    pass

# DP subprocess 안에서는 logging_mp / logging 호출 회피. QueueHandler 가 mp.Queue
# 를 거쳐 connection._send 에서 block 될 수 있어 (deadlock risk) 모든 진단 출력은
# stdout 직접 (_print_flush) 으로 보낸다. main process 의 tee 가 deploy.log 캡처.

def _print_flush(msg: str) -> None:
    print(msg, flush=True)
    sys.stdout.flush()


_print_flush("[DP-Subproc] module import complete.")


def run_dp_inference_subprocess(
    backend_kwargs: Dict,
    inference_kwargs: Dict,
    shm_names: Dict,
    locks: Dict,
    events,
) -> int:
    """Subprocess entry function. mp.Process(target=run_dp_inference_subprocess, args=(...)).

    Args:
        backend_kwargs: PyTorchDPBackend 생성자 인자 (ckpt_path, device,
            num_inference_steps, warmup_iters)
        inference_kwargs: DPInferenceThread 생성자 인자 (slow_hz, fast_hz,
            action_method, decay, window_size, chunking_mode, exec_frac,
            blend_curve, smooth_alpha, smooth_alpha_hand, lag_compensate,
            lag_log_every, obs_ts_policy, camera_key_map)
        shm_names: {"state": ..., "frames": {"ego":..., "wrist_l":..., "wrist_r":...}, "action": ...}
        locks: {"state": Lock, "frames": {"ego":Lock,...}, "action": Lock}
        events: MPControlEvents 인스턴스 (mp.Event 묶음)

    Subprocess 안에서:
        1) MPSharedBundle.attach → 동일 shared memory view
        2) PyTorchDPBackend 로드 + warmup → events.policy_ready.set
        3) DPInferenceThread(bundle.state, bundle.frames, bundle.action, events, ...) .start()
        4) events.shutdown 까지 wait
        5) DPInferenceThread.stop + cleanup
    """
    _print_flush("[DP-Subproc] starting (PID owns its own Python interpreter → GIL 격리)")
    try:
        from threads.shared_mp import MPSharedBundle
        from threads.dp_inference import DPInferenceThread
        from backends.pytorch_dp import PyTorchDPBackend

        # 1) shared memory attach
        bundle = MPSharedBundle.attach(shm_names=shm_names, locks=locks, events=events)
        _print_flush("[DP-Subproc] shared memory attached (state + 3 frames + action + stats)")

        # 2) 백엔드 로드 + warmup
        _print_flush(f"[DP-Subproc] loading backend: {backend_kwargs.get('ckpt_path')}")
        backend = PyTorchDPBackend(**backend_kwargs)
        _print_flush(f"[DP-Subproc] backend ready  n_obs_steps={backend.n_obs_steps} "
                     f"n_action_steps={backend.n_action_steps}  obs_hw={backend.obs_hw}")
        backend.warmup()

        # 3) DPInferenceThread 생성 + start (slow + fast 내부 thread)
        dp = DPInferenceThread(
            backend=backend,
            state=bundle.state,
            frames=bundle.frames,
            action=bundle.action,
            events=events,
            stats=bundle.stats,
            **inference_kwargs,
        )
        dp.start()
        events.policy_ready.set()
        _print_flush("[DP-Subproc] DPInferenceThread started — policy_ready set + faulthandler SIGUSR1 등록")

        # 4) shutdown 까지 blocking wait
        while not events.shutdown.is_set() and not events.emergency.is_set():
            time.sleep(0.1)

        # 5) cleanup
        _print_flush("[DP-Subproc] shutdown signal received — stopping DPInferenceThread")
        try:
            dp.stop()
        except Exception:
            pass
        try:
            dp.join(timeout=3.0)
        except Exception:
            pass

        # subprocess 안 shared memory 는 close (unlink 는 main process 가 담당).
        bundle.state.close()
        for s in bundle.frames.all().values():
            s.close()
        bundle.action.close()
        bundle.stats.close()

        _print_flush("[DP-Subproc] clean exit")
        return 0
    except Exception:
        import traceback
        _print_flush(f"[DP-Subproc] fatal exception:\n{traceback.format_exc()}")
        events.emergency.set()
        return 1


if __name__ == "__main__":
    print("This module is meant to be invoked via mp.Process(target=run_dp_inference_subprocess, ...)")
    sys.exit(2)
