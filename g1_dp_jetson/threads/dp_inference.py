"""Diffusion Policy 추론 스레드 (slow + fast 2 thread, 단일 ckpt).

데스크탑 `workers/worker_deploy_dp.DP_Inference` 의 검증된 골격을 가져오되:
- SHM (camera*, robot_obs, robot_action, ...) → 공유 객체 (RobotState, FrameSnapBundle,
  SharedAction) 직접 접근.
- 정책 로딩 → `DPBackend` 추상 (PyTorch / TRT 백엔드 가능).
- modality_json / teleop_config / hand_type 분기 제거 — Jetson 운용 가정: DEX3 + arm14
  + hand14 (28D state).

Loops:
- DP_SLOW (slow_hz=10): obs (state + 3 camera) 수집 + history deque → backend.predict
  → action chunk (Ta,28) → arm14/hand14 분해 → spline 업샘플 (slow→fast) →
  lag-trim → cross-fade (legacy) 또는 receding horizon blend (soft_rtc) → primary_*.
- DP_FAST (fast_hz=60): primary_* 에서 1 step pop + EMA + action_method 평활화 →
  SharedAction.update(arm14, hand14).

Deploy gate: events.deploy_on set 일 때만 추론 + cmd 갱신. clear 되면 primary 비움 +
SharedAction.invalidate (publisher 가 default 자세로 fallback).
"""
from __future__ import annotations
import gc
import sys
import threading
import time
import traceback
from collections import deque
from typing import Dict, Optional

import cv2
import numpy as np
import torch
from scipy.interpolate import make_interp_spline


def _print_flush(msg: str) -> None:
    """subprocess 안 안전 로깅. logging_mp 의 QueueHandler 는 mp.Queue.put_nowait
    가 underlying connection._send 에서 block 될 수 있어 DP subprocess 안에서는
    logger 대신 stdout 으로 직접 flush 한다 (main 의 tee 가 deploy.log 캡처).
    """
    print(msg, flush=True)
    sys.stdout.flush()

from threads.shared import (RobotState, FrameSnapBundle, SharedAction, ControlEvents)
from backends import DPBackend


# =============================================================================
# Frame / observation helpers (data parity with desktop worker_deploy_dp)
# =============================================================================

def _bgr_to_rgb_chw01(bgr_uint8: np.ndarray, target_hw=None) -> np.ndarray:
    """BGR HxWxC uint8 → RGB CxHxW float32 [0,1]. target_hw=(H,W) 면 resize."""
    if target_hw is not None and tuple(bgr_uint8.shape[:2]) != (int(target_hw[0]), int(target_hw[1])):
        th, tw = int(target_hw[0]), int(target_hw[1])
        bgr_uint8 = cv2.resize(bgr_uint8, (tw, th), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(bgr_uint8, cv2.COLOR_BGR2RGB)
    return np.moveaxis(rgb, -1, 0).astype(np.float32) / 255.0


def _upsample(seq: np.ndarray, slow_hz: float, fast_hz: float, k: int) -> np.ndarray:
    """(T,D) 시퀀스를 slow_hz → fast_hz 로 업샘플. arm=k=5(spline), hand=k=1(linear)."""
    T, D = seq.shape
    if T < 2:
        return seq
    t_in = np.linspace(0.0, (T - 1) / slow_hz, T)
    n_out = int(round((T - 1) * (fast_hz / slow_hz))) + 1
    t_out = np.linspace(0.0, (T - 1) / slow_hz, n_out)
    out = np.empty((n_out, D), dtype=seq.dtype)
    order = min(k, T - 1)
    # scipy make_interp_spline 의 _not_a_knot boundary 는 odd degree (1, 3, 5) 만
    # 지원 — RTC lag_native trim 으로 T 가 작아져 order 가 짝수로 떨어지면 ValueError
    # ("Odd degree for now only. Got 4"). 짝수면 1 줄여 가장 가까운 odd 로 강제.
    if order % 2 == 0:
        order = max(1, order - 1)
    for j in range(D):
        spl = make_interp_spline(t_in, seq[:, j], k=order)
        out[:, j] = spl(t_out)
    return out


def _dp_chunk_split(action_chunk: np.ndarray) -> tuple:
    """DP 28D action chunk → (arm14, hand14).

    28D 레이아웃: [left_arm7, right_arm7, left_hand7, right_hand7] (DEX3, convert_to_dp 와 동일).
    """
    chunk = np.asarray(action_chunk, dtype=np.float32)
    if chunk.ndim == 3:
        chunk = chunk[0]
    left_arm = chunk[:, 0:7]
    right_arm = chunk[:, 7:14]
    left_hand = chunk[:, 14:21]
    right_hand = chunk[:, 21:28]
    arm14 = np.concatenate([left_arm, right_arm], axis=1)
    hand14 = np.concatenate([left_hand, right_hand], axis=1)
    return arm14, hand14


# =============================================================================
# Inference thread (slow + fast)
# =============================================================================

class DPInferenceThread(threading.Thread):
    """DP 추론 메인 스레드 — slow 루프 (10Hz) + 자식 fast 루프 (60Hz).

    Args:
        backend:     DPBackend (PyTorchDPBackend or TRT). 로딩은 호출측이 미리.
        state:       RobotState — arm/hand qpos read.
        frames:      FrameSnapBundle — 3 camera 최신 프레임 read.
        action:      SharedAction — arm14/hand14 publish.
        events:      ControlEvents — deploy_on gate, shutdown/emergency.
        slow_hz/fast_hz: 학습 다운샘플 timestep (10) / arm 제어 (60).
        action_method: 'base' / 'maf' / 'tem' (TEM 권장 — chunk smoothing).
        decay, window_size: TEM/MAF 파라미터.
        chunking_mode: 'legacy' (매 tick replan + cross-fade) 또는
                       'soft_rtc' (receding horizon + tail-continuation).
        exec_frac:     soft_rtc 의 buf 소비 비율 임계.
        blend_curve:   soft_rtc tail↔새청크 blend ('exp' / 'linear').
        smooth_alpha/smooth_alpha_hand: 출력 EMA (60Hz fast loop).
        lag_compensate: True 면 obs_ts 기준 chunk 앞부분 trim.
        lag_log_every: lag 로그 주기 (chunk 개수).
        obs_ts_policy: 'min' (가장 stale) / 'max' (가장 최신). min 권장.
        camera_key_map: role → camera_N (학습 shape_meta 키).
    """
    def __init__(self,
                 backend: DPBackend,
                 state: RobotState,
                 frames: FrameSnapBundle,
                 action: SharedAction,
                 events: ControlEvents,
                 stats=None,
                 slow_hz: float = 10.0,
                 fast_hz: float = 60.0,
                 action_method: str = "tem",
                 decay: float = 0.3,
                 window_size: int = 5,
                 chunking_mode: str = "legacy",
                 exec_frac: float = 0.5,
                 blend_curve: str = "exp",
                 smooth_alpha: float = 1.0,
                 smooth_alpha_hand: float = 1.0,
                 lag_compensate: bool = True,
                 lag_log_every: int = 50,
                 obs_ts_policy: str = "min",
                 camera_key_map: Optional[Dict[str, str]] = None):
        super().__init__(name="DP_SLOW", daemon=True)
        assert action_method in ("base", "maf", "tem")
        assert chunking_mode in ("legacy", "soft_rtc")
        assert blend_curve in ("exp", "linear")
        assert obs_ts_policy in ("min", "max")

        self.backend = backend
        self.state = state
        self.frames = frames
        self.action = action
        self.events = events
        # DP_SLOW / DP_FAST 별 heartbeat + STALL counter shared memory.
        # None 이면 (테스트/standalone) heartbeat no-op. Main watchdog 이 stats.snapshot()
        # 으로 어느 thread 가 stuck 인지 분리 진단 가능.
        self.stats = stats

        self.slow_hz = float(slow_hz)
        self.fast_hz = float(fast_hz)
        self.action_method = action_method
        self.decay = float(decay)
        self.window_size = int(window_size)
        self.chunking_mode = chunking_mode
        self.exec_frac = float(exec_frac)
        self.blend_curve = blend_curve
        self.smooth_alpha = float(smooth_alpha)
        self.smooth_alpha_hand = float(smooth_alpha_hand)
        self.lag_compensate = bool(lag_compensate)
        self.lag_log_every = max(1, int(lag_log_every))
        self.obs_ts_policy = obs_ts_policy

        self.camera_key_map = camera_key_map or {
            "ego": "camera_0", "wrist_l": "camera_1", "wrist_r": "camera_2",
        }

        # obs history deque (학습 cfg.n_obs_steps 길이)
        self._obs_hist = deque(maxlen=self.backend.n_obs_steps)

        # primary action buffer (slow 가 채우고 fast 가 pop).
        self._lock = threading.Lock()
        self._primary_arm: Optional[np.ndarray] = None
        self._primary_hand: Optional[np.ndarray] = None
        self._primary_idx: int = 0
        self._prev_arm: Optional[np.ndarray] = None
        self._prev_hand: Optional[np.ndarray] = None
        self._action_buf = deque(maxlen=self.window_size)
        self._hand_buf = deque(maxlen=self.window_size)
        self._ema_a: Optional[np.ndarray] = None
        self._ema_h: Optional[np.ndarray] = None

        # soft_rtc
        self._rtc_threshold = 0
        self._rtc_count = 0
        # Phase 4: 메모리 누적 방지 — 매 N cycle 마다 GPU cache 비우기 + gc.collect.
        # Jetson 통합 메모리(15GB)에서 DP 추론 누적 시 VmRSS 가 임계 도달하면 swap →
        # freeze. 정량 진단 출력 ([DP/MEM]) 도 같이.
        self._mem_cleanup_every = 20

        # STALL 누적 60s 윈도우 — RTC scheduling drift 가 누적되면 단기간에 N회 STALL.
        # 60s 안 4회 이상이면 [DP/STALL-SPIKE] 사전 warning (5s throttle).
        self._stall_ts_win = deque(maxlen=64)
        self._last_stall_spike_print_ns = 0

        # lag stats
        self._lag_chunks = 0
        self._lag_ns_acc = 0
        self._lag_ns_max = 0

        self._stop_event = threading.Event()
        self._fast_thread = threading.Thread(target=self._fast_loop, name="DP_FAST", daemon=True)

    # ----- public ------------------------------------------------------------
    def stop(self) -> None:
        self._stop_event.set()

    # ----- obs build ---------------------------------------------------------
    def _build_obs(self):
        """RobotState + FrameSnapBundle 에서 단일 프레임 obs 구성.

        Returns:
            (obs_frame_dict, obs_ts_ns) or None.
            obs_frame_dict = {state(28,), camera_0/1/2(C,H,W)}.
        """
        s = self.state.snapshot()
        ts_body = s["body_recv_ts"]
        ts_hand = s["hand_recv_ts"]
        if ts_body <= 0 and ts_hand <= 0:
            return None

        # state 28D = arm14 + hand14
        arm = s["arm_qpos"]   # 14
        hand = s["hand_qpos"] # 14
        state_28 = np.concatenate([arm, hand], axis=0).astype(np.float32)

        # 카메라 프레임 + ts 후보 수집
        ts_candidates = [t for t in (ts_body, ts_hand) if t > 0]
        frame_dict: Dict[str, np.ndarray] = {}
        for role, snap in self.frames.all().items():
            cam_key = self.camera_key_map.get(role)
            if cam_key is None:
                continue
            res = snap.snapshot()
            if res is None:
                continue
            bgr, cam_ts = res
            if cam_ts > 0:
                ts_candidates.append(cam_ts)
            frame_dict[cam_key] = _bgr_to_rgb_chw01(
                bgr, target_hw=self.backend.obs_hw if self.backend.obs_hw != (0, 0) else None
            )
        if not frame_dict or not ts_candidates:
            return None

        obs_frame: Dict[str, np.ndarray] = {"state": state_28}
        obs_frame.update(frame_dict)
        obs_ts = (min(ts_candidates) if self.obs_ts_policy == "min" else max(ts_candidates))
        return obs_frame, obs_ts

    def _hist_to_tensor(self) -> Dict[str, torch.Tensor]:
        """obs history deque → policy 입력 (1, To, *) tensor dict on CPU.
        backend.predict 가 device 이동 처리."""
        hist = list(self._obs_hist)
        # To 미만이면 첫 프레임 복제 padding.
        while len(hist) < self.backend.n_obs_steps:
            hist.insert(0, hist[0])
        keys = hist[-1].keys()
        out: Dict[str, torch.Tensor] = {}
        for k in keys:
            stacked = np.stack([h[k] for h in hist], axis=0)
            out[k] = torch.from_numpy(stacked[None, ...]).float()
        return out

    # ----- chunk handling ----------------------------------------------------
    def _trim_for_lag(self, arm_up: np.ndarray, hand_up: np.ndarray,
                     obs_ts_ns: int, t_after_ns: int) -> tuple:
        if not self.lag_compensate:
            return arm_up, hand_up, 0, 0
        lag_ns = max(0, t_after_ns - obs_ts_ns)
        trim = int(round(lag_ns * self.fast_hz / 1e9))
        if 0 < trim < len(arm_up) - 1:
            arm_up = arm_up[trim:]
            hand_up = hand_up[trim:]
        elif trim >= len(arm_up) - 1:
            arm_up = arm_up[-1:]
            hand_up = hand_up[-1:]
        return arm_up, hand_up, lag_ns, trim

    def _maybe_log_lag(self, lag_ns: int, trim: int, arm_remain: int) -> None:
        self._lag_chunks += 1
        self._lag_ns_acc += lag_ns
        if lag_ns > self._lag_ns_max:
            self._lag_ns_max = lag_ns
        if self._lag_chunks % self.lag_log_every == 0:
            avg_ms = (self._lag_ns_acc / self._lag_chunks) / 1e6
            max_ms = self._lag_ns_max / 1e6
            _print_flush(f"[DP] lag avg={avg_ms:.1f}ms max={max_ms:.1f}ms "
                         f"trim_last={trim} remain={arm_remain} compensate={self.lag_compensate}")

    def _do_inference_legacy(self) -> None:
        """legacy: 매 slow tick replan + cross-fade."""
        res = self._build_obs()
        if res is None:
            return
        obs_frame, obs_ts_ns = res
        self._obs_hist.append(obs_frame)
        obs_in = self._hist_to_tensor()

        action_chunk = self.backend.predict(obs_in)    # (Ta, 28)
        t_after_ns = time.perf_counter_ns()
        arm, hand = _dp_chunk_split(action_chunk)
        arm_up = _upsample(arm, self.slow_hz, self.fast_hz, k=5)
        hand_up = _upsample(hand, self.slow_hz, self.fast_hz, k=1)

        arm_up, hand_up, lag_ns, trim = self._trim_for_lag(arm_up, hand_up, obs_ts_ns, t_after_ns)
        self._maybe_log_lag(lag_ns, trim, len(arm_up))

        # cross-fade with previous chunk tail (락 안에서 일관 snap)
        with self._lock:
            idx = self._primary_idx
            prev_a = self._prev_arm
            prev_h = self._prev_hand
        if prev_a is not None and idx < len(prev_a):
            remain_prev = prev_a[idx:]
            ovl = min(len(remain_prev), len(arm_up))
            if ovl > 0:
                alpha = np.linspace(0.0, 1.0, ovl)[:, None]
                arm_up[:ovl] = (1 - alpha) * remain_prev[:ovl] + alpha * arm_up[:ovl]
                if prev_h is not None:
                    ovl_h = min(ovl, len(prev_h) - idx, len(hand_up))
                    if ovl_h > 0:
                        a_h = alpha[:ovl_h]
                        hand_up[:ovl_h] = (1 - a_h) * prev_h[idx:idx + ovl_h] + a_h * hand_up[:ovl_h]

        with self._lock:
            self._prev_arm = self._primary_arm
            self._prev_hand = self._primary_hand
            self._primary_arm = arm_up
            self._primary_hand = hand_up
            self._primary_idx = 0
            self._action_buf.clear()
            self._hand_buf.clear()

    # ----- soft_rtc ----------------------------------------------------------
    def _blend_alpha(self, n: int) -> np.ndarray:
        t = np.linspace(0.0, 1.0, n)
        if self.blend_curve == "exp":
            g = 3.0
            a = (np.exp(g * t) - 1.0) / (np.exp(g) - 1.0)
        else:
            a = t
        return a[:, None]

    def _do_inference_rtc(self) -> None:
        with self._lock:
            have = self._primary_arm is not None
            idx = self._primary_idx
            thr = self._rtc_threshold
            tail_remain = (len(self._primary_arm) - idx) if have else 0
        if have and idx < thr:
            return  # 버퍼 아직 충분 — replan 안함

        res = self._build_obs()
        if res is None:
            return
        obs_frame, obs_ts_ns = res
        self._obs_hist.append(obs_frame)
        obs_in = self._hist_to_tensor()

        t_pre_ns = time.perf_counter_ns()
        action_chunk = self.backend.predict(obs_in)
        t_after_ns = time.perf_counter_ns()
        infer_ms = (t_after_ns - t_pre_ns) / 1e6
        infer_samples = int(round(infer_ms * self.fast_hz / 1000))
        arm, hand = _dp_chunk_split(action_chunk)
        T = arm.shape[0]
        # native slow_hz timebase 에서 lag trim
        lag_ns = max(0, t_after_ns - obs_ts_ns) if self.lag_compensate else 0
        lag_native = int(round(lag_ns * self.slow_hz / 1e9))
        lag_native = max(0, min(lag_native, T - 2))
        arm_n = arm[lag_native:]
        hand_n = hand[lag_native:]

        arm_up = _upsample(arm_n, self.slow_hz, self.fast_hz, k=5)
        hand_up = _upsample(hand_n, self.slow_hz, self.fast_hz, k=1)

        # 현재 미실행 tail 과 blend
        with self._lock:
            i = self._primary_idx
            tail_a = self._primary_arm[i:].copy() if self._primary_arm is not None else None
            tail_h = self._primary_hand[i:].copy() if self._primary_hand is not None else None
        if tail_a is not None and len(tail_a) > 0 and len(arm_up) > 0:
            ovl = int(min(len(tail_a), len(arm_up), len(tail_h), len(hand_up)))
            if ovl > 0:
                a = self._blend_alpha(ovl)
                arm_up[:ovl] = tail_a[:ovl] * (1 - a) + arm_up[:ovl] * a
                hand_up[:ovl] = tail_h[:ovl] * (1 - a) + hand_up[:ovl] * a

        new_thr = max(2, int(len(arm_up) * self.exec_frac))
        margin = len(arm_up) - new_thr   # 다음 replan 시 가용 잔량 (samples)
        # tail_remain (이번 replan 트리거 시점 잔량) - infer_samples (추론 동안 소비)
        stall_risk = (tail_remain - infer_samples) <= 0 if have else False

        with self._lock:
            self._primary_arm = arm_up
            self._primary_hand = hand_up
            self._primary_idx = 0
            self._rtc_threshold = new_thr
            self._action_buf.clear()
            self._hand_buf.clear()

        self._rtc_count += 1

        # STALL 60s 윈도우 추세 추적 — 4회 이상이면 RTC drift 의심 warning (5s throttle).
        now_ns = time.perf_counter_ns()
        cutoff_ns = now_ns - 60 * 1_000_000_000
        while self._stall_ts_win and self._stall_ts_win[0] < cutoff_ns:
            self._stall_ts_win.popleft()
        if stall_risk:
            self._stall_ts_win.append(now_ns)
            if self.stats is not None:
                self.stats.add_stall(len(self._stall_ts_win))
        elif self.stats is not None:
            self.stats.update_recent_window(len(self._stall_ts_win))
        stall_w60 = len(self._stall_ts_win)
        # 5s throttle — 매 cycle 출력 X.
        if stall_w60 >= 4 and (now_ns - self._last_stall_spike_print_ns) > 5_000_000_000:
            _print_flush(f"[DP/STALL-SPIKE] 최근 60s 안 STALL {stall_w60}회 — RTC scheduling 누적 drift 의심")
            self._last_stall_spike_print_ns = now_ns

        # 초반 3회 + N회마다 상세 로그 (timing/margin/stall 진단). stdout 직접 출력
        # (logging_mp 의 mp.Queue 는 subprocess 안에서 deadlock 위험).
        if self._rtc_count <= 3 or self._rtc_count % self.lag_log_every == 0:
            warn = "  ⚠️STALL" if stall_risk else ""
            _print_flush(
                f"[DP/RTC] #{self._rtc_count} infer={infer_ms:.0f}ms "
                f"lag={lag_ns/1e6:.0f}ms(native {lag_native}) "
                f"chunk_buf={len(arm_up)} replan_at={new_thr} "
                f"margin={margin}({margin*1000/self.fast_hz:.0f}ms) "
                f"tail_remain={tail_remain} infer_samp={infer_samples} "
                f"stall_w60={stall_w60}{warn}"
            )
        # 추론 시간 통계 누적
        self._lag_chunks += 1
        self._lag_ns_acc += lag_ns
        if lag_ns > self._lag_ns_max:
            self._lag_ns_max = lag_ns

        # N cycle 마다 PyTorch cached GPU memory 해제 + gc.collect. Jetson 의 통합
        # 메모리에선 RSS 누적이 swap thrashing 으로 이어질 수 있어 주기적 정리.
        # mem_get_info() 가 Tegra 에서 미지원될 수 있어 /proc/self/status VmRSS 도 출력.
        if self._rtc_count % self._mem_cleanup_every == 0:
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
            gc.collect()
            gpu_str = ""
            try:
                if torch.cuda.is_available():
                    free, total = torch.cuda.mem_get_info()
                    gpu_str = f"gpu_free={free/1e9:.2f}/{total/1e9:.2f}GB "
            except Exception:
                pass
            rss_str = ""
            try:
                with open("/proc/self/status", "r") as f:
                    for line in f:
                        if line.startswith("VmRSS:"):
                            rss_kb = int(line.split()[1])
                            rss_str = f"vmrss={rss_kb/1024:.0f}MB"
                            break
            except Exception:
                pass
            _print_flush(f"[DP/MEM] rtc=#{self._rtc_count} {gpu_str}{rss_str}")

    # ----- action pop + EMA + publish ----------------------------------------
    def _get_action(self):
        with self._lock:
            if self._primary_arm is None or self._primary_idx >= len(self._primary_arm):
                return None, None
            i = self._primary_idx
            a = self._primary_arm[i]
            h = self._primary_hand[i]

            if self.action_method == "base":
                out_a, out_h = a, h
                self._primary_idx += 1
            elif self.action_method == "maf":
                self._action_buf.append(a)
                self._hand_buf.append(h)
                out_a = np.mean(np.stack(self._action_buf, axis=0), axis=0)
                out_h = np.mean(np.stack(self._hand_buf, axis=0), axis=0)
                self._primary_idx += 1
            else:  # "tem"
                remain = len(self._primary_arm) - i
                N = min(remain, self.window_size)
                w = np.exp(-self.decay * np.arange(N))
                w = w / w.sum()
                out_a = (w[:, None] * self._primary_arm[i:i + N]).sum(axis=0)
                out_h = (w[:, None] * self._primary_hand[i:i + N]).sum(axis=0)
                self._primary_idx += 1
        return out_a, out_h

    def _smooth(self, a, h):
        if a is None or h is None:
            return a, h
        if self.smooth_alpha < 1.0:
            self._ema_a = a.copy() if self._ema_a is None else (
                self.smooth_alpha * a + (1.0 - self.smooth_alpha) * self._ema_a)
            a = self._ema_a
        if self.smooth_alpha_hand < 1.0:
            self._ema_h = h.copy() if self._ema_h is None else (
                self.smooth_alpha_hand * h + (1.0 - self.smooth_alpha_hand) * self._ema_h)
            h = self._ema_h
        return a, h

    # ----- loops -------------------------------------------------------------
    def _slow_loop(self) -> None:
        period = 1.0 / self.slow_hz
        next_t = time.perf_counter()
        while not self._stop_event.is_set() and not self.events.shutdown.is_set() \
                and not self.events.emergency.is_set():
            if self.events.deploy_on.is_set():
                try:
                    if self.chunking_mode == "soft_rtc":
                        self._do_inference_rtc()
                    else:
                        self._do_inference_legacy()
                except Exception as e:
                    # Phase 4 freeze 의 root cause — logger.exception 이 logging_mp 의
                    # mp.Queue.put_nowait → connection._send 에서 block 되어 DP_SLOW
                    # 영구 hang. stdout 으로 직접 traceback 출력해서 deadlock 회피.
                    _print_flush(f"[DP_SLOW] inference exception: {type(e).__name__}: {e}")
                    try:
                        tb = traceback.format_exc()
                        _print_flush(tb)
                    except Exception:
                        pass
            else:
                with self._lock:
                    self._primary_arm = None
                    self._primary_hand = None
                    self._primary_idx = 0
                    self._rtc_threshold = 0
                self._obs_hist.clear()
                self._ema_a = None
                self._ema_h = None
                self.action.invalidate()
            # SLOW heartbeat — Main watchdog 이 polling 해서 hang 진단.
            if self.stats is not None:
                self.stats.beat_slow()
            next_t += period
            sleep = next_t - time.perf_counter()
            if sleep > 0:
                time.sleep(sleep)
            else:
                next_t = time.perf_counter()

    def _fast_loop(self) -> None:
        period = 1.0 / self.fast_hz
        next_t = time.perf_counter()
        while not self._stop_event.is_set() and not self.events.shutdown.is_set() \
                and not self.events.emergency.is_set():
            if self.events.deploy_on.is_set():
                a, h = self._get_action()
                a, h = self._smooth(a, h)
                if a is not None and h is not None:
                    self.action.update(a.astype(np.float32), h.astype(np.float32))
            # FAST heartbeat.
            if self.stats is not None:
                self.stats.beat_fast()
            next_t += period
            sleep = next_t - time.perf_counter()
            if sleep > 0:
                time.sleep(sleep)
            else:
                next_t = time.perf_counter()

    def run(self) -> None:
        # 정책 워밍업 (cold-start 제거). 실패해도 무시 — 첫 추론에서 비용 발생.
        try:
            self.backend.warmup()
        except Exception as e:
            _print_flush(f"[DP] warmup 실패(무시): {e}")
        self.events.policy_ready.set()
        self._fast_thread.start()
        self._slow_loop()
