"""RealSense color 60Hz 캡처 스레드.

데스크탑 `workers/worker_camera.py` 의 코어 (pyrealsense2 pipeline + Global Time +
BGR8 640×360 60fps + USB type descriptor 로깅) 를 그대로 옮기고, **SHM write 대신
`FrameSnap.update()`** 로 변경한 것이 차이.

한 인스턴스 = 한 RealSense device (serial 명시). 보통 ego/wrist_l/wrist_r 3개 인스턴스.
"""
from __future__ import annotations
import threading
import time
from typing import Optional

import numpy as np
import pyrealsense2 as rs
import logging_mp

from threads.shared import FrameSnap, ControlEvents
from utils.rate import Rate

logger = logging_mp.getLogger(__name__)


class CameraThread(threading.Thread):
    """RealSense 60Hz 캡처 → FrameSnap.

    Args:
        snap:    공유 FrameSnap 객체 (역할 별 1개).
        events:  ControlEvents (shutdown/emergency).
        serial:  RealSense device serial (str).
        width/height/fps: 캡처 해상도 (기본 640×360 @ 60Hz, BGR8 color only).
        max_missed: 연속 miss 이 한계 도달 시 emergency set + 종료.
    """
    def __init__(self,
                 snap: FrameSnap,
                 events: ControlEvents,
                 serial: str,
                 width: int = 640,
                 height: int = 360,
                 fps: int = 60,
                 max_missed: int = 5):
        super().__init__(name=f"CAM_{snap.role}", daemon=True)
        self.snap = snap
        self.events = events
        self.serial = str(serial)
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self.max_missed = int(max_missed)

        self._rate = Rate(float(fps))   # 측정용 (캡처 속도는 wait_for_frames 가 결정)
        self._pipeline: Optional[rs.pipeline] = None
        self._sys0_ns: int = 0
        self._mono0_ns: int = 0
        self._use_global_time: bool = False
        self._domain_logged: bool = False
        self._stop_event = threading.Event()

    # ----- public ------------------------------------------------------------
    def stop(self) -> None:
        self._stop_event.set()

    # ----- internal ----------------------------------------------------------
    def _hardware_reset(self) -> bool:
        """librealsense device.hardware_reset() + 재 enumerate. 이전 deploy abort 시
        release 불완전으로 profile enumeration 이 망가지는 D405 의 degraded state
        를 복구 (Phase 4 발견: wrist_l D405 fw 5.15.1 에서 자주 발생).
        """
        try:
            ctx = rs.context()
            for d in ctx.query_devices():
                if d.get_info(rs.camera_info.serial_number) == self.serial:
                    logger.info(f"[{self.snap.role}] hardware_reset 시도 (이전 state 복구)")
                    d.hardware_reset()
                    time.sleep(5.0)  # USB 재 enumerate 대기
                    return True
            logger.warning(f"[{self.snap.role}] hardware_reset: serial 찾을 수 없음")
            return False
        except Exception as e:
            logger.warning(f"[{self.snap.role}] hardware_reset 실패: {e}")
            return False

    def _try_start_pipeline(self) -> bool:
        """pipeline.start() 시도. 실패 시 False 반환 (호출측에서 reset 후 재시도)."""
        self._pipeline = rs.pipeline()
        config = rs.config()
        try:
            config.enable_device(self.serial)
        except Exception as e:
            logger.warning(f"[{self.snap.role}] enable_device({self.serial}) 실패: {e}")
        config.enable_stream(rs.stream.color, self.width, self.height, rs.format.bgr8, self.fps)
        try:
            profile = self._pipeline.start(config)
            logger.info(f"[{self.snap.role}] pipeline started (serial={self.serial})")
            return profile
        except Exception as e:
            logger.warning(f"[{self.snap.role}] pipeline start 실패: {e}")
            return None

    def _setup_pipeline(self):
        """pipeline.start() — 실패 시 hardware_reset 후 1회 재시도."""
        profile = self._try_start_pipeline()
        if profile is None:
            # 1회 hardware_reset 후 재시도
            if self._hardware_reset():
                profile = self._try_start_pipeline()
        if profile is None:
            logger.error(f"[{self.snap.role}] pipeline start 최종 실패 (reset 후에도)")
            return False

        # USB type 로깅 (USB2 면 60fps × 3 대 동시 시 대역폭 부족 위험).
        try:
            dev = profile.get_device()
            usb_str = dev.get_info(rs.camera_info.usb_type_descriptor)
            logger.info(f"[{self.snap.role}] USB type = {usb_str}")
            if usb_str.startswith("2"):
                logger.warning(f"[{self.snap.role}] USB2 detected — 3대 동시 60fps 대역폭 부족 위험")
        except Exception:
            pass

        # Global Time 활성 시도 → host monotonic 으로 매핑.
        try:
            dev = profile.get_device()
            for s in dev.query_sensors():
                try:
                    if s.supports(rs.option.global_time_enabled):
                        s.set_option(rs.option.global_time_enabled, 1)
                        self._use_global_time = True
                except Exception:
                    pass
            if self._use_global_time:
                logger.info(f"[{self.snap.role}] global_time_enabled set")
            else:
                logger.warning(f"[{self.snap.role}] global_time 미지원 → perf_counter_ns fallback")
        except Exception as e:
            logger.warning(f"[{self.snap.role}] global_time setup 실패: {e}")

        self._sys0_ns = time.time_ns()
        self._mono0_ns = time.perf_counter_ns()
        return True

    def _epoch_to_mono_ns(self, epoch_ns: int) -> int:
        return int(epoch_ns - self._sys0_ns + self._mono0_ns)

    def _capture_ts_ns(self, color_frame) -> int:
        if not self._domain_logged:
            try:
                dom = color_frame.get_frame_timestamp_domain()
                logger.info(f"[{self.snap.role}] timestamp_domain = {dom}")
            except Exception:
                pass
            self._domain_logged = True
        if self._use_global_time:
            try:
                return self._epoch_to_mono_ns(int(color_frame.get_timestamp() * 1e6))
            except Exception:
                pass
        return time.perf_counter_ns()

    # ----- main loop ---------------------------------------------------------
    def run(self) -> None:
        if not self._setup_pipeline():
            self.events.emergency.set()
            return
        missed = 0
        try:
            while not self._stop_event.is_set() \
                    and not self.events.shutdown.is_set() \
                    and not self.events.emergency.is_set():
                try:
                    frames = self._pipeline.wait_for_frames(timeout_ms=1000)
                    if not frames:
                        raise RuntimeError("frame timeout")
                    color = frames.get_color_frame()
                    if not color:
                        raise RuntimeError("no color frame")
                    ts_ns = self._capture_ts_ns(color)
                    img = np.asanyarray(color.get_data())   # HxWxC BGR uint8
                    self.snap.update(img, ts_ns)
                    self._rate.tick_hz()  # 측정
                    missed = 0
                except Exception as e:
                    missed += 1
                    logger.warning(f"[{self.snap.role}] missed ({missed}/{self.max_missed}): {e}")
                    if missed >= self.max_missed:
                        logger.error(f"[{self.snap.role}] too many misses → emergency")
                        self.events.emergency.set()
                        break
                    time.sleep(0.05)
        finally:
            try:
                self._pipeline.stop()
                logger.info(f"[{self.snap.role}] pipeline stopped")
            except Exception:
                pass
