"""스레드 간 공유 상태.

데스크탑 SHM 의 직접 대응:
    rt/lowstate + rt/dex3/.../state   →  `RobotState`
    rs_ego_shm / rs_wrist_l_shm / rs_wrist_r_shm → `FrameSnap` × 3 (FrameSnapBundle)
    robot_action_shm                  →  `SharedAction`
    record_mode_shm.deploy 등 토글     →  `ControlEvents` (threading.Event 묶음)

설계 원칙:
- 단일 프로세스이므로 SHM 직렬화 불요 — 객체에 numpy 배열 직접 보관.
- writer/reader 가 다른 스레드이면 `threading.Lock` 으로 보호.
- 빈번한 read 가 일어나는 데이터는 *copy* 를 반환해 호출자가 락 밖에서 안전하게
  사용. write 는 in-place 갱신.
- ts 는 host `time.perf_counter_ns()` 단조 시각 (epoch 아님).
"""
from __future__ import annotations
import threading
import time
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import numpy as np


# =============================================================================
# RobotState — body (arm14) + hand (dex3 7×2 = 14)
# =============================================================================
class RobotState:
    """G1 body (arm14) + DEX3 (hand14) 의 최신 관측값.

    Worker 가 ~300/100Hz 갱신, DP_Slow 가 10Hz 로 read. 14D arm 만 보관 (DP 입력
    state 가 arm+hand=28D 라 leg/waist/head 미사용).
    """
    def __init__(self):
        self._lock = threading.Lock()
        self.arm_qpos: np.ndarray = np.zeros(14, dtype=np.float32)
        self.hand_qpos: np.ndarray = np.zeros(14, dtype=np.float32)
        self.body_recv_ts: int = 0    # host perf_counter_ns at LowState_ Read()
        self.hand_recv_ts: int = 0    # host perf_counter_ns at HandState_ Read()

    def update_body(self, arm_qpos: np.ndarray, ts_ns: int) -> None:
        with self._lock:
            self.arm_qpos[:] = arm_qpos
            self.body_recv_ts = int(ts_ns)

    def update_hand(self, hand_qpos: np.ndarray, ts_ns: int) -> None:
        with self._lock:
            self.hand_qpos[:] = hand_qpos
            self.hand_recv_ts = int(ts_ns)

    def snapshot(self) -> Dict:
        """일관된 스냅샷 1회 read. arm/hand 카피 + ts 두 개. 락 밖에서 사용 가능."""
        with self._lock:
            return {
                "arm_qpos": self.arm_qpos.copy(),
                "hand_qpos": self.hand_qpos.copy(),
                "body_recv_ts": self.body_recv_ts,
                "hand_recv_ts": self.hand_recv_ts,
            }


# =============================================================================
# FrameSnap — 카메라 한 대의 *최신* 프레임 + ts (히스토리 누적은 DP 측 deque)
# =============================================================================
class FrameSnap:
    """RealSense 한 대의 latest (frame_ts_ns, BGR HxWxC uint8) 스냅샷.

    Worker 가 60Hz 캡처 → update, DP_Slow 가 10Hz 로 snapshot.
    프레임 카피는 numpy.copy() — 약 700 KB (360×640×3) 한 번.
    """
    def __init__(self, role: str):
        self.role = role
        self._lock = threading.Lock()
        self._frame: Optional[np.ndarray] = None
        self._ts: int = 0
        self._count: int = 0

    def update(self, frame: np.ndarray, ts_ns: int) -> None:
        """캡처 스레드: 캡처 직후 호출. frame 은 in-place 갱신 가능 (next iter 에서 덮어씀)."""
        with self._lock:
            self._frame = frame
            self._ts = int(ts_ns)
            self._count += 1

    def snapshot(self) -> Optional[Tuple[np.ndarray, int]]:
        """최신 frame 의 copy + ts. 아직 첫 frame 미수신이면 None."""
        with self._lock:
            if self._frame is None:
                return None
            return self._frame.copy(), self._ts

    def count(self) -> int:
        with self._lock:
            return self._count


@dataclass
class FrameSnapBundle:
    """역할별 FrameSnap 묶음 (ego / wrist_l / wrist_r)."""
    ego: FrameSnap = field(default_factory=lambda: FrameSnap("ego"))
    wrist_l: FrameSnap = field(default_factory=lambda: FrameSnap("wrist_l"))
    wrist_r: FrameSnap = field(default_factory=lambda: FrameSnap("wrist_r"))

    def all(self) -> Dict[str, FrameSnap]:
        return {"ego": self.ego, "wrist_l": self.wrist_l, "wrist_r": self.wrist_r}


# =============================================================================
# SharedAction — DP_Fast (60Hz) 가 쓰고 G1/DEX3 publisher 가 읽음
# =============================================================================
class SharedAction:
    """DP 추론 산출 → 로봇 명령으로 가는 마지막 stage 의 latched 값.

    DP_Fast 가 청크에서 popped + EMA + clip 후 갱신. G1_Cmd / Dex3_Cmd 스레드가
    각자 주기로 read 후 DDS publish.

    `valid=False` 이면 publisher 는 명령 발행 안 함 (default_dof_pos 유지).
    DP 가 처음으로 청크 산출 + first action 갱신 시점에 valid=True.
    """
    def __init__(self):
        self._lock = threading.Lock()
        self.target_arm: np.ndarray = np.zeros(14, dtype=np.float32)
        self.target_hand: np.ndarray = np.zeros(14, dtype=np.float32)
        self.action_ts: int = 0           # host perf_counter_ns at update
        self.valid: bool = False

    def update(self, arm: np.ndarray, hand: np.ndarray) -> None:
        with self._lock:
            self.target_arm[:] = arm[:14]
            self.target_hand[:] = hand[:14]
            self.action_ts = time.perf_counter_ns()
            self.valid = True

    def snapshot(self) -> Dict:
        with self._lock:
            return {
                "target_arm": self.target_arm.copy(),
                "target_hand": self.target_hand.copy(),
                "action_ts": self.action_ts,
                "valid": self.valid,
            }

    def invalidate(self) -> None:
        """Deploy 종료 시 호출. publisher 가 default 자세 유지로 fallback."""
        with self._lock:
            self.valid = False


# =============================================================================
# ControlEvents — 스레드 간 토글/시그널
# =============================================================================
@dataclass
class ControlEvents:
    """전체 종료, 비상정지, deploy on/off, 홈 복귀, 컴포넌트별 ready 플래그."""
    shutdown: threading.Event = field(default_factory=threading.Event)
    emergency: threading.Event = field(default_factory=threading.Event)
    deploy_on: threading.Event = field(default_factory=threading.Event)
    home_request: threading.Event = field(default_factory=threading.Event)

    g1_ready: threading.Event = field(default_factory=threading.Event)
    hand_ready: threading.Event = field(default_factory=threading.Event)
    policy_ready: threading.Event = field(default_factory=threading.Event)

    def request_shutdown(self) -> None:
        self.shutdown.set()

    def request_emergency(self) -> None:
        self.emergency.set()
        self.deploy_on.clear()

    def stop_deploy(self) -> None:
        self.deploy_on.clear()


# =============================================================================
# 한 번에 묶어서 진입점에서 만드는 컨테이너
# =============================================================================
@dataclass
class SharedBundle:
    state: RobotState = field(default_factory=RobotState)
    frames: FrameSnapBundle = field(default_factory=FrameSnapBundle)
    action: SharedAction = field(default_factory=SharedAction)
    events: ControlEvents = field(default_factory=ControlEvents)
