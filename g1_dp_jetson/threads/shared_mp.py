"""multiprocessing.shared_memory 기반 공유 상태 객체.

`threads.shared` 의 RobotState / FrameSnap / SharedAction 과 동일 인터페이스
(update/snapshot) 를 갖되, 백킹 스토리지가 `multiprocessing.shared_memory.SharedMemory`
라서 **프로세스 간** 공유 가능. 동기화는 `multiprocessing.Lock`.

용도: DP 추론 subprocess 격리 (GIL 회피) — Main 의 G1/Dex3/Camera 스레드와
DP subprocess 가 동일 shared memory 를 통해 obs/action 교환.

설계:
- 각 공유 객체는 단일 SharedMemory 블록 + 내부 offset 으로 numpy view 구성
- Lock 은 객체 단위 (RobotState 1개, FrameSnap 3개, SharedAction 1개)
- subprocess 는 SharedMemory 의 *name* 으로 attach (생성하지 않음)

레이아웃:
  MPRobotState (128 bytes)
    arm_qpos[14] float32  | 0..55
    hand_qpos[14] float32 | 56..111
    body_recv_ts int64    | 112..119
    hand_recv_ts int64    | 120..127

  MPFrameSnap (691216 bytes per camera, 3 cameras)
    frame[H,W,3] uint8    | 0 .. H*W*3-1
    frame_ts int64        | H*W*3 .. H*W*3+7
    count int64           | H*W*3+8 .. H*W*3+15

  MPSharedAction (128 bytes, padded)
    target_arm[14] float32   | 0..55
    target_hand[14] float32  | 56..111
    action_ts int64          | 112..119
    valid int32              | 120..123
    (4 bytes padding)
"""
from __future__ import annotations
import multiprocessing as mp
import time
from dataclasses import dataclass
from multiprocessing import shared_memory
from typing import Dict, Optional, Tuple

import numpy as np


# =============================================================================
# Layout 상수
# =============================================================================
_F32 = np.dtype(np.float32).itemsize   # 4
_I64 = np.dtype(np.int64).itemsize     # 8
_I32 = np.dtype(np.int32).itemsize     # 4
_U8  = 1

_ROBOT_STATE_SIZE = 14*_F32 + 14*_F32 + _I64 + _I64   # 128
_OFFSET_ARM    = 0
_OFFSET_HAND   = 14*_F32                              # 56
_OFFSET_BODYTS = _OFFSET_HAND + 14*_F32               # 112
_OFFSET_HANDTS = _OFFSET_BODYTS + _I64                # 120

_FRAME_H, _FRAME_W, _FRAME_C = 360, 640, 3
_FRAME_BYTES = _FRAME_H * _FRAME_W * _FRAME_C
_FRAME_TS_OFFSET = _FRAME_BYTES                       # ts after frame
_FRAME_COUNT_OFFSET = _FRAME_BYTES + _I64
_FRAME_TOTAL_SIZE = _FRAME_BYTES + _I64 + _I64        # 691216

_ACTION_SIZE = 14*_F32 + 14*_F32 + _I64 + _I32        # 124 (+pad)
_OFFSET_TARM   = 0
_OFFSET_THAND  = 14*_F32                              # 56
_OFFSET_ACTTS  = _OFFSET_THAND + 14*_F32              # 112
_OFFSET_VALID  = _OFFSET_ACTTS + _I64                 # 120

# MPDPStats: DP subprocess 안 SLOW/FAST thread heartbeat + STALL 누적 카운터.
# Lock 없이 단일 writer 가 atomic int64 store 로 갱신, main 이 polling reader.
_DP_STATS_SIZE = 8 + 8 + 4 + 4 + 8 + 8    # 40 bytes
_OFFSET_SLOW_TS    = 0     # int64  perf_counter_ns DP_SLOW last loop end
_OFFSET_FAST_TS    = 8     # int64  perf_counter_ns DP_FAST last loop end
_OFFSET_STALL_TOT  = 16    # int32  누적 STALL 횟수
_OFFSET_STALL_W60  = 20    # int32  최근 60s 안 STALL 횟수 (rolling)
_OFFSET_SLOW_N     = 24    # int64  DP_SLOW iter count (overflow 거의 없음)
_OFFSET_FAST_N     = 32    # int64  DP_FAST iter count


# =============================================================================
# MPRobotState
# =============================================================================
class MPRobotState:
    """프로세스 간 공유 RobotState. 같은 SharedMemory name 으로 main/subproc 양쪽
    이 view 구성하면 update/snapshot 이 동일 영역을 참조."""

    @classmethod
    def create(cls) -> "MPRobotState":
        """Main process 가 호출 — SharedMemory 새로 생성."""
        shm = shared_memory.SharedMemory(create=True, size=_ROBOT_STATE_SIZE)
        return cls(shm=shm, owner=True)

    @classmethod
    def attach(cls, name: str) -> "MPRobotState":
        """Subprocess 가 호출 — 기존 SharedMemory 에 attach."""
        shm = shared_memory.SharedMemory(name=name)
        return cls(shm=shm, owner=False)

    def __init__(self, shm: shared_memory.SharedMemory, owner: bool, lock: Optional[mp.synchronize.Lock] = None):
        self._shm = shm
        self._owner = owner
        # lock 은 외부에서 주입 (SharedBundle 이 관리). 없으면 thread-safety 책임은 호출측.
        self._lock = lock
        self.arm_qpos = np.ndarray((14,), dtype=np.float32, buffer=shm.buf, offset=_OFFSET_ARM)
        self.hand_qpos = np.ndarray((14,), dtype=np.float32, buffer=shm.buf, offset=_OFFSET_HAND)
        self._ts = np.ndarray((2,), dtype=np.int64, buffer=shm.buf, offset=_OFFSET_BODYTS)

    @property
    def name(self) -> str:
        return self._shm.name

    def set_lock(self, lock: mp.synchronize.Lock) -> None:
        self._lock = lock

    def update_body(self, arm_qpos: np.ndarray, ts_ns: int) -> None:
        with self._lock:
            self.arm_qpos[:] = arm_qpos
            self._ts[0] = int(ts_ns)

    def update_hand(self, hand_qpos: np.ndarray, ts_ns: int) -> None:
        with self._lock:
            self.hand_qpos[:] = hand_qpos
            self._ts[1] = int(ts_ns)

    def snapshot(self) -> Dict:
        with self._lock:
            return {
                "arm_qpos": self.arm_qpos.copy(),
                "hand_qpos": self.hand_qpos.copy(),
                "body_recv_ts": int(self._ts[0]),
                "hand_recv_ts": int(self._ts[1]),
            }

    def close(self) -> None:
        try:
            self._shm.close()
            if self._owner:
                self._shm.unlink()
        except Exception:
            pass


# =============================================================================
# MPFrameSnap (per camera)
# =============================================================================
class MPFrameSnap:
    """프로세스 간 공유 FrameSnap. 1 카메라 = 1 SharedMemory."""

    @classmethod
    def create(cls, role: str) -> "MPFrameSnap":
        shm = shared_memory.SharedMemory(create=True, size=_FRAME_TOTAL_SIZE)
        return cls(role=role, shm=shm, owner=True)

    @classmethod
    def attach(cls, role: str, name: str) -> "MPFrameSnap":
        shm = shared_memory.SharedMemory(name=name)
        return cls(role=role, shm=shm, owner=False)

    def __init__(self, role: str, shm: shared_memory.SharedMemory, owner: bool, lock: Optional[mp.synchronize.Lock] = None):
        self.role = role
        self._shm = shm
        self._owner = owner
        self._lock = lock
        self.frame = np.ndarray((_FRAME_H, _FRAME_W, _FRAME_C), dtype=np.uint8, buffer=shm.buf, offset=0)
        self._tsbuf = np.ndarray((2,), dtype=np.int64, buffer=shm.buf, offset=_FRAME_TS_OFFSET)

    @property
    def name(self) -> str:
        return self._shm.name

    def set_lock(self, lock: mp.synchronize.Lock) -> None:
        self._lock = lock

    def update(self, frame: np.ndarray, ts_ns: int) -> None:
        if frame.shape != (_FRAME_H, _FRAME_W, _FRAME_C):
            # 해상도 불일치 — 무시 (camera 가 다른 해상도면 caller 책임)
            return
        with self._lock:
            self.frame[:] = frame
            self._tsbuf[0] = int(ts_ns)
            self._tsbuf[1] += 1

    def snapshot(self) -> Optional[Tuple[np.ndarray, int]]:
        with self._lock:
            if self._tsbuf[1] <= 0:
                return None
            return self.frame.copy(), int(self._tsbuf[0])

    def count(self) -> int:
        with self._lock:
            return int(self._tsbuf[1])

    def close(self) -> None:
        try:
            self._shm.close()
            if self._owner:
                self._shm.unlink()
        except Exception:
            pass


# =============================================================================
# MPFrameSnapBundle (3 cameras)
# =============================================================================
@dataclass
class MPFrameSnapBundle:
    ego: MPFrameSnap
    wrist_l: MPFrameSnap
    wrist_r: MPFrameSnap

    @classmethod
    def create(cls) -> "MPFrameSnapBundle":
        return cls(
            ego=MPFrameSnap.create("ego"),
            wrist_l=MPFrameSnap.create("wrist_l"),
            wrist_r=MPFrameSnap.create("wrist_r"),
        )

    @classmethod
    def attach(cls, names: Dict[str, str]) -> "MPFrameSnapBundle":
        return cls(
            ego=MPFrameSnap.attach("ego", names["ego"]),
            wrist_l=MPFrameSnap.attach("wrist_l", names["wrist_l"]),
            wrist_r=MPFrameSnap.attach("wrist_r", names["wrist_r"]),
        )

    def all(self) -> Dict[str, MPFrameSnap]:
        return {"ego": self.ego, "wrist_l": self.wrist_l, "wrist_r": self.wrist_r}

    def names(self) -> Dict[str, str]:
        return {r: s.name for r, s in self.all().items()}

    def set_locks(self, locks: Dict[str, mp.synchronize.Lock]) -> None:
        for r, s in self.all().items():
            s.set_lock(locks[r])

    def close(self) -> None:
        for s in self.all().values():
            s.close()


# =============================================================================
# MPSharedAction
# =============================================================================
class MPSharedAction:
    @classmethod
    def create(cls) -> "MPSharedAction":
        shm = shared_memory.SharedMemory(create=True, size=_ACTION_SIZE)
        return cls(shm=shm, owner=True)

    @classmethod
    def attach(cls, name: str) -> "MPSharedAction":
        shm = shared_memory.SharedMemory(name=name)
        return cls(shm=shm, owner=False)

    def __init__(self, shm: shared_memory.SharedMemory, owner: bool, lock: Optional[mp.synchronize.Lock] = None):
        self._shm = shm
        self._owner = owner
        self._lock = lock
        self.target_arm = np.ndarray((14,), dtype=np.float32, buffer=shm.buf, offset=_OFFSET_TARM)
        self.target_hand = np.ndarray((14,), dtype=np.float32, buffer=shm.buf, offset=_OFFSET_THAND)
        self._ts = np.ndarray((1,), dtype=np.int64, buffer=shm.buf, offset=_OFFSET_ACTTS)
        self._valid = np.ndarray((1,), dtype=np.int32, buffer=shm.buf, offset=_OFFSET_VALID)
        if owner:
            self._valid[0] = 0   # init invalid

    @property
    def name(self) -> str:
        return self._shm.name

    def set_lock(self, lock: mp.synchronize.Lock) -> None:
        self._lock = lock

    def update(self, arm: np.ndarray, hand: np.ndarray) -> None:
        with self._lock:
            self.target_arm[:] = arm[:14]
            self.target_hand[:] = hand[:14]
            self._ts[0] = time.perf_counter_ns()
            self._valid[0] = 1

    def snapshot(self) -> Dict:
        with self._lock:
            return {
                "target_arm": self.target_arm.copy(),
                "target_hand": self.target_hand.copy(),
                "action_ts": int(self._ts[0]),
                "valid": bool(self._valid[0]),
            }

    def invalidate(self) -> None:
        with self._lock:
            self._valid[0] = 0

    def close(self) -> None:
        try:
            self._shm.close()
            if self._owner:
                self._shm.unlink()
        except Exception:
            pass


# =============================================================================
# MPDPStats — DP subprocess heartbeat + STALL aggregation
# =============================================================================
class MPDPStats:
    """DP subprocess 안 SLOW/FAST thread heartbeat + STALL 카운터 공유 메모리.

    - SLOW/FAST 각자 매 iter 끝에 자신의 perf_counter_ns 를 기록 (writer)
    - Main process 가 polling 으로 stale (=hang) 여부 판정 (reader)
    - STALL 누적 + 최근 60s 윈도우 카운트도 별도 노출 → STALL spike alert

    Lock 없이 동작 (단일 writer 가정 / int64 store 는 atomic). 가시성만 보장.
    """

    @classmethod
    def create(cls) -> "MPDPStats":
        shm = shared_memory.SharedMemory(create=True, size=_DP_STATS_SIZE)
        return cls(shm=shm, owner=True)

    @classmethod
    def attach(cls, name: str) -> "MPDPStats":
        shm = shared_memory.SharedMemory(name=name)
        return cls(shm=shm, owner=False)

    def __init__(self, shm: shared_memory.SharedMemory, owner: bool):
        self._shm = shm
        self._owner = owner
        self._slow_ts = np.ndarray((1,), dtype=np.int64, buffer=shm.buf, offset=_OFFSET_SLOW_TS)
        self._fast_ts = np.ndarray((1,), dtype=np.int64, buffer=shm.buf, offset=_OFFSET_FAST_TS)
        self._stall_total = np.ndarray((1,), dtype=np.int32, buffer=shm.buf, offset=_OFFSET_STALL_TOT)
        self._stall_w60 = np.ndarray((1,), dtype=np.int32, buffer=shm.buf, offset=_OFFSET_STALL_W60)
        self._slow_n = np.ndarray((1,), dtype=np.int64, buffer=shm.buf, offset=_OFFSET_SLOW_N)
        self._fast_n = np.ndarray((1,), dtype=np.int64, buffer=shm.buf, offset=_OFFSET_FAST_N)
        if owner:
            self._slow_ts[0] = 0
            self._fast_ts[0] = 0
            self._stall_total[0] = 0
            self._stall_w60[0] = 0
            self._slow_n[0] = 0
            self._fast_n[0] = 0

    @property
    def name(self) -> str:
        return self._shm.name

    def beat_slow(self) -> None:
        self._slow_ts[0] = time.perf_counter_ns()
        self._slow_n[0] += 1

    def beat_fast(self) -> None:
        self._fast_ts[0] = time.perf_counter_ns()
        self._fast_n[0] += 1

    def add_stall(self, recent_w60: int) -> None:
        self._stall_total[0] += 1
        self._stall_w60[0] = int(recent_w60)

    def update_recent_window(self, recent_w60: int) -> None:
        self._stall_w60[0] = int(recent_w60)

    def snapshot(self) -> Dict:
        return {
            "slow_ts": int(self._slow_ts[0]),
            "fast_ts": int(self._fast_ts[0]),
            "stall_total": int(self._stall_total[0]),
            "stall_w60": int(self._stall_w60[0]),
            "slow_n": int(self._slow_n[0]),
            "fast_n": int(self._fast_n[0]),
        }

    def close(self) -> None:
        try:
            self._shm.close()
            if self._owner:
                self._shm.unlink()
        except Exception:
            pass


# =============================================================================
# MPControlEvents — mp.Event 묶음 (subprocess 와 공유 가능)
# =============================================================================
@dataclass
class MPControlEvents:
    shutdown: mp.synchronize.Event
    emergency: mp.synchronize.Event
    deploy_on: mp.synchronize.Event
    home_request: mp.synchronize.Event
    g1_ready: mp.synchronize.Event
    hand_ready: mp.synchronize.Event
    policy_ready: mp.synchronize.Event

    @classmethod
    def create(cls, ctx=None) -> "MPControlEvents":
        c = ctx or mp.get_context("spawn")
        return cls(
            shutdown=c.Event(),
            emergency=c.Event(),
            deploy_on=c.Event(),
            home_request=c.Event(),
            g1_ready=c.Event(),
            hand_ready=c.Event(),
            policy_ready=c.Event(),
        )

    # 호환 API (threads.shared.ControlEvents 와 동일)
    def request_shutdown(self) -> None:
        self.shutdown.set()

    def request_emergency(self) -> None:
        self.emergency.set()
        self.deploy_on.clear()

    def stop_deploy(self) -> None:
        self.deploy_on.clear()


# =============================================================================
# MPSharedBundle — entry 가 1회 생성 후 subprocess 에 names + locks + events 전달
# =============================================================================
@dataclass
class MPSharedBundle:
    state: MPRobotState
    frames: MPFrameSnapBundle
    action: MPSharedAction
    stats: "MPDPStats"
    events: MPControlEvents
    state_lock: mp.synchronize.Lock
    frame_locks: Dict[str, mp.synchronize.Lock]
    action_lock: mp.synchronize.Lock

    @classmethod
    def create(cls, ctx=None) -> "MPSharedBundle":
        c = ctx or mp.get_context("spawn")
        state = MPRobotState.create()
        frames = MPFrameSnapBundle.create()
        action = MPSharedAction.create()
        stats = MPDPStats.create()
        events = MPControlEvents.create(ctx=c)
        state_lock = c.Lock()
        frame_locks = {r: c.Lock() for r in ("ego", "wrist_l", "wrist_r")}
        action_lock = c.Lock()
        # bind locks
        state.set_lock(state_lock)
        frames.set_locks(frame_locks)
        action.set_lock(action_lock)
        return cls(state=state, frames=frames, action=action, stats=stats, events=events,
                   state_lock=state_lock, frame_locks=frame_locks, action_lock=action_lock)

    def shm_names(self) -> Dict:
        """Subprocess 에 전달할 SharedMemory name 묶음."""
        return {
            "state": self.state.name,
            "frames": self.frames.names(),
            "action": self.action.name,
            "stats": self.stats.name,
        }

    @classmethod
    def attach(cls, shm_names: Dict, locks: Dict, events: MPControlEvents) -> "MPSharedBundle":
        """Subprocess 가 호출 — names + locks + events 받아 view 재구성."""
        state = MPRobotState.attach(shm_names["state"])
        frames = MPFrameSnapBundle.attach(shm_names["frames"])
        action = MPSharedAction.attach(shm_names["action"])
        stats = MPDPStats.attach(shm_names["stats"])
        state.set_lock(locks["state"])
        frames.set_locks(locks["frames"])
        action.set_lock(locks["action"])
        return cls(state=state, frames=frames, action=action, stats=stats, events=events,
                   state_lock=locks["state"], frame_locks=locks["frames"], action_lock=locks["action"])

    def close(self) -> None:
        """Main process 종료 시 호출 — 모든 SharedMemory unlink + Lock cleanup."""
        self.state.close()
        self.frames.close()
        self.action.close()
        self.stats.close()
