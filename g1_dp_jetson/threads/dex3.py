"""DEX3 양손 제어 스레드 (폴링 방식).

데스크탑 `hand_control/robot_hand_dex3.Dex3_Controller` 의 deploy 분기만 유지.
**중요 변경 (Phase 4 튜닝)**: state 수신은 callback 이 아닌 **폴링** 방식.
원인: cyclonedds Python binding 의 callback 은 메시지마다 Python 실행 →
GIL 점유. DEX3 양손 ~1800Hz callback 이 DiT 의 작은 CUDA kernel 수백 개 launch 를
직렬화 → 추론 시간 30배 폭증 (벤치: 181ms → 5313ms). 폴링으로 전환 시 GIL 점유
빈도 1800Hz → sub_hz(100Hz) 로 18배 감소.

기능:
- DDS pub  : rt/dex3/{left,right}/cmd  (HandCmd_, 7 motor) @ pub_hz=100Hz
- DDS sub  : rt/dex3/{left,right}/state (HandState_) — *폴링* @ sub_hz=100Hz
- 폴링 스레드에서 perf_counter_ns 캡처 → RobotState.update_hand 갱신
- 발행 루프: SharedAction.target_hand[14] → rate-limit(_STEP_MAX) + e_max cap.
- ChannelFactoryInitialize 는 G1ControlThread 가 먼저 호출 (events.g1_ready wait).
"""
from __future__ import annotations
import threading
import time
from typing import Optional

import numpy as np
import logging_mp

from threads.shared import RobotState, SharedAction, ControlEvents
from utils.rate import Rate
from hand_control.dex3_constants import (
    Dex3_Num_Motors,
    kTopicDex3LeftCommand, kTopicDex3RightCommand,
    kTopicDex3LeftState, kTopicDex3RightState,
    Dex3_1_Left_JointIndex, Dex3_1_Right_JointIndex,
    _STEP_MAX, _MAX_POS_ERR, _RIS_Mode,
    get_open_pose,
)
from unitree_sdk2py.core.channel import ChannelPublisher, ChannelSubscriber
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import HandCmd_, HandState_
from unitree_sdk2py.idl.default import unitree_hg_msg_dds__HandCmd_

logger = logging_mp.getLogger(__name__)

_DEFAULT_KP = 2.0
_DEFAULT_KD = 0.2


class Dex3Thread(threading.Thread):
    """양손 DEX3 의 state 폴링 + cmd 발행.

    Args:
        state:  RobotState — hand_qpos(14,) = left7 + right7 갱신.
        action: SharedAction — target_hand 14D read.
        events: ControlEvents — g1_ready wait, hand_ready set, shutdown.
        pub_hz: cmd 발행 주기 (Hz). 데스크탑은 100Hz.
        sub_hz: state 폴링 주기 (Hz). callback 방식 ~900Hz GIL 점유 → 폴링 100Hz
                로 18배 감소. DP 가 10Hz 추론이라 obs 신선도엔 충분.
    """
    def __init__(self,
                 state: RobotState,
                 action: SharedAction,
                 events: ControlEvents,
                 pub_hz: float = 100.0,
                 sub_hz: float = 100.0,
                 thumb_yaw: float = 0.5,
                 thumb_bend: float = 0.5):
        super().__init__(name="DEX3", daemon=True)
        self.state = state
        self.action = action
        self.events = events
        self.pub_hz = float(pub_hz)
        self.sub_hz = float(sub_hz)
        # 데스크탑 control_process 와 동등: deploy off 시 controller-mode 의
        # release/open pose 를 100Hz 로 명령 → "쥐었던 손이 펴지는" init.
        self._open_left, self._open_right = get_open_pose(thumb_yaw, thumb_bend)

        self._stop_event = threading.Event()

        # state 최근값 (폴링 스레드에서 갱신).
        self._left_q = np.zeros(Dex3_Num_Motors, dtype=np.float32)
        self._right_q = np.zeros(Dex3_Num_Motors, dtype=np.float32)
        self._left_ts: int = 0
        self._right_ts: int = 0

        # cmd 목표 (rate-limit 후 publish 되는 값).
        self._cmd_q_left: Optional[np.ndarray] = None
        self._cmd_q_right: Optional[np.ndarray] = None

        # DDS handles (run() 안에서 init).
        self._left_pub = None
        self._right_pub = None
        self._left_sub = None
        self._right_sub = None
        self._left_msg = None
        self._right_msg = None
        self._state_thread = None

    # ----- public ------------------------------------------------------------
    def stop(self) -> None:
        self._stop_event.set()

    # ----- DDS init (콜백 없는 폴링 setup) -----------------------------------
    def _init_dds(self) -> bool:
        try:
            # Publishers
            self._left_pub = ChannelPublisher(kTopicDex3LeftCommand, HandCmd_)
            self._left_pub.Init()
            self._right_pub = ChannelPublisher(kTopicDex3RightCommand, HandCmd_)
            self._right_pub.Init()

            # Subscribers — callback 인자 없이 Init(). _state_poll_loop 가 Read().
            self._left_sub = ChannelSubscriber(kTopicDex3LeftState, HandState_)
            self._left_sub.Init()
            self._right_sub = ChannelSubscriber(kTopicDex3RightState, HandState_)
            self._right_sub.Init()

            # cmd msg 초기 (mode = position control, kp/kd 디폴트).
            self._left_msg = unitree_hg_msg_dds__HandCmd_()
            for jid in Dex3_1_Left_JointIndex:
                self._left_msg.motor_cmd[jid].mode = _RIS_Mode(id=jid, status=0x01).to_uint8()
                self._left_msg.motor_cmd[jid].q = 0.0
                self._left_msg.motor_cmd[jid].dq = 0.0
                self._left_msg.motor_cmd[jid].tau = 0.0
                self._left_msg.motor_cmd[jid].kp = _DEFAULT_KP
                self._left_msg.motor_cmd[jid].kd = _DEFAULT_KD
            self._right_msg = unitree_hg_msg_dds__HandCmd_()
            for jid in Dex3_1_Right_JointIndex:
                self._right_msg.motor_cmd[jid].mode = _RIS_Mode(id=jid, status=0x01).to_uint8()
                self._right_msg.motor_cmd[jid].q = 0.0
                self._right_msg.motor_cmd[jid].dq = 0.0
                self._right_msg.motor_cmd[jid].tau = 0.0
                self._right_msg.motor_cmd[jid].kp = _DEFAULT_KP
                self._right_msg.motor_cmd[jid].kd = _DEFAULT_KD
            return True
        except Exception as e:
            logger.exception(f"[Dex3] DDS init 실패: {e}")
            return False

    # ----- 폴링 스레드: HandState_.Read() ------------------------------------
    def _state_poll_loop(self) -> None:
        """sub_hz 주기로 left/right state Read(). 데스크탑 g1_whole_control
        _subscribe_motor_state 패턴 그대로 — callback 대신 폴링.
        """
        rate = Rate(self.sub_hz)
        while not self._stop_event.is_set() and not self.events.shutdown.is_set():
            # Read() 는 cyclonedds 의 take_first — 메시지 있으면 반환, 없으면 None.
            l_msg = self._left_sub.Read()
            if l_msg is not None:
                recv_ts = time.perf_counter_ns()
                for idx, jid in enumerate(Dex3_1_Left_JointIndex):
                    self._left_q[idx] = l_msg.motor_state[jid].q
                self._left_ts = recv_ts
            r_msg = self._right_sub.Read()
            if r_msg is not None:
                recv_ts = time.perf_counter_ns()
                for idx, jid in enumerate(Dex3_1_Right_JointIndex):
                    self._right_q[idx] = r_msg.motor_state[jid].q
                self._right_ts = recv_ts
            # 양손 모두 한 번 이상 도착했을 때만 RobotState 갱신.
            if self._left_ts > 0 and self._right_ts > 0:
                combined = np.concatenate([self._left_q, self._right_q]).astype(np.float32)
                # ts 는 두 timestamp 중 더 최신 (deploy 측 obs_ts_policy='min' 이 stale
                # 쪽 잡아주니, 여기는 더 max 로 두는게 자연스러움).
                ts = max(self._left_ts, self._right_ts)
                self.state.update_hand(combined, ts)
            rate.sleep()

    def _wait_first_state(self, timeout_s: float = 10.0) -> bool:
        t0 = time.time()
        warn_at = 0.0
        while not (self._left_ts > 0 and self._right_ts > 0):
            if time.time() - t0 > timeout_s:
                missing = []
                if self._left_ts <= 0: missing.append("left")
                if self._right_ts <= 0: missing.append("right")
                logger.warning(f"[Dex3] 첫 state 미수신 ({timeout_s}s) — 미수신: {missing}")
                return False
            if time.time() - warn_at >= 2.0:
                warn_at = time.time()
                missing = []
                if self._left_ts <= 0: missing.append("left")
                if self._right_ts <= 0: missing.append("right")
                logger.info(f"[Dex3] state 도착 대기 ... 미수신: {missing}")
            time.sleep(0.05)
        return True

    # ----- 안전 cmd 갱신 (rate-limit + e_max cap) ----------------------------
    def _safe_step(self, tgt: np.ndarray, cur: np.ndarray, cmd: Optional[np.ndarray]) -> np.ndarray:
        if cmd is None:
            cmd = cur.copy()
        # 1) 최종목표 쪽으로 최대 _STEP_MAX 전진
        delta = np.clip(tgt - cmd, -_STEP_MAX, _STEP_MAX)
        cmd = cmd + delta
        # 2) 현재 위치 기준 ±_MAX_POS_ERR 로 cap
        cmd = np.clip(cmd, cur - _MAX_POS_ERR, cur + _MAX_POS_ERR)
        return cmd.astype(np.float32)

    def _publish(self) -> None:
        for idx, jid in enumerate(Dex3_1_Left_JointIndex):
            self._left_msg.motor_cmd[jid].q = float(self._cmd_q_left[idx])
        self._left_pub.Write(self._left_msg)
        for idx, jid in enumerate(Dex3_1_Right_JointIndex):
            self._right_msg.motor_cmd[jid].q = float(self._cmd_q_right[idx])
        self._right_pub.Write(self._right_msg)

    # ----- main: cmd publish 루프 --------------------------------------------
    def _wait_event(self, ev: threading.Event, timeout_s: float, what: str) -> bool:
        t0 = time.time()
        while not ev.is_set():
            if time.time() - t0 > timeout_s:
                logger.warning(f"[Dex3] timeout({timeout_s}s) waiting for {what}")
                return False
            time.sleep(0.05)
        return True

    def run(self) -> None:
        # ChannelFactory 는 G1ControlThread 가 먼저 init.
        if not self._wait_event(self.events.g1_ready, timeout_s=120.0, what="events.g1_ready"):
            logger.error("[Dex3] g1_ready 대기 timeout — abort")
            return
        if not self._init_dds():
            self.events.emergency.set()
            return
        # state 폴링 스레드 start (sub_hz).
        self._state_thread = threading.Thread(target=self._state_poll_loop,
                                              name="DEX3_SUB", daemon=True)
        self._state_thread.start()
        if not self._wait_first_state():
            self.events.emergency.set()
            return
        self.events.hand_ready.set()
        logger.info(f"[Dex3] hand_ready set (sub poll @ {self.sub_hz}Hz, pub @ {self.pub_hz}Hz)")

        # 초기 cmd_q = 현재 state.
        self._cmd_q_left = self._left_q.copy()
        self._cmd_q_right = self._right_q.copy()

        rate = Rate(self.pub_hz)
        try:
            while not self._stop_event.is_set() \
                    and not self.events.shutdown.is_set() \
                    and not self.events.emergency.is_set():
                # target 결정 (데스크탑 control_process + worker_hand_ctrl 동등):
                #   - deploy ON + SharedAction valid : 정책 target_hand
                #   - 그 외 (deploy OFF 또는 첫 추론 전) : OPEN/release pose
                # 데스크탑은 deploy 가 아닐 때 _grip_q_*(grasp=False) = open 을 100Hz
                # 로 publish → hand init = "open" 자세로 자동 정착. 우리도 동일.
                # rate-limit (_safe_step) 이 현재 위치에서 open 까지 부드럽게 ramp.
                snap = self.action.snapshot()
                if self.events.deploy_on.is_set() and snap["valid"]:
                    tgt = snap["target_hand"].astype(np.float32)
                    tgt_left, tgt_right = tgt[:7], tgt[7:14]
                else:
                    tgt_left = self._open_left
                    tgt_right = self._open_right

                self._cmd_q_left = self._safe_step(tgt_left, self._left_q, self._cmd_q_left)
                self._cmd_q_right = self._safe_step(tgt_right, self._right_q, self._cmd_q_right)
                self._publish()
                rate.sleep()
        finally:
            logger.info("[Dex3] thread exit")
