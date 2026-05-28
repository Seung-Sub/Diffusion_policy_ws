"""G1 본체 제어 스레드.

데스크탑 `g1_control/g1_whole_control.G1_29_ArmController` 는 이미:
- 내부 subscribe_thread (rt/lowstate, 500Hz Rate)
- 내부 publish_thread (rt/lowcmd, 250Hz Rate, self.arm_q_target 읽어 publish)
- `zero_torque_state()` → 리모컨 `start` 대기 → `move_to_default_pos()` (2초 선형 보간) →
  `default_pos_state()` → 리모컨 `A` 대기 까지 init 시퀀스가 있음.

본 스레드는 그 위 thin wrapper:
- run() : 컨트롤러 초기화 + speed ramp + g1_ready set → 60Hz 루프에서 SharedAction
  읽어 ctrl_arm 호출, RobotState 갱신.
- 종료 시 damp_to_release(2.5s) 후 stop — 팔 부드럽게 힘 빼기.

데스크탑 `worker_g1_ctrl.G1CtrlWorker` 의 FSM (WAIT_CONNECT → WAIT_START → RUN) 은
Jetson 에선 단순화: g1 init = 동기 (run() 안에서 직접 호출). VR/replay/loco/Inspire 미사용.
hoist 모드만 (Jetson 운용 시 G1 호이스트 현수 가정).
"""
from __future__ import annotations
import threading
import time

import numpy as np
import logging_mp

from threads.shared import RobotState, SharedAction, ControlEvents
from utils.rate import Rate

logger = logging_mp.getLogger(__name__)


class G1ControlThread(threading.Thread):
    """G1 본체 (arm 14D) 의 상태 관측 + 명령 발행.

    Args:
        state:   공유 RobotState — arm_qpos 갱신.
        action:  공유 SharedAction — target_arm read.
        events:  ControlEvents — g1_ready, shutdown, emergency, home_request.
        mode:    joint_setting.yaml 의 kp/kd 프로파일 키 ('teleop' / 'gr00t' / 'gr00t_zed').
                 본 프로젝트 기본 'teleop' (사용자 채택 1.75× arm 게인).
        cmd_hz:  ctrl_arm 갱신 주기 (Hz). 기본 60 — DP_Fast 와 일치.
        obs_hz:  RobotState 갱신 주기 (Hz). 기본 300 — 데스크탑 do_fast 와 동급.
    """
    def __init__(self,
                 state: RobotState,
                 action: SharedAction,
                 events: ControlEvents,
                 mode: str = "teleop",
                 cmd_hz: float = 60.0,
                 obs_hz: float = 300.0):
        super().__init__(name="G1_CTRL", daemon=True)
        self.state = state
        self.action = action
        self.events = events
        self.mode = mode
        self.cmd_hz = float(cmd_hz)
        self.obs_hz = float(obs_hz)

        self.g1 = None
        self._obs_thread = None
        self._stop_event = threading.Event()
        self._buf_arm = np.empty(14, dtype=np.float32)
        # home 보간 상태 (home_request 처리 시 사용).
        self._home_active = False
        self._home_start_ns = 0
        self._home_dur_s = 3.0    # 데스크탑 worker_g1_ik 의 ready-pose cosine ramp 와 동일

    # ----- public -------------------------------------------------------------
    def stop(self) -> None:
        self._stop_event.set()

    # ----- subthread: state observation --------------------------------------
    def _obs_loop(self) -> None:
        rate = Rate(self.obs_hz)
        while not self._stop_event.is_set() and not self.events.shutdown.is_set():
            if self.g1 is None:
                rate.sleep()
                continue
            recv_ts = self.g1.get_state_recv_ts()
            if recv_ts <= 0:
                rate.sleep()
                continue
            arm = self.g1.get_current_arm_q(out=self._buf_arm)
            if arm is not None:
                self.state.update_body(arm, recv_ts)
            rate.sleep()

    # ----- main thread: init + command loop ----------------------------------
    def _init_g1(self) -> bool:
        from g1_control.g1_whole_control import G1_29_ArmController
        logger.info("[G1] G1_29_ArmController init — 리모컨 start → A 시퀀스 대기")
        try:
            self.g1 = G1_29_ArmController(self.mode, lower_body="hoist")
            self.g1.speed_gradual_max()
            self.events.g1_ready.set()
            logger.info("[G1] init 완료 — g1_ready set")
            return True
        except Exception as e:
            logger.exception(f"[G1] init 실패: {e}")
            self.events.emergency.set()
            return False

    def _maybe_home_target(self, current_arm: np.ndarray) -> np.ndarray:
        """home_request 가 set 되어 있으면 default_dof_pos arm14 로 cosine ease.

        return: arm14 target. (home 비활성 시 None — 호출측이 SharedAction 사용 결정.)
        """
        if self.events.home_request.is_set() and not self._home_active:
            self._home_active = True
            self._home_start_ns = time.perf_counter_ns()
            self._home_from = current_arm.copy()
            logger.info("[G1] home_request → ready-pose cosine ramp 시작")
        if not self._home_active:
            return None
        dt = (time.perf_counter_ns() - self._home_start_ns) / 1e9
        alpha = 0.5 * (1.0 - np.cos(np.pi * min(1.0, dt / self._home_dur_s)))
        target = (1 - alpha) * self._home_from + alpha * self.g1.default_dof_pos[15:29].astype(np.float32)
        if dt >= self._home_dur_s:
            self._home_active = False
            self.events.home_request.clear()
            self.action.invalidate()   # deploy 중이었다면 정지
            logger.info("[G1] home recovery 완료")
        return target

    def run(self) -> None:
        if not self._init_g1():
            return
        self._obs_thread = threading.Thread(target=self._obs_loop, name="G1_OBS", daemon=True)
        self._obs_thread.start()

        rate = Rate(self.cmd_hz)
        try:
            while not self._stop_event.is_set() \
                    and not self.events.shutdown.is_set() \
                    and not self.events.emergency.is_set():
                # 현재 arm q 읽기 (home 보간 출발점 / safe target)
                cur_arm = self.g1.get_current_arm_q(out=self._buf_arm)

                # 우선순위 1) home_request — cosine ramp
                home_target = self._maybe_home_target(cur_arm if cur_arm is not None else self._buf_arm)
                if home_target is not None:
                    self.g1.ctrl_arm(home_target.astype(np.float32))
                    rate.sleep()
                    continue

                # 우선순위 2) deploy 활성 + SharedAction valid → 정책 target
                if self.events.deploy_on.is_set():
                    snap = self.action.snapshot()
                    if snap["valid"]:
                        self.g1.ctrl_arm(snap["target_arm"].astype(np.float32))
                    # else: 첫 추론 전 — default 유지
                # else: deploy off — default 유지 (publish_thread 가 기존 arm_q_target 유지)
                rate.sleep()
        finally:
            try:
                logger.info("[G1] damp_to_release (2.5s) — 팔 부드럽게 힘 빼기")
                self.g1.damp_to_release(ramp_sec=2.5, kd_hold=5.0)
            except Exception as e:
                logger.warning(f"[G1] damp_to_release 실패: {e}")
            try:
                self.g1.stop()
            except Exception as e:
                logger.warning(f"[G1] stop 실패: {e}")
            logger.info("[G1] thread exit")
