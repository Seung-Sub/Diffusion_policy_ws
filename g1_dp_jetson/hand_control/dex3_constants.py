"""DEX3 DDS 토픽 / 조인트 인덱스 / 안전 파라미터 상수.

데스크탑 `robot_hand_dex3.py` 에서 `threads/dex3.py` 가 실제로 쓰는 상수만 발췌.
robot_hand_dex3.py 본체 (VR retargeting / SHM FSM / Quest controller / replay) 는
Jetson DP deploy 에서 미사용 → 삭제. 이 모듈만 가벼운 상수 컨테이너.
"""
from __future__ import annotations
from enum import IntEnum

import numpy as np


# === DDS 토픽 / motor 수 ====================================================
Dex3_Num_Motors = 7
kTopicDex3LeftCommand  = "rt/dex3/left/cmd"
kTopicDex3RightCommand = "rt/dex3/right/cmd"
kTopicDex3LeftState    = "rt/dex3/left/state"
kTopicDex3RightState   = "rt/dex3/right/state"


# === 안전 파라미터 (robot_hand_dex3 와 동일) ================================
# rate-limit: 내부 명령목표(_cmd_q)를 매 프레임 _STEP_MAX 만큼 최종목표로 전진시키되,
# _cmd_q 가 *현재 측정 위치*보다 _MAX_POS_ERR 이상 앞서지 못하게 한다.
#   - 빈손: 손가락 자유 → _cmd_q 가 _STEP_MAX 씩 빠르게 전진 → 빠른 파지/펴기.
#   - 막힘: 물체에 막혀 현재 위치가 안 따라옴 → _cmd_q 가 현재+_MAX_POS_ERR 에서 멈춤
#           → 위치오차 = _MAX_POS_ERR 상한 → tau = kp·err 포화 방지 (안전).
_STEP_MAX    = 0.28
_MAX_POS_ERR = 0.30


# === 조인트 IntEnum (xr_teleoperate robot_hand_unitree 와 동일) =============
class Dex3_1_Left_JointIndex(IntEnum):
    kLeftHandThumb0  = 0
    kLeftHandThumb1  = 1
    kLeftHandThumb2  = 2
    kLeftHandMiddle0 = 3
    kLeftHandMiddle1 = 4
    kLeftHandIndex0  = 5
    kLeftHandIndex1  = 6


class Dex3_1_Right_JointIndex(IntEnum):
    kRightHandThumb0  = 0
    kRightHandThumb1  = 1
    kRightHandThumb2  = 2
    kRightHandIndex0  = 3
    kRightHandIndex1  = 4
    kRightHandMiddle0 = 5
    kRightHandMiddle1 = 6


# === _RIS_Mode — motor.mode 비트 인코딩 (id 5bit + status 3bit + timeout 비트) ===
class _RIS_Mode:
    """xr_teleoperate `_RIS_Mode` 와 동일.

    status: 0x01 = position control (DEX3 deploy 표준).
    """
    def __init__(self, id: int = 0, status: int = 0x01, timeout: int = 0):
        self.mode = 0
        self.id = int(id) & 0b1111
        self.status = int(status) & 0b111
        self.timeout = int(timeout) & 0b1

    def _mode_format(self) -> int:
        # bit layout: [timeout:1][status:3][id:4]
        return (self.id << 0) | (self.status << 4) | (self.timeout << 7)

    def to_uint8(self) -> int:
        return self._mode_format() & 0xFF


# === Open / Release 자세 (데스크탑 _grip_q_*(grasp=False, ...) 와 동등) ====
# DEX3 손가락 가동범위 (rad). 좌/우 거울대칭 (closed 방향 부호 반전).
_THUMB0_LIMIT    = (-1.04719755,  1.04719755)   # yaw -60~60 (좌우 동일)
_THUMB1_LIMIT_L  = (-0.61086524,  1.04719755)   # bend left
_THUMB1_LIMIT_R  = ( 0.61086524, -1.04719755)   # bend right (거울)

def _lerp_unit(u: float, lo: float, hi: float) -> float:
    u = float(np.clip(u, 0.0, 1.0))
    return lo + u * (hi - lo)


def get_open_pose(thumb_yaw: float = 0.5, thumb_bend: float = 0.5):
    """Deploy off / init 시점에 사용할 양손 OPEN pose (7,) × 2 (left, right).

    데스크탑 `hand_control/robot_hand_dex3._grip_q_left/right(grasp=False, ...)` 와
    동등. controller-mode 의 기본 release 자세 — 손가락 모두 펴짐, thumb 만
    thumb_yaw/thumb_bend 로 미세조정.

    JointIndex 순서 (hardware order):
      left:  [Thumb0(yaw), Thumb1(bend), Thumb2, Middle0, Middle1, Index0, Index1]
      right: [Thumb0(yaw), Thumb1(bend), Thumb2, Index0,  Index1,  Middle0, Middle1]
    """
    left = np.array([
        _lerp_unit(thumb_yaw,  *_THUMB0_LIMIT),
        _lerp_unit(thumb_bend, *_THUMB1_LIMIT_L),
        0.0,   # Thumb2 OPEN
        0.0,   # Middle0 OPEN
        0.0,   # Middle1 OPEN
        0.0,   # Index0 OPEN
        0.0,   # Index1 OPEN
    ], dtype=np.float32)
    right = np.array([
        _lerp_unit(thumb_yaw,  *_THUMB0_LIMIT),
        _lerp_unit(thumb_bend, *_THUMB1_LIMIT_R),
        0.0,   # Thumb2 OPEN
        0.0,   # Index0 OPEN (right enum 순서는 Index→Middle)
        0.0,   # Index1 OPEN
        0.0,   # Middle0 OPEN
        0.0,   # Middle1 OPEN
    ], dtype=np.float32)
    return left, right
