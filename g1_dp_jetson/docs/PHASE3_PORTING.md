# Phase 3 — 코드 포팅 (단일 프로세스 멀티스레드 + 백엔드 분리)

> 2026-05-28. Phase 1 설계 ([PHASE1_DESIGN.md](PHASE1_DESIGN.md)) 의 실 구현.

---

## 1. 목적

데스크탑 2-터미널 SHM 구조 (`evaluate_dp.py` + `main.py`) 를 Jetson 한 컨테이너 안의
**단일 프로세스 + 멀티스레드**로 통합. VR teleop / 데이터 수집 / GR00T / Inspire / IK
경로 모두 제외. DP deploy 만.

설계 근거 (요약 — 상세는 [PHASE1_DESIGN.md §1](PHASE1_DESIGN.md)):
- 데스크탑 SHM 은 *teleop env ↔ umi env* 분리 강제 때문. 한 env 에 못 들어감.
- Jetson 단일 컨테이너 = 한 venv → 강제 사라짐.
- 주요 I/O (RealSense / cyclonedds / CUDA / numpy / cv2) 가 GIL 을 풀어 스레드로
  충분히 병렬화됨. SHM IPC 비용 제거 → 메모리/지연 절감.

---

## 2. 신규 모듈 구조 (3.1~3.9)

```
g1_dp_jetson/
├── jetson_deploy.py                 [3.7] entry point — argparse, 스레드 orch, CLI
│
├── backends/
│   ├── __init__.py                  [3.1] DPBackend Protocol
│   ├── pytorch_dp.py                [3.1] PyTorchDPBackend (실작동)
│   ├── trt_dp.py                    [3.9] TRTDPBackend (스켈레톤, Phase 4)
│   └── trt_export.py                [3.9] ckpt → ONNX → engine 변환 (스켈레톤)
│
├── threads/
│   ├── __init__.py
│   ├── shared.py                    [3.2] RobotState / FrameSnap / SharedAction /
│   │                                       ControlEvents / SharedBundle
│   ├── camera.py                    [3.3] CameraThread (RealSense 60Hz)
│   ├── g1_ctrl.py                   [3.4] G1ControlThread (G1_29_ArmController 활용)
│   ├── dex3.py                      [3.5] Dex3Thread (DDS 직접 sub/pub, 100Hz)
│   └── dp_inference.py              [3.6] DPInferenceThread (slow 10Hz + fast 60Hz)
│
├── hand_control/
│   ├── dex3_constants.py            [3.8] 발췌 상수/IntEnum/_RIS_Mode
│   └── DEX3-1_spec.md               참고
│
├── g1_control/                      [그대로]
│   ├── g1_whole_control.py          G1_29_ArmController — 내부 250Hz pub +
│   │                                500Hz sub 스레드 이미 보유, 그대로 사용
│   ├── joint_setting.yaml           kp/kd 프로파일 (mode=teleop)
│   └── remote_controller.py         리모컨 KeyMap
│
└── utils/
    ├── rate.py                      Rate (slow_hz / fast_hz / cmd 루프)
    ├── cameras.yaml                 RealSense role↔serial (ego=D455, wrist_l/r=D405)
    └── lan_config.yaml              network_interface: eth0 (G1 서브넷)
```

---

## 3. 각 단계별 상세

### 3.1 DPBackend Protocol + PyTorch 백엔드 (`backends/`)

- **Protocol** (`__init__.py`): `state_dim / n_obs_steps / n_action_steps / obs_hw`
  속성 + `warmup() / predict(obs)` 메서드. PyTorch / TRT 가 동일 시그니처.
- **PyTorchDPBackend** (`pytorch_dp.py`):
  - `torch.load(ckpt, pickle_module=dill)` → `hydra.utils.get_class(cfg._target_)`
    → `workspace.load_payload(payload)`.
  - `cfg.training.use_ema` 면 `workspace.ema_model` 사용, 아니면 `workspace.model`.
  - `policy.eval().to(device)` + `policy.reset()`.
  - `policy.num_inference_steps = num_inference_steps` (학습 100 → 추론 8 subsample).
  - `cfg.shape_meta['obs']['camera_0']['shape']` 에서 `(H, W)` 추출 → `obs_hw`.
  - `warmup()`: zero obs 로 `policy.predict_action` 1회 호출 — cold-start 제거.

### 3.2 공유 상태 (`threads/shared.py`)

| 클래스 | 책임 | writer | reader |
|---|---|---|---|
| `RobotState` | arm14, hand14, body_recv_ts, hand_recv_ts | G1_OBS / Dex3 콜백 | DP_SLOW |
| `FrameSnap` (×role) | (ts, BGR HxWxC uint8) latest only | Camera × 3 | DP_SLOW |
| `FrameSnapBundle` | ego / wrist_l / wrist_r 묶음 | — | — |
| `SharedAction` | target_arm14, target_hand14, valid 토글 | DP_FAST | G1_CMD, Dex3 |
| `ControlEvents` | shutdown / emergency / deploy_on / home_request / *_ready | CLI / 스레드 | 전 스레드 |
| `SharedBundle` | 위 5개 묶음 (entry 가 1회 생성) | — | — |

`threading.Lock` 으로 보호. read 시 copy 반환 (락 밖에서 안전 사용).

### 3.3 CameraThread (`threads/camera.py`)

데스크탑 `worker_camera.py` 의 코어 (pyrealsense2 60Hz + Global Time → host monotonic
매핑 + BGR8 640×360 + USB type 로깅 + missed-frame 카운터) 를 그대로 옮기고, SHM
write 대신 `FrameSnap.update(frame, ts_ns)`.

### 3.4 G1ControlThread (`threads/g1_ctrl.py`)

`G1_29_ArmController` 가 이미 내부 250Hz publish + 500Hz subscribe 스레드를 가지고,
`zero_torque_state()` → 리모컨 `start` → `move_to_default_pos()` → 리모컨 `A` 시퀀스도
보유. 본 클래스는:

- `_init_g1()`: `G1_29_ArmController(mode, lower_body='hoist')` 생성 (리모컨 대기는
  동기 — 사용자가 G1 리모컨 누름) → `speed_gradual_max()` → `events.g1_ready.set()`.
- `_obs_loop` (300Hz): `g1.get_state_recv_ts()` + `g1.get_current_arm_q()` →
  `RobotState.update_body`.
- main loop (60Hz):
  1. home_request 우선 — `default_dof_pos[15:29]` 로 3s cosine ease 보간 ctrl_arm.
  2. deploy_on + SharedAction.valid → `g1.ctrl_arm(target_arm)`.
  3. 그 외 — 명령 없음 (publish_thread 가 이전 target 유지).
- 종료: `g1.damp_to_release(2.5s, kd_hold=5.0)` → `g1.stop()`. 팔 부드럽게 힘 빼기.

`worker_g1_ctrl.G1CtrlWorker` 의 FSM (WAIT_CONNECT → WAIT_START → RUN) 제거.
Jetson 운용에서 g1_ready = G1 init 완료 = run 진입 (set_g1/set_start event 추상화 불요).

### 3.5 Dex3Thread (`threads/dex3.py`)

데스크탑 `Dex3_Controller` 는 VR retargeting / Quest controller / SHM FSM / replay /
tactile 분기로 ~400 줄. Jetson deploy 만 필요한 ~180 줄로 재작성:

- DDS: `rt/dex3/{left,right}/state` listener (콜백에서 motor.q 추출 + `perf_counter_ns`
  + `state.update_hand(left7+right7)`), `rt/dex3/{left,right}/cmd` publisher.
- `_RIS_Mode` (motor.mode 비트: id 4bit + status 3bit + timeout 1bit) 동일.
- 100Hz publish 루프:
  1. `deploy_on + valid` → `target_hand = SharedAction.target_hand[14]`. 아니면 현재 state 유지.
  2. `_safe_step(tgt, cur, cmd_q)` — rate-limit (`_STEP_MAX=0.28`) + position-error
     cap (`_MAX_POS_ERR=0.30`). 빈손에서 빠른 파지, 막힘에서 토크 포화 방지.
  3. left/right HandCmd_ 각 7 motor q 갱신 후 publish.
- `ChannelFactoryInitialize` 는 G1ControlThread 가 먼저 호출 (싱글톤). `events.g1_ready`
  대기 후 init.

### 3.6 DPInferenceThread (`threads/dp_inference.py`)

`workers/worker_deploy_dp.DP_Inference` 의 검증된 로직 (~700 줄) 을 단일 프로세스용
~400 줄로 압축. 변경점:

- SHM 4종(robot_obs/robot_action/teleop_config/rs_*) → `RobotState`/`FrameSnapBundle`/
  `SharedAction` 직접 접근.
- `init_dp_policy` → `DPBackend` 추상 (PyTorch 또는 TRT).
- `hand_type` / `modality.json` 분기 제거. DEX3 + 28D state 고정.
- 기존 기능 모두 보존:
  - obs history deque (To=`backend.n_obs_steps`), 첫 프레임 복제 padding.
  - `legacy` (매 tick replan + cross-fade) 또는 `soft_rtc` (receding horizon +
    tail-continuation + exp/linear blend).
  - lag compensation (`obs_ts_ns` 기준 chunk 앞부분 trim).
  - upsample arm=k=5(spline), hand=k=1(linear) — slow_hz→fast_hz.
  - action method: `base` / `maf` / `tem(default)`.
  - 출력 EMA (smooth_alpha, smooth_alpha_hand) — 청크경계 jerk 완화.
- 스레드:
  - `_slow_loop` (10Hz): obs build + backend.predict + chunk handling + primary buf write.
  - `_fast_loop` (60Hz): primary pop + EMA → `SharedAction.update(arm14, hand14)`.

### 3.7 jetson_deploy.py (entry point)

- argparse: `--backend pytorch|trt`, `--ckpt`, `--device`, `--num-inference-steps`,
  `--mode {teleop,gr00t,gr00t_zed}`, `--slow-hz/--fast-hz/--cmd-hz/--obs-hz/--hand-hz`,
  `--action-method/--decay/--window-size`, `--chunking-mode/--exec-frac/--blend-curve`,
  `--smooth-alpha[-hand]`, `--lag-compensate/--no-lag-compensate/--lag-log-every`,
  `--obs-ts-policy`, `--cameras-config`, `--network-interface`, `--auto-deploy`,
  `--dry-run`.
- 시작 순서:
  1. backend = `_make_backend()` (ckpt 로딩 — 수십 초).
  2. `G1ControlThread.start()` → `events.g1_ready` 대기 (사용자 리모컨 `start` → `A`).
  3. `Dex3Thread.start()` → `events.hand_ready` 대기.
  4. `CameraThread × N.start()` (cameras.yaml 의 serial 사용).
  5. `DPInferenceThread.start()` → warmup → `events.policy_ready` 대기.
- CLI (line-buffered stdin): `s/q/h/e/r/x` — `s=start deploy / q=stop / h=home /
  e=emergency / r=stats / x=quit`. Ctrl-C / SIGTERM → `events.shutdown.set`.
- 종료: 모든 스레드 `.stop()` 후 `.join(timeout=5)`. G1 thread 가 `damp_to_release`
  → `stop` 으로 안전 종료.

### 3.8 cleanup — 데스크탑 잔재 제거

| 제거 | 이유 |
|---|---|
| `workers/` | mp.Process 기반 — 스레드 구조로 대체 |
| `sharedmemory/` | SHM 미사용 (단일 프로세스) |
| `evaluate_dp.py`, `setup.py` | entry 변경, pip install 불요 (컨테이너) |
| `g1_control/g1_head_dynamixel.py` | head=off, 미사용 |
| `hand_control/robot_hand_dex3.py` | VR/SHM 분기. 상수는 `dex3_constants.py` 발췌 |
| `hand_control/hand_retargeting.py + dex_retargeting/ + unitree_dex3_hand/` | VR 'hand' 모드 only |
| `utils/state.py, modality_layout.py, camera_discovery.py` | 데이터 수집/FSM 분기 |

남은 디렉토리: `backends/`, `threads/`, `g1_control/`, `hand_control/{dex3_constants.py, DEX3-1_spec.md}`,
`utils/{rate.py, cameras.yaml, lan_config.yaml}`.

### 3.9 TRT 백엔드 (스켈레톤)

`backends/trt_dp.py + trt_export.py` — Protocol 만 충족, `predict()` 는
`NotImplementedError`. Phase 4 에서:

- `trt_export.py`: ckpt → workspace → policy.ema_model → vision encoder ONNX
  export + UNet ONNX export → `trtexec` → `.engine` × 2 + `meta.json`.
- `trt_dp.py.predict`: encoder TRT 실행 → cond 텐서 구성 → DDIM scheduler N step
  반복 (Python) → UNet TRT 호출 → normalizer inverse → (n_action_steps, 28).

### 3.10 jetson_deploy --dry-run 검증 (Phase 4 로 이연)

`--dry-run` 은 모든 스레드 ready 까지만 진행. **단, backend 로딩이 실 ckpt 를 요구**
하므로 진짜 검증은 학습 ckpt 를 호스트 `/home/unitree/g1_dp_jetson_ws/ckpts/` 에
scp 한 뒤 Phase 4 에서 함께 진행.

대신 컨테이너 내 import smoke test 로 워크플로 무결성을 검증:
- `docker/smoke_test.py`: **36 OK / 0 FAIL** (Phase 2 baseline 14 + threads 신구조 22).

---

## 4. 컨테이너 내 검증 결과 (3.1~3.9, smoke test 누적)

| 모듈 | 검증 |
|---|---|
| backends.DPBackend Protocol | ✅ import + 어트리뷰트 검사 |
| backends.pytorch_dp.PyTorchDPBackend | ✅ import + Protocol shape match |
| backends.trt_dp.TRTDPBackend | ✅ import (skeleton, predict→NotImplementedError) |
| threads.shared.* (6 클래스) | ✅ ctor + update/snapshot 동작 |
| threads.camera.CameraThread | ✅ import + ctor |
| threads.g1_ctrl.G1ControlThread | ✅ import + ctor |
| threads.dex3.Dex3Thread | ✅ import + ctor |
| threads.dp_inference.DPInferenceThread + 헬퍼 | ✅ import + helper output shapes |
| hand_control.dex3_constants (\_RIS_Mode 비트 layout) | ✅ 원본과 일치 |
| g1_control.g1_whole_control.G1_29_ArmController | ✅ import (DDS 실연결은 Phase 4) |
| jetson_deploy main / `--help` | ✅ argparse 전체 노출 |
| Container core + DP deps + DDS + RealSense + mount | ✅ 36 OK |

---

## 5. Phase 3 미해결 / 이연

1. **3.10 `--dry-run` 실 검증** → Phase 4 (학습 ckpt 필요).
2. **3.9 TRT 백엔드 실 동작** → Phase 4 (ONNX export + trtexec + 추론).
3. **G1 DDS 통신 실 검증** → Phase 4 (호스트에 실 G1 연결, `eth0` 도달).
4. **RealSense 3대 캡처 실 검증** → Phase 4 (사용자 카메라 USB 재배선).
5. **DP 추론 정합성 (Jetson torch 2.0 ↔ 데스크탑 torch 2.3 ckpt 호환)** → Phase 4 실측.
6. **soft_rtc 모드 lag/buf margin 튜닝** → Phase 4 실측 기반.
