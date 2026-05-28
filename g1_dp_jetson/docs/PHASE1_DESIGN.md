# Phase 1 — Jetson DP deploy 아키텍처 설계

> 2026-05-28. Phase 0 사실([PHASE0_FACTS.md](PHASE0_FACTS.md)) 기반.

---

## 1. 핵심 결정: 단일 프로세스 + 멀티스레드

### 데스크탑이 SHM/multiprocessing 을 쓴 진짜 이유
1. `teleop` / `umi` **conda env 분리 강제** — 한 env 에 vuer+PyQt5+torch 다 못 넣음.
2. Workers (`worker_camera×3`, `worker_g1_ctrl`, `worker_hand_ctrl`, ...) 는 GIL 회피 + 안정성 목적 `mp.Process` 로 띄움. SHM 은 큰 프레임 데이터 전송에 효율적이라 채택.
   - 즉 "병렬성을 위해 SHM" 이 아니라 "프로세스 분리가 강제됐고 그 사이 데이터 채널이 SHM".

### Jetson 에선 두 강제가 모두 사라진다
- 단일 docker 컨테이너 = 단일 venv = env 분리 불필요.
- 주요 워크로드의 GIL 영향 (직접 검증):
  | 작업 | GIL 영향 | 근거 |
  |---|---|---|
  | `pyrealsense2.pipeline.wait_for_frames` | GIL release | C++ 블로킹 호출 |
  | `unitree_sdk2py ... Read()/Write()` | GIL release | cyclonedds C 바인딩 |
  | `torch.predict_action` (CUDA) | GIL release | 커널 launch 후 |
  | numpy / cv2 bulk ops | GIL release | C 구현, GIL 푸는 함수들 |
  | 60/10 Hz 루프 제어 (Python) | GIL 잡음, <1 ms | 무시 가능 |
- SHM 패턴의 비용 (15 GiB Jetson 환경에서 더 큼):
  - 직렬화/역직렬화 (numpy → bytes → numpy)
  - 인터프로세스 락
  - 메모리 중복 (각 프로세스가 Python 인터프리터 + 모듈 풀세트 적재)
  - CUDA 컨텍스트 분리 — GPU 메모리 페이지 단편화

### 결론
**단일 프로세스 + 멀티스레드** 로 동일한 병렬성을 얻으면서 IPC 비용 0.
- SHM 제거 → 공유 객체(`threading.Lock` 보호 + `collections.deque`).
- GPU 컨텍스트 1개 → 메모리/지연 최적.
- 디버깅/오류 추적 단순화.

---

## 2. 스레드 아키텍처

```
jetson_deploy.py (main thread = CLI control)
 │  키 입력 / 신호 / cyclonedds 초기화 / 종료 정리
 │
 ├─ Thread RS_ego        — pyrealsense2 60Hz → SharedFrameRing(role='ego')
 ├─ Thread RS_wrist_l    — pyrealsense2 60Hz → SharedFrameRing(role='wrist_l')
 ├─ Thread RS_wrist_r    — pyrealsense2 60Hz → SharedFrameRing(role='wrist_r')
 │
 ├─ Thread G1_State_Sub  — rt/lowstate 구독 (~500Hz) → SharedRobotState
 │     (remote button polling 도 여기서 — start/A/select/Right-A 트리거)
 │
 ├─ Thread G1_Cmd_Pub    — rt/lowcmd 250Hz (control_dt=4ms)
 │     SharedAction 읽어 LowCmd_ 발행 (publish thread 가 본체 안에 이미 있음 → 그대로 활용)
 │
 ├─ Thread Dex3_Sub      — rt/dex3/{l,r}/state 구독
 ├─ Thread Dex3_Pub      — rt/dex3/{l,r}/cmd 발행 (~100Hz rate-limit)
 │
 ├─ Thread DP_Slow (10Hz) — backend.predict(obs) → action chunk → SharedActionChunkBuf
 │     soft_rtc 모드 시 receding horizon + tail-continuation.
 │
 └─ Thread DP_Fast (60Hz) — chunk pop + spline upsample + EMA + lag trim
                          → SharedAction (arm 14D), SharedHandAction (14D)
```

### 공유 상태 (`threading.Lock` 보호)
| 객체 | 내용 | writer | reader |
|---|---|---|---|
| `state.qpos (19,)` | leg/waist/arm joint 현재값 (사실 DP 입력엔 arm14 만 필요) | G1_State_Sub | DP_Slow |
| `state.hand_qpos (14,)` | DEX3 양손 7+7 현재값 | Dex3_Sub | DP_Slow |
| `state.obs_body_ts`, `obs_hand_ts` | host perf_counter_ns | G1_State_Sub / Dex3_Sub | DP_Slow |
| `state.frame_ring[role]` | ring of (ts, BGR frame) | RS_role | DP_Slow |
| `action.arm14 (14,)` | 60Hz 목표 | DP_Fast | G1_Cmd_Pub |
| `action.hand14 (14,)` | 60Hz 목표 | DP_Fast | Dex3_Pub |
| `control.deploy_on` | bool | CLI/Remote | DP_Slow |
| `control.shutdown` | `threading.Event` | CLI/Signal | all |

### 데스크탑 워커 → Jetson 스레드 매핑
| 데스크탑 | Jetson |
|---|---|
| `worker_camera.py` × 3 (mp.Process) | `CameraThread` × 3 (`threading.Thread`) — 코드 거의 그대로, SHM write 만 in-process write |
| `worker_g1_ctrl.G1CtrlWorker.do_fast/do_slow` | `G1_State_Sub` + `G1_Cmd_Pub` (또는 본체 publish_thread 그대로 활용) |
| `worker_hand_ctrl.py` | `Dex3_Sub` + `Dex3_Pub` (deploy 분기만 유지) |
| `worker_deploy_dp.DP_Inference` 의 `_inference_loop` | `DP_Slow` |
| 동 `_ctrl_loop` | `DP_Fast` |
| `gui/ui_launcher.py` (Deploy 토글) | `main thread CLI` |

---

## 3. 추론 백엔드 분리 (PyTorch + TensorRT 병행 설계)

```
backends/
├── __init__.py          # DPBackend Protocol
├── pytorch_dp.py        # 기본: torch + dill + hydra (기존 init_dp_policy 거의 그대로)
├── trt_dp.py            # TensorRT engine 추론 (대안)
└── trt_export.py        # .ckpt → ONNX → .engine 변환 도구
```

### 인터페이스 (`backends/__init__.py`)
```python
class DPBackend(Protocol):
    n_obs_steps: int
    n_action_steps: int
    obs_hw: tuple[int, int]   # (H, W) 학습 이미지 입력 해상도
    state_dim: int            # 28

    def warmup(self) -> None: ...
    def predict(self, obs: dict) -> np.ndarray:
        """obs: {state(1,To,28), camera_0/1/2(1,To,3,H,W) torch.Tensor on device}
           returns action (n_action_steps, 28) np.ndarray on CPU."""
```

### PyTorch 백엔드 (`pytorch_dp.py`)
- 기존 `worker_deploy_dp.init_dp_policy` 거의 그대로:
  1. `torch.load(ckpt, dill)`
  2. workspace 인스턴스화 + `load_payload`
  3. `policy = workspace.ema_model if cfg.training.use_ema else workspace.model`
  4. `policy.eval().to(device)`
- `cfg.n_obs_steps / n_action_steps / shape_meta` 에서 메타 추출.
- predict: `policy.predict_action(obs_dev)["action"][0].cpu().numpy()`.

### TRT 백엔드 (`trt_dp.py`)
- `trt_export.py` 가 PyTorch policy 를 가져와 분리 export:
  1. Vision encoder × 3 → ONNX → TRT engine (fp16 권장).
  2. UNet noise predictor (conditional) → ONNX → TRT engine.
  3. DDIM scheduler 는 Python (numpy) 으로 유지.
- 런타임:
  1. RGB CHW 텐서 → vision encoder TRT → feat.
  2. cond = concat(state, feats).
  3. n_inference_steps 회 UNet TRT 추론 (denoise).
  4. final sample → action_pred → action slice.
- TRT 추론 wrapper 는 `pycuda` 또는 `torch2trt` 또는 `tensorrt python API` 사용. Jetson L4T-PyTorch 컨테이너에는 TRT 가 기본 포함.
- TRT 백엔드는 **선택 기능** — PyTorch 백엔드 동작 후 도입.

### 백엔드 선택 CLI
```
python jetson_deploy.py --backend pytorch --ckpt /path/to/latest.ckpt ...
python jetson_deploy.py --backend trt     --trt-engine /path/to/dp.engine ...
```

---

## 4. CLI 기반 제어 흐름 (GUI 대체)

기존 GUI 시퀀스 → 터미널 명령으로:
| 데스크탑 GUI | Jetson CLI/리모컨 |
|---|---|
| **G1 connect** 버튼 (`set_g1` event) | `python jetson_deploy.py ... --auto-connect` (즉시 G1 초기화 진입) |
| 리모컨 **start** 누르기 | (그대로 — `zero_torque_state` 가 대기) |
| 리모컨 **A** 누르기 | (그대로 — `default_pos_state` 가 대기) |
| **Hand control** 버튼 (`set_hand`) | 코드가 G1 초기화 후 자동으로 DEX3 init 진입 (CLI 옵션 `--auto-hand`) |
| GUI 우측 **START** (FSM RUN 진입) | 자동 — G1+Hand 준비 완료되면 RUN 으로 자동 전이 |
| GUI **Deploy** 토글 | 터미널 키 입력 `s` (start_deploy) / `q` (stop_deploy) |
| 리모컨 **Right-A** (ready-pose 복귀) | (그대로 — 또는 CLI `h`=home) |

### 메인 스레드 키 입력 매핑 (TUI)
| 키 | 동작 |
|---|---|
| `s` | deploy_on = True (DP 추론 시작) |
| `q` | deploy_on = False (안전 정지, ready-pose 유지) |
| `h` | home recovery (3s cosine → default_dof_pos) |
| `e` | emergency_stop (즉시 damp_to_release) |
| `r` | print runtime stats (Hz, lag, GPU 사용량) |
| `Ctrl-C` | shutdown |

`select` (G1 리모컨) → 동일 shutdown 트리거 (기존 코드 흐름 유지).

---

## 5. 파일 구조 (목표)

```
g1_dp_jetson/
├── README.md                         새 README (Jetson 한정)
├── docs/
│   ├── PHASE0_FACTS.md               (현재 문서)
│   ├── PHASE1_DESIGN.md              (이 문서)
│   ├── PHASE2_DOCKER.md              Phase 2 산출물
│   ├── PHASE3_PORTING.md             Phase 3 산출물
│   └── INSTALL.md                    Jetson 컨테이너 설치 가이드
│
├── docker/
│   ├── Dockerfile                    L4T-PyTorch 기반 이미지 정의
│   ├── build.sh                      이미지 빌드 헬퍼
│   ├── run.sh                        컨테이너 실행 헬퍼 (USB/네트워크/X11)
│   └── requirements.txt              pip 의존성 (torch/torchvision 제외)
│
├── jetson_deploy.py                  새 entry point (스레드 오케스트레이션 + CLI)
│
├── backends/
│   ├── __init__.py                   DPBackend Protocol
│   ├── pytorch_dp.py                 기본 백엔드
│   ├── trt_dp.py                     TRT 백엔드 (Phase 4)
│   └── trt_export.py                 ONNX/TRT 변환 도구 (Phase 4)
│
├── threads/                          데스크탑 workers → 스레드 리팩토링
│   ├── __init__.py
│   ├── camera.py                     CameraThread (worker_camera 변형)
│   ├── g1_ctrl.py                    G1 state sub + cmd pub
│   ├── dex3.py                       DEX3 sub/pub
│   ├── dp_inference.py               DP_Slow + DP_Fast (worker_deploy_dp 변형)
│   └── shared.py                     SharedRobotState, SharedAction, FrameRing
│
├── g1_control/                       (참고 그대로, IK/visualize/dynamixel 제거 예정)
│   ├── g1_whole_control.py           G1_29_ArmController — 거의 그대로
│   ├── joint_setting.yaml            kp/kd 프로파일
│   ├── remote_controller.py          리모컨 버튼 매핑
│   └── g1_head_dynamixel.py          (--head off 면 미사용 — 또는 import 분기)
│
├── hand_control/
│   ├── robot_hand_dex3.py            (deploy 분기만 유지)
│   ├── DEX3-1_spec.md                (참고)
│   └── hand_retargeting.py           (DP deploy 에선 불필요 — 제거 예정)
│
├── utils/
│   ├── rate.py, state.py             그대로
│   ├── modality_layout.py            DP layout (build_state_layout)
│   ├── camera_discovery.py           (선택)
│   ├── cameras.yaml                  Jetson 카메라 serial (검출 후 갱신)
│   └── lan_config.yaml               network_interface: eth0
│
└── (sharedmemory/ — Phase 3 단일 프로세스 리팩토링 후 제거)
```

---

## 6. Phase 1 산출물 체크리스트

- [x] Phase 0 사실 수집 (Jetson HW/env + 데스크탑 DP 파이프라인)
- [x] SHM vs 단일 프로세스 분석 + 결정 (단일 프로세스 + 멀티스레드 채택)
- [x] 스레드 아키텍처 + 공유 상태 정의
- [x] 백엔드 분리 (PyTorch + TRT) 인터페이스 설계
- [x] CLI 기반 제어 흐름 정의 (GUI → 터미널 키)
- [x] 파일 구조 목표 정의
- [x] 신규 폴더 `/home/kist/g1_dp_jetson/` 으로 코드 베이스 복사 + git init + 초기 cleanup
- [ ] Phase 2 — Docker 이미지 / 컨테이너 환경
- [ ] Phase 3 — 코드 포팅 (단일 프로세스 + 백엔드 분리)
- [ ] Phase 4 — 실기 검증
