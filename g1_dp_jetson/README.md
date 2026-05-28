# g1_dp_jetson

G1 휴머노이드의 내장 Jetson Orin NX 에서 **학습된 Diffusion Policy 를 단독으로 실행**하여 외부 데스크탑 없이 로봇을 동작시키는 deploy 파이프라인.

> **Status**: Phase 4 (실기 검증) 완료. 안정적인 실 deploy 검증됨 — 1000+ inference cycle 연속 운영 시 freeze/STALL/exception 0건.
> 핵심 fix: DDS 폴링 + G1 Debug Mode + warmup 타이밍 + DP multiprocessing 분리 + scipy odd-degree fix + watchdog/heartbeat 진단 인프라.
> 자세한 진단/해결 과정: [docs/PHASE4_VERIFICATION.md](docs/PHASE4_VERIFICATION.md).

---

## 1. Why

데스크탑 (`/home/kist/G1_Teleop_Datacollection`) 에서 학습된 DP 가 **한정 자원(Jetson)에서도 실시간 deploy 가능한지** 검증하는 별도 프로젝트. 데스크탑 코드를 건드리지 않고, Jetson 한정으로 최적화된 새 파이프라인 구축.

스코프:
- ✅ 학습된 DP ckpt 를 Jetson 위에서 단독 deploy → G1 동작
- ❌ VR Teleop / 데이터 수집 / GR00T 모델 / Inspire 손 / IK
- ❌ 데스크탑 코드베이스 수정

본 repo 는 데스크탑 `G1_Teleop_Datacollection` 의 핵심 코드를 발췌해 시작했으며, 이후 Jetson 환경 특성에 맞춰 대폭 재구성됨.

---

## 2. Quick Start

### 2.1 사전 조건 (사용자 측 물리·설정)

- G1 호이스트 현수 + 전원 ON
- **G1 리모컨에서 `L2+R2 → L2+A` 로 Debug Mode 진입** ← 매우 중요 (안 하면 모터 진동)
- RealSense 3대 USB 를 Jetson 에 연결 (D455 ego + D405 wrist_l + D405 wrist_r)
- 학습된 DP `.ckpt` 가 Jetson 의 `/home/unitree/g1_dp_jetson_ws/ckpts/` 에 존재

### 2.2 데스크탑에서 → Jetson 동기화 (코드 변경 시)

```bash
rsync -avz --exclude='.git/' --exclude='**/__pycache__/' \
    /home/kist/g1_dp_jetson/ \
    unitree@192.168.123.164:/home/unitree/g1_dp_jetson_ws/g1_dp_jetson/
```

### 2.3 Jetson 에서 컨테이너 실행

```bash
ssh unitree@192.168.123.164
cd /home/unitree/g1_dp_jetson_ws/g1_dp_jetson/docker
bash build.sh           # 1회만 (또는 deps 변경 시), 15~30분
bash run.sh             # 매번 컨테이너 진입
```

### 2.4 컨테이너 안에서 deploy 시작

```bash
# 사전 검증 (카메라 3대 + DDS Debug Mode 확인)
python3 docker/smoke_test.py
cyclonedds ps | grep motion_switcher        # 비어있으면 Debug Mode OK

# 본 deploy
python3 jetson_deploy.py \
    --backend pytorch \
    --ckpt /workspace/ckpts/<your_dp_checkpoint>.ckpt \
    --chunking-mode soft_rtc --exec-frac 0.2 \
    --slow-hz 10 --fast-hz 60 \
    --action-method tem --decay 0.3 --window-size 5 \
    --mode teleop --lag-log-every 10 --monitor-hz 0.5 \
    2>&1 | tee /workspace/logs/deploy.log

# 리모컨 start → A 시퀀스 → CLI 's' 입력 시 deploy on
```

---

## 3. Architecture (요약)

### 3.1 데스크탑 vs Jetson 의 핵심 차이

| 항목 | 데스크탑 | Jetson |
|---|---|---|
| 프로세스 모델 | 2-터미널 SHM (conda env 분리 강제) | main + **DP subprocess** (multiprocessing.Process, GIL 격리) |
| DDS state 수신 | 일부 callback / 일부 폴링 (혼재) | **전부 폴링** (GIL 경합 회피) |
| 카메라 캡처 | mp.Process (per camera) | threading.Thread (per camera) |
| 진입점 | `main.py` + `evaluate_dp.py` | `jetson_deploy.py` (단일) |
| GUI | PyQt5 toggle | CLI (`s/q/h/e/r/x`) |
| 백엔드 | PyTorch only | PyTorch + TRT (스켈레톤) |
| Freeze 안전망 | (없음) | **watchdog + emergency damp + SIGUSR1 thread dump** |

### 3.2 프로세스/스레드 토폴로지

```
jetson_deploy.py (main process)
│
├── G1ControlThread (60Hz cmd loop)
│   ├── G1_29_ArmController.subscribe_thread (500Hz, 폴링)
│   ├── G1_29_ArmController.publish_thread   (250Hz, rt/lowcmd)
│   └── _obs_loop                            (100Hz, → MPRobotState)
│
├── Dex3Thread
│   ├── _state_poll_loop  (100Hz, rt/dex3/{l,r}/state 폴링)
│   └── cmd publish loop  (100Hz, rt/dex3/{l,r}/cmd)
│
├── CameraThread × 3       (60Hz, pyrealsense2 → MPFrameSnap)
│
├── _monitor_thread        (0.5Hz, [MON] 진단 + freeze watchdog)
│
└── CLI input loop
    │
    ▼ spawn (multiprocessing.Process)
DP inference subprocess (별도 Python interpreter, GIL 격리)
│
├── DPInferenceThread
│   ├── _slow_loop (10Hz, backend.predict + chunk upsample + RTC blend)
│   └── _fast_loop (60Hz, action pop + EMA → MPSharedAction)
│
└── faulthandler SIGUSR1 등록 (watchdog 가 freeze 감지 시 stack dump 트리거)
```

**프로세스 간 통신**: `multiprocessing.shared_memory` + `mp.Lock` 으로 zero-copy IPC. 공유 객체는 `threads/shared_mp.py`:
- `MPRobotState` (arm14 + hand14 + recv_ts) — main → DP read
- `MPFrameSnapBundle` (3 cameras, BGR + ts + count) — main → DP read
- `MPSharedAction` (target_arm14 + target_hand14 + action_ts + valid) — DP → main read
- `MPDPStats` (SLOW/FAST heartbeat + STALL counter) — DP → main read (watchdog 진단)
- `MPControlEvents` (deploy_on / shutdown / emergency / policy_ready) — bidirectional

### 3.3 주요 설계 결정 (와 근거)

| 결정 | 근거 |
|---|---|
| **DP inference 를 별도 multiprocessing.Process** | 단일 process 안에서 11개 thread (G1/Dex3/Camera/DP) 가 GIL 경쟁 시 DP 추론이 단독 측정의 ~20× 폭증 가능. OS process 분리 + `multiprocessing.shared_memory` 가 표준. 데스크탑 2-터미널 구조의 등가물 |
| **shared_memory + mp.Lock 으로 zero-copy IPC** | `multiprocessing.Queue` 의 pickle 직렬화 비용 회피. obs (state + frames) / action 둘 다 raw ndarray view |
| **모든 DDS sub 폴링** | Callback 방식은 메시지마다 Python 콜백 호출 → GIL 점유. 1800Hz callback × 35-motor 처리 = DP CUDA kernel launch 직렬화 → 추론 29× 폭증 (bench: 5313ms). 폴링은 폴링 주기로 GIL 점유 빈도 제한 (100Hz) |
| **폴링 1회당 큐 drain → 최신만 처리** | 단순 Read 1회 패턴은 큐가 누적된 상태에서 oldest 만 소비 → buffer 가 stale. `while m=Read(): keep_latest` 로 보장 |
| **Warmup 을 G1 thread 시작 *전* 실행** | CUDA cold-start 가 ~수초 GIL 점유. publish_thread 가동 중 발생하면 명령 끊김 → G1 watchdog → 모터 자유낙하. 현재는 DP subprocess 안에서 warmup 후 policy_ready set |
| **chunking-mode `soft_rtc` 기본** | 추론 181~263ms > slow_hz=10 의 100ms period. legacy 면 replan 시도 누적. soft_rtc 는 청크 일정 비율 소비 후만 replan, blend 로 연속 |
| **`exec_frac=0.2` Jetson 튜닝** | 추론 263ms ≈ 16 fast samples 소비. 청크 31 samples 에서 exec=0.2 → 추론 종료 시 잔량 9 samples (150ms 마진). 데스크탑 기본 0.5 는 마진 5 → stall 위험 |
| **`_upsample` order 짝수 회피** | scipy `make_interp_spline` 의 `_not_a_knot` boundary 는 odd degree 만 지원. RTC lag trim 으로 T=5 떨어지면 order=4 → ValueError → cycle 실패. 짝수면 1 줄여 odd 강제 |
| **DP subprocess 안 logger 회피** | `logging_mp` 의 QueueHandler 가 mp.Queue.put 안에서 block 위험. subprocess 진단은 `print(flush=True)` 직접 출력 + main 의 tee 캡처 |
| **freeze 진단 인프라** | (1) `MPDPStats` heartbeat — SLOW/FAST iter 끝마다 ts 기록. (2) `_monitor_thread` watchdog — `action_ts` 4초 정체 시 emergency 자동. (3) `faulthandler.register(SIGUSR1)` — watchdog 가 SIGUSR1 보내면 모든 thread stack dump |
| **백엔드 추상화 (DPBackend Protocol)** | 같은 인터페이스로 PyTorch + TRT 둘 다 가능. TRT 는 후속 작업 (현재 PyTorch 만) |

---

## 4. Repository Structure

```
g1_dp_jetson/
│
├── README.md                      이 파일
├── jetson_deploy.py               ★ entry point — argparse, thread orch, CLI
│
├── backends/                      DP 추론 백엔드 (PyTorch / TRT 분리)
│   ├── __init__.py                  DPBackend Protocol (state_dim/n_obs_steps/n_action_steps/obs_hw + warmup/predict)
│   ├── pytorch_dp.py                ★ PyTorchDPBackend — torch.load(ckpt, dill) + hydra workspace + ema_model
│   ├── trt_dp.py                    TRTDPBackend (스켈레톤, Phase 4 미구현)
│   └── trt_export.py                ckpt → ONNX → TRT engine 변환 (스켈레톤)
│
├── threads/                       데스크탑 mp.Process workers → in-process Thread
│   ├── shared.py                    공유 객체: RobotState / FrameSnap(×role) / SharedAction / ControlEvents
│   ├── camera.py                    CameraThread — pyrealsense2 60Hz Global Time 매핑
│   ├── g1_ctrl.py                   G1ControlThread — G1_29_ArmController 활용 + obs_loop + cmd 60Hz
│   ├── dex3.py                      Dex3Thread — DDS pub/sub 폴링 (callback X)
│   └── dp_inference.py              DPInferenceThread — slow(10Hz) + fast(60Hz), legacy/soft_rtc chunking, lag-trim, TEM/MAF
│
├── g1_control/                    G1 본체 DDS 통신 (데스크탑 코드 거의 그대로)
│   ├── g1_whole_control.py          G1_29_ArmController — 내부 subscribe/publish thread, zero_torque → start → default_pos → A
│   ├── joint_setting.yaml           kp/kd 프로파일 (teleop / gr00t / gr00t_zed)
│   └── remote_controller.py         리모컨 버튼 KeyMap
│
├── hand_control/
│   ├── dex3_constants.py            DDS 토픽 + IntEnum + 안전 파라미터 (_STEP_MAX, _MAX_POS_ERR, _RIS_Mode)
│   └── DEX3-1_spec.md               공식 가동범위/기구학 참고
│
├── utils/
│   ├── rate.py                      Rate.sleep / tick_hz (스레드 주기 제어)
│   ├── cameras.yaml                 RealSense role↔serial 매핑
│   └── lan_config.yaml              DDS network_interface (Jetson: eth0)
│
├── docker/
│   ├── Dockerfile                   L4T-PyTorch r35.3.1 base + cyclonedds 빌드 + DP deps
│   ├── requirements.txt             scipy/dill/hydra/diffusers/einops/robomimic/numba/wandb/pandas 등
│   ├── build.sh                     이미지 빌드 헬퍼
│   ├── run.sh                       --runtime nvidia --network host --privileged + workspace mount
│   ├── bootstrap_workspace.sh       호스트 /home/unitree/g1_dp_jetson_ws 1회 초기화
│   └── smoke_test.py                컨테이너 import 검증 (베이스 + DP deps + DDS + mounted sources)
│
├── tools/                         진단/벤치 (Phase 4 작업의 산출물)
│   ├── bench_inference_under_load.py    DDS callback 시 시나리오 A/B/C/D 추론 timing
│   ├── bench_inference_polling.py       DDS 폴링 시 동일 측정 (현재 권장 패턴)
│   └── check_lowcmd_publishers.py       rt/lowcmd 의 외부 publisher 존재 여부 (Debug Mode 검증용)
│
└── docs/                          상세 phase 별 의도/결정/실측 데이터
    ├── PHASE0_FACTS.md              Jetson HW/SW + 데스크탑 파이프라인 사실 정리
    ├── PHASE1_DESIGN.md              단일 프로세스 + 스레드 아키텍처 설계 근거
    ├── PHASE2_DOCKER.md              컨테이너 환경 구성 (Dockerfile, 의존성, smoke test)
    ├── PHASE3_PORTING.md             코드 포팅 (backends/ + threads/ 신규 + cleanup)
    ├── PHASE4_VERIFICATION.md        ★ 실측 timing + 문제 발견·해결 (현재 진행 중)
    ├── INSTALL.md                    참고 (데스크탑 INSTALL 의 일부, 데스크탑 컨텍스트)
    └── dp_deploy_env_umi_requirements.txt   참고 (데스크탑 umi env requirements)
```

---

## 5. 운용 시 알아둘 것 (실측 기반)

### 5.1 G1 Debug Mode 필수
G1 본체 main controller (`Unitree` host) 는 부팅 시 sport mode 로 자체 rt/lowcmd 를 ~1000Hz 발행. 외부 publisher (우리) 와 충돌하면 **모터가 두 명령 사이를 빠르게 alternate → 진동**.

해결: **리모컨 `L2+R2 → L2+A` 로 Debug Mode 진입**. 컨테이너 안에서 `cyclonedds ps | grep motion_switcher` 결과가 비어 있으면 진입 확인됨.

### 5.2 RealSense USB 재인식 이슈
연속 실행 시 wrist_l (D405) 가 종종 `No device connected` 또는 `Couldn't resolve requests` 로 실패. 컨테이너 자체를 재시작하면 librealsense state 가 리셋되어 회복됨. 케이블 재삽입은 추가 보험.

### 5.3 추론 timing 특성 (DiT, DDIM 8 step)

| 환경 | mean | 비고 |
|---|---|---|
| DP only (워커 없음) | 181 ms | bench A — pure inference baseline |
| + Cameras × 3 | 200 ms | 카메라 60Hz callback 영향 미미 |
| + G1 sub 100Hz 폴링 | 231 ms | DDS state 폴링 |
| + Dex3 sub × 2 100Hz 폴링 | 263 ms | DDS state 폴링 양손 |
| Full deploy (모든 thread + publish) | ~263-400 ms | 실측 — 폴링 적용 후 |
| ⚠️ DDS callback 방식 (구) | 5313 ms | callback 시 GIL 경합으로 29× 폭증 (회피됨) |

UNet 백엔드는 ~806ms 로 Jetson Orin NX 에서 실시간 불가 → **DiT 사용 권장**.

### 5.4 비상 정지 / 안전
- 리모컨 우측 상단 Emergency 버튼: G1 자체 비상 정지 (하드웨어)
- CLI `q<Enter>` : deploy off (안전 정지, 현재 자세 유지)
- CLI `e<Enter>` : emergency.set → 즉시 damp_to_release (호이스트 현수 전제로 안전 처짐)
- CLI `x<Enter>` 또는 Ctrl-C / SIGTERM : 정상 종료 시퀀스 (G1 damp_to_release 2.5s 후 thread join)
- **Watchdog 자동 emergency** : DP subprocess 가 4초 이상 새 action 을 publish 못 하면 (hang 판정) 자동으로 emergency 발동 + SIGUSR1 으로 thread stack dump → `deploy.log` 에 진단 정보 기록

### 5.5 진단 로그 포맷

`[MON]` 1Hz 또는 `--monitor-hz 0.5` 출력 외에 DP subprocess 가 stdout 으로 보내는 진단:

| 패턴 | 의미 |
|---|---|
| `[PyTorchDP] loaded ...` | backend load 완료 (1회) |
| `[PyTorchDP] warmup ... last=Xms` | warmup 시간 안정 확인 |
| `[DP-Subproc] DPInferenceThread started — policy_ready set` | DP ready, CLI `s` 가능 |
| `[DP/RTC] #N infer=Xms lag=Yms ...` | `lag-log-every` 마다 chunk 진단 |
| `[DP/MEM] rtc=#N gpu_free=X.XX/16.14GB vmrss=YMB` | 20 cycle 마다 메모리 정량 |
| `[DP/STALL-SPIKE] 최근 60s 안 STALL N회` | RTC drift 사전 warning (4회+, 5s throttle) |
| `[DP_SLOW] inference exception: ...` + traceback | DP_SLOW exception 발생 (운영 중엔 정상이면 0건) |
| `[MON] ⚠️ DP FREEZE 감지` | watchdog 자동 emergency (정상이면 발생 X) |

---

## 6. 의존성 (요약)

이미지 베이스 `dustynv/l4t-pytorch:r35.3.1` 가 다음을 이미 포함:
- Python 3.8, torch 2.0+nv23.05, torchvision, CUDA 11.4, TensorRT 8.5.2, OpenCV 4.5

Dockerfile 이 추가 설치:
- Eclipse Cyclone DDS 0.10.5 (소스 빌드 — Unitree SDK 의존)
- pyrealsense2 2.55 (aarch64 manylinux wheel)
- DP 추론: scipy / dill / hydra-core / omegaconf / diffusers / einops / robomimic / numba / zarr / numcodecs / h5py / wandb / pandas
- DDS: cyclonedds (Python binding)
- 기타: dynamixel_sdk / logging_mp

호스트에 이미 있는 것 (bind-mount 로 사용):
- `/home/unitree/unitree_sdk2_python` (Unitree DDS Python wrapper)
- `/home/unitree/g1_dp_jetson_ws/diffusion_policy` (데스크탑에서 scp 한 DP 원본 source)
- `/home/unitree/g1_dp_jetson_ws/ckpts` (학습된 .ckpt)

---

## 7. 알려진 한계 / 향후 작업

- [ ] **TRT 백엔드 실 변환·검증** (`backends/trt_export.py` 채우기 — vision encoder + UNet ONNX 분리, FP16 engine)
- [ ] **camera USB 재인식 root-cause** — 현재는 컨테이너 재시작으로 회피, 펌웨어/허브 분석 필요
- [ ] **추론 시간 추가 최적화** — 폴링 적용 후도 263ms+. TRT FP16 시 ~50-80ms 기대
- [ ] **실 task 정확도 검증** — yellow drink pick 성공률, 모션 부드러움, deploy 안정성
- [ ] **다중 task DP 지원** — 현재 단일 task 가정
- [ ] **장기 운영 (30분+) 검증** — 현재 1000+ inference cycle (~3분 20초) 까지 안정 확인
- ℹ️ **`resource_tracker: leaked 1 semaphore` warning** (cosmetic) — Python `multiprocessing` 의 spawn context + mp.Lock/Event 와 child process reference 의 GC race 로 종료 시 1건 보고. **OS 자원 leak 아님** (Python interpreter 종료 시 회수). 운영 안정성 영향 없음. Python upstream 의 well-known minor issue.

---

## 8. 변경 이력 (`git log --oneline`)

상세는 git 히스토리 참고. 단계별 산출물은 `docs/PHASE*.md` 에 정리.

---

## 9. 라이센스 / 출처

- 데스크탑 원본: `/home/kist/G1_Teleop_Datacollection` (저자: Seung-Sub)
- 본 프로젝트: 위 코드의 발췌 + Jetson 한정 재구성
- Diffusion Policy: real-stanford/diffusion_policy (Chi et al., 2023)
- Unitree SDK2 Python: github.com/unitreerobotics/unitree_sdk2_python
- Eclipse Cyclone DDS: github.com/eclipse-cyclonedds/cyclonedds
- 카메라 SDK: librealsense (Intel)
