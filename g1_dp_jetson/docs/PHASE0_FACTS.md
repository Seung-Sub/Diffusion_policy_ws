# Phase 0 — 사실 수집 (Jetson 환경 + 데스크탑 DP 파이프라인)

> 2026-05-28 작성. 모든 항목은 직접 SSH 점검 또는 데스크탑 코드 read 로 검증된 사실.

---

## 1. Jetson 하드웨어/소프트웨어 사실

`ssh unitree@192.168.123.164` (pw 123) 로 직접 점검.

| 항목 | 값 | 출처 |
|---|---|---|
| 모델 | NVIDIA Jetson Orin NX (Developer Kit 캐리어) | `cat /proc/device-tree/model` |
| TNSPEC | `jetson-orin-nano-devkit-` | `/etc/nv_boot_control.conf` |
| 모듈 RAM | 15 GiB (실 free 13 GiB) + 7.5 GiB swap | `free -h` |
| OS | Ubuntu 20.04.6 LTS (Focal) | `/etc/os-release` |
| 커널 | Linux 5.10.104-tegra aarch64 | `uname -a` |
| L4T | R35.3.1 (REV 3.1, 2023-03-19 빌드) | `/etc/nv_tegra_release` |
| JetPack | 5.1.1 (L4T R35.3.1 = JetPack 5.1.1) | NVIDIA mapping |
| CUDA | 11.4 (`/usr/local/cuda-11.4`) | `ls /usr/local/` |
| Tegra chip ID | 0x23 (T234, Orin family) | nv_boot_control |
| CPU | 8× ARMv8 @ 2.0 GHz | `lscpu` |
| Disk | 1.9 TB NVMe (`/dev/nvme0n1p1`), 1.6 TB 가용 | `df -h` |
| GPU 상태 | 정지 시 GR3D_FREQ 0% | `tegrastats` |

### 컨테이너 인프라
| 항목 | 값 |
|---|---|
| Docker | 24.0.7 |
| Docker Runtimes | `io.containerd.runc.v2 nvidia runc` (Default: `runc`) |
| nvidia-container-toolkit | 1.11.0-rc.1 (`/usr/bin/nvidia-ctk`) |
| `unitree` user | `docker`, `video`, `i2c`, `gpio`, `jtop`, ... 그룹 소속 |

### 네트워크
| NIC | IP | 비고 |
|---|---|---|
| `eth0` | 192.168.123.164/24 | G1 controller 동일 서브넷 — DDS 통신 가능 |
| `wlan0` | 192.168.123.90/24 | 기본 라우트 |
| `lo`, `docker0`, `usb0`, `l4tbr0`, `rndis0` | — | |

ping 192.168.123.164 → 0% loss, <0.2ms (G1 controller 도달 확인).

### 카메라 (현재)
- USB: Realtek HUB 만 검출, RealSense 0대.
- V4L2: `/dev/media0` (CSI MIPI 카메라 1개) 만.
- → **RealSense 3대 (D455 + D405 ×2) 물리 재배선 사용자가 진행**. USB3 호스트 포트 분산 필수 (USB2 시 대역폭 부족).

### 기존 Unitree SDK 설치 상태 (재사용 가능)
| 경로 | 내용 |
|---|---|
| `/home/unitree/unitree_sdk2_python/` | Python 바인딩 (setup.py + egg-info 존재 → 이미 pip install -e 됨) |
| `/home/unitree/unitree_sdk2-main/`, `/home/unitree/unitree_sdk2/` | C++ SDK |
| `/usr/local/lib/cmake/unitree_sdk2` | 시스템 CMake config |
| `/home/unitree/Unitree-G1-Sim2Real/` | (별도 프로젝트, 무관) |

### Python (system)
- `/usr/bin/python3` = Python 3.8.10. torch 미설치 (`ModuleNotFoundError`).
- → 컨테이너 내부에서 NVIDIA L4T-PyTorch wheel 사용 예정.

---

## 2. 데스크탑 DP deploy 파이프라인 사실 (read 기반)

### 2.1 2-터미널 SHM 구조 — 그 이유
- **터미널 1** (`teleop` conda env): `main.py` → SHM owner + multiprocessing 워커 spawn
  - Workers: `worker_vr`, `worker_g1_ik`, `worker_g1_ctrl`, `worker_hand_ctrl`, `worker_camera`×3 (또는 `worker_zed`), `worker_record`, `gui/ui_launcher`(Deploy 토글)
- **터미널 2** (`umi` conda env): `evaluate_dp.py` → SHM attach + `DP_Inference`
- 두 env 분리 이유: `teleop` 에는 `vuer / PyQt5 / pinocchio / casadi` 등이 있고, `umi` 에는 `torch 2.3 / diffusion_policy / hydra / dill / diffusers` 등이 있어 **한 env 에 다 못 들어감**.
  - 즉 SHM 은 "병렬성 최적화" 라기 보다 "**env 분리 강제로 인한 IPC 다리**" 였음.
- 내부 multiprocessing (camera×3, g1_ctrl, hand_ctrl, ik, ...) 은 GIL 회피 + 안정성 목적. 데이터 채널이 큰 frame 이라 mp.Queue 대신 SHM 채택.

### 2.2 DDS 토픽 (G1 + DEX3, unitree_hg IDL)
| 방향 | 토픽 | 메시지 | 사용 워커 |
|---|---|---|---|
| pub | `rt/lowcmd` (hoist) | `LowCmd_` (35 motor) | `g1_whole_control._ctrl_motor_state` |
| pub | `rt/arm_sdk` (loco) | `LowCmd_` | (loco 모드, 이번 Jetson 스코프 외) |
| sub | `rt/lowstate` | `LowState_` (motor + IMU + remote button) | `g1_whole_control._subscribe_motor_state` |
| pub | `rt/dex3/left/cmd`, `rt/dex3/right/cmd` | `HandCmd_` (7 motor) | `robot_hand_dex3.Dex3_Controller` |
| sub | `rt/dex3/left/state`, `rt/dex3/right/state` | `HandState_` | 위 컨트롤러 |

- `network_interface` (cyclonedds) — 데스크탑 `enp129s0` → **Jetson `eth0` 으로 바뀜**.
- `ChannelFactoryInitialize(0, network_interface)` 가 cyclonedds 초기화.

### 2.3 DP 추론 핵심 (evaluate_dp.py + worker_deploy_dp.py)
- `init_dp_policy`: `torch.load(ckpt, pickle_module=dill)` → workspace 클래스 → `load_payload` → ema_model.
- `predict_action` 입력: `{state(1,To,28) float32, camera_0/1/2(1,To,3,H,W) float32 [0,1]}` (To=`n_obs_steps=2`).
- 출력: `{action: (1, n_action_steps=8, 28)}` → arm14+hand14 분해 → spline (k=5/1) 으로 10→60Hz 업샘플 → cross-fade / TEM 평활화 → `robot_action_shm` write.
- 28D state 레이아웃: `[left_arm7, right_arm7, left_hand7, right_hand7]` (waist/head 제외 — DP 학습 데이터 dim).
- 카메라 입력 해상도: cfg.shape_meta 의 (C,H,W) 기반 자동 resize (학습 시 보통 180×320, 라이브 캡처는 640×360).
- DDIM step: `num_inference_steps` (기본 8) 로 override. 학습 100 step → 추론 8 step 으로 subsample.
- lag compensation: `obs_ts_ns` 와 `t_after_ns` 차이만큼 chunk 앞부분 trim.
- chunking mode: `legacy` (매 tick replan+cross-fade) 또는 `soft_rtc` (receding horizon + tail-continuation).

### 2.4 카메라 워커 (worker_camera.py)
- `pyrealsense2.pipeline.start(config)` — color BGR8 640×360 60fps, depth 비활성.
- Global Time 활성 (`rs.option.global_time_enabled=1`) 시 frame.get_timestamp() = host epoch ms.
- ego/wrist_l/wrist_r 각각 1 워커 = 1 RealSense device (serial 명시).
- 현재 serial:
  - ego = D455 `046322250265`
  - wrist_l = D405 `128422272260`
  - wrist_r = D405 `409122271579`

### 2.5 G1 본체 컨트롤러 (g1_whole_control.py)
- `G1_29_ArmController.__init__`:
  1. `ChannelFactoryInitialize(0, network_interface)`
  2. publisher `rt/lowcmd` + subscriber `rt/lowstate`
  3. subscribe thread 시작
  4. `zero_torque_state()` — 리모컨 `start` 대기, 토크 0 출력
  5. `move_to_default_pos()` — 2초간 default_dof_pos 선형 보간
  6. `default_pos_state()` — 리모컨 `A` 대기
  7. publish thread `_ctrl_motor_state` (250Hz) 시작
- 종료 시 `damp_to_release(ramp_sec=2.5, kd_hold=5.0)` — kp 점진 감소 → 팔 자유낙하 방지.
- joint_setting.yaml 의 `teleop` 모드: kp arm 180/120, kd 4.0 (사용자 채택, 2026-05-27).

### 2.6 손 컨트롤러 (robot_hand_dex3.py)
- DDS pub `rt/dex3/{left,right}/cmd`, sub `rt/dex3/{left,right}/state`.
- DEX3 7 motor × 2 hand. rate-limit (`_STEP_MAX=0.28`) + position-error cap (`_MAX_POS_ERR=0.30`) → 빈손 빠르고 막힘에서 안전.
- 좌우 거울대칭 (thumb2/index/middle 닫힘 부호 좌우 반대).
- VR teleop 모드는 `hand_retargeting.HandRetargeting` 사용 (URDF + dex_retargeting). **DP deploy 는 28D 의 hand14 를 직접 joint angle 로 publish** — retargeting 불필요.

---

## 3. Jetson 포팅 시 실측 호환성 risk

| 항목 | risk | 처리 |
|---|---|---|
| `pyrealsense2` aarch64 | PyPI wheel 은 x86_64 only | librealsense source build (JetsonHacks 스크립트) + Python binding |
| `torch 2.3+cu121` | JetPack 5.1.1 = CUDA 11.4 — 호환 wheel 없음 | NVIDIA L4T-PyTorch wheel (`torch 2.1.0a0+41361538.nv23.06` 등) 사용 |
| ckpt BC | 학습 = torch 2.3, 추론 = torch 2.1 | torch 직렬화는 보통 호환 — Phase 4 실측 검증 |
| PyQt5 GUI / vuer | Jetson docker X11 패스스루 부담 | **헤드리스 CLI** 로 대체 (SSH 터미널 키 입력) |
| Inspire / VR / 데이터수집 | 이번 스코프 외 | 코드 자체 제거 (DEX3 only) |
| dynamixel_sdk static import | `worker_g1_ctrl` 가 head 무관하게 `g1_head_dynamixel` import | head 코드 분기 또는 install (Jetson 에도 pip install dynamixel_sdk) |
| network_interface | 데스크탑 `enp129s0` | Jetson `eth0` 로 lan_config.yaml 갱신 |
| `record_mode_shm.deploy` GUI 토글 | 데스크탑 PyQt5 GUI 의존 | CLI 입력 또는 fast file flag 로 대체 |
| 학습 cfg.shape_meta image HxW | 학습 시 결정 (보통 180×320) | 라이브 640×360 자동 resize (`worker_deploy_dp.build_obs_frame` 이미 처리) |

---

## 4. 데이터 / git 등 제외 사실

원본 `/home/kist/G1_Teleop_Datacollection/` 디스크 사용량:
| 디렉토리 | 크기 | Jetson 포팅 처리 |
|---|---|---|
| `.git/` | 43 GB | 제외 (별도 git init) |
| `record/` | 42 GB | 제외 (데이터) |
| `record_gr00t/` | 4.5 GB | 제외 (GR00T) |
| `checkpoints/` | 43 GB | 제외 — 학습 ckpt 는 별도 scp 로 Jetson 으로 전송 |
| `g1_control/assets/` | 90 MB | 제외 (URDF/mesh — IK 미사용) |
| `hand_control/inspire_hand/` | 33 MB | 제외 |
| `hand_control/unitree_dex3_hand/` | 16 MB | 제외 |
| `hand_control/dex_retargeting/` | 284 KB | 제외 (VR retargeting only) |
| `gui/`, `open_television/`, `data_refinement/`, `image/` | — | 제외 (GUI/VR/데이터수집) |
| 그 외 코드 | ~1 MB | 복사 후 정리 (이 디렉토리에 약 30 파일 남음) |
