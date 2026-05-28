# Phase 2 — Jetson Docker 컨테이너 환경

> 2026-05-28. 베이스 이미지·시스템 deps·Python deps·런타임 패스스루 구성.

---

## 1. 베이스 이미지 결정

Jetson 에 이미 `pull` 되어 있던 `dustynv/l4t-pytorch:r35.3.1` 을 채택. 내부 확인 (`docker run --rm dustynv/l4t-pytorch:r35.3.1 python3 -c ...`):

| 패키지 | 버전 |
|---|---|
| Python | 3.8.10 |
| PyTorch | **2.0.0+nv23.05** (CUDA 11.4) |
| torchvision | 0.15.1a0 |
| TensorRT | **8.5.2.2** ← TRT backend(Phase 3 옵션) 에 사용 |
| OpenCV | 4.5.0 |
| numpy | 포함 |
| scipy / dill / hydra / diffusers / einops / pyrealsense2 / cyclonedds | **없음 → 추가 설치 필요** |

`torch.cuda.is_available()` = True, device = `Orin`. CUDA 11.4 / L4T R35.3.1 호환.

이미지 크기: ~11.5 GB.

## 2. 시스템 의존성 (Dockerfile §1, §2)

### apt
- `build-essential`, `cmake`, `git`, `pkg-config` — cyclonedds 빌드 및 일반 빌드 도구
- `libusb-1.0-0-dev`, `libudev-dev` — RealSense USB 동작
- `libssl-dev`, `bison`, `flex` — cyclonedds 일부 옵션
- `usbutils`, `iputils-ping`, `net-tools` — 디버깅

### Eclipse Cyclone DDS (C lib)
`pip install cyclonedds` 가 build wheel 단계에서 system C 라이브러리 + idlc 컴파일러를 요구하므로, 소스 빌드 후 `/usr/local` 에 설치:

```
git clone --depth 1 --branch 0.10.5 https://github.com/eclipse-cyclonedds/cyclonedds
cmake -DBUILD_IDLC=ON -DBUILD_EXAMPLES=OFF -DBUILD_TESTING=OFF -DENABLE_SECURITY=NO -DENABLE_SSL=NO ..
make -j$(nproc) && make install && ldconfig
ENV CYCLONEDDS_HOME=/usr/local
```

대안 검토 (선택 안 함):
- `apt search cyclonedds` → 0 결과 (Ubuntu 20.04 기본 repo 미포함).
- `dustynv/ros:foxy-*` 베이스 사용 시 cyclonedds 가 ROS 와 함께 들어옴 → 그러나 ROS 17 GB+ 오버헤드.

## 3. Python 의존성 (`requirements.txt`)

### DP 추론 (workspace ckpt 로딩 + DDIM)
| 패키지 | 핀 | 용도 |
|---|---|---|
| scipy | >=1.10,<1.16 | `upsample_actions` 의 `make_interp_spline` |
| dill | >=0.3.7 | `torch.load(ckpt, pickle_module=dill)` |
| hydra-core | >=1.2,<1.4 | workspace cfg target resolve |
| omegaconf | >=2.2,<2.4 | cfg dict |
| diffusers | >=0.20,<0.27 | DDIMScheduler |
| einops | >=0.6 | tensor rearrange (DP encoder) |
| huggingface-hub, filelock, threadpoolctl, tqdm | — | diffusers 전이 deps |
| robomimic | ==0.2.0 | DP 학습 cfg target 일부 의존 |
| numba | >=0.57,<0.62 | robomimic 일부 경로 |
| zarr, numcodecs | — | DP dataset (추론만이면 미사용 가능, 안전망) |

### DDS / 카메라
| 패키지 | 핀 | 용도 |
|---|---|---|
| cyclonedds | >=0.10,<0.11 | Eclipse Cyclone DDS Python binding (system C lib 빌드 후 설치) |
| pyrealsense2 | >=2.55,<3.0 | **aarch64 manylinux2014 wheel 존재** (`pip download` 로 확인) — 3.6MB |

### 그 외
| 패키지 | 용도 |
|---|---|
| `dynamixel_sdk` | `worker_g1_ctrl` 가 정적으로 `g1_head_dynamixel` import — head 비활성이어도 모듈 import 자체는 성공해야 함 |
| `logging_mp` | 기존 코드 호환 (alias shim 은 `worker_deploy_dp.py` 내부에 이미 있음) |
| `pyyaml` | yaml config |

**제외** (데스크탑엔 있지만 Jetson 추론에 불필요): vuer, params_proto, PyQt5, pinocchio, casadi, nlopt, anytree, trimesh, pytransform3d, pyqtgraph, glfw, scikit-learn (DP 추론 자체엔 미사용).

## 4. 워크스페이스 / Bind Mount 패턴

**원칙**: 이미지는 **stateless** — 시스템 + Python deps 만. 코드/ckpt/로그는 호스트 폴더에 두고 컨테이너에 mount → 컨테이너 종료/재시작 무관하게 영속.

### Jetson 호스트 레이아웃
```
/home/unitree/g1_dp_jetson_ws/
├── g1_dp_jetson/              ← 이 프로젝트 (rsync from 데스크탑)
├── diffusion_policy/          ← DP 원본 코드 (rsync from /home/kist/diffusion_policy)
├── unitree_sdk2_python/       ← symlink → /home/unitree/unitree_sdk2_python (기존)
├── ckpts/                     ← 학습된 .ckpt (사용자가 별도 scp)
└── logs/                      ← 컨테이너 런타임 로그
```

### `docker run` 핵심 옵션 (`docker/run.sh`)
| 옵션 | 이유 |
|---|---|
| `--runtime nvidia` | CUDA / TRT 접근 |
| `--network host` | DDS 멀티캐스트 + G1 192.168.123.x 서브넷 직결 (`eth0` 공유) |
| `--device /dev/bus/usb` | RealSense USB 핸드오버 (privileged 불필요) |
| `-v $WS:/workspace` | 호스트 워크스페이스를 컨테이너로 그대로 노출 |
| `-e PYTHONPATH=/workspace/g1_dp_jetson:/workspace/diffusion_policy:/workspace/unitree_sdk2_python` | 세 코드 베이스 모두 import 가능 |
| `-w /workspace/g1_dp_jetson` | 컨테이너 진입 시 작업 디렉토리 |
| `--rm`, `-it` | 종료 시 자동 정리, stdin 연결 (TUI 키 입력) |
| `--name g1-dp-jetson` | 재진입 편의 (`run.sh` 가 기존 컨테이너 감지 → exec) |

### 누락 시 일어나는 일
- `--network host` 누락 → DDS multicast 도달 불가 (rt/lowstate 수신 0). G1 컨트롤러 통신 X.
- `--runtime nvidia` 누락 → torch.cuda.is_available() False. CPU only.
- `--device /dev/bus/usb` 누락 → pyrealsense2 가 "no device" 에러.
- workspace mount 누락 → 컨테이너 내 `import diffusion_policy` 실패.

## 5. 빌드 / 실행 절차 (Jetson 측)

### 5.1 데스크탑에서 코드 sync (사용자 워크플로)
```bash
# 이번 프로젝트 코드 sync
rsync -avz --exclude='.git/' /home/kist/g1_dp_jetson/ \
    unitree@192.168.123.164:/home/unitree/g1_dp_jetson_ws/g1_dp_jetson/

# DP 원본 코드 sync (1회 또는 변경 시)
rsync -avz --exclude='.git/' --exclude='data/' --exclude='*.zarr' \
    /home/kist/diffusion_policy/ \
    unitree@192.168.123.164:/home/unitree/g1_dp_jetson_ws/diffusion_policy/

# 학습된 ckpt scp (실제 deploy 직전)
scp /home/kist/diffusion_policy/data/outputs/.../checkpoints/latest.ckpt \
    unitree@192.168.123.164:/home/unitree/g1_dp_jetson_ws/ckpts/
```

### 5.2 Jetson 에서 워크스페이스 부트스트랩 (1회)
```bash
ssh unitree@192.168.123.164
bash /home/unitree/g1_dp_jetson_ws/g1_dp_jetson/docker/bootstrap_workspace.sh
```

### 5.3 이미지 빌드 (1회 또는 deps 변경 시, 15~30 분)
```bash
cd /home/unitree/g1_dp_jetson_ws/g1_dp_jetson/docker
bash build.sh
```

### 5.4 컨테이너 실행 (매번)
```bash
cd /home/unitree/g1_dp_jetson_ws/g1_dp_jetson/docker
bash run.sh                         # bash 진입
# 또는 명령 한 번:
bash run.sh python3 -c "import torch, cyclonedds, pyrealsense2; print('OK')"
```

## 6. Phase 2 산출물 체크리스트

- [x] 베이스 이미지 검증 (`dustynv/l4t-pytorch:r35.3.1` — torch 2.0+nv23.05, TRT 8.5.2.2, CUDA 11.4)
- [x] `docker/Dockerfile` — cyclonedds 소스 빌드 + pip deps
- [x] `docker/requirements.txt` — pyrealsense2, scipy, hydra, dill, diffusers 등
- [x] `docker/build.sh` — Jetson 측 이미지 빌드 헬퍼
- [x] `docker/run.sh` — bind-mount + nvidia runtime + network host + USB
- [x] `docker/bootstrap_workspace.sh` — 호스트 폴더 1회 초기화
- [x] 빌드 + 컨테이너 진입 + smoke test — **37 OK / 0 FAIL** (`docker/smoke_test.py` 참고)
- [ ] G1 DDS 통신 smoke test (rt/lowstate 수신 확인) — Phase 3/4 (호스트에 실 G1 연결 후)
- [ ] RealSense smoke test (USB 카메라 인식) — Phase 3/4 (사용자 카메라 USB 재배선 후)
- [ ] Phase 3 코드 포팅 진입

## 부록 A — Smoke test 결과 (`docker/smoke_test.py` 최종 통과)

빌드 차수 4회 (요약):
1. **빌드 #1 실패** — h5py 소스 빌드 시 `libhdf5-dev` 없음. tee 가 exit code 가려 background task 가 성공으로 오보고.
2. **빌드 #2 실패** — 인지 못한 이전 실패. 동일 원인. `build.sh` 에 pipefail 활성화 + Dockerfile §2.5 에 `libhdf5-dev` 별도 RUN 추가.
3. **빌드 #3** — `unitree_sdk2py` mount 누락 (`/workspace/unitree_sdk2_python` 가 호스트 절대경로 symlink 라 컨테이너에서 unresolved) + `diffusion_policy.workspace` 모듈 레벨 `wandb` import. 수정: `run.sh` 에 `-v /home/unitree/unitree_sdk2_python:/home/unitree/unitree_sdk2_python:ro` 추가, `WANDB_MODE=offline` 환경변수, `wandb` requirements.txt 추가.
4. **빌드 #4** — `utils/__init__.py` 가 삭제된 video_sink/parquet_sink import → 비움. `worker_hand_ctrl` 가 `import pandas` → requirements.txt 에 `pandas` 추가. **`hand_control.dex_retargeting` (anytree/trimesh/nlopt chain) 깊은 의존성** → `robot_hand_dex3.py` 의 `HandRetargeting` import 를 lazy 로 변환 (vr_input=='hand' 일 때만 import), 사용 안 되는 객체 conditional 생성으로 cycle 차단. dex_retargeting + unitree_dex3_hand 폴더는 rsync 로 복구 (Phase 3 에서 VR 코드 정리 시 함께 제거 검토).

| Smoke test 항목 | 결과 |
|---|---|
| Container core (torch 2.0+nv23.05, CUDA 11.4, Orin GPU 12.5/16.1 GB free, TRT 8.5.2.2, numpy 1.24.4, cv2 4.5.0) | ✅ |
| DP deps (scipy 1.10.1, dill 0.4.0, hydra 1.3.2, omegaconf 2.3.0, diffusers 0.26.3, einops 0.8.1, robomimic 0.2.0, numba 0.58.1, zarr 2.16.1, numcodecs 0.12.1, h5py 3.11.0, yaml 6.0.3, logging_mp 0.2.1, wandb 0.17.9) | ✅ |
| DDS + RealSense (cyclonedds 0.10.5, pyrealsense2 2.55.1.6486 — 카메라 0개는 예상값) | ✅ |
| Mounted sources (unitree_sdk2py.core.channel, IDL, diffusion_policy.workspace TrainDiffusionUnetImageWorkspace) | ✅ |
| Jetson 내부 (workers.worker_deploy_dp.DP_Inference, g1_whole_control.G1_29_ArmController, worker_g1/hand/camera, Dex3_Controller, utils.rate/state/modality_layout, sharedmemory.*) | ✅ |
| **합계: 37 OK / 0 FAIL** | ✅ |

이미지 SHA: `sha256:10770e8e31...` (이후 reload), 크기 12.2 GB. 베이스 (dustynv/l4t-pytorch:r35.3.1) 가 11.5 GB 이므로 우리가 추가한 layer 는 ~0.7 GB.

## 부록 B — 알려진 비차단 경고

```
RequestsDependencyWarning: urllib3 (2.2.3) or chardet (3.0.4) doesn't match a supported version!
```
컨테이너 베이스에 미리 깔린 system requests 와 pip 으로 들어온 urllib3 버전 매칭 경고. 동작에 영향 없음. 필요 시 `requests` 를 venv 격리할 수 있으나 우리 코드 경로엔 무관.
