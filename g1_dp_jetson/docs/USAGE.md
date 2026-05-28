# 사용법 (USAGE.md)

본 repo 의 **모든 entry point 명령어 + 인자 + 사용 시점** 정리.

> 인자/기본값은 `argparse` 코드 기반. 아키텍처/설계 결정은 [`README.md`](../README.md), 진단/실측은 [`docs/PHASE4_VERIFICATION.md`](PHASE4_VERIFICATION.md).

---

## 0. 사전 — 환경

| 위치 | 용도 |
|---|---|
| 데스크탑 (`/home/kist/g1_dp_jetson/`) | 코드 편집 + git push → rsync source |
| Jetson 호스트 (`unitree@192.168.123.164:/home/unitree/g1_dp_jetson_ws/`) | 컨테이너 mount point, ckpt 보관 |
| 컨테이너 `g1-dp-jetson` (mount `/workspace`) | 실 deploy 실행 (`/workspace/g1_dp_jetson/`) |

설치: [`PHASE2_DOCKER.md`](PHASE2_DOCKER.md), 포팅 상세: [`PHASE3_PORTING.md`](PHASE3_PORTING.md).

---

## 1. 데스크탑 → Jetson 코드 동기화

코드 편집 후 매번 (또는 git push 후):

```bash
# 데스크탑에서
rsync -avz --exclude='.git/' --exclude='**/__pycache__/' \
    --exclude='checkpoints/' --exclude='logs/' --exclude='*.ckpt' \
    /home/kist/g1_dp_jetson/ \
    unitree@192.168.123.164:/home/unitree/g1_dp_jetson_ws/g1_dp_jetson/
```

호스트 `/home/unitree/g1_dp_jetson_ws/` 가 컨테이너 `/workspace` 에 bind-mount 되므로 sync 즉시 컨테이너에서 반영됨 (Python interpreter 재시작 필요).

---

## 2. 컨테이너 이미지 빌드 (1회)

Dockerfile 수정 또는 의존성 변경 시만:

```bash
# Jetson 안에서
cd /home/unitree/g1_dp_jetson_ws/g1_dp_jetson/docker
bash build.sh           # 15-30분 소요 (cyclonedds 소스 빌드 포함)
```

빌드 산출물: `g1-dp-jetson:latest` 이미지.

---

## 3. 워크스페이스 초기화 (1회)

신규 Jetson 또는 워크스페이스 디렉토리 없을 때:

```bash
cd /home/unitree/g1_dp_jetson_ws/g1_dp_jetson/docker
bash bootstrap_workspace.sh
```

`/home/unitree/g1_dp_jetson_ws/{ckpts,logs}` 등 디렉토리 생성.

---

## 4. 컨테이너 진입 (매번)

```bash
cd /home/unitree/g1_dp_jetson_ws/g1_dp_jetson/docker
bash run.sh
```

기존 컨테이너 살아있으면 `docker exec` 로 재진입. 없으면 새로 `docker run` (`--privileged`, `--network host`, `--runtime nvidia`, `/dev:/dev` 패스스루).

종료: 컨테이너 셸에서 `exit` (이후 `bash run.sh` 다시 호출 시 새 컨테이너).

---

## 5. 컨테이너 안 sanity check (deploy 전 권장)

```bash
# 컨테이너 안 (PWD = /workspace/g1_dp_jetson)
python3 docker/smoke_test.py                 # 베이스 + DP deps + DDS import 검증
cyclonedds ps | grep -iE 'motion_switcher'   # 비어있으면 G1 Debug Mode OK
python3 -c 'import pyrealsense2 as rs; print(len(list(rs.context().query_devices())))'
                                              # 결과 3 → 카메라 3대 정상
python3 tools/check_lowcmd_publishers.py     # Debug Mode 면 외부 발행자 0건
```

---

## 6. 본 deploy — `jetson_deploy.py`

### 6.1 표준 명령 (yellow drink pick task, DiT ckpt)

```bash
python3 jetson_deploy.py \
    --backend pytorch \
    --ckpt /workspace/ckpts/g1_yellow_drink_dit_ep390_heldout0.02599.ckpt \
    --chunking-mode soft_rtc --exec-frac 0.2 \
    --slow-hz 10 --fast-hz 60 \
    --action-method tem --decay 0.3 --window-size 5 \
    --mode teleop --lag-log-every 10 --monitor-hz 0.5 \
    2>&1 | tee /workspace/logs/deploy.log
```

### 6.2 주요 인자

| 인자 | default | 의미 |
|---|---|---|
| `--backend` | `pytorch` | `pytorch` (PyTorchDPBackend) / `trt` (TBD) |
| `--ckpt` | (필수, pytorch) | DP workspace `.ckpt` 경로 (dill+hydra 로 로드) |
| `--trt-engine` | (trt) | TRT `.engine` 경로 — Phase 4 미구현 |
| `--device` | `cuda` | torch device |
| `--num-inference-steps` | `8` | DDIM step 수 (학습 100 → subsample) |
| `--mode` | `teleop` | kp/kd 프로파일 (`teleop`/`gr00t`/`gr00t_zed`) |
| `--slow-hz` | `10` | DP 추론 주기 (Hz) |
| `--fast-hz` | `60` | action pop + publish 주기 |
| `--cmd-hz` | `60` | G1 arm 명령 주기 |
| `--obs-hz` | `100` | G1 obs 수집 주기 (state polling) |
| `--hand-hz` | `100` | DEX3 cmd publish 주기 |
| `--thumb-yaw` / `--thumb-bend` | `0.5` / `0.5` | DEX3 open pose 의 thumb 기본값 |
| `--action-method` | `tem` | `base`/`maf`/`tem` (시간 평활화) |
| `--decay` | `0.3` | TEM/MAF decay factor |
| `--window-size` | `5` | EMA window |
| `--chunking-mode` | `soft_rtc` | `legacy`/`soft_rtc` (receding horizon blend 권장) |
| `--exec-frac` | `0.2` | soft_rtc 의 청크 소비 비율 (낮을수록 안전한 마진) |
| `--blend-curve` | `exp` | RTC blend curve (`exp`/`linear`) |
| `--smooth-alpha` | `1.0` | arm EMA (1.0=off) |
| `--smooth-alpha-hand` | `1.0` | hand EMA |
| `--lag-compensate` / `--no-lag-compensate` | enabled | 추론 lag 만큼 chunk head trim |
| `--lag-log-every` | `50` | N cycle 마다 `[DP/RTC]` 진단 출력 |
| `--obs-ts-policy` | `min` | 다중 카메라 ts 정책 (`min`/`max`) |
| `--cameras-config` | `utils/cameras.yaml` | role↔serial 매핑 |
| `--network-interface` | (yaml) | DDS NIC 강제 (Jetson 권장 `eth0`) |
| `--monitor-hz` | `1.0` | `[MON]` 진단 출력 빈도 |
| `--auto-deploy` | off | 시작 즉시 deploy on (CLI `s` 생략) |
| `--dry-run` | off | 명령 검증만, robot 미연결 |

### 6.3 CLI 키 (deploy 중)

| 키 | 동작 |
|---|---|
| `s` | deploy on — DP 가 action publish 시작 |
| `q` | deploy off — 현재 자세 유지 (DP idle) |
| `h` | home request — default_pos 로 복귀 |
| `e` | emergency — 즉시 damp_to_release (호이스트 현수 전제) |
| `r` | stats — 현재 카운터 출력 |
| `x` | quit — 안전 종료 시퀀스 (damp 2.5s 후 thread join) |

---

## 7. 진단 도구 (`tools/`)

### 7.1 추론 timing 벤치 (DDS callback 시나리오)

DDS 콜백 방식의 GIL 경합 영향 측정:

```bash
python3 tools/bench_inference_under_load.py \
    --ckpt /workspace/ckpts/<your.ckpt> \
    --device cuda --n-iters 20 \
    --network-interface eth0
```

각 시나리오 A/B/C/D 의 추론 평균/표준편차 출력.

### 7.2 추론 timing 벤치 (DDS 폴링)

현재 deploy 패턴 (폴링) 의 추론 timing:

```bash
python3 tools/bench_inference_polling.py \
    --ckpt /workspace/ckpts/<your.ckpt> \
    --poll-hz 100 --n-iters 20
```

### 7.3 G1 Debug Mode 확인

리모컨 `L2+R2 → L2+A` 입력 전후 비교:

```bash
python3 tools/check_lowcmd_publishers.py
# Debug Mode OFF → motion_switcher_service 등 외부 발행자 출력
# Debug Mode ON → 0건
```

### 7.4 deploy.log 사후 분석

```bash
python3 tools/analyze_deploy_log.py /workspace/logs/deploy.log
```

추론 timing 분포 / STALL 빈도 / freeze 발생 시각 / exception 카운트 한눈에.

---

## 8. 흔한 시나리오

### 8.1 새 ckpt 시험

1. 호스트에서 `scp` 로 `/home/unitree/g1_dp_jetson_ws/ckpts/<new>.ckpt` 업로드
2. `bash docker/run.sh` 진입
3. § 6.1 의 `--ckpt` 만 교체해 실행

### 8.2 코드 수정 후 즉시 재테스트

1. 데스크탑 편집 → § 1 rsync
2. 컨테이너 진입 (이미 떠 있으면 새 셸)
3. § 6.1 재실행 (Python interpreter 재시작 = 새 코드 반영)

### 8.3 freeze 발생 시 진단

1. CLI 가 응답하면 `e` (emergency) → 안전 정지 / `x` 로 종료
2. 응답 없으면 컨테이너 셸에서 `Ctrl-C` (watchdog 가 자동 emergency 발동했을 가능성 높음 — `deploy.log` 의 `[MON] ⚠️ DP FREEZE 감지` 라인 확인)
3. `[DP_SLOW] inference exception` traceback + faulthandler stack dump 가 `deploy.log` 에 기록되어 있음
4. § 7.4 의 `analyze_deploy_log.py` 로 timing/STALL 패턴 요약

### 8.4 카메라 인식 실패 (D405 wrist_l)

```bash
# 컨테이너 내
exit                    # 컨테이너 빠져나옴
bash docker/run.sh      # 새 컨테이너 (librealsense state 리셋)
python3 -c 'import pyrealsense2 as rs; print(len(list(rs.context().query_devices())))'
```

3 출력되면 정상. 안 되면 USB 케이블 재삽입 + 컨테이너 재시작 반복.

---

## 9. 정상 종료 시퀀스 (참고)

`x` 또는 `Ctrl-C` 입력 시:

1. `events.shutdown.set()` 호출
2. main thread (Camera × 3 / Dex3 / G1) stop + join (timeout 5s 각)
3. `damp_to_release` — G1 kp→0 2.5초 점진 (팔 부드럽게 힘 빼기)
4. DP subprocess join (timeout 5s → SIGTERM → 최후 SIGKILL fallback)
5. `bundle.close()` — SharedMemory unlink
6. `Bye` 출력 + main return

종료 후 `resource_tracker: leaked 1 semaphore` 경고는 Python multiprocessing 의 cosmetic warning (OS 자원 leak 아님, [`README.md`](../README.md) §7 참조).
