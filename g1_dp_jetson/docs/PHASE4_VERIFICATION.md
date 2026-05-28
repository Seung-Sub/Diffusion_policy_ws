# Phase 4 — 실기 검증 및 Jetson 특성 기반 최적화

> 2026-05-28 시작 ~ 진행 중. 컨테이너 환경(Phase 2) + 단일 프로세스 멀티스레드 포팅(Phase 3) 위에서 실 G1 + 실 RealSense 3대 + 학습 ckpt 를 사용한 검증.
> 본 문서는 측정 데이터·발견된 문제·해결책 결정 과정을 사실 기반으로 정리.

---

## 1. 사전 검증 결과 (정상 동작 항목)

| 항목 | 결과 |
|---|---|
| RealSense 컨테이너 인식 | 3대 (D455 sn=046322250265 / D405 sn=128422272260 / D405 sn=409122271579, USB 3.2) |
| RealSense 60fps 3대 동시 캡처 | 55-58 Hz (target 60Hz, 5-8% drop, USB3 한계 부근) |
| DDS `rt/lowstate` (eth0) | ≈1050 Hz 수신 (G1 본체 정상) |
| DDS `rt/dex3/left/state` | ≈800 Hz |
| DDS `rt/dex3/right/state` | ≈830 Hz |
| DiT ckpt 로딩 | 3.9s, GPU 2.5GB |
| UNet ckpt 로딩 | 11.7s, GPU 5GB |
| DiT 추론 (단독) | mean **181 ms**, std 0.5 ms, p99 182 ms |
| UNet 추론 (단독) | 806 ms (DDIM 8 step), 419 ms (4 step) — Jetson Orin NX 실시간 불가 |

→ **DiT 백엔드 채택** (UNet 은 Orin NX 에서 추론 시간 한계).

---

## 2. 발견된 문제와 해결책 (시간순)

### 2.1 첫 deploy 시 추론 5500 ms (mean) — DDS callback GIL 경합 (해결됨)

**증상**: 모든 워커 가동 후 첫 실 deploy 의 warmup 이 5540ms 로 측정됨. 단독 측정의 181ms 대비 30배.

**진단 (bench `tools/bench_inference_under_load.py`)** — DDS sub 를 callback 방식으로 등록 한 채 시나리오별 시간 측정:

| 시나리오 | 추론 mean |
|---|---|
| A. DP only | 180.8 ms |
| B. + Camera × 3 (60Hz) | 204.7 ms (+24ms) |
| C. + G1 LowState callback (~1000Hz) | **739.5 ms** (+535ms) |
| D. + Dex3 left/right callback (~900Hz × 2) | **5312.7 ms** (+4573ms) |

**원인**: cyclonedds Python binding 의 callback 은 메시지마다 Python 콜백을 호출 → GIL 점유. DEX3 양손 ~1800Hz callback × 35-motor Python 처리 = DP 의 작은 CUDA kernel 수백 개 launch 와 GIL 경쟁 → kernel launch 직렬화 → 추론 30× 폭증.

**해결 (`tools/bench_inference_polling.py` 로 재측정)** — DDS sub 를 callback 없이 `Init()` + 별도 폴링 스레드에서 `Read()` 호출 패턴으로 변경:

| 시나리오 | callback (이전) | **폴링 (적용)** | 회복률 |
|---|---|---|---|
| A. DP only | 180.8 ms | 178.7 ms | (baseline) |
| B. + Camera × 3 | 204.7 ms | 200.0 ms | 1.02× |
| C. + G1 sub 100Hz | 739.5 ms | **231.2 ms** | **3.2× 개선** |
| D. + Dex3 sub × 2 100Hz | 5312.7 ms | **262.7 ms** | **20.2× 개선** |

**적용된 코드 변경** (commit `762026e`):
- `threads/dex3.py` 전면 재작성 — `ChannelSubscriber.Init()` 콜백 없이 + `_state_poll_loop` 가 `Read()` 폴링 100Hz.
- `g1_control/g1_whole_control.py` obs_rate 500Hz → 100Hz (그러나 이게 §2.2 진동 유발 → §2.3 에서 다시 조정).
- `jetson_deploy.py --exec-frac` 기본 0.5 → 0.4 → 0.2 (실측 추론 263ms 기반 마진 재계산).

### 2.2 모터 진동 (대형 발진) — obs_rate 100Hz 부작용 (해결됨)

**증상**: G1 리모컨 `start` 누른 직후 모터 격렬 진동, 동작 어려움.

**진단**:
- 시점은 `move_to_default_pos` 의 step 0 — kp/kd 가 즉시 활성되는 순간.
- `init_pos = lowstate_buffer.GetData().motor_state[i].q` 로 캐시 스냅샷 사용.
- `obs_rate=100Hz + 큐 누적` 이면 buffer 가 G1 가 published 한 메시지 중 가장 *오래된 처리분* 을 보관 (FIFO Read 1회/cycle 패턴). zero_torque(kp=0,kd=0, motor floppy) 1-2초 지나면 buffer 는 1.5초 전 위치 → kp=180 활성 순간 큰 위치오차 → kp×err 충격 토크.

**해결 (commit `5791700`)**: `_subscribe_motor_state` 루프를 "큐 완전 drain → 가장 최신 1건만 process" 패턴으로 변경. 폴링 빈도와 무관하게 buffer 가 항상 최신 메시지 보관. + `move_to_default_pos` 직전 명시적 freshen Read 추가.

이 fix 시도 후에도 진동이 계속됨 → §2.3 으로 이어짐.

### 2.3 진동 지속 — 진짜 원인은 G1 Sport Mode (해결됨) ⭐

**증상**: §2.2 fix 적용 후에도 모터 진동 발생.

**진단**:
- 우리 deploy 정지 상태에서 `rt/lowcmd` subscribe 해보니 **외부에서 ~998 Hz 로 발행 중** (`tools/check_lowcmd_publishers.py`).
- 발행 데이터: motor q=0, kp=0 — zero_torque 명령 패턴.
- 호스트 sudo `ps -ef` 에 G1 관련 process 없음, 컨테이너 1개만, 데스크탑도 G1 관련 process 없음.
- **`cyclonedds ps`** 로 DDS 참가자 enumerate → Host=`Unitree` (G1 본체 main controller, IP 192.168.123.161) 에 다수의 daemon 실행 중: `battery_guard`, `motion_switcher_service`, `python3 (sport mode)`, `g1_dex_protocol_v*`, `lidar_driver`, `robot_state_service`, `ros_bridge` 등.
- → G1 본체가 sport mode 상태라 main controller 가 자체 rt/lowcmd 발행. 외부 publisher (Jetson) 와 명령 충돌 → 모터가 두 target 사이 alternate → 진동.

**해결**: 데스크탑 `README.md` line 260 에 절차 명시되어 있었음 —
> "G1 리모컨 `L2+R2 → L2+A` 로 **Debug Mode** 진입 (hoist 모드 필수 — 내장 컨트롤러 OFF)"

Debug Mode 진입 시 motion_switcher / sport python3 등 daemon 들이 정지 또는 rt/lowcmd 발행 중단 → 우리 publisher 단독 운영 → 진동 없음.

**검증 후**: G1 init (start → A) 무진동 통과 확인 ✅.

**참고**: `g1_dex_protocol_v...` daemon 들은 Debug Mode 에서도 rt/dex3/{l,r}/cmd 를 listen + state publish 함 (DEX3 모터 자체는 본체 main controller 의 별도 protocol 으로 제어). 우리 DEX3 cmd publish 는 정상 동작.

### 2.4 A 누른 후 팔 떨어졌다 튀어오름 — warmup GIL 경합 (해결됨)

**증상**: G1 init 완료 후 (A 직후) 팔이 잠시 floppy 처지다가 튀어오름.

**진단**:
- 로그 분석: `[PyTorchDP] warmup (5 iters) first=6248ms last=4011ms final_stable=+64ms`.
- 단독 측정 181ms 였던 warmup 이 4011ms — 모든 11개 스레드 (G1 sub/pub/obs, Dex3 sub/pub, Camera×3, DP_SLOW/FAST, Monitor, main) 동시 가동 상태에서 측정됨.
- DiT 의 수백 개 CUDA kernel launch 가 GIL 경합으로 직렬화 → 추론 4초.
- 그 4초 동안 `G1_29_ArmController.publish_thread` 도 GIL 못 잡아 250Hz 명령 발행 끊김.
- G1 firmware watchdog 발동 → motor floppy → 팔 처짐.
- publish 재개 → motor 가 default_dof_pos 로 명령받아 빠르게 복귀 → 튀어오름.

**해결 (commit `e6854a5`)**:
- `jetson_deploy.py main()` 에서 `backend.warmup()` 을 `_make_backend()` 직후, **G1ControlThread.start() 이전**에 호출. 이 시점엔 robot thread 미가동, CUDA cold-start 가 단독으로 CPU 점유 → warmup 빠르게 끝 + 모터에 영향 없음.
- `backends/pytorch_dp.py` 에 `_warmed_up` 플래그 추가 — `DPInferenceThread.run()` 의 중복 호출 방지.
- `--obs-hz` 기본값 300Hz → 100Hz (DP 10Hz 추론엔 100Hz 충분, GIL 부담 1/3).

### 2.5 RealSense USB 재인식 간헐 실패 (회피 가능)

**증상**: 연속 실행 시 wrist_l 가 종종 `No device connected` 또는 `Couldn't resolve requests` 로 pipeline.start() 실패.

**진단**:
- 호스트 v4l2 / lsusb 에선 정상 검출. pyrealsense2 컨테이너 안에서 enumerate 도 OK.
- 그러나 pipeline.start() 가 17초 hang 후 timeout.
- 컨테이너 재시작 (exit + bash run.sh) 시 회복.
- → librealsense 의 컨테이너 내 state 가 이전 실행의 핸들을 깨끗이 release 못 해 일어나는 듯.

**임시 해결**: 컨테이너 재시작.

**근본 해결** (Phase 4 후속): TBD — librealsense 버전 업, USB 허브 power 분리, 또는 명시적 device.hardware_reset() 도입 검토.

### 2.6 폴링 도입 후 잔여 GIL 부담 (관찰)

DP only 178.7ms 대비 모든 워커 가동 시 약 +85ms (262.7ms). 폴링이 callback 만큼 줄이지 못한 잔여 GIL 부담 추정:
- DDS Read() C 바인딩 내부 GIL hold (브리프하지만 100Hz × N 스레드 누적)
- numpy / cv2 / 채널 호출의 짧은 GIL hold
- Python 인터프리터 스레드 스위치 오버헤드

→ §2.7 (DP 별도 process 분리) 로 해결.

### 2.7 DP inference 를 별도 process 로 분리 (해결됨)

**증상**: §2.6 의 잔여 부담 (~+85ms) 외에도, 단일 process 안에서 11개 thread (G1 sub/pub/obs, Dex3 sub/pub, Camera×3, DP_SLOW/FAST, Monitor, main) 가 GIL 경쟁 시 DP 추론이 단독 측정의 ~20× 까지 폭증 가능. 데스크탑 (`G1_Teleop_Datacollection`) 은 2-터미널 (`run_worker` + `evaluate_dp`) 구조로 OS process 가 분리되어 있어 자연스럽게 GIL 격리.

**해결**: DP inference 를 `multiprocessing.Process` (`spawn` context) 로 분리.
- `threads/dp_inference_proc.py` — subprocess entry point. backend 로드 + `DPInferenceThread` 가동.
- `threads/shared_mp.py` — `multiprocessing.shared_memory` 기반 공유 객체 (`MPRobotState`, `MPFrameSnap`, `MPSharedAction`, `MPDPStats`). Main 의 G1/Dex3/Camera thread 와 DP subprocess 가 동일 shared memory view 로 obs/action 교환. 동기화는 `multiprocessing.Lock`.
- `jetson_deploy.py` — `MPSharedBundle.create()` → `ctx.Process(target=run_dp_inference_subprocess, ...)` 로 spawn.

**결과**: GIL 완전 격리. DP 추론 198-208ms 안정 (단독 측정 +20-30ms, 거의 무부담).

### 2.8 freeze 진단 인프라 (예방 + 사후 분석)

운영 중 발생할 수 있는 hang/freeze 의 즉시 감지 + 사후 분석 위해 다음 도구를 코드에 포함:

| 컴포넌트 | 역할 |
|---|---|
| `MPDPStats` heartbeat | DP_SLOW / DP_FAST 가 각자 iter 끝마다 `perf_counter_ns` 를 shared memory 에 기록. Main 의 monitor thread 가 polling 으로 어느 thread 가 stale 한지 분리 진단. |
| watchdog (`jetson_deploy.py:_monitor_thread`) | `SharedAction.action_ts` 가 4초 이상 변하지 않으면 freeze 로 판정 → `events.request_emergency()` 자동 발동 → `damp_to_release` 안전 정지. |
| `faulthandler` + SIGUSR1 | DP subprocess 가 `faulthandler.register(SIGUSR1, all_threads=True)`. watchdog 가 freeze 감지하면 SIGUSR1 송신 → 모든 thread 의 Python stack 이 stderr 로 dump. 사후 stuck location 확인. |
| `[DP/RTC]`/`[DP/MEM]`/`[DP/STALL-SPIKE]` print | subprocess 안 진단 로그를 stdout 직접 flush (logger 우회). main 의 tee 가 `deploy.log` 캡처. |
| STALL 60s 윈도우 | `_do_inference_rtc` 의 chunk margin 가 0 인 cycle (STALL) 을 deque 에 기록, 60s 안 4회 이상이면 `[DP/STALL-SPIKE]` 사전 warning (5s throttle). |

이 인프라가 §2.9 의 root cause 진단을 가능하게 했다.

### 2.9 logger.exception 의 mp.Queue deadlock (해결됨)

**증상**: §2.7 적용 후 deploy 가 일정 시간 (~4분) 정상 동작 후 freeze. watchdog 가 emergency 발동 후 stack dump 분석.

**진단 (SIGUSR1 stack dump)**: DP_SLOW thread 가 `logger.exception` 안의 `logging_mp.QueueHandler.emit` → `multiprocessing.queues.Queue.put` → `connection._send` 에서 stuck. mp.Queue 의 underlying pipe buffer 가 full 이라 `put_nowait` 도 block.

**원인 chain**:
1. DP_SLOW 의 `_do_inference_rtc` 안에서 어떤 cycle 에 exception raise (당시엔 원인 불명, §2.10 에서 확정).
2. `try/except` 가 잡고 `logger.exception(...)` 호출.
3. `logging_mp` 의 QueueHandler 가 mp.Queue 에 LogRecord enqueue. main process 측 reader 가 backed up (또는 부재).
4. 누적되어 underlying pipe buffer full → 다음 `put` 이 block.
5. DP_SLOW 가 영구 wait → `action_ts` 정체 → watchdog freeze.

**해결**: DP subprocess 안의 모든 `logger.*` 호출을 `_print_flush` (stdout 직접 flush) 로 교체. logging_mp 자체를 DP subprocess 측에서 사용 안 함.
- `threads/dp_inference.py`, `threads/dp_inference_proc.py`, `backends/pytorch_dp.py` 에 `_print_flush` 헬퍼.
- main process 의 `tee /workspace/logs/deploy.log` 가 모든 출력 캡처.

deadlock 해결 후 freeze 시점이 immediate (첫 cycle) 으로 옮겨짐 — §2.10 의 진짜 원인 노출.

### 2.10 진짜 root cause — scipy `_not_a_knot` odd-degree 제약 (해결됨) ⭐

**증상**: §2.9 fix 후 deploy 시작 직후 `[DP_SLOW] inference exception` 라인이 stdout 으로 매 cycle 출력. 일부 cycle 만 성공 (T 값 따라) 해 동작은 어느 정도 유지되지만 STALL 누적.

**Traceback (전부 가시화됨)**:
```
[DP_SLOW] inference exception: ValueError: Odd degree for now only. Got 4.
  threads/dp_inference.py:_slow_loop
    → _do_inference_rtc
      → _upsample (line 71)
        → scipy.interpolate.make_interp_spline
          → _not_a_knot
```

**원인**: `_upsample` 의 spline order 계산:
```python
order = min(k, T - 1)   # k=5 for arm
```
RTC 의 `lag_native` trim 으로 `arm_n = arm[lag_native:]` 의 길이 T 가 5 로 떨어지면 `order = min(5, 4) = 4`. **scipy `make_interp_spline` 의 `_not_a_knot` boundary 는 odd degree (1, 3, 5) 만 지원** — `ValueError: "Odd degree for now only. Got 4"` raise.

매 cycle 의 lag_native 값 (DDIM scheduler + obs ts 의 미세 차이) 에 따라 T 가 짝수 order 떨어지는 일이 빈번 → exception 매 cycle → primary buffer 갱신 실패 → FAST 가 stale buffer 다 pop → watchdog freeze.

이 exception 이 모든 라운드 freeze 의 진짜 원인이었음. §2.9 의 logger deadlock 은 이 exception 처리 흐름이 트리거 한 secondary effect.

**해결 (한 줄)**:
```python
order = min(k, T - 1)
if order % 2 == 0:
    order = max(1, order - 1)
```

**검증**: 1000+ cycle 운영 (~3분 20초) 동안 STALL 0건 / exception 0건 / freeze 0건. infer 196-208ms 일정.

---

## 3. 현재 적용된 설정 (운용 표준)

`jetson_deploy.py` 권장 명령:
```bash
python3 jetson_deploy.py \
    --backend pytorch \
    --ckpt /workspace/ckpts/<your_dp.ckpt> \
    --chunking-mode soft_rtc \
    --exec-frac 0.2 \
    --slow-hz 10 --fast-hz 60 \
    --action-method tem --decay 0.3 --window-size 5 \
    --mode teleop \
    --lag-log-every 10 --monitor-hz 0.5 \
    2>&1 | tee /workspace/logs/deploy.log
```

운용 표준 default (CLI 미지정 시 적용):
| 인자 | 값 | 근거 |
|---|---|---|
| `--obs-hz` | 100 | DP 10Hz 추론, GIL 부담 1/3 |
| `--cmd-hz` | 60 | fast-hz 와 동일, arm 제어 |
| `--hand-hz` | 100 | Dex3 cmd publish (데스크탑 동등) |
| `--chunking-mode` | `soft_rtc` | 추론 > slow_period 라 legacy 면 누적 |
| `--exec-frac` | 0.2 | 추론 263ms = 16 samples 기준 마진 9 samples |
| `--num-inference-steps` | 8 | DDIM subsample, 학습 100 step |
| `--smooth-alpha` | 1.0 | EMA off. 첫 운용은 그대로, jerk 보이면 0.7 시도 |
| `PyTorchDPBackend.warmup_iters` | 5 | first 호출 시 cold-start 흡수 |
| `G1 obs_rate` | 100Hz | 데스크탑 500Hz 대비 감속, init_pos 신선도는 drain pattern + freshen Read 로 보장 |
| `Dex3 sub_hz` | 100Hz | callback → 폴링 전환 (Phase 4 핵심 fix) |

---

## 4. 운용 전 체크리스트 (실 deploy 직전)

- [ ] G1 호이스트 현수 + 전원 ON + 안전 거리 확보
- [ ] **G1 리모컨 `L2+R2 → L2+A` 로 Debug Mode 진입**
- [ ] RealSense 3대 USB 가 Jetson 에 견고히 연결 (각각 USB3 포트, 가급적 분산)
- [ ] 학습 ckpt 가 `/home/unitree/g1_dp_jetson_ws/ckpts/` 에 존재
- [ ] `bash docker/run.sh` 로 새 컨테이너 진입 (이전 컨테이너 잔재 회피)
- [ ] 컨테이너 안에서:
  - [ ] `python3 docker/smoke_test.py` 통과 (~36 OK)
  - [ ] `cyclonedds ps | grep -E "motion_switcher|python3.*1025"` 결과 비어있음 (Debug Mode 검증)
  - [ ] `python3 -c "import pyrealsense2 as rs; print(len(list(rs.context().query_devices())))"` 가 `3` 출력
- [ ] (선택) `python3 tools/check_lowcmd_publishers.py` — Debug Mode 면 0건 출력

---

## 5. 운용 중 모니터링 포인트

`[MON]` 1Hz 또는 `--monitor-hz 0.5` 출력에서 확인:

| 지표 | 정상 | 비정상 |
|---|---|---|
| `arm_q → tgt` 차이 (`\|Δ_arm\|`) | 0.01~0.2 rad | >0.5 rad 점프 = 모델 폭주 가능 |
| `\|Δ_hand\|` | 0.01~0.3 rad (grasp 시 0.5~1) | NaN / >2 rad |
| `obs_age body/hand` | <20 ms | >100 ms = DDS 끊김 |
| `cam ego/wrist_l/wrist_r` | 54~60 Hz 안정 | <30 Hz 또는 0 Hz |
| `[DP/RTC] #N` | 추론 시작 후 ~3-4Hz 증가 | 0 유지 = warmup 실패 |
| `lag_avg/max` | avg≈260ms, max<400ms | max>500ms 자주 |
| `⚠️STALL` 출현 | 0건 | 1건이라도 → `--exec-frac` 더 낮춤 |

비상 정지: `q` (deploy off, 안전), `e` (emergency damp), `Ctrl-C` (전체 종료 + damp_to_release 2.5s).

---

## 6. 미해결 / 후속

- [x] ~~**추론 시간 잔여 폴링 부담 (~85ms)** 줄이기 — DP inference 를 별도 process 로 분리~~ → §2.7 적용 완료.
- [x] ~~**freeze 진짜 원인 추적**~~ → §2.10 의 scipy odd-degree 로 확정, fix 적용.
- [ ] **TRT 백엔드 실 변환** (`backends/trt_export.py` ONNX export + trtexec). DiT 의 vision encoder + Transformer 를 FP16 TRT 로 → 추론 ~50-80ms 기대.
- [ ] **장기 운영 검증** (30분+ 연속) — 현재 1000+ cycle (~3분 20초) 까지 안정 확인.
- [ ] **실 task 정확도 검증** — yellow drink pick 성공률, 모션 부드러움.
- [ ] **camera USB 재인식** root-cause (librealsense state 또는 hub power).
- [ ] **soft_rtc blend_curve exp vs linear** 비교 후 확정.
- [ ] **카메라 60Hz drop 5-8%** USB 대역폭/encoder load 검토.
- [ ] **semaphore leak (1개)** — `resource_tracker` 의 cosmetic 경고. 종료 흐름에 영향 없음.

---

## 7. 핵심 학습

1. **DDS callback 은 Jetson 에서 위험** — Python callback 이 GIL 잡으면 CUDA kernel launch 가 직렬화. Sub 는 폴링 패턴 (`Init()` + `Read()` 폴링) 이 표준.
2. **폴링 시 큐 drain → 최신만 처리** 가 필수 — 단순 Read 1회 패턴은 큐 누적 시 buffer 가 stale.
3. **G1 sport mode 가 rt/lowcmd 발행** — 외부 publisher 와 충돌. Debug Mode 진입 필수.
4. **GPU-heavy 초기화 (warmup) 는 robot thread 가동 *전* 에 끝내야 안전** — G1 watchdog 회피.
5. **DPBackend Protocol 추상화 가 옳았음** — PyTorch / TRT 백엔드 교체가 깔끔.
6. **사실 기반 측정** 이 추측보다 빠르다 — 추측을 측정으로 검증 (callback vs 폴링, DiT vs UNet, polling rate 별 timing) 한 흐름이 모든 의사결정의 핵심.
7. **DP inference 는 multiprocessing.Process 분리** — Jetson 환경에서 단일 process 의 thread-level 격리만으론 GIL 부담 회피 불가. OS process 분리 + `multiprocessing.shared_memory` 가 표준.
8. **subprocess 안 logger 사용 회피** — `logging_mp` 의 QueueHandler 는 mp.Queue.put 안에서 block 위험. subprocess 진단 로그는 `print(flush=True)` 직접 출력 + main 의 tee 캡처.
9. **장시간 운영 hang 진단의 핵심 도구**: heartbeat shared memory + watchdog + `faulthandler.register(SIGUSR1, all_threads=True)`. SIGUSR1 으로 모든 thread 의 Python stack 을 freeze 시점에 dump 가능 → 사후 원인 분석.
10. **scipy `make_interp_spline` 의 `_not_a_knot` boundary 는 odd degree 만 지원** — spline order 계산 시 짝수 회피. 작은 detail 이지만 receding-horizon RTC 의 lag trim 과 결합하면 매 cycle exception 발생 → freeze 의 root cause.
