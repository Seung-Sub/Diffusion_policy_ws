# g1_dp_jetson/quant_exp — 양자화 실험 (Jetson 도커)

> 본 폴더는 **G1 Jetson Orin NX 도커 안에서** Diffusion Policy 의 양자화 버전(PTQ, AgileDP)을 FP32 와 비교 측정하기 위한 실험 코드 모음입니다.
> **원본 `jetson_deploy.py` 와 `backends/` 는 일절 수정하지 않습니다.** 양자화 실험을 끝낸 뒤 이 폴더만 안 쓰면 production 파이프라인은 원본 그대로입니다.

---

## 목표

`U-Net` / `DiT` 각각의 denoising 백본에 대해 다음 **3가지 버전**을 같은 Jetson 환경(JetPack 5.1.1 / TensorRT 8.5.2.2 / CUDA 11.4 / Orin)에서 비교:

| 버전 | 구현 클래스 (PyTorch) | TRT 표현 |
|---|---|---|
| **FP32** | 원본 policy (workspace.ema_model) | TRT FP32 engine |
| **PTQ** | `QuantModel` (W8A8 naive PTQ) | TRT INT8 engine (Explicit Precision via QDQ in ONNX) |
| **AgileDP** | `QuantModelLoRATaDA_org` (TaDA + LoRA + delta0) | TRT INT8 engine (Explicit Precision, LoRA-folded weight + QDQ) |

비교 지표 (각 6 조합):
- **Inference latency**: `policy.predict_action(obs)` 한 번(=DDIM N step + obs encoder + normalize) 의 wall-clock 시간. warmup 후 **10회 반복 mean ± std**.
- **Denoising-model parameter size**: `policy.model`(=ConditionalUnet1D / TransformerForDiffusion) 의 *파라미터* 바이트 — *양자화 인식형* (QuantModule의 weight 는 1byte/elem, 그 외 native dtype). VRAM peak 아님.

---

## Jetson 환경 (사실 검증 — 도커 내부)

| 항목 | 값 |
|---|---|
| OS | Ubuntu 20.04.6 LTS, aarch64, L4T R35.3.1 (= JetPack 5.1.1) |
| GPU | Orin, compute capability 8.7 |
| Unified VRAM | 15.03 GB |
| Python | 3.8.10 |
| PyTorch | 2.0.0+nv23.05 |
| CUDA | 11.4 |
| TensorRT (Python binding) | 8.5.2.2 |
| trtexec CLI | `/usr/src/tensorrt/bin/trtexec` (PATH 추가 필요 — `run_in_docker.sh` 가 자동 추가) |
| libnvinfer | 8.5.2 |
| 도커 이미지 | `g1-dp-jetson:latest` (12.3GB) |
| 호스트 mount | `/home/unitree/g1_dp_jetson_ws` → `/workspace` |

---

## 폴더 구조

```
g1_dp_jetson/quant_exp/
├── README.md                  ← 본 문서
├── __init__.py                ← (빈 파일, package 표시)
├── pytorch_quant_dp.py        ← PyTorchQuantDPBackend (DPBackend Protocol 호환, fp32/ptq/agile 통합 로더)
├── measure_all_jetson.py      ← Phase 1: PyTorch baseline 6 조합 latency + 파라미터 size 측정
├── run_in_docker.sh           ← 비대화식 docker run helper (run.sh 동등 옵션, -it 제외)
├── trt_export_quant.py        ← Phase 2~4: FP32/PTQ/AgileDP → ONNX(QDQ) → trtexec → engine  (TBD)
├── trt_quant_dp.py            ← Phase 5: TRT 런타임 backend (DDIM loop + encoder/UNet engines) (TBD)
└── measure_all_trt_jetson.py  ← Phase 5: TRT 6 조합 측정 (TBD)
```

호스트 path 매핑 (도커 안):
- `/workspace/g1_dp_jetson/quant_exp/`
- `/workspace/diffusion_policy/quant/` (PTQ/Agile ckpt, calib_data, quant_layer/model 코드)
- `/workspace/ckpts/` (FP32 base ckpt 두 개)
- `/workspace/logs/quant_bench/` (측정 결과 csv/md 저장 위치)

---

## 실행 방법

### Phase 1: PyTorch baseline (FP32/PTQ/AgileDP × UNet/DiT 6 조합)

Jetson 호스트에서 (SSH 접속 후):
```bash
cd /home/unitree/g1_dp_jetson_ws/g1_dp_jetson/quant_exp
./run_in_docker.sh python3 -m quant_exp.measure_all_jetson --n-runs 10 --n-warmup 2
```

결과:
- stdout 의 요약 테이블
- `/home/unitree/g1_dp_jetson_ws/logs/quant_bench/pytorch_baseline_jetson.csv`
- `/home/unitree/g1_dp_jetson_ws/logs/quant_bench/pytorch_baseline_jetson.md`

옵션:
- 일부만: `--models unet --versions fp32 ptq` 처럼 부분 선택
- 출력 위치 변경: `--out-dir /workspace/.../where`

### Phase 2~5: TRT 빌드 + 측정 (예정)

```bash
# (1) FP32/PTQ/AgileDP × UNet/DiT 6개 engine 빌드 (Phase 2~4)
./run_in_docker.sh python3 -m quant_exp.trt_export_quant --all --out-dir /workspace/ckpts/trt
# (2) TRT 런타임으로 6 조합 측정 (Phase 5)
./run_in_docker.sh python3 -m quant_exp.measure_all_trt_jetson --n-runs 10
```

---

## 양자화 적용 절차 (검증된 사실)

### PTQ 로딩 (`QuantModel`)
```python
from quant.quant_model import QuantModel
qm = QuantModel(policy.model, W_PARAMS, A_PARAMS, need_init=False)
sd = torch.load(ptq_ckpt, map_location="cpu")
sd_strip = {(k[4:] if k.startswith("net.") else k): v for k, v in sd.items()}
policy.model.load_state_dict(sd_strip, strict=False)   # miss=0, unexp=0
qm.set_quant_state(weight_quant=True, act_quant=True)
```

### AgileDP 로딩 (`QuantModelLoRATaDA_org`)
```python
class _NetWrapper(nn.Module):
    def __init__(self, net): super().__init__(); self.net = net
    def forward(self, *a, **kw): return self.net(*a, **kw)

# AgileDP 저장은 policy.model = QuantModelLoRATaDA_org(NetWrapper(diffusion_model)) 구조
# state_dict 키 prefix: 'model.model.net.*' (3중) + 'obs_encoder.*'/'normalizer.*' (top-level)
wrapped = _NetWrapper(policy.model)
qw = QuantModelLoRATaDA_org(wrapped, W_PARAMS, A_PARAMS, num_steps=100)
policy.model = qw
policy.to(DEVICE)
qw.set_quant_state(True, True)
# dummy predict_action 1회 → quantizer.delta lazy 초기화 (scalar → per-channel)
backend._dummy_predict_for_init()
sd_ag = torch.load(agile_ckpt, map_location="cpu")
policy.load_state_dict(sd_ag, strict=False)   # miss=0, unexp=0
policy.to(DEVICE)
```

### AgileDP forward signature 우회 (UNet kwargs / DiT positional)
원본 `QuantModelLoRATaDA_org.forward(x, t, global_cond=None, **kw)` 는 DiT 의 `model(traj, t, cond)` positional 호출에서 `cond` 가 `global_cond` 슬롯에 잘못 들어감 → 본 모듈 import 시 `adapted_forward(x, t, *args, **kwargs)` 패스스루로 *프로세스 한정* monkey-patch. `quant_model.py` 본체는 미접촉. TRT 빌드 머신에서도 동일 우회 적용 필요.

---

## TRT 빌드 설계 (Phase 2~4 예정)

### 방식: Explicit Precision (QDQ in ONNX)
PTQ/AgileDP 의 사용자 정의 weight quantizer scale 을 ONNX 의 `QuantizeLinear`/`DequantizeLinear` 노드로 명시 embed → `trtexec --int8 --precisionConstraints=obey` (또는 Python TRT API + setFlag(INT8) + setStrictTypeConstraints) 로 빌드. TRT 가 내장 calibration 하지 않고 우리가 준 scale 을 *그대로 사용*.

### 단계
| Phase | 내용 |
|---|---|
| 2 | FP32 → ONNX → FP32(또는 FP16) engine (TRT 파이프라인 자체 검증) |
| 3 | PTQ → QDQ ONNX (각 QuantModule 의 weight/act delta·zero_point embed) → INT8 engine |
| 4 | AgileDP → QDQ ONNX + LoRA-fused weight (`w_eff = w + B@A` 를 그래프에 미리 합쳐 양자화) → INT8 engine. *TaDA(t-conditional act scale)* 는 1차 구현에선 고정 scale (학습 시 중간 timestep 의 값) 로 baking; 동적 scale 은 향후 plugin 또는 multi-engine 으로 확장. |
| 5 | encoder/diffusion engine + DDIM Python loop 통합 런타임 + 측정 entry |

### 빌드 시 산출물 (예상)
```
/workspace/ckpts/trt/<model>_<version>/
├── vision_encoder.engine        (단일 모달 — encoder forward 분리)
├── diffusion.engine             (UNet 또는 Transformer noise predictor)
├── meta.json                    (n_obs_steps, n_action_steps, obs_hw, scheduler config, normalizer stats)
└── build_info.json              (TRT version, flags, INT8/FP16, calib source 등)
```

---

## 알려진 제약 / 주의

1. **PyTorch 시뮬에서 quant 가 FP32 보다 느림** — fake-quant 비용 때문. TRT INT8 빌드 후 측정해야 *진짜* 가속이 보임.
2. **AgileDP TaDA dynamic act-scale** 는 TRT explicit precision 에서 1차 구현에선 고정값으로 baking (학습 timestep 의 중간값 또는 평균). 동적 scaling 필요 시 추가 작업.
3. **AgileDP LoRA** 는 inference 시 `w_eff = w + B@A` 로 한 번만 계산하면 되므로 ONNX export 전에 weight 에 합치는 게 효율적 (graph 단순화 + TRT 가 한 conv 로 보고 양자화).
4. TRT 8.5.2.2 (JetPack 5.1.1) 는 explicit precision INT8 지원 — 단 일부 op 는 INT8 미지원이라 자동 fallback.
5. 데스크탑 (5080) 측정과 Jetson Orin 측정은 GPU 자체 차이로 latency 절대값이 8~15× 다름 — *상대 비교*만 의미. 비교는 같은 Jetson 내에서 6 조합으로.

---

## 변경 사항 추적

이 폴더 추가로 인한 *production 영향 0*:
- `g1_dp_jetson/backends/*` 미수정 (FP32 deploy 원본 그대로)
- `g1_dp_jetson/jetson_deploy.py` 미수정
- `/workspace/diffusion_policy/quant/*` 의 `quant_layer.py` / `quant_model.py` 본체 미수정 — monkey-patch 는 `pytorch_quant_dp.py` 안에서만 효력
- `quant_exp/` 폴더 안 모든 산출물만 새로 추가
