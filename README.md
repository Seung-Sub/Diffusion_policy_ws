# Diffusion Policy — G1 Humanoid Quantization Workspace

본 워크스페이스는 Unitree **G1 humanoid** 에서 [Diffusion Policy](https://github.com/real-stanford/diffusion_policy) (DP) 를 양자화(Quantization)해 Jetson 에서 실시간 동작시키기 위한 실험 코드와 결과를 정리한 것입니다. 학습 알고리즘 (Naive PTQ, AgileDP) 부터 Jetson 상의 TensorRT INT8 deploy + 측정까지의 전체 파이프라인이 포함됩니다.

---

## 0. 결론 (요약)

Jetson Orin NX (JetPack 5.1.1, TRT 8.5.2.2) 에서 G1 의 yellow_drink task ep390 ckpt 측정. `policy.predict_action(obs)` 의 mean ± std (10회).

| Model | Version | PyTorch FP32 | PyTorch fake-quant | **TRT INT8** | vs FP32 | engine (MB) |
|---|---|---|---|---|---|---|
| **U-Net** | FP32      | **809.6 ± 0.4 ms** | — | — | 1.00× | — |
| U-Net     | PTQ       | — | 4590.7 ± 0.6 ms | **95.4 ± 0.2 ms** | **8.5× faster** | 343.4 |
| U-Net     | AgileDP   | — | 6034.4 ± 1.1 ms | **94.3 ± 0.3 ms** | **8.6× faster** | 343.6 |
| **DiT**   | FP32      | **339.6 ± 0.3 ms** | — | — | 1.00× | — |
| DiT       | PTQ       | — | 1443.1 ± 2.3 ms | **124.0 ± 0.3 ms** | **2.7× faster** | 21.2 |
| DiT       | AgileDP   | — | 1882.6 ± 1.2 ms | **122.9 ± 0.2 ms** | **2.8× faster** | 21.5 |

`results/results_combined.md` 에 더 상세한 사이즈 / param 비교 포함.

핵심 관찰:
- **PyTorch fake-quant 는 FP32 보다 느림** (UNet 5.7×↓, DiT 4.3×↓) — 모든 layer 의 quant↔dequant 산술 시뮬레이션 비용. 사이즈 감소만 의미 있음.
- **TRT INT8 deploy 가 가속의 본질** — PyTorch quant ↔ TRT INT8 사이 latency 12~64×.
- **UNet 의 가속률이 더 큼** (8.5× vs DiT 2.7×) — UNet 의 거의 모든 layer 가 Conv1d/Linear (INT8 가능). DiT 는 16 개 `MultiheadAttention` 이 FP32 fallback (학습 시 양자화 정책 + TRT 8.5 의 일부 op 제약).

---

## 1. 폴더 구조

```
Diffusion_policy_ws/
├── README.md                  ← 본 문서 (전체 일대기 + 사용법)
├── diffusion_policy/          ← DP 학습 코드 (원본 fork)
│   ├── quant/                 ← Quantization 알고리즘 (PTQ / AgileDP) + calibration
│   │   ├── quant_layer.py     ← UniformAffineQuantizer, QuantModule, QuantModuleLoRATaDA_org, ...
│   │   ├── quant_model.py     ← QuantModel (PTQ), QuantModelLoRATaDA_org (AgileDP wrapper)
│   │   ├── quant_dataset.py   ← DiffusionInputDataset (UNet/DiT 양쪽 cond shape 지원)
│   │   ├── calib/             ← 캘리브레이션 input 수집 (forward_pre_hook + monkey-patch)
│   │   ├── tools/             ← PTQ / AgileDP 학습 스크립트
│   │   └── bench/             ← 데스크탑 측정 entry
│   ├── diffusion_policy/      ← DP 본체 (정책/모델/데이터셋/스케줄러)
│   └── ... (cfg, scripts, …)
├── g1_dp_jetson/              ← Jetson deploy 코드
│   ├── jetson_deploy.py       ← 메인 entry (원본 미접촉)
│   ├── backends/              ← DPBackend Protocol + PyTorch 백엔드 (원본 미접촉)
│   ├── docker/                ← Dockerfile + run.sh (원본 미접촉)
│   └── quant_exp/             ← 본 실험 추가 코드 (모든 quant deploy/측정)
│       ├── pytorch_quant_dp.py    ← PyTorchQuantDPBackend (FP32/PTQ/Agile 통합 로더)
│       ├── trt_export_quant.py    ← FP32/PTQ/AgileDP → ONNX(QDQ) → trtexec INT8 engine
│       ├── trt_quant_dp.py        ← TRTRuntimeBackend (TRT engine + Python encoder + DDIM loop)
│       ├── measure_all_jetson.py  ← PyTorch baseline 6 조합 측정
│       ├── measure_all_trt_jetson.py  ← TRT INT8 4 조합 측정
│       ├── run_in_docker.sh       ← 비대화식 docker run helper
│       └── README.md
└── results/                   ← Jetson 측정 산출물 (csv + md)
    ├── pytorch_baseline_jetson.{csv,md}    ← Phase 1
    ├── pytorch_baseline_agile_only.csv     ← Phase 1 (Agile 별도 fix 후)
    ├── trt_int8_jetson.{csv,md}            ← Phase 5
    └── results_combined.md                  ← 6 + 4 조합 통합 표
```

**보존 원칙 (실험 전체에 걸쳐)**: 원본 DP 학습 코드, `g1_dp_jetson/backends/`, `g1_dp_jetson/jetson_deploy.py`, `diffusion_policy/quant/quant_layer.py` / `quant_model.py` **본체는 일절 수정하지 않았습니다**. 모든 변경은 `quant_exp/` 안에 한정되며 monkey-patch 도 모듈 import 시점에만 효력이 있습니다. 따라서 본 폴더 안 코드를 안 쓰면 원본 production 파이프라인은 그대로 동작합니다.

> **별도 배포 필요한 파일**: 학습된 base ckpt (.ckpt), Quant state_dict (.pth), calibration data, TensorRT engine (.engine) 은 사이즈 문제로 본 repo 에 포함되지 않습니다. `.gitignore` 참고. 사용 시 사용자 본인의 학습 산출물 또는 별도 배포 채널의 ckpt 를 같은 경로에 두고 진행하세요.

---

## 2. Quantization 알고리즘 (학습 측, `diffusion_policy/quant/`)

DP 의 denoising 네트워크 (U-Net = `ConditionalUnet1D`, DiT = `TransformerForDiffusion`) 의 모든 `Conv1d`/`Linear` 를 `QuantModule` 변형으로 in-place refactor. 두 가지 방식:

### 2.1 Naive PTQ (Post-Training Quantization)
- `QuantModel` 이 모듈 트리를 재귀 탐색해 `nn.Conv1d`/`nn.Linear` → `QuantModule` 으로 교체 (`nn.MultiheadAttention` → `QuantMultiheadAttention`)
- 각 layer 에 `UniformAffineQuantizer` 두 개 (weight, activation) 부착
- weight 와 activation 의 (min, max) 통계를 calibration data 로 결정 → static fake-quant
- W=8bit per-channel, A=8bit per-tensor (asymmetric)
- 저장 형식: `state_dict` (각 quantizer 의 `delta`, `zero_point` 포함)

### 2.2 AgileDP (TaDA + LoRA, `QuantModuleLoRATaDA_org`)
- PTQ 의 위에 추가:
  - **LoRA** (rank r=64) 가 weight 에 더해짐 (`w_eff = w + B@A`)
  - **TaDA** (Timestep-aware Dynamic Adaptation): activation scale 을 timestep 의 함수로 만듦. `s_t = t_scaler(t/(N-1))` (작은 MLP), forward 안에서 `x_scaled = x * s_t` → `delta0` 으로 양자화 → `x / s_t` 로 복원. **forward 마다 zero_point=0 강제** → activation 은 사실상 symmetric.
- 학습 시 LoRA + TaDA 파라미터만 trainable, base weight 는 frozen.

### 2.3 Calibration data
- `quant/calib/collect_input_4_calib.py` 가 `forward_pre_hook` + global var monkey-patch 로 PTQ 학습용 input snapshot 수집
- 결과는 `DiffusionInputDataset` (3D `(batch, time, dim)` 또는 4D 양쪽 cond shape 지원)

---

## 3. Jetson TRT Deploy (실험 측, `g1_dp_jetson/quant_exp/`)

DP 의 양자화된 모델을 Jetson Orin NX (JetPack 5.1.1 / TRT 8.5.2.2 / CUDA 11.4) 에서 *실제로* 빠르게 돌리기 위한 deploy 코드와 측정 entry. 모든 동작은 docker 컨테이너 안 (`g1-dp-jetson:latest`, base `dustynv/l4t-pytorch:r35.3.1`).

### 3.1 PyTorchQuantDPBackend (`pytorch_quant_dp.py`)

DPBackend Protocol 호환. `quant_kind` 인자로 FP32 / PTQ / AgileDP 3가지를 한 클래스가 처리:

- **FP32**: base ckpt → workspace → ema_model
- **PTQ**: base ckpt → `QuantModel(policy.model, W_PARAMS, A_PARAMS, need_init=False)` → state_dict 의 `net.` prefix strip 후 load
- **AgileDP**: base ckpt → `policy.model = QuantModelLoRATaDA_org(NetWrapper(policy.model))` → `set_quant_state(True,True)` → **dummy `predict_action` 1회 실행 (per-channel delta lazy init trigger)** → state_dict load

추가로 monkey-patch 한 가지: `QuantModelLoRATaDA_org.forward(x, t, global_cond=None, **kw)` 가 DiT 의 positional `cond` 호출에서 cond 슬롯이 잘못 바인딩되는 버그 → `adapted_forward(x, t, *args, **kwargs)` 패스스루로 *프로세스 한정* 우회. `quant_model.py` 본체는 미접촉.

### 3.2 trt_export_quant.py — ONNX QDQ + TRT INT8 빌드

UNet/DiT × PTQ/AgileDP 4 조합의 diffusion network 만 ONNX 로 export → TRT INT8 engine 빌드. encoder/normalizer 는 PyTorch FP32 유지 (양자화 대상 아님).

핵심 단계:
1. `PyTorchQuantDPBackend` 로 양자화된 policy 로드 (학습된 delta/zero_point 확보)
2. **Asymmetric → Symmetric 변환** (deploy-time):
   - Weight: `δ_sym[c] = max(|w_eff[c]|) / 127`, zp=0, signed int8 [-128, 127] per-channel
   - Activation: `δ_sym = max(zp, 255-zp) * δ_asym / 127`, zp=0
   - AgileDP 의 TaDA scale: `t_middle = N/2` 의 `s_t` 1회 평가해 fixed scale `δ0/s_t` 로 baking
3. `QuantModule.forward` (또는 `QuantModuleLoRATaDA_org.forward`) 를 *export-only* forward 로 **per-instance monkey-patch** (원본 quant_layer.py 미수정):
   - `torch.fake_quantize_per_channel_affine` / `_per_tensor_affine` 사용
   - AgileDP 의 경우 forward 전에 `m.weight.data` 를 LoRA-folded w_eff 로 in-place 교체 (`register_buffer` 사용 시 ONNX 가 inline attribute 화하는 문제 회피)
4. `torch.onnx.export(opset=15, do_constant_folding=True)` — opset 17 의 `LayerNormalization` op 가 TRT 8.5.2.2 에서 native 미지원이라 15 로 fix
5. ONNX 1.3 GB 인 경우 **`onnx.save(save_as_external_data=True)` 로 weight 분리** — trtexec 의 protobuf 2GB 한계 + 메모리 OOM 회피
6. `trtexec --int8 --memPoolSize=workspace:1024` 빌드 — explicit precision (zero_point=0 강제)

산출:
```
ckpts/trt/<model>_<version>/
├── diffusion.engine        ← TRT INT8 engine
├── diffusion.onnx          ← graph (external 분리시 작음)
├── diffusion.onnx.weights  ← external weights (대형 ONNX 만)
├── diffusion.trtlog
└── meta.json               ← 런타임 메타 (shape, scheduler, cond_shape, ...)
```

### 3.3 TRTRuntimeBackend (`trt_quant_dp.py`)

DPBackend Protocol 호환. base ckpt 로 FP32 policy 로드 후 **`policy.model` 만 `TRTDiffusionWrapper` 로 swap**. encoder, normalizer, DDIM Python loop 은 그대로.

`TRTDiffusionWrapper`:
- `trt.init_libnvinfer_plugins(logger, "")` 명시 호출 (INT8 engine deserialize 에 필요)
- forward 는 **zero-copy** (PyTorch `tensor.data_ptr()` → TRT bindings, current CUDA stream)
- UNet: `forward(traj, t, local_cond=None, global_cond=cond)` — kwargs 에서 cond 추출
- DiT: `forward(traj, t, cond)` — positional 첫 인자

### 3.4 측정 entries

```bash
# PyTorch baseline 6 조합
./quant_exp/run_in_docker.sh python3 -m quant_exp.measure_all_jetson \
    --n-runs 10 --n-warmup 2

# TRT INT8 빌드 (4 조합)
./quant_exp/run_in_docker.sh python3 -m quant_exp.trt_export_quant \
    --models unet dit --versions ptq agile --workspace-mb 1024

# TRT INT8 latency 측정 (4 조합)
./quant_exp/run_in_docker.sh python3 -m quant_exp.measure_all_trt_jetson \
    --n-runs 10 --n-warmup 2
```

각 단계 결과는 `/workspace/logs/quant_bench/` 의 csv + md 로 저장.

---

## 4. Jetson TRT 디버깅 일대기 (단계별 사실)

본 실험에서 TRT 8.5.2.2 호환성 / 환경 제약을 만나고 해결한 과정. 모든 결정은 **toy probe 실측 검증** 또는 **trtexec 로그의 정확한 에러 메시지** 에 근거.

### Round 1: TRT asymmetric quantization 거부
- 1차 시도: PyTorch `fake_quantize_*_affine` 에 학습된 asymmetric quantizer 의 (delta, zero_point) 그대로 → ONNX export → trtexec --int8
- ONNX QDQ 노드 생성은 정상 (Q=78, DQ=78 for UNet)
- trtexec parsing 단계에서:
  ```
  Assertion failed: shiftIsAllZeros(zeroPoint) && 
      "TRT only supports symmetric quantization - zeroPt must be all zeros"
  ```
- 결정: **Deploy-time symmetric 변환** (학습된 weight 보존, scale 만 재계산). 재학습 회피.
- 검증: signed int8 [-128, 127], zp=0 으로 toy probe → trtexec PASSED, engine 504 KB. 사실 확인 완료.

### Round 2: ONNX 1.3 GB → trtexec OOM (SIGKILL)
- UNet PTQ ONNX 1288 MB → trtexec rc=-9, 직전 로그:
  ```
  [W TRT] onnx2trt_utils.cpp: Your ONNX model has been generated with INT64 weights ...
  [W TRT] Calibrator won't be used in explicit precision mode.
  ```
- 원인: libprotobuf "Reading dangerously large protocol message" + Jetson Orin 16GB 통합 메모리 한계.
- 해결: `onnx.save(save_as_external_data=True, size_threshold=1024)` → graph 0.5 MB + weights 1287 MB 로 분리. trtexec 가 graph 만 메모리 로드.
- 결과: UNet PTQ 빌드 184초, engine 343.4 MB ✅

### Round 3: opset 17 의 LayerNormalization native 미지원 (DiT 빌드 실패)
- DiT 빌드 시:
  ```
  [E] [TRT] ModelImporter ... LayerNormalization
  Plugin not found, are the plugin name, version, and namespace correct?
  ```
- 원인: opset 17 의 `LayerNormalization` op → TRT 8.5.2.2 가 native 미지원, plugin fallback 도 없음
- 해결: **opset_version=15** 로 변경 — `LayerNormalization` op 는 opset 17 도입, 15 에서는 `ReduceMean → Sub → Mul → Sqrt → Div` 등 primitive 로 분해 → TRT 가 처리
- (QDQ 의 per-channel `axis` attribute 는 opset 13+ 부터라 15 가 안전 마진)

### Round 4: AgileDP 의 register_buffer → ONNX inline attribute
- AgileDP UNet 빌드 시 onnx external 변환 후에도 graph 가 1.35 GB (PTQ 와 달리 weight 가 안 분리됨)
- 원인: `_qdq_w_eff` 를 `register_buffer(persistent=False)` 로 등록 → PyTorch ONNX export 가 attribute(inline) 화 → external 변환 대상 외
- 해결: register_buffer 대신 **`m.weight.data.copy_(w_eff)` in-place 교체** → nn.Parameter 유지 → ONNX initializer → external 변환 가능
- 결과: UNet AgileDP 빌드 164초, engine 343.6 MB ✅

### Round 5: TRT engine deserialize 시 plugin not found
- Sanity check 시:
  ```
  [E] Cannot deserialize plugin since corresponding IPluginCreator not found in Plugin Registry
  ```
- 원인: TRT 8.5.x 가 일부 INT8 op 를 standard plugin 으로 처리. plugin registry 자동 초기화 안 됨.
- 해결: `trt.init_libnvinfer_plugins(logger, "")` 명시 호출. TRTRuntimeBackend / sanity script 모두 적용.

---

## 5. 환경 / 재현 가이드

### Jetson 측 (Orin NX, JetPack 5.1.1)
| 항목 | 값 |
|---|---|
| OS | Ubuntu 20.04, L4T R35.3.1 |
| Docker base | `dustynv/l4t-pytorch:r35.3.1` |
| Image | `g1-dp-jetson:latest` (build instructions in `g1_dp_jetson/docker/`) |
| PyTorch | 2.0.0+nv23.05 |
| CUDA | 11.4 |
| TensorRT | 8.5.2.2 (binding 동일 버전) |
| trtexec | `/usr/src/tensorrt/bin/trtexec` (PATH 추가 필요 — `quant_exp/run_in_docker.sh` 가 자동) |

### Desktop 측 (Quant 학습용)
- PyTorch + CUDA 환경 (RTX 5080 기반)
- `quant/tools/` 스크립트로 PTQ / AgileDP 학습
- 산출물 `.pth` 를 Jetson 호스트로 복사 (`/home/unitree/g1_dp_jetson_ws/diffusion_policy/quant/{PTQ_data,agiledp_data}/<model>_<epoch>/`)

### 호스트 → 컨테이너 mount
```
/home/unitree/g1_dp_jetson_ws  →  /workspace
  ├── ckpts/                   ← base ckpt 두 개 + trt/<model>_<version>/
  ├── diffusion_policy/        ← rsync 본 (quant/ 포함)
  └── g1_dp_jetson/            ← rsync 본 (quant_exp/ 포함)
```

---

## 6. 라이센스 / 출처

본 워크스페이스의 학습 코드 (diffusion_policy/) 는 Cheng Chi et al. 의 [real-stanford/diffusion_policy](https://github.com/real-stanford/diffusion_policy) 위에서 G1 task 적용 + Quantization 확장으로 구성되었습니다. 원 저작자의 라이센스를 따릅니다. Quantization 학습 코드와 Jetson deploy 코드는 본 워크스페이스 작업자가 추가했습니다.

---

> 본 워크스페이스 의 작업 일대기를 한 줄로: *"PyTorch 학습 → Symmetric INT8 변환 → ONNX QDQ → TensorRT 8.5.2 explicit precision INT8 → Jetson Orin 에서 PyTorch FP32 대비 2.7~8.6× 가속, encoder/scheduler 보존, 원본 DP/Jetson 파이프라인 무손상."*
