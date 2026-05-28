# Diffusion Policy 양자화 실험 (G1 task) — 운영 노트

> 본 폴더는 **`diffusion_policy/` 본체와 `G1_Teleop_Datacollection/` deploy 코드를 일절 수정하지 않고**, G1 task의 Diffusion Policy(U-Net, DiT)를 양자화해 비교 실험을 수행하기 위한 자료를 모은 곳입니다. 양자화 실험이 끝나면 이 폴더만 안 쓰면 production 파이프라인은 원본 그대로입니다.

---

## 목표

`U-Net` 과 `DiT` 두 denoising 백본에 대해 다음 **3가지 버전**을 비교:

| 버전 | 의미 | quant 클래스 |
|---|---|---|
| **FP32** | 기준 (학습된 원본) | — |
| **PTQ** | naive Post-Training Quantization (W8A8) | `QuantModel` |
| **AgileDP** | timestep-conditional + LoRA 보정 양자화 (사용자 자체 방식) | `QuantModelLoRATaDA_org` |

비교 지표:
- **Inference latency**: `policy.predict_action()` 한 번(=denoising N step 전체) 평균. **warmup 후 10회**의 mean ± std.
- **Denoising model parameter size**: `policy.model` (= ConditionalUnet1D / TransformerForDiffusion) 만의 파라미터를 **양자화 인식형**으로 바이트 합산 (QuantModule weight=1 byte/elem, 그 외 native dtype).
- VRAM peak 가 아니라 **순수 파라미터 size**.

---

## 폴더 구조

```
quant/
├── README.md                          ← (이 문서)
├── quant_layer.py                     ← 양자화 레이어: QuantModule 4종 + UniformAffineQuantizer + TScaler
├── quant_model.py                     ← 양자화 모델 래퍼 4종 (QuantModel/QuantModelLoRA/...LoRATaDA/...LoRATaDA_org)
├── quant_dataset.py                   ← calibration .pth 로더 (DiffusionInputDataset) — U-Net 2D cond / DiT 3D cond 둘 다 호환
├── calib/
│   ├── collect_input_4_calib.py       ← 배포 파이프라인 위에서 (sample,t,cond) 수집 → DiffusionInput_calib.pth
│   ├── dp_globalvar.py                ← forward_pre_hook 헬퍼 + 전역 list (UNet kwargs / DiT positional 모두 지원)
│   └── check_calib_data.py            ← 저장된 .pth 의 첫 N개 튜플 shape 출력
├── calib_data/
│   ├── unet_ep390/DiffusionInput_calib.pth   (이미 수집 완료, 2000 tuples, t∈[0..84] 8값)
│   └── dit_ep390/DiffusionInput_calib.pth    (이미 수집 완료, 2000 tuples, t∈[0..90] 16값)
├── PTQ_data/
│   ├── unet_ep390/quantw8a8_naiveq_unet.pth  ← QuantModel (W8A8 naive PTQ) state_dict, "net." prefix
│   └── dit_ep390/quantw8a8_naiveq.pth        ← (동상)
├── agiledp_data/
│   ├── unet_ep390/best_unet.pth              ← QuantModelLoRATaDA_org state_dict, "model.model.net.*" 3중 prefix
│   └── dit_ep390/best.pth                    ← (동상)
└── bench/
    └── measure_all.py                 ← latency × 10 + 파라미터 size 측정 (FP32/PTQ/AgileDP × UNet/DiT = 6)
```

---

## 두 양자화 방식의 의도

### A. PTQ = `QuantModel` (naive W8A8)

**개념**: 학습된 FP32 모델의 `nn.Conv1d`/`nn.Linear`/`nn.MultiheadAttention` 자식을 `QuantModule`/`QuantMultiheadAttention` 로 그대로 교체. 각 모듈 안에 `UniformAffineQuantizer` 두 개:
- `weight_quantizer` — per-channel `delta`/`zero_point` (channel_wise=True)
- `act_quantizer` — scalar `delta`/`zero_point` (channel_wise=False)

scale 은 calibration 데이터로 min-max 통계 잡아 단순히 결정. 별도 학습/보정 없음.

**저장 형식** (state_dict 키): 외부 래퍼가 `self.net = <diffusion_model>` 패턴이라 키가 모두 `net.*` prefix.
```
net.input_emb.weight, net.input_emb.weight_quantizer.delta, net.input_emb.act_quantizer.delta, ...
```

### B. AgileDP = `QuantModelLoRATaDA_org` (timestep-conditional + LoRA 보정)

PTQ 의 골격(weight/act quantizer per-channel/scalar) 위에 **세 가지 추가 메커니즘**:

1. **`t_scaler` (TScaler MLP, 1→16→1)** — denoising timestep `t` 를 `t_norm = t/(num_train_timesteps-1)` 로 정규화해 통과시켜 **timestep-conditional 한 activation quant scale 조정**. diffusion 의 t별로 입력 통계가 크게 달라지는 문제 완화.
2. **`loraA` + `loraB` (rank=64)** — 양자화된 weight 에 저랭크 잔차(residual)를 더해 양자화 손실을 보정. `loraA: (r, in, k)`, `loraB: (out, r, 1)` (Conv1d) / `(r, in_feat), (out, r)` (Linear).
3. **`delta0` buffer (=0.005)** — act_quantizer 의 기본 scale 기준 (특정 timestep에서 lazy init 실패 시 백업).

forward 에서 `self._t_norm` 을 인스턴스 속성으로 보관하고, 안의 `QuantModuleLoRATaDA_org` 모듈들이 `weakref` 로 그 값을 가져가 timestep-aware quant 를 적용.

**저장 형식** (state_dict 키): 외부 래퍼가 더 깊음 — `policy.model = QuantModelLoRATaDA_org(NetWrapper(diffusion_model))` 의 이중 래핑이라 **3중 prefix `model.model.net.*`** + obs_encoder/normalizer 는 top-level.
```
model.model.net.mid_modules.0.blocks.0.block.0.weight                       (원본 weight)
model.model.net.mid_modules.0.blocks.0.block.0.weight_quantizer.delta       (per-channel)
model.model.net.mid_modules.0.blocks.0.block.0.act_quantizer.delta          (scalar)
model.model.net.mid_modules.0.blocks.0.block.0.delta0                       (buffer, 0.005)
model.model.net.mid_modules.0.blocks.0.block.0.t_scaler.net.0.weight        (TScaler MLP)
model.model.net.mid_modules.0.blocks.0.block.0.loraA.weight                  (LoRA A)
model.model.net.mid_modules.0.blocks.0.block.0.loraB.weight                  (LoRA B)
obs_encoder.*, normalizer.*, _dummy_variable                                 (정책의 다른 부분, top-level)
```

---

## 전체 워크플로우 (현재 진행 단계 기준)

```
┌───────────────────────────────────────────────────────────────────────────────┐
│ ① calibration 데이터 수집 (이미 완료)                                          │
│   - quant/calib/collect_input_4_calib.py                                       │
│   - DP_Inference._init_policy 를 monkey-patch 해 policy.model 에 forward_pre_  │
│     hook 등록 → (sample, timestep, cond) 캡처 → DiffusionInput_calib.pth      │
│   - 결과: quant/calib_data/{unet,dit}_ep390/DiffusionInput_calib.pth          │
│                                                                                │
│ ② PTQ / AgileDP 체크포인트 빌드 (이미 완료, 외부 스크립트로)                  │
│   - calibration data + FP32 원본 ckpt → quant 모델 생성 → 저장                │
│   - 결과: PTQ_data/, agiledp_data/ 의 .pth 파일들                              │
│                                                                                │
│ ③ Latency + Param Size 측정 (← 현 단계)                                       │
│   - quant/bench/measure_all.py                                                 │
│   - 6 조합 (FP32/PTQ/AgileDP × UNet/DiT) 의 predict_action 10회 + 파라미터 size│
│                                                                                │
│ ④ TRT 빌드 (다른 머신, 추후)                                                  │
│   - 필요 입력: calib_data + FP32 ckpt + PTQ ckpt (이 폴더에 정리되어 있음)    │
│   - 빌드 코드는 타겟 머신 하드웨어 받으면 그때 구현                            │
└───────────────────────────────────────────────────────────────────────────────┘
```

---

## 체크포인트 로딩 방법 (검증된 절차)

`measure_all.py` 의 `load_policy(version, model_type)` 가 그대로 구현하고 있으니 코드를 보시는 게 빠르지만, 의도 요약:

### PTQ 로딩
```python
# 1. FP32 base policy 로드 (DP 표준: workspace → ema_model)
policy = load_fp32_policy(base_ckpt)
# 2. QuantModel 로 in-place refactor (nn.Conv1d/Linear → QuantModule)
qm = QuantModel(policy.model, W_PARAMS, A_PARAMS, need_init=False)
# 3. state_dict 의 "net." prefix strip 후 policy.model 에 load
sd = torch.load(ptq_ckpt, map_location="cpu", weights_only=False)
sd_stripped = {(k[4:] if k.startswith("net.") else k): v for k, v in sd.items()}
policy.model.load_state_dict(sd_stripped, strict=False)
# 4. quant 활성화
qm.set_quant_state(weight_quant=True, act_quant=True)
policy.to(DEVICE).eval()
```
→ missing=0, unexpected=0 (실측 검증됨, U-Net 336키 / DiT 437키)

### AgileDP 로딩 (PTQ보다 한 단계 더 복잡)
```python
# 1. FP32 base policy 로드 (동상)
policy = load_fp32_policy(base_ckpt)

# 2. 저장 시점의 wrapping 재현: policy.model = QuantModelLoRATaDA_org(NetWrapper(dm))
class NetWrapper(nn.Module):
    def __init__(self, net): super().__init__(); self.net = net
    def forward(self, *a, **kw): return self.net(*a, **kw)

original_dm = policy.model
wrapped = NetWrapper(original_dm)
qw = QuantModelLoRATaDA_org(wrapped, W_PARAMS, A_PARAMS, num_steps=100)
policy.model = qw
policy.to(DEVICE)

# 3. quant 활성화 + dummy forward (channel-wise delta shape lazy 초기화)
qw.set_quant_state(weight_quant=True, act_quant=True)
with torch.no_grad():
    if is_dit:  qw(x_dummy, t_dummy, cond_dummy_3d)   # DiT positional cond (B,T',C)
    else:       qw(x_dummy, t_dummy, local_cond=None, global_cond=gc_dummy_2d)

# 4. policy 전체 state_dict 로 load (top-level: model.* + obs_encoder.* + normalizer.* + ...)
sd = torch.load(agile_ckpt, map_location="cpu", weights_only=False)
policy.load_state_dict(sd, strict=False)
policy.to(DEVICE).eval()  # 새로 만들어진 param 들도 cuda 보장
```
→ missing=0, unexpected=0 (실측 검증됨, U-Net 878키 / DiT 1124키)

---

## 알려진 이슈와 우회

### 1. `QuantModelLoRATaDA_org.forward` 의 DiT 시그니처 비호환
quant_model.py 의 원본 forward:
```python
def forward(self, x, t, global_cond=None, **kwargs):
    ...
    out = self.model(x, t, global_cond=global_cond, **kwargs)
```
- UNet: `model(traj, t, local_cond=..., global_cond=...)` — kwargs 호출이라 OK.
- DiT : `model(traj, t, cond)` — positional. → `cond` 가 `global_cond` 슬롯에 잘못 바인딩 → 내부에서 `self.model(x, t, global_cond=cond)` 로 호출되면 TransformerForDiffusion 가 cond 를 None 으로 받음 → 결과 망가짐.

**우회 (production quant_model.py 미접촉)**: 측정·실행 스크립트 시작 시 monkey-patch.
```python
def adapted_forward(self, x, t, *args, **kwargs):
    t_long = t.to(dtype=torch.long).reshape(-1)
    den = max(self.num_steps - 1, 1)
    self._t_norm = (t_long.to(torch.float32) / float(den)).unsqueeze(1)
    try: return self.model(x, t, *args, **kwargs)        # *args/**kwargs 패스스루
    finally: self._t_norm = None
QuantModelLoRATaDA_org.forward = adapted_forward
```
- UNet: kwargs 그대로 통과 ✓
- DiT : 3번째 인자(cond) 가 positional 로 통과 ✓

> TRT 빌드 머신에서도 `QuantModelLoRATaDA_org.forward` 가 동일 문제를 가지면 같은 우회를 적용하시거나, 본체 forward 를 `*args/**kwargs` 패스스루로 통일하시는 게 안전합니다.

### 2. AgileDP: lazy quantizer shape 초기화
`UniformAffineQuantizer.__init__` 은 `weight_tensor` 미제공 시 `delta = torch.tensor(0.005)` (scalar) 로 생성하고, 첫 forward 의 `init_quantization_scale` 에서 per-channel shape 으로 reshape. 저장된 ckpt 의 delta 는 이미 per-channel `(C,1,1)`/`(C,1)` 이라 **load 전 dummy forward 한 번** 거치지 않으면 shape mismatch 로 load 실패. → 위 로딩 절차 ③ 의 dummy forward 필수.

### 3. AgileDP `num_steps` 값
`QuantModelLoRATaDA_org(model, ..., num_steps=N)` — 이 `N` 은 **DDIM training steps(=100)** 와 같아야 `t_norm = t/(N-1)` 정규화가 학습 시점과 일치. 우리는 `num_train_timesteps=100`이므로 **`num_steps=100`** 로 고정.

### 4. PTQ `net.` prefix
저장 시 사용자가 `self.net = diffusion_model` 패턴의 외부 래퍼를 사용한 흔적. quant 폴더 내부엔 그 래퍼 클래스가 없으므로 로드 시 단순히 prefix 만 strip 해 `policy.model` 로 load 함.

---

## TRT 빌드용 자료 (다른 머신으로 옮길 때)

빌드 머신으로 가져가야 할 파일들:

| 종류 | 위치 |
|---|---|
| Calibration data | `quant/calib_data/{unet,dit}_ep390/DiffusionInput_calib.pth` |
| FP32 원본 ckpt | `G1_Teleop_Datacollection/checkpoints/g1_yellow_drink_{unet,dit}_ep390_heldout*.ckpt` |
| PTQ ckpt | `quant/PTQ_data/{unet,dit}_ep390/quantw8a8_naiveq*.pth` |
| (참고) AgileDP ckpt | `quant/agiledp_data/{unet,dit}_ep390/best*.pth` |
| quant 코드 일체 | `quant/` 폴더 전체 (loader 절차가 필요하므로) |

빌드 코드는 타겟 머신 하드웨어 정보(GPU 모델, TRT 버전 등) 받은 뒤 별도로 작성합니다.

---

## 측정 결과 (PyTorch baseline, RTX 5080)

`quant/bench/measure_all.py --n-runs 10 --n-warmup 2` 결과 (DDIM 전체 denoising 평균):

| Model | Version | Steps | Latency (ms) | Params | Size (MB) | vs FP32 |
|---|---|---|---|---|---|---|
| UNet  | FP32    | 8  | **53.1 ± 0.8**  | 337,506,460 | **1287.48** | 1.00× |
| UNet  | PTQ     | 8  | 378.3 ± 3.2     | 337,636,914 | **337.73**  | **3.81×** ↓ |
| UNet  | AgileDP | 8  | 487.8 ± 2.6     | 355,340,337 | 405.26      | 3.34× ↓ |
| DiT   | FP32    | 16 | **34.9 ± 1.1**  |   9,029,660 | **34.45**   | 1.00× |
| DiT   | PTQ     | 16 | 152.9 ± 0.8     |   9,086,718 | **17.96**   | **1.93×** ↓ |
| DiT   | AgileDP | 16 | 252.0 ± 5.6     |  11,154,195 | 25.85       | 1.65× ↓ |

### 해석

**모델 사이즈는 의도대로 감소** — PTQ 가 가장 효율적이고 AgileDP 가 약간 더 큰 것은 LoRA(rank=64) + TScaler MLP + delta0 같은 FP32 보조 파라미터를 의도적으로 들고 있기 때문(설계상 정상).

**Latency 는 PyTorch 시뮬레이션 환경에선 오히려 증가** — `QuantModule.forward` 가 매번 weight 를 `round(w/delta)+zp` → `(x-zp)*delta` 로 *디퀀트한 뒤* FP32 conv1d/linear 로 계산하는 **fake-quant 방식**이라 양자화 비용만 더해지고 int8 가속 이득은 없음. AgileDP 는 추가로 LoRA matmul + TScaler MLP 비용까지 누적. → 진짜 가속은 **TRT 빌드 후 int8 커널로 컴파일**됐을 때 측정해야 의미가 있음. 이 PyTorch 측정은 *기준선(baseline)* 으로만 보관.

### 재현 명령
```bash
cd /home/kist/diffusion_policy
PYTHONPATH=/home/kist/diffusion_policy:/home/kist/G1_Teleop_Datacollection \
  python -m quant.bench.measure_all --n-runs 10 --n-warmup 2
```
인자: `--models {unet,dit}`, `--versions {fp32,ptq,agile}` 로 부분 선택 가능, `--device cpu/cuda`.
