# Quantization 실험 — 통합 결과 (Jetson Orin NX, JetPack 5.1.1, TRT 8.5.2.2)

> Diffusion Policy (G1, yellow_drink task, ep390) 의 PTQ / AgileDP 양자화를 PyTorch baseline 과 TRT INT8 deploy 양쪽에서 측정한 통합 표. 측정 환경: `g1-dp-jetson:latest` Docker (l4t-pytorch r35.3.1), latency = `policy.predict_action(obs)` 한 번의 wall-clock 시간 (encoder + DDIM N step + scheduler/normalizer 포함), warmup 후 **10회 평균 ± 표준편차**.

## 6 조합 PyTorch baseline + 4 조합 TRT INT8

| Model | Version | Steps | PyTorch latency (ms) | TRT INT8 latency (ms) | Speedup (vs PyTorch FP32) | PyTorch param size (MB) | TRT engine (MB) |
|---|---|---|---|---|---|---|---|
| **UNet** | FP32      | 8  | **809.6 ± 0.4**  | —                  | 1.00× (baseline)        | 1287.48 | — |
| UNet     | PTQ       | 8  | 4590.7 ± 0.6     | **95.4 ± 0.2**     | **8.5×**                | 337.73 (3.81×↓) | **343.4** |
| UNet     | AgileDP   | 8  | 6034.4 ± 1.1     | **94.3 ± 0.3**     | **8.6×**                | 405.26 (3.34×↓) | **343.6** |
| **DiT**  | FP32      | 16 | **339.6 ± 0.3**  | —                  | 1.00× (baseline)        | 34.45   | — |
| DiT      | PTQ       | 16 | 1443.1 ± 2.3     | **124.0 ± 0.3**    | **2.7×**                | 17.96 (1.93×↓)  | **21.2** |
| DiT      | AgileDP   | 16 | 1882.6 ± 1.2     | **122.9 ± 0.2**    | **2.8×**                | 25.85 (1.65×↓)  | **21.5** |

### 관찰 (사실)

1. **PyTorch fake-quant 는 FP32 보다 5~7× 느림** — quant→dequant 산술이 모든 layer 마다 추가되어 비용. PyTorch 환경에서 양자화는 *사이즈 감소*가 가치이지 latency 의 가치는 없음.
2. **TRT INT8 deploy 가 본질** — PyTorch quant ↔ TRT quant 사이의 latency 차이가 12~64×. INT8 kernel 사용이 효과.
3. **UNet 의 가속이 더 큼** (8.5× vs DiT 2.7×) — UNet 의 거의 모든 layer 가 Conv1d/Linear 라 INT8 가능. DiT 는 `MultiheadAttention` 16개가 FP32 fallback (PTQ 의 학습 시 양자화 정책상 본 실험 deploy 도 FP32 유지).
4. **PTQ vs AgileDP TRT latency 차이는 미미** (UNet 95.4 vs 94.3, DiT 124 vs 122.9) — engine 그래프가 동일 (QDQ 패턴 위에 conv/matmul) 라 TRT 가 동일 kernel 선택. AgileDP 의 LoRA-folded weight 도 같은 conv layer 로 표현.
5. **TRT 빌드 시 AgileDP 의 QDQ Q/DQ 노드가 더 많음** (UNet: 78→94, DiT: 74→74). LoRA fold 후의 weight 분포 변화에 따른 추가 보정점.

### 환경 (검증된 사실)

| 항목 | 값 |
|---|---|
| Jetson | Orin NX 16GB, compute 8.7 |
| OS / L4T | Ubuntu 20.04, L4T R35.3.1 (JetPack 5.1.1) |
| Docker base | `dustynv/l4t-pytorch:r35.3.1` |
| PyTorch | 2.0.0+nv23.05 |
| CUDA | 11.4 |
| TensorRT | 8.5.2.2 (Python binding + `/usr/src/tensorrt/bin/trtexec`) |
| num_inference_steps | UNet=8, DiT=16 (학습 100 → subsample) |
