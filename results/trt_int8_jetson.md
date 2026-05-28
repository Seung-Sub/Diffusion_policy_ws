# Jetson TRT INT8 Measurement

DPBackend = `TRTRuntimeBackend` on Jetson Orin NX (JetPack 5.1.1, TRT 8.5.2.2).
Latency = mean ± std over **10** runs (warmup=2).
Pipeline = encoder(PyTorch FP32) + DDIM Python loop + diffusion engine (TRT INT8 explicit precision).

| Model | Version | Steps | Latency (ms) | Engine (MB) |
|---|---|---|---|---|
| unet | ptq | 8 | 95.4 ± 0.2 | 343.40 |
| unet | agile | 8 | 94.3 ± 0.3 | 343.56 |
| dit | ptq | 16 | 124.0 ± 0.3 | 21.15 |
| dit | agile | 16 | 122.9 ± 0.2 | 21.49 |

> Symmetric INT8 (zp=0) via deploy-time variance: weight δ=max|w|/127, activation δ=max(zp,255−zp)*δ_asym/127. AgileDP TaDA scale = t_middle 의 fixed baking. DiT attention 은 FP32 fallback.
