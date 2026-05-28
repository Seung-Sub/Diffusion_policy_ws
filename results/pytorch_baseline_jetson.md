# Jetson PyTorch Baseline Measurement

DPBackend=`PyTorchQuantDPBackend` on Jetson Orin NX (JetPack 5.1.1, TRT 8.5.2.2).
latency = mean ± std over **10** runs (warmup=2).
size = denoising-model params only, quant-aware (QuantModule weight = 1 byte/elem).

| Model | Version | Steps | Latency (ms) | Params | Size (MB) | vs FP32 |
|---|---|---|---|---|---|---|
| unet | fp32 | 8 | 809.6 ± 0.4 | 337,506,460 | 1287.48 | 1.00× |
| unet | ptq | 8 | 4590.7 ± 0.6 | 337,636,914 | 337.73 | 3.81× |
| unet | agile | FAIL | AttributeError: 'NoneType' object has no attribute 'predict_ | — | — | — |
| dit | fp32 | 16 | 339.6 ± 0.3 | 9,029,660 | 34.45 | 1.00× |
| dit | ptq | 16 | 1443.1 ± 2.3 | 9,086,718 | 17.96 | 1.93× |
| dit | agile | FAIL | AttributeError: 'NoneType' object has no attribute 'predict_ | — | — | — |

> Note: PyTorch baseline. Quantized 가 FP32 보다 느린 건 fake-quant 시뮬레이션 비용.
> 진짜 가속은 TRT int8 빌드 후 측정 — quant_exp/trt_*.py 참고.
