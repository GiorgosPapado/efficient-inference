# Latency predictor report

Hardware: 11th Gen Intel(R) Core(TM) i5-11400H @ 2.70GHz (12 logical threads), Windows 11, onnxruntime 1.31.1, intra=4 inter=1

Latency is measured with ONNX Runtime on this machine: a proxy for the real target (Unity/WebXR), not a prediction for it.

- archs: 150, 5-fold CV (out-of-fold metrics), ridge alpha 0.01
- measured latency: min 0.330 ms, median 1.054 ms, max 2.573 ms (7.8x)
- parameters: 58,118 to 1,205,126
- corr(log latency, log params) 0.939, corr(log latency, log MACs) 0.954
- measurement noise (relative spread across rounds): median 13.3%, max 39.1%

| model | MAE (ms) | MAPE | Spearman | within 10% |
|---|---|---|---|---|
| ridge | 0.0447 | 3.9% | 0.994 | 95.3% |
| params_only | 0.1550 | 17.1% | 0.930 | 38.0% |
| macs_only | 0.1375 | 15.1% | 0.948 | 42.0% |
| gradient_boosting | 0.0505 | 4.2% | 0.992 | 91.3% |

Baselines are linear fits of latency (ms) on params only or MACs only. Ridge and gradient boosting predict log-latency from engineered features.

Top ridge coefficients (standardised features): log_macs +0.690, log_params -0.322, depth +0.172, depth*d_model*mean_ffn +0.038, depth*d_model -0.030
