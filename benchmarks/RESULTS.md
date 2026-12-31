# Single-worker CPU results

See [method and interpretation](../COMPETITIVE.md) for scope and caveats. Each latency is the median of round medians, in milliseconds. The ratio divides goonnx latency by ONNX Runtime latency. Lower is better.

| Workload | goonnx | ORT | OpenVINO | Go / ORT |
|---|---:|---:|---:|---:|
| mobile | 55.7863 | 12.9390 | 14.0803 | 4.31× |
| resnet | 122.7712 | 57.5844 | 55.7433 | 2.13× |
| minilm | 58.0107 | 24.0730 | 27.1064 | 2.41× |
| rec | 78.3146 | 32.1059 | 24.0132 | 2.44× |
| det | 95.1999 | 36.7379 | 35.1162 | 2.59× |
| silero | 1.7797 | 0.1021 | 0.1484 | 17.43× |
| MatMul | 0.0454 | 0.0358 | 0.0780 | 1.27× |
| Conv | 8.8650 | 5.1768 | 6.6000 | 1.71× |
| Attention | 2.6986 | 0.7454 | 0.8670 | 3.62× |
| LSTM | 3.1079 | 1.4720 | 2.0155 | 2.11× |
| MatMulInteger | 0.0041 | 0.0052 | 0.0347 | 0.78× |
| QLinearMatMul | 0.0043 | 0.0055 | 0.0346 | 0.77× |
| ConvInteger | 0.0264 | 0.0085 | 0.0368 | 3.11× |
| QLinearConv | 0.0287 | 0.0087 | 0.0342 | 3.29× |
| MatMulNBits | 0.0068 | 0.0055 | 0.0278 | 1.24× |

## Process and timing details

P95 and serial runs per second pool warm calls. Load, first call and peak process RSS are medians across launches. Error is maximum absolute deviation from ORT. Python process peaks include interpreter and imported libraries.

| Model | Engine | P95 ms | Runs/s | Load ms | First ms | Peak MiB | Max error |
|---|---|---:|---:|---:|---:|---:|---:|
| mobile | go | 88.9352 | 16.2 | 51.54 | 74.286 | 54.3 | 1e-05 |
| mobile | ort | 17.4828 | 76.0 | 80.94 | 15.111 | 88.6 | 0 |
| mobile | ov | 20.9884 | 63.9 | 252.23 | 62.325 | 129.5 | 1e-05 |
| resnet | go | 201.0254 | 7.6 | 211.98 | 120.735 | 178.1 | 3.58e-06 |
| resnet | ort | 95.9338 | 15.7 | 395.01 | 57.383 | 200.3 | 0 |
| resnet | ov | 96.4406 | 16.5 | 228.71 | 97.507 | 187.5 | 4.41e-06 |
| minilm | go | 76.5462 | 17.1 | 410.66 | 70.254 | 244.3 | 2.26e-06 |
| minilm | ort | 31.6028 | 40.0 | 212.48 | 25.293 | 187.2 | 0 |
| minilm | ov | 42.8515 | 36.0 | 611.20 | 58.571 | 239.4 | 2.44e-06 |
| rec | go | 105.3088 | 12.5 | 90.37 | 76.351 | 74.6 | 3.04e-06 |
| rec | ort | 51.8471 | 28.4 | 103.35 | 36.316 | 85.5 | 0 |
| rec | ov | 36.8371 | 38.6 | 384.60 | 57.421 | 131.8 | 2.98e-06 |
| det | go | 122.0797 | 10.3 | 67.01 | 111.537 | 80.8 | 5.16e-07 |
| det | ort | 73.8999 | 22.6 | 50.89 | 34.052 | 94.5 | 0 |
| det | ov | 65.1680 | 26.2 | 481.25 | 77.209 | 126.2 | 4.64e-07 |
| silero | go | 16.4502 | 166.8 | 5.77 | 2.831 | 17.4 | 3.43e-07 |
| silero | ort | 0.6029 | 4650.3 | 24.85 | 1.070 | 62.4 | 0 |
| silero | ov | 0.3936 | 4502.0 | 161.55 | 6.075 | 97.6 | 4.17e-07 |
| MatMul | go | 0.2283 | 11979.2 | 15.42 | 0.095 | 11.0 | 2.24e-07 |
| MatMul | ort | 0.0870 | 15815.1 | 12.74 | 0.521 | 59.3 | 0 |
| MatMul | ov | 0.3540 | 7852.7 | 33.26 | 1.240 | 84.5 | 2.24e-07 |
| Conv | go | 13.0146 | 110.2 | 0.45 | 12.341 | 13.7 | 2.68e-07 |
| Conv | ort | 6.5961 | 181.2 | 4.49 | 10.674 | 65.3 | 0 |
| Conv | ov | 11.2102 | 121.4 | 41.51 | 9.581 | 96.2 | 3.13e-07 |
| Attention | go | 4.7774 | 328.3 | 1.95 | 5.854 | 8.5 | 2.98e-08 |
| Attention | ort | 1.5780 | 1107.2 | 5.26 | 2.439 | 57.8 | 0 |
| Attention | ov | 1.2980 | 1095.7 | 47.40 | 3.046 | 89.3 | 4.47e-08 |
| LSTM | go | 5.5731 | 276.3 | 6.01 | 2.930 | 12.9 | 5.22e-08 |
| LSTM | ort | 2.6632 | 626.8 | 9.12 | 2.111 | 59.8 | 0 |
| LSTM | ov | 9.0632 | 330.9 | 59.47 | 3.118 | 94.2 | 5.96e-08 |
| MatMulInteger | go | 0.0104 | 108743.4 | 0.10 | 0.011 | 4.2 | 0 |
| MatMulInteger | ort | 0.0083 | 154547.6 | 3.45 | 0.374 | 55.1 | 0 |
| MatMulInteger | ov | 0.2087 | 13091.9 | 43.92 | 1.214 | 86.7 | 0 |
| QLinearMatMul | go | 0.0098 | 148905.3 | 0.11 | 0.011 | 4.3 | 0 |
| QLinearMatMul | ort | 0.0072 | 159880.9 | 3.07 | 0.374 | 55.3 | 0 |
| QLinearMatMul | ov | 0.1692 | 15327.6 | 63.04 | 1.446 | 90.8 | 0 |
| ConvInteger | go | 0.0675 | 23155.3 | 0.04 | 0.058 | 4.3 | 0 |
| ConvInteger | ort | 0.0119 | 82179.4 | 4.72 | 0.585 | 55.3 | 0 |
| ConvInteger | ov | 0.2125 | 11061.7 | 67.50 | 1.554 | 87.1 | 0 |
| QLinearConv | go | 0.1128 | 14146.1 | 0.07 | 0.060 | 4.3 | 0 |
| QLinearConv | ort | 0.0343 | 74343.7 | 4.16 | 0.441 | 55.6 | 0 |
| QLinearConv | ov | 0.0770 | 19017.2 | 49.14 | 3.493 | 89.3 | 0 |
| MatMulNBits | go | 0.0134 | 73792.6 | 0.08 | 0.029 | 4.0 | 5.96e-08 |
| MatMulNBits | ort | 0.0141 | 66216.3 | 3.22 | 0.458 | 55.5 | 0 |
| MatMulNBits | ov | 0.0662 | 21252.1 | 40.37 | 1.028 | 79.6 | 0 |

## goonnx allocation and operator samples

Medians of per-process allocation averages and operator shares. Profile shares come from one additional call per process.

| Model | Allocations/run | Allocated bytes/run | Largest operator shares |
|---|---:|---:|---|
| mobile | 571 | 88,504 | Conv 98%, Gemm 2% |
| resnet | 327 | 36,320 | Conv 89%, MaxPool 9% |
| minilm | 3090 | 541,677 | MatMul 48%, Erf 27% |
| rec | 1270 | 1,687,184 | Conv 78%, Softmax 9% |
| det | 880 | 3,533,064 | Conv 80%, ConvTranspose 13% |
| silero | 459 | 596,656 | If 100%, Equal 0% |
| MatMul | 13 | 3,768 | MatMul 100% |
| Conv | 15 | 1,574,129 | Conv 100% |
| Attention | 11 | 132,800 | Attention 100% |
| LSTM | 28 | 341,168 | LSTM 100% |
| MatMulInteger | 17 | 2,600 | MatMulInteger 100% |
| QLinearMatMul | 18 | 2,760 | QLinearMatMul 100% |
| ConvInteger | 16 | 3,664 | ConvInteger 100% |
| QLinearConv | 18 | 3,872 | QLinearConv 100% |
| MatMulNBits | 11 | 992 | MatMulNBits 100% |
