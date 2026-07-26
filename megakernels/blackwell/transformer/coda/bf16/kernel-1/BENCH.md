# GEMM + RMSNorm Scale + RoPe Bench

## Overview

This kernel fuses an RMSNorm scale and RoPe into the bf16 GEMM epilogue. Throughput is reported in TFLOP/s (`2·M·N·K / runtime`), averaged over 100 benchmark iterations per run on a single B200 (Modal). Each row reports 5 runs of `make bench` plus their average, at a fixed warmup-iteration count. Inputs are drawn from a uniform distribution [-1, 1]; correctness is checked against a reference GEMM + RMSNorm Scale + RoPe.

`% cuBLAS` and `% cuBLASLt` are the 5-run average throughput as a percentage of the respective bf16 plain-GEMM baseline (`kernels/b200/gemm/bf16/baselines/cublas`, `kernels/b200/gemm/bf16/baselines/cublaslt`). This kernel fuses an RMSNorm scale + RoPe into the GEMM epilogue, and therefore the plain-GEMM baseline is a throughput upper bound.

### 10 Warmup Iterations

| Matrix Size | Run 1   | Run 2   | Run 3   | Run 4   | Run 5   | Avg      | % cuBLAS | % cuBLASLt |
|-------------|---------|---------|---------|---------|---------|----------|----------|------------|
| 1024        | 123.362 | 123.072 | 123.797 | 124.239 | 122.640 | 123.422  | 25.5     | 25.5       |
| 2048        | 635.749 | 628.368 | 634.547 | 627.193 | 631.435 | 631.458  | 51.3     | 51.3       |
| 4096        | 1514.71 | 1472.17 | 1455.89 | 1463.02 | 1501.48 | 1481.454 | 98.5     | 98.6       |
| 8192        | 1628.70 | 1640.90 | 1527.24 | 1556.93 | 1610.96 | 1592.946 | 104.6    | 103.4      |
| 16384       | 1458.28 | 1388.35 | 1359.75 | 1449.15 | 1440.14 | 1419.134 | 98.6     | 99.0       |

### 500 Warmup Iterations

| Matrix Size | Run 1   | Run 2   | Run 3   | Run 4   | Run 5   | Avg      | % cuBLAS | % cuBLASLt |
|-------------|---------|---------|---------|---------|---------|----------|----------|------------|
| 1024        | 123.945 | 123.512 | 124.018 | 123.651 | 123.434 | 123.712  | 25.3     | 25.4       |
| 2048        | 643.545 | 641.078 | 642.559 | 639.147 | 637.198 | 640.705  | 50.7     | 51.2       |
| 4096        | 1311.34 | 1419.10 | 1334.57 | 1305.01 | 1341.76 | 1342.356 | 98.0     | 99.9       |
| 8192        | 1425.14 | 1385.76 | 1399.61 | 1385.15 | 1415.22 | 1402.176 | 103.5    | 103.6      |
| 16384       | 1402.77 | 1414.76 | 1405.43 | 1299.54 | 1370.99 | 1378.698 | 99.1     | 98.3       |

## 10 Warmup Iterations

Averaged over 5 runs (`make bench`), 10 warmup iterations, uniform distribution [-1, 1].

| Matrix Size | Run 1   | Run 2   | Run 3   | Run 4   | Run 5   | Avg      | % cuBLAS | % cuBLASLt |
|-------------|---------|---------|---------|---------|---------|----------|----------|------------|
| 1024        | 123.362 | 123.072 | 123.797 | 124.239 | 122.640 | 123.422  | 25.5     | 25.5       |
| 2048        | 635.749 | 628.368 | 634.547 | 627.193 | 631.435 | 631.458  | 51.3     | 51.3       |
| 4096        | 1514.71 | 1472.17 | 1455.89 | 1463.02 | 1501.48 | 1481.454 | 98.5     | 98.6       |
| 8192        | 1628.70 | 1640.90 | 1527.24 | 1556.93 | 1610.96 | 1592.946 | 104.6    | 103.4      |
| 16384       | 1458.28 | 1388.35 | 1359.75 | 1449.15 | 1440.14 | 1419.134 | 98.6     | 99.0       |

### Run 1 — Sample Output
```
Shape: 1024 * 1024 * 1024
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + RoPe on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 20 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 201.214 W min 201.214 W max 201.214 W (1 samples)
Temp: avg 31 C min 31 C max 31 C (1 samples)
Throttle: none
Average Runtime: 17.408 us
Average Throughput: 123.362 TFLOP/s
Check Correctness: GEMM + RMSNormScale + RoPe
abs mean:     0.424081
abs max:          3.75
err mean:  3.08603e-07
err max:     0.0078125
rel mean:  1.79464e-06
rel max:     0.0078125

Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + RoPe on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 20 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 202.446 W min 202.446 W max 202.446 W (1 samples)
Temp: avg 32 C min 32 C max 32 C (1 samples)
Throttle: none
Average Runtime: 27.023 us
Average Throughput: 635.749 TFLOP/s
Check Correctness: GEMM + RMSNormScale + RoPe
abs mean:     0.603044
abs max:       5.65625
err mean:  1.09746e-06
err max:      0.015625
rel mean:  4.05617e-06
rel max:     0.0078125

Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + RoPe on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 31 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 229.107 W min 229.107 W max 229.107 W (1 samples)
Temp: avg 33 C min 33 C max 33 C (1 samples)
Throttle: none
Average Runtime: 90.7363 us
Average Throughput: 1514.71 TFLOP/s
Check Correctness: GEMM + RMSNormScale + RoPe
abs mean:     0.853686
abs max:         8.375
err mean:  3.32704e-06
err max:       0.03125
rel mean:  9.37486e-06
rel max:     0.0143885

Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + RoPe on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 116 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 240.997 W min 240.997 W max 240.997 W (1 samples)
Temp: avg 34 C min 34 C max 34 C (1 samples)
Throttle: none
Average Runtime: 675.084 us
Average Throughput: 1628.7 TFLOP/s
Check Correctness: GEMM + RMSNormScale + RoPe
abs mean:      1.20642
abs max:            12
err mean:  1.00261e-05
err max:        0.0625
rel mean:  2.12331e-05
rel max:      0.035461

Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + RoPe on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 598 J
SM Clock: avg 1425.48 MHz min 1215 MHz max 1965 MHz (470 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (470 samples)
Power: avg 514.724 W min 294.752 W max 702.765 W (470 samples)
Temp: avg 45.3213 C min 33 C max 48 C (470 samples)
Throttle: SwPowerCap
Average Runtime: 6031.81 us
Average Throughput: 1458.28 TFLOP/s
Check Correctness: GEMM + RMSNormScale + RoPe
abs mean:       1.7011
abs max:         18.75
err mean:  2.99203e-05
err max:        0.0625
rel mean:  4.71938e-05
rel max:      0.102941


```

### Run 2 — Sample Output
```
Shape: 1024 * 1024 * 1024
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + RoPe on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 205.042 W min 205.042 W max 205.042 W (1 samples)
Temp: avg 30 C min 30 C max 30 C (1 samples)
Throttle: none
Average Runtime: 17.449 us
Average Throughput: 123.072 TFLOP/s
Check Correctness: GEMM + RMSNormScale + RoPe
abs mean:     0.424081
abs max:          3.75
err mean:  3.08603e-07
err max:     0.0078125
rel mean:  1.79464e-06
rel max:     0.0078125

Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + RoPe on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 205.095 W min 205.095 W max 205.095 W (1 samples)
Temp: avg 30 C min 30 C max 30 C (1 samples)
Throttle: none
Average Runtime: 27.3405 us
Average Throughput: 628.368 TFLOP/s
Check Correctness: GEMM + RMSNormScale + RoPe
abs mean:     0.603044
abs max:       5.65625
err mean:  1.09746e-06
err max:      0.015625
rel mean:  4.05617e-06
rel max:     0.0078125

Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + RoPe on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 27 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 219.537 W min 219.537 W max 219.537 W (1 samples)
Temp: avg 30 C min 30 C max 30 C (1 samples)
Throttle: none
Average Runtime: 93.3578 us
Average Throughput: 1472.17 TFLOP/s
Check Correctness: GEMM + RMSNormScale + RoPe
abs mean:     0.853686
abs max:         8.375
err mean:  3.32704e-06
err max:       0.03125
rel mean:  9.37486e-06
rel max:     0.0143885

Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + RoPe on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 92 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 289.481 W min 289.481 W max 289.481 W (1 samples)
Temp: avg 30 C min 30 C max 30 C (1 samples)
Throttle: none
Average Runtime: 670.066 us
Average Throughput: 1640.9 TFLOP/s
Check Correctness: GEMM + RMSNormScale + RoPe
abs mean:      1.20642
abs max:            12
err mean:  1.00261e-05
err max:        0.0625
rel mean:  2.12331e-05
rel max:      0.035461

Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + RoPe on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 647 J
SM Clock: avg 1357.33 MHz min 1125 MHz max 1965 MHz (474 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (474 samples)
Power: avg 495.4 W min 247.75 W max 734.705 W (474 samples)
Temp: avg 41.7342 C min 31 C max 45 C (474 samples)
Throttle: SwPowerCap
Average Runtime: 6335.63 us
Average Throughput: 1388.35 TFLOP/s
Check Correctness: GEMM + RMSNormScale + RoPe
abs mean:       1.7011
abs max:         18.75
err mean:  2.99203e-05
err max:        0.0625
rel mean:  4.71938e-05
rel max:      0.102941


```

### Run 3 — Sample Output
```
Shape: 1024 * 1024 * 1024
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + RoPe on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 248.652 W min 248.652 W max 248.652 W (1 samples)
Temp: avg 27 C min 27 C max 27 C (1 samples)
Throttle: none
Average Runtime: 17.3469 us
Average Throughput: 123.797 TFLOP/s
Check Correctness: GEMM + RMSNormScale + RoPe
abs mean:     0.424081
abs max:          3.75
err mean:  3.08603e-07
err max:     0.0078125
rel mean:  1.79464e-06
rel max:     0.0078125

Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + RoPe on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 251.033 W min 251.033 W max 251.033 W (1 samples)
Temp: avg 27 C min 27 C max 27 C (1 samples)
Throttle: none
Average Runtime: 27.0742 us
Average Throughput: 634.547 TFLOP/s
Check Correctness: GEMM + RMSNormScale + RoPe
abs mean:     0.603044
abs max:       5.65625
err mean:  1.09746e-06
err max:      0.015625
rel mean:  4.05617e-06
rel max:     0.0078125

Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + RoPe on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 30 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (2 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (2 samples)
Power: avg 263.125 W min 263.125 W max 263.125 W (2 samples)
Temp: avg 27 C min 27 C max 27 C (2 samples)
Throttle: none
Average Runtime: 94.4022 us
Average Throughput: 1455.89 TFLOP/s
Check Correctness: GEMM + RMSNormScale + RoPe
abs mean:     0.853686
abs max:         8.375
err mean:  3.32704e-06
err max:       0.03125
rel mean:  9.37486e-06
rel max:     0.0143885

Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + RoPe on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 84 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (68 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (68 samples)
Power: avg 388.817 W min 372.536 W max 412.075 W (68 samples)
Temp: avg 33.1765 C min 30 C max 38 C (68 samples)
Throttle: none
Average Runtime: 719.935 us
Average Throughput: 1527.24 TFLOP/s
Check Correctness: GEMM + RMSNormScale + RoPe
abs mean:      1.20642
abs max:            12
err mean:  1.00261e-05
err max:        0.0625
rel mean:  2.12331e-05
rel max:      0.035461

Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + RoPe on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 686 J
SM Clock: avg 1166.32 MHz min 1087 MHz max 1965 MHz (400 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (400 samples)
Power: avg 599.86 W min 375.728 W max 763.355 W (400 samples)
Temp: avg 40.5975 C min 38 C max 42 C (400 samples)
Throttle: SwPowerCap
Average Runtime: 6468.93 us
Average Throughput: 1359.75 TFLOP/s
Check Correctness: GEMM + RMSNormScale + RoPe
abs mean:       1.7011
abs max:         18.75
err mean:  2.99203e-05
err max:        0.0625
rel mean:  4.71938e-05
rel max:      0.102941


```

### Run 4 — Sample Output
```
Shape: 1024 * 1024 * 1024
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + RoPe on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 213.6 W min 213.6 W max 213.6 W (1 samples)
Temp: avg 29 C min 29 C max 29 C (1 samples)
Throttle: none
Average Runtime: 17.2851 us
Average Throughput: 124.239 TFLOP/s
Check Correctness: GEMM + RMSNormScale + RoPe
abs mean:     0.424081
abs max:          3.75
err mean:  3.08603e-07
err max:     0.0078125
rel mean:  1.79464e-06
rel max:     0.0078125

Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + RoPe on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 247.827 W min 247.827 W max 247.827 W (1 samples)
Temp: avg 29 C min 29 C max 29 C (1 samples)
Throttle: none
Average Runtime: 27.3917 us
Average Throughput: 627.193 TFLOP/s
Check Correctness: GEMM + RMSNormScale + RoPe
abs mean:     0.603044
abs max:       5.65625
err mean:  1.09746e-06
err max:      0.015625
rel mean:  4.05617e-06
rel max:     0.0078125

Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + RoPe on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (7 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (7 samples)
Power: avg 258.469 W min 258.469 W max 258.469 W (7 samples)
Temp: avg 30 C min 30 C max 30 C (7 samples)
Throttle: none
Average Runtime: 93.9418 us
Average Throughput: 1463.02 TFLOP/s
Check Correctness: GEMM + RMSNormScale + RoPe
abs mean:     0.853686
abs max:         8.375
err mean:  3.32704e-06
err max:       0.03125
rel mean:  9.37486e-06
rel max:     0.0143885

Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + RoPe on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (69 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (69 samples)
Power: avg 365.249 W min 365.249 W max 365.249 W (69 samples)
Temp: avg 32 C min 32 C max 32 C (69 samples)
Throttle: none
Average Runtime: 706.204 us
Average Throughput: 1556.93 TFLOP/s
Check Correctness: GEMM + RMSNormScale + RoPe
abs mean:      1.20642
abs max:            12
err mean:  1.00261e-05
err max:        0.0625
rel mean:  2.12331e-05
rel max:      0.035461

Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + RoPe on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 600 J
SM Clock: avg 1492.77 MHz min 1290 MHz max 1965 MHz (607 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (607 samples)
Power: avg 553.772 W min 360.931 W max 747.428 W (607 samples)
Temp: avg 42.9143 C min 32 C max 45 C (607 samples)
Throttle: SwPowerCap
Average Runtime: 6069.83 us
Average Throughput: 1449.15 TFLOP/s
Check Correctness: GEMM + RMSNormScale + RoPe
abs mean:       1.7011
abs max:         18.75
err mean:  2.99203e-05
err max:        0.0625
rel mean:  4.71938e-05
rel max:      0.102941


```

### Run 5 — Sample Output
```
Shape: 1024 * 1024 * 1024
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + RoPe on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 198.32 W min 198.32 W max 198.32 W (1 samples)
Temp: avg 31 C min 31 C max 31 C (1 samples)
Throttle: none
Average Runtime: 17.5104 us
Average Throughput: 122.64 TFLOP/s
Check Correctness: GEMM + RMSNormScale + RoPe
abs mean:     0.424081
abs max:          3.75
err mean:  3.08603e-07
err max:     0.0078125
rel mean:  1.79464e-06
rel max:     0.0078125

Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + RoPe on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 200.23 W min 200.23 W max 200.23 W (1 samples)
Temp: avg 31 C min 31 C max 31 C (1 samples)
Throttle: none
Average Runtime: 27.2077 us
Average Throughput: 631.435 TFLOP/s
Check Correctness: GEMM + RMSNormScale + RoPe
abs mean:     0.603044
abs max:       5.65625
err mean:  1.09746e-06
err max:      0.015625
rel mean:  4.05617e-06
rel max:     0.0078125

Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + RoPe on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 212.312 W min 212.312 W max 212.312 W (1 samples)
Temp: avg 32 C min 32 C max 32 C (1 samples)
Throttle: none
Average Runtime: 91.5354 us
Average Throughput: 1501.48 TFLOP/s
Check Correctness: GEMM + RMSNormScale + RoPe
abs mean:     0.853686
abs max:         8.375
err mean:  3.32704e-06
err max:       0.03125
rel mean:  9.37486e-06
rel max:     0.0143885

Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + RoPe on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 111 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 225.056 W min 225.056 W max 225.056 W (1 samples)
Temp: avg 32 C min 32 C max 32 C (1 samples)
Throttle: none
Average Runtime: 682.518 us
Average Throughput: 1610.96 TFLOP/s
Check Correctness: GEMM + RMSNormScale + RoPe
abs mean:      1.20642
abs max:            12
err mean:  1.00261e-05
err max:        0.0625
rel mean:  2.12331e-05
rel max:      0.035461

Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + RoPe on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 602 J
SM Clock: avg 1380.29 MHz min 1170 MHz max 1965 MHz (517 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (517 samples)
Power: avg 524.558 W min 320.664 W max 744.572 W (517 samples)
Temp: avg 44.2244 C min 34 C max 48 C (517 samples)
Throttle: SwPowerCap
Average Runtime: 6107.82 us
Average Throughput: 1440.14 TFLOP/s
Check Correctness: GEMM + RMSNormScale + RoPe
abs mean:       1.7011
abs max:         18.75
err mean:  2.99203e-05
err max:        0.0625
rel mean:  4.71938e-05
rel max:      0.102941

```

---

## 500 Warmup Iterations

Averaged over 5 runs (`make bench`), 500 warmup iterations, uniform distribution [-1, 1].

| Matrix Size | Run 1   | Run 2   | Run 3   | Run 4   | Run 5   | Avg      | % cuBLAS | % cuBLASLt |
|-------------|---------|---------|---------|---------|---------|----------|----------|------------|
| 1024        | 123.945 | 123.512 | 124.018 | 123.651 | 123.434 | 123.712  | 25.3     | 25.4       |
| 2048        | 643.545 | 641.078 | 642.559 | 639.147 | 637.198 | 640.705  | 50.7     | 51.2       |
| 4096        | 1311.34 | 1419.10 | 1334.57 | 1305.01 | 1341.76 | 1342.356 | 98.0     | 99.9       |
| 8192        | 1425.14 | 1385.76 | 1399.61 | 1385.15 | 1415.22 | 1402.176 | 103.5    | 103.6      |
| 16384       | 1402.77 | 1414.76 | 1405.43 | 1299.54 | 1370.99 | 1378.698 | 99.1     | 98.3       |

### Run 1 — Sample Output
```
Shape: 1024 * 1024 * 1024
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + RoPe on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 243.015 W min 243.015 W max 243.015 W (1 samples)
Temp: avg 30 C min 30 C max 30 C (1 samples)
Throttle: none
Average Runtime: 17.3261 us
Average Throughput: 123.945 TFLOP/s
Check Correctness: GEMM + RMSNormScale + RoPe
abs mean:     0.424081
abs max:          3.75
err mean:  3.08603e-07
err max:     0.0078125
rel mean:  1.79464e-06
rel max:     0.0078125

Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + RoPe on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 244.737 W min 244.737 W max 244.737 W (1 samples)
Temp: avg 31 C min 31 C max 31 C (1 samples)
Throttle: none
Average Runtime: 26.6957 us
Average Throughput: 643.545 TFLOP/s
Check Correctness: GEMM + RMSNormScale + RoPe
abs mean:     0.603044
abs max:       5.65625
err mean:  1.09746e-06
err max:      0.015625
rel mean:  4.05617e-06
rel max:     0.0078125

Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + RoPe on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (16 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (16 samples)
Power: avg 266.584 W min 266.584 W max 266.584 W (16 samples)
Temp: avg 31 C min 31 C max 31 C (16 samples)
Throttle: none
Average Runtime: 104.808 us
Average Throughput: 1311.34 TFLOP/s
Check Correctness: GEMM + RMSNormScale + RoPe
abs mean:     0.853686
abs max:         8.375
err mean:  3.32704e-06
err max:       0.03125
rel mean:  9.37486e-06
rel max:     0.0143885

Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + RoPe on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 470 J
SM Clock: avg 1431.18 MHz min 1297 MHz max 1965 MHz (376 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (376 samples)
Power: avg 491.327 W min 355.895 W max 635.346 W (376 samples)
Temp: avg 41.0559 C min 32 C max 45 C (376 samples)
Throttle: SwPowerCap
Average Runtime: 771.51 us
Average Throughput: 1425.14 TFLOP/s
Check Correctness: GEMM + RMSNormScale + RoPe
abs mean:      1.20642
abs max:            12
err mean:  1.00261e-05
err max:        0.0625
rel mean:  2.12331e-05
rel max:      0.035461

Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + RoPe on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3768 J
SM Clock: avg 1318.56 MHz min 1200 MHz max 1965 MHz (3494 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (3494 samples)
Power: avg 910.662 W min 357.022 W max 1007.93 W (3494 samples)
Temp: avg 47.5512 C min 42 C max 49 C (3494 samples)
Throttle: SwPowerCap
Average Runtime: 6270.52 us
Average Throughput: 1402.77 TFLOP/s
Check Correctness: GEMM + RMSNormScale + RoPe
abs mean:       1.7011
abs max:         18.75
err mean:  2.99203e-05
err max:        0.0625
rel mean:  4.71938e-05
rel max:      0.102941


```

### Run 2 — Sample Output
```
Shape: 1024 * 1024 * 1024
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + RoPe on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (3 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (3 samples)
Power: avg 211.235 W min 211.235 W max 211.235 W (3 samples)
Temp: avg 27 C min 27 C max 27 C (3 samples)
Throttle: none
Average Runtime: 17.3869 us
Average Throughput: 123.512 TFLOP/s
Check Correctness: GEMM + RMSNormScale + RoPe
abs mean:     0.424081
abs max:          3.75
err mean:  3.08603e-07
err max:     0.0078125
rel mean:  1.79464e-06
rel max:     0.0078125

Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + RoPe on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (10 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (10 samples)
Power: avg 250.967 W min 250.967 W max 250.967 W (10 samples)
Temp: avg 27 C min 27 C max 27 C (10 samples)
Throttle: none
Average Runtime: 26.7984 us
Average Throughput: 641.078 TFLOP/s
Check Correctness: GEMM + RMSNormScale + RoPe
abs mean:     0.603044
abs max:       5.65625
err mean:  1.09746e-06
err max:      0.015625
rel mean:  4.05617e-06
rel max:     0.0078125

Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + RoPe on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 43 J
SM Clock: avg 1943.2 MHz min 1747 MHz max 1965 MHz (50 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (50 samples)
Power: avg 273.168 W min 269.393 W max 316.576 W (50 samples)
Temp: avg 28.36 C min 28 C max 34 C (50 samples)
Throttle: none
Average Runtime: 96.8493 us
Average Throughput: 1419.1 TFLOP/s
Check Correctness: GEMM + RMSNormScale + RoPe
abs mean:     0.853686
abs max:         8.375
err mean:  3.32704e-06
err max:       0.03125
rel mean:  9.37486e-06
rel max:     0.0143885

Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + RoPe on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 395 J
SM Clock: avg 1517.7 MHz min 1365 MHz max 1965 MHz (427 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (427 samples)
Power: avg 484.172 W min 365.334 W max 632.191 W (427 samples)
Temp: avg 37.1241 C min 29 C max 41 C (427 samples)
Throttle: SwPowerCap
Average Runtime: 793.436 us
Average Throughput: 1385.76 TFLOP/s
Check Correctness: GEMM + RMSNormScale + RoPe
abs mean:      1.20642
abs max:            12
err mean:  1.00261e-05
err max:        0.0625
rel mean:  2.12331e-05
rel max:      0.035461

Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + RoPe on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3774 J
SM Clock: avg 1284.98 MHz min 1170 MHz max 1965 MHz (3546 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (3546 samples)
Power: avg 908.176 W min 370.96 W max 1017.11 W (3546 samples)
Temp: avg 43.8889 C min 31 C max 46 C (3546 samples)
Throttle: SwPowerCap
Average Runtime: 6217.38 us
Average Throughput: 1414.76 TFLOP/s
Check Correctness: GEMM + RMSNormScale + RoPe
abs mean:       1.7011
abs max:         18.75
err mean:  2.99203e-05
err max:        0.0625
rel mean:  4.71938e-05
rel max:      0.102941

```

### Run 3 — Sample Output
```
Shape: 1024 * 1024 * 1024
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + RoPe on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 24 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 225.881 W min 225.881 W max 225.881 W (1 samples)
Temp: avg 31 C min 31 C max 31 C (1 samples)
Throttle: none
Average Runtime: 17.3158 us
Average Throughput: 124.018 TFLOP/s
Check Correctness: GEMM + RMSNormScale + RoPe
abs mean:     0.424081
abs max:          3.75
err mean:  3.08603e-07
err max:     0.0078125
rel mean:  1.79464e-06
rel max:     0.0078125

Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + RoPe on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (12 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (12 samples)
Power: avg 251.262 W min 248.616 W max 256.554 W (12 samples)
Temp: avg 31 C min 31 C max 31 C (12 samples)
Throttle: none
Average Runtime: 26.7366 us
Average Throughput: 642.559 TFLOP/s
Check Correctness: GEMM + RMSNormScale + RoPe
abs mean:     0.603044
abs max:       5.65625
err mean:  1.09746e-06
err max:      0.015625
rel mean:  4.05617e-06
rel max:     0.0078125

Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + RoPe on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 68 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (44 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (44 samples)
Power: avg 271.696 W min 271.696 W max 271.696 W (44 samples)
Temp: avg 32 C min 32 C max 32 C (44 samples)
Throttle: none
Average Runtime: 102.983 us
Average Throughput: 1334.57 TFLOP/s
Check Correctness: GEMM + RMSNormScale + RoPe
abs mean:     0.853686
abs max:         8.375
err mean:  3.32704e-06
err max:       0.03125
rel mean:  9.37486e-06
rel max:     0.0143885

Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + RoPe on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 474 J
SM Clock: avg 1588.93 MHz min 1372 MHz max 1965 MHz (419 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (419 samples)
Power: avg 499.018 W min 365.839 W max 623.514 W (419 samples)
Temp: avg 41.136 C min 34 C max 45 C (419 samples)
Throttle: SwPowerCap
Average Runtime: 785.582 us
Average Throughput: 1399.61 TFLOP/s
Check Correctness: GEMM + RMSNormScale + RoPe
abs mean:      1.20642
abs max:            12
err mean:  1.00261e-05
err max:        0.0625
rel mean:  2.12331e-05
rel max:      0.035461

Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + RoPe on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3686 J
SM Clock: avg 1345.61 MHz min 1290 MHz max 1965 MHz (3465 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (3465 samples)
Power: avg 914.338 W min 366.923 W max 1029.77 W (3465 samples)
Temp: avg 47.574 C min 35 C max 50 C (3465 samples)
Throttle: SwPowerCap
Average Runtime: 6258.66 us
Average Throughput: 1405.43 TFLOP/s
Check Correctness: GEMM + RMSNormScale + RoPe
abs mean:       1.7011
abs max:         18.75
err mean:  2.99203e-05
err max:        0.0625
rel mean:  4.71938e-05
rel max:      0.102941


```

### Run 4 — Sample Output
```
Shape: 1024 * 1024 * 1024
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + RoPe on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 25 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (3 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (3 samples)
Power: avg 249.946 W min 249.946 W max 249.946 W (3 samples)
Temp: avg 27 C min 27 C max 27 C (3 samples)
Throttle: none
Average Runtime: 17.3674 us
Average Throughput: 123.651 TFLOP/s
Check Correctness: GEMM + RMSNormScale + RoPe
abs mean:     0.424081
abs max:          3.75
err mean:  3.08603e-07
err max:     0.0078125
rel mean:  1.79464e-06
rel max:     0.0078125

Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + RoPe on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 32 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (9 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (9 samples)
Power: avg 253.505 W min 253.505 W max 253.505 W (9 samples)
Temp: avg 27 C min 27 C max 27 C (9 samples)
Throttle: none
Average Runtime: 26.8794 us
Average Throughput: 639.147 TFLOP/s
Check Correctness: GEMM + RMSNormScale + RoPe
abs mean:     0.603044
abs max:       5.65625
err mean:  1.09746e-06
err max:      0.015625
rel mean:  4.05617e-06
rel max:     0.0078125

Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + RoPe on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (49 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (49 samples)
Power: avg 287.012 W min 269.063 W max 289.517 W (49 samples)
Temp: avg 28 C min 28 C max 28 C (49 samples)
Throttle: none
Average Runtime: 105.316 us
Average Throughput: 1305.01 TFLOP/s
Check Correctness: GEMM + RMSNormScale + RoPe
abs mean:     0.853686
abs max:         8.375
err mean:  3.32704e-06
err max:       0.03125
rel mean:  9.37486e-06
rel max:     0.0143885

Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + RoPe on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 444 J
SM Clock: avg 1463.62 MHz min 1320 MHz max 1965 MHz (396 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (396 samples)
Power: avg 497.869 W min 383.088 W max 646.446 W (396 samples)
Temp: avg 37.4394 C min 29 C max 43 C (396 samples)
Throttle: SwPowerCap
Average Runtime: 793.784 us
Average Throughput: 1385.15 TFLOP/s
Check Correctness: GEMM + RMSNormScale + RoPe
abs mean:      1.20642
abs max:            12
err mean:  1.00261e-05
err max:        0.0625
rel mean:  2.12331e-05
rel max:      0.035461

Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + RoPe on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4056 J
SM Clock: avg 1215.74 MHz min 1110 MHz max 1965 MHz (3816 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (3816 samples)
Power: avg 913.087 W min 377.405 W max 1010.39 W (3816 samples)
Temp: avg 43.7607 C min 31 C max 46 C (3816 samples)
Throttle: SwPowerCap
Average Runtime: 6768.64 us
Average Throughput: 1299.54 TFLOP/s
Check Correctness: GEMM + RMSNormScale + RoPe
abs mean:       1.7011
abs max:         18.75
err mean:  2.99203e-05
err max:        0.0625
rel mean:  4.71938e-05
rel max:      0.102941

```

### Run 5 — Sample Output
```
Shape: 1024 * 1024 * 1024
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + RoPe on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 25 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (3 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (3 samples)
Power: avg 249.172 W min 249.172 W max 249.172 W (3 samples)
Temp: avg 27 C min 27 C max 27 C (3 samples)
Throttle: none
Average Runtime: 17.3978 us
Average Throughput: 123.434 TFLOP/s
Check Correctness: GEMM + RMSNormScale + RoPe
abs mean:     0.424081
abs max:          3.75
err mean:  3.08603e-07
err max:     0.0078125
rel mean:  1.79464e-06
rel max:     0.0078125

Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + RoPe on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 27 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (10 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (10 samples)
Power: avg 251.594 W min 251.594 W max 251.594 W (10 samples)
Temp: avg 27 C min 27 C max 27 C (10 samples)
Throttle: none
Average Runtime: 26.9616 us
Average Throughput: 637.198 TFLOP/s
Check Correctness: GEMM + RMSNormScale + RoPe
abs mean:     0.603044
abs max:       5.65625
err mean:  1.09746e-06
err max:      0.015625
rel mean:  4.05617e-06
rel max:     0.0078125

Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + RoPe on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 65 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (42 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (42 samples)
Power: avg 275.738 W min 268.75 W max 278.533 W (42 samples)
Temp: avg 28 C min 28 C max 28 C (42 samples)
Throttle: none
Average Runtime: 102.432 us
Average Throughput: 1341.76 TFLOP/s
Check Correctness: GEMM + RMSNormScale + RoPe
abs mean:     0.853686
abs max:         8.375
err mean:  3.32704e-06
err max:       0.03125
rel mean:  9.37486e-06
rel max:     0.0143885

Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + RoPe on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 489 J
SM Clock: avg 1542.3 MHz min 1372 MHz max 1965 MHz (428 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (428 samples)
Power: avg 486.232 W min 370.195 W max 658.786 W (428 samples)
Temp: avg 35.9369 C min 29 C max 41 C (428 samples)
Throttle: SwPowerCap
Average Runtime: 776.919 us
Average Throughput: 1415.22 TFLOP/s
Check Correctness: GEMM + RMSNormScale + RoPe
abs mean:      1.20642
abs max:            12
err mean:  1.00261e-05
err max:        0.0625
rel mean:  2.12331e-05
rel max:      0.035461

Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + RoPe on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3780 J
SM Clock: avg 1298.07 MHz min 1200 MHz max 1965 MHz (3638 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (3638 samples)
Power: avg 910.549 W min 375.001 W max 1004.23 W (3638 samples)
Temp: avg 43.1061 C min 31 C max 45 C (3638 samples)
Throttle: SwPowerCap
Average Runtime: 6415.89 us
Average Throughput: 1370.99 TFLOP/s
Check Correctness: GEMM + RMSNormScale + RoPe
abs mean:       1.7011
abs max:         18.75
err mean:  2.99203e-05
err max:        0.0625
rel mean:  4.71938e-05
rel max:      0.102941


```
