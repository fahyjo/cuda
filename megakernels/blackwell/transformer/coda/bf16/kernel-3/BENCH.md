# GEMM + RMSNorm Scale + SwiGLU Bench

## Overview

This kernel fuses an RMSNorm scale and SwiGLU into the bf16 GEMM epilogue. Throughput is reported in TFLOP/s (`2·M·N·K / runtime`), averaged over 100 benchmark iterations per run on a single B200 (Modal). Each row reports 5 runs of `make bench` plus their average, at a fixed warmup-iteration count. Inputs are drawn from a uniform distribution [-1, 1]; correctness is checked against a reference GEMM + RMSNorm Scale + SwiGLU.

`% cuBLAS` and `% cuBLASLt` are the 5-run average throughput as a percentage of the respective bf16 plain-GEMM baseline (`kernels/b200/gemm/bf16/baselines/cublas`, `kernels/b200/gemm/bf16/baselines/cublaslt`) for the matching warmup config. This kernel fuses an RMSNorm scale + SwiGLU into the GEMM epilogue, and therefore the plain-GEMM baseline is a throughput upper bound.

### 10 Warmup Iterations

| Matrix Size | Run 1   | Run 2   | Run 3   | Run 4   | Run 5   | Avg      | % cuBLAS | % cuBLASLt |
|-------------|---------|---------|---------|---------|---------|----------|----------|------------|
| 1024        | 133.407 | 132.396 | 131.568 | 132.315 | 133.068 | 132.551  | 27.4     | 27.4       |
| 2048        | 675.921 | 659.741 | 656.908 | 668.423 | 649.022 | 662.003  | 53.8     | 53.8       |
| 4096        | 1499.47 | 1477.33 | 1539.31 | 1494.95 | 1513.51 | 1504.914 | 100.1    | 100.2      |
| 8192        | 1666.13 | 1543.08 | 1649.85 | 1589.71 | 1664.27 | 1622.608 | 106.6    | 105.3      |
| 16384       | 1384.18 | 1336.85 | 1478.87 | 1435.66 | 1427.27 | 1412.566 | 98.1     | 98.6       |

### 500 Warmup Iterations

| Matrix Size | Run 1   | Run 2   | Run 3   | Run 4   | Run 5   | Avg      | % cuBLAS | % cuBLASLt |
|-------------|---------|---------|---------|---------|---------|----------|----------|------------|
| 1024        | 132.480 | 132.970 | 132.652 | 132.815 | 132.480 | 132.679  | 27.2     | 27.2       |
| 2048        | 670.820 | 676.782 | 670.276 | 672.973 | 670.820 | 672.334  | 53.2     | 53.8       |
| 4096        | 1410.59 | 1375.33 | 1438.70 | 1364.14 | 1300.94 | 1377.940 | 100.6    | 102.6      |
| 8192        | 1419.49 | 1442.35 | 1456.47 | 1417.50 | 1318.11 | 1410.784 | 104.1    | 104.2      |
| 16384       | 1329.68 | 1474.05 | 1318.16 | 1390.71 | 1320.75 | 1366.670 | 98.2     | 97.5       |

## 10 Warmup Iterations

Averaged over 5 runs (`make bench`), 10 warmup iterations, uniform distribution [-1, 1].

| Matrix Size | Run 1   | Run 2   | Run 3   | Run 4   | Run 5   | Avg      | % cuBLAS | % cuBLASLt |
|-------------|---------|---------|---------|---------|---------|----------|----------|------------|
| 1024        | 133.407 | 132.396 | 131.568 | 132.315 | 133.068 | 132.551  | 27.4     | 27.4       |
| 2048        | 675.921 | 659.741 | 656.908 | 668.423 | 649.022 | 662.003  | 53.8     | 53.8       |
| 4096        | 1499.47 | 1477.33 | 1539.31 | 1494.95 | 1513.51 | 1504.914 | 100.1    | 100.2      |
| 8192        | 1666.13 | 1543.08 | 1649.85 | 1589.71 | 1664.27 | 1622.608 | 106.6    | 105.3      |
| 16384       | 1384.18 | 1336.85 | 1478.87 | 1435.66 | 1427.27 | 1412.566 | 98.1     | 98.6       |

### Run 1 — Sample Output
```
Shape: 1024 * 1024 * 1024
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + SwiGLU on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 25 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 242.221 W min 242.221 W max 242.221 W (1 samples)
Temp: avg 35 C min 35 C max 35 C (1 samples)
Throttle: none
Average Runtime: 16.0973 us
Average Throughput: 133.407 TFLOP/s
Check Correctness: GEMM + RMSNorm Scale + SwiGLU
abs mean:     0.100724
abs max:         6.875
err mean:   1.4971e-07
err max:    0.00390625
rel mean:  2.45748e-06
rel max:    0.00775194

Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + SwiGLU on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 254.953 W min 254.953 W max 254.953 W (1 samples)
Temp: avg 35 C min 35 C max 35 C (1 samples)
Throttle: none
Average Runtime: 25.417 us
Average Throughput: 675.921 TFLOP/s
Check Correctness: GEMM + RMSNorm Scale + SwiGLU
abs mean:     0.203381
abs max:         12.75
err mean:  7.55943e-07
err max:       0.03125
rel mean:   5.4085e-06
rel max:     0.0078125

Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + SwiGLU on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (8 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (8 samples)
Power: avg 269.855 W min 269.855 W max 269.855 W (8 samples)
Temp: avg 36 C min 36 C max 36 C (8 samples)
Throttle: none
Average Runtime: 91.6582 us
Average Throughput: 1499.47 TFLOP/s
Check Correctness: GEMM + RMSNorm Scale + SwiGLU
abs mean:     0.407181
abs max:          33.5
err mean:  2.96486e-06
err max:        0.0625
rel mean:  1.29369e-05
rel max:      0.011236

Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + SwiGLU on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 84 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (54 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (54 samples)
Power: avg 373.882 W min 373.882 W max 373.882 W (54 samples)
Temp: avg 38 C min 38 C max 38 C (54 samples)
Throttle: none
Average Runtime: 659.918 us
Average Throughput: 1666.13 TFLOP/s
Check Correctness: GEMM + RMSNorm Scale + SwiGLU
abs mean:     0.813209
abs max:            90
err mean:  1.27968e-05
err max:          0.25
rel mean:  3.12139e-05
rel max:       0.09375

Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + SwiGLU on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 674 J
SM Clock: avg 1407.4 MHz min 1147 MHz max 1965 MHz (635 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (635 samples)
Power: avg 581.496 W min 377.43 W max 804.721 W (635 samples)
Temp: avg 46.8866 C min 38 C max 51 C (635 samples)
Throttle: SwPowerCap
Average Runtime: 6354.71 us
Average Throughput: 1384.18 TFLOP/s
Check Correctness: GEMM + RMSNorm Scale + SwiGLU
abs mean:      1.62045
abs max:           154
err mean:  5.45384e-05
err max:           0.5
rel mean:  7.39484e-05
rel max:      0.323308


```

### Run 2 — Sample Output
```
Shape: 1024 * 1024 * 1024
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + SwiGLU on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 221.229 W min 221.229 W max 221.229 W (1 samples)
Temp: avg 34 C min 34 C max 34 C (1 samples)
Throttle: none
Average Runtime: 16.2202 us
Average Throughput: 132.396 TFLOP/s
Check Correctness: GEMM + RMSNorm Scale + SwiGLU
abs mean:     0.100724
abs max:         6.875
err mean:   1.4971e-07
err max:    0.00390625
rel mean:  2.45748e-06
rel max:    0.00775194

Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + SwiGLU on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (2 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (2 samples)
Power: avg 250.86 W min 250.86 W max 250.86 W (2 samples)
Temp: avg 34 C min 34 C max 34 C (2 samples)
Throttle: none
Average Runtime: 26.0403 us
Average Throughput: 659.741 TFLOP/s
Check Correctness: GEMM + RMSNorm Scale + SwiGLU
abs mean:     0.203381
abs max:         12.75
err mean:  7.55943e-07
err max:       0.03125
rel mean:   5.4085e-06
rel max:     0.0078125

Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + SwiGLU on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (7 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (7 samples)
Power: avg 273.962 W min 273.962 W max 273.962 W (7 samples)
Temp: avg 36 C min 36 C max 36 C (7 samples)
Throttle: none
Average Runtime: 93.032 us
Average Throughput: 1477.33 TFLOP/s
Check Correctness: GEMM + RMSNorm Scale + SwiGLU
abs mean:     0.407181
abs max:          33.5
err mean:  2.96486e-06
err max:        0.0625
rel mean:  1.29369e-05
rel max:      0.011236

Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + SwiGLU on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 78 J
SM Clock: avg 1786.99 MHz min 1582 MHz max 1965 MHz (71 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (71 samples)
Power: avg 396.641 W min 383.794 W max 413.218 W (71 samples)
Temp: avg 40.493 C min 37 C max 45 C (71 samples)
Throttle: none
Average Runtime: 712.542 us
Average Throughput: 1543.08 TFLOP/s
Check Correctness: GEMM + RMSNorm Scale + SwiGLU
abs mean:     0.813209
abs max:            90
err mean:  1.27968e-05
err max:          0.25
rel mean:  3.12139e-05
rel max:       0.09375

Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + SwiGLU on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 769 J
SM Clock: avg 1402.93 MHz min 1042 MHz max 1965 MHz (662 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (662 samples)
Power: avg 599.364 W min 386.978 W max 841.781 W (662 samples)
Temp: avg 47.2432 C min 39 C max 50 C (662 samples)
Throttle: SwPowerCap
Average Runtime: 6579.69 us
Average Throughput: 1336.85 TFLOP/s
Check Correctness: GEMM + RMSNorm Scale + SwiGLU
abs mean:      1.62045
abs max:           154
err mean:  5.45384e-05
err max:           0.5
rel mean:  7.39484e-05
rel max:      0.323308


```

### Run 3 — Sample Output
```
Shape: 1024 * 1024 * 1024
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + SwiGLU on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 202.598 W min 202.598 W max 202.598 W (1 samples)
Temp: avg 33 C min 33 C max 33 C (1 samples)
Throttle: none
Average Runtime: 16.3222 us
Average Throughput: 131.568 TFLOP/s
Check Correctness: GEMM + RMSNorm Scale + SwiGLU
abs mean:     0.100724
abs max:         6.875
err mean:   1.4971e-07
err max:    0.00390625
rel mean:  2.45748e-06
rel max:    0.00775194

Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + SwiGLU on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 205.102 W min 205.102 W max 205.102 W (1 samples)
Temp: avg 33 C min 33 C max 33 C (1 samples)
Throttle: none
Average Runtime: 26.1526 us
Average Throughput: 656.908 TFLOP/s
Check Correctness: GEMM + RMSNorm Scale + SwiGLU
abs mean:     0.203381
abs max:         12.75
err mean:  7.55943e-07
err max:       0.03125
rel mean:   5.4085e-06
rel max:     0.0078125

Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + SwiGLU on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (4 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (4 samples)
Power: avg 219.793 W min 219.793 W max 219.793 W (4 samples)
Temp: avg 34 C min 34 C max 34 C (4 samples)
Throttle: none
Average Runtime: 89.2861 us
Average Throughput: 1539.31 TFLOP/s
Check Correctness: GEMM + RMSNorm Scale + SwiGLU
abs mean:     0.407181
abs max:          33.5
err mean:  2.96486e-06
err max:        0.0625
rel mean:  1.29369e-05
rel max:      0.011236

Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + SwiGLU on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 88 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (46 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (46 samples)
Power: avg 308.337 W min 308.337 W max 308.337 W (46 samples)
Temp: avg 35 C min 35 C max 35 C (46 samples)
Throttle: none
Average Runtime: 666.431 us
Average Throughput: 1649.85 TFLOP/s
Check Correctness: GEMM + RMSNorm Scale + SwiGLU
abs mean:     0.813209
abs max:            90
err mean:  1.27968e-05
err max:          0.25
rel mean:  3.12139e-05
rel max:       0.09375

Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + SwiGLU on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 654 J
SM Clock: avg 1480.91 MHz min 1237 MHz max 1965 MHz (485 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (485 samples)
Power: avg 528.832 W min 325.786 W max 708.045 W (485 samples)
Temp: avg 45.7175 C min 36 C max 49 C (485 samples)
Throttle: SwPowerCap
Average Runtime: 5947.85 us
Average Throughput: 1478.87 TFLOP/s
Check Correctness: GEMM + RMSNorm Scale + SwiGLU
abs mean:      1.62045
abs max:           154
err mean:  5.45384e-05
err max:           0.5
rel mean:  7.39484e-05
rel max:      0.323308

```

### Run 4 — Sample Output
```
Shape: 1024 * 1024 * 1024
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + SwiGLU on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 242.2 W min 242.2 W max 242.2 W (1 samples)
Temp: avg 31 C min 31 C max 31 C (1 samples)
Throttle: none
Average Runtime: 16.2301 us
Average Throughput: 132.315 TFLOP/s
Check Correctness: GEMM + RMSNorm Scale + SwiGLU
abs mean:     0.100724
abs max:         6.875
err mean:   1.4971e-07
err max:    0.00390625
rel mean:  2.45748e-06
rel max:    0.00775194

Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + SwiGLU on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 242.03 W min 242.03 W max 242.03 W (1 samples)
Temp: avg 31 C min 31 C max 31 C (1 samples)
Throttle: none
Average Runtime: 25.7021 us
Average Throughput: 668.423 TFLOP/s
Check Correctness: GEMM + RMSNorm Scale + SwiGLU
abs mean:     0.203381
abs max:         12.75
err mean:  7.55943e-07
err max:       0.03125
rel mean:   5.4085e-06
rel max:     0.0078125

Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + SwiGLU on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (4 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (4 samples)
Power: avg 258.542 W min 258.542 W max 258.542 W (4 samples)
Temp: avg 33 C min 33 C max 33 C (4 samples)
Throttle: none
Average Runtime: 91.9354 us
Average Throughput: 1494.95 TFLOP/s
Check Correctness: GEMM + RMSNorm Scale + SwiGLU
abs mean:     0.407181
abs max:          33.5
err mean:  2.96486e-06
err max:        0.0625
rel mean:  1.29369e-05
rel max:      0.011236

Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + SwiGLU on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (53 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (53 samples)
Power: avg 374.441 W min 361.198 W max 380.695 W (53 samples)
Temp: avg 34 C min 34 C max 34 C (53 samples)
Throttle: none
Average Runtime: 691.645 us
Average Throughput: 1589.71 TFLOP/s
Check Correctness: GEMM + RMSNorm Scale + SwiGLU
abs mean:     0.813209
abs max:            90
err mean:  1.27968e-05
err max:          0.25
rel mean:  3.12139e-05
rel max:       0.09375

Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + SwiGLU on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 604 J
SM Clock: avg 1439.45 MHz min 1290 MHz max 1965 MHz (428 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (428 samples)
Power: avg 555.89 W min 363.388 W max 766.39 W (428 samples)
Temp: avg 43.9182 C min 35 C max 47 C (428 samples)
Throttle: SwPowerCap
Average Runtime: 6126.86 us
Average Throughput: 1435.66 TFLOP/s
Check Correctness: GEMM + RMSNorm Scale + SwiGLU
abs mean:      1.62045
abs max:           154
err mean:  5.45384e-05
err max:           0.5
rel mean:  7.39484e-05
rel max:      0.323308


```

### Run 5 — Sample Output
```
Shape: 1024 * 1024 * 1024
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + SwiGLU on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 224.11 W min 224.11 W max 224.11 W (1 samples)
Temp: avg 29 C min 29 C max 29 C (1 samples)
Throttle: none
Average Runtime: 16.1382 us
Average Throughput: 133.068 TFLOP/s
Check Correctness: GEMM + RMSNorm Scale + SwiGLU
abs mean:     0.100724
abs max:         6.875
err mean:   1.4971e-07
err max:    0.00390625
rel mean:  2.45748e-06
rel max:    0.00775194

Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + SwiGLU on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 245.265 W min 245.265 W max 245.265 W (1 samples)
Temp: avg 29 C min 29 C max 29 C (1 samples)
Throttle: none
Average Runtime: 26.4704 us
Average Throughput: 649.022 TFLOP/s
Check Correctness: GEMM + RMSNorm Scale + SwiGLU
abs mean:     0.203381
abs max:         12.75
err mean:  7.55943e-07
err max:       0.03125
rel mean:   5.4085e-06
rel max:     0.0078125

Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + SwiGLU on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (9 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (9 samples)
Power: avg 257.588 W min 252.314 W max 261.807 W (9 samples)
Temp: avg 29.4444 C min 29 C max 30 C (9 samples)
Throttle: none
Average Runtime: 90.8083 us
Average Throughput: 1513.51 TFLOP/s
Check Correctness: GEMM + RMSNorm Scale + SwiGLU
abs mean:     0.407181
abs max:          33.5
err mean:  2.96486e-06
err max:        0.0625
rel mean:  1.29369e-05
rel max:      0.011236

Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + SwiGLU on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 37 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (41 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (41 samples)
Power: avg 360.294 W min 360.294 W max 360.294 W (41 samples)
Temp: avg 31 C min 31 C max 31 C (41 samples)
Throttle: none
Average Runtime: 660.655 us
Average Throughput: 1664.27 TFLOP/s
Check Correctness: GEMM + RMSNorm Scale + SwiGLU
abs mean:     0.813209
abs max:            90
err mean:  1.27968e-05
err max:          0.25
rel mean:  3.12139e-05
rel max:       0.09375

Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + SwiGLU on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 677 J
SM Clock: avg 1480.09 MHz min 1237 MHz max 1965 MHz (628 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (628 samples)
Power: avg 575.863 W min 374.356 W max 763.301 W (628 samples)
Temp: avg 42.0971 C min 34 C max 45 C (628 samples)
Throttle: SwPowerCap
Average Runtime: 6162.87 us
Average Throughput: 1427.27 TFLOP/s
Check Correctness: GEMM + RMSNorm Scale + SwiGLU
abs mean:      1.62045
abs max:           154
err mean:  5.45384e-05
err max:           0.5
rel mean:  7.39484e-05
rel max:      0.323308

```

---

## 500 Warmup Iterations

Averaged over 5 runs (`make bench`), 500 warmup iterations, uniform distribution [-1, 1].

| Matrix Size | Run 1   | Run 2   | Run 3   | Run 4   | Run 5   | Avg      | % cuBLAS | % cuBLASLt |
|-------------|---------|---------|---------|---------|---------|----------|----------|------------|
| 1024        | 132.480 | 132.970 | 132.652 | 132.815 | 132.480 | 132.679  | 27.2     | 27.2       |
| 2048        | 670.820 | 676.782 | 670.276 | 672.973 | 670.820 | 672.334  | 53.2     | 53.8       |
| 4096        | 1410.59 | 1375.33 | 1438.70 | 1364.14 | 1300.94 | 1377.940 | 100.6    | 102.6      |
| 8192        | 1419.49 | 1442.35 | 1456.47 | 1417.50 | 1318.11 | 1410.784 | 104.1    | 104.2      |
| 16384       | 1329.68 | 1474.05 | 1318.16 | 1390.71 | 1320.75 | 1366.670 | 98.2     | 97.5       |

### Run 1 — Sample Output
```
Shape: 1024 * 1024 * 1024
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + SwiGLU on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (3 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (3 samples)
Power: avg 224.028 W min 224.028 W max 224.028 W (3 samples)
Temp: avg 28 C min 28 C max 28 C (3 samples)
Throttle: none
Average Runtime: 16.2099 us
Average Throughput: 132.48 TFLOP/s
Check Correctness: GEMM + RMSNorm Scale + SwiGLU
abs mean:     0.100724
abs max:         6.875
err mean:   1.4971e-07
err max:    0.00390625
rel mean:  2.45748e-06
rel max:    0.00775194

Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + SwiGLU on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (11 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (11 samples)
Power: avg 250.489 W min 250.489 W max 250.489 W (11 samples)
Temp: avg 28 C min 28 C max 28 C (11 samples)
Throttle: none
Average Runtime: 25.6102 us
Average Throughput: 670.82 TFLOP/s
Check Correctness: GEMM + RMSNorm Scale + SwiGLU
abs mean:     0.203381
abs max:         12.75
err mean:  7.55943e-07
err max:       0.03125
rel mean:   5.4085e-06
rel max:     0.0078125

Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + SwiGLU on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 66 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (46 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (46 samples)
Power: avg 272.698 W min 270.629 W max 318.205 W (46 samples)
Temp: avg 29.1957 C min 29 C max 38 C (46 samples)
Throttle: none
Average Runtime: 97.4339 us
Average Throughput: 1410.59 TFLOP/s
Check Correctness: GEMM + RMSNorm Scale + SwiGLU
abs mean:     0.407181
abs max:          33.5
err mean:  2.96486e-06
err max:        0.0625
rel mean:  1.29369e-05
rel max:      0.011236

Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + SwiGLU on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 405 J
SM Clock: avg 1485.95 MHz min 1380 MHz max 1965 MHz (416 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (416 samples)
Power: avg 501.387 W min 375.022 W max 634.171 W (416 samples)
Temp: avg 38.8197 C min 31 C max 42 C (416 samples)
Throttle: SwPowerCap
Average Runtime: 774.584 us
Average Throughput: 1419.49 TFLOP/s
Check Correctness: GEMM + RMSNorm Scale + SwiGLU
abs mean:     0.813209
abs max:            90
err mean:  1.27968e-05
err max:          0.25
rel mean:  3.12139e-05
rel max:       0.09375

Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + SwiGLU on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3946 J
SM Clock: avg 1253.84 MHz min 1087 MHz max 1965 MHz (3688 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (3688 samples)
Power: avg 911.604 W min 377.055 W max 1019 W (3688 samples)
Temp: avg 44.7413 C min 32 C max 47 C (3688 samples)
Throttle: SwPowerCap
Average Runtime: 6615.19 us
Average Throughput: 1329.68 TFLOP/s
Check Correctness: GEMM + RMSNorm Scale + SwiGLU
abs mean:      1.62045
abs max:           154
err mean:  5.45384e-05
err max:           0.5
rel mean:  7.39484e-05
rel max:      0.323308

```

### Run 2 — Sample Output
```
Shape: 1024 * 1024 * 1024
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + SwiGLU on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 20 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 180.77 W min 180.77 W max 180.77 W (1 samples)
Temp: avg 32 C min 32 C max 32 C (1 samples)
Throttle: none
Average Runtime: 16.1501 us
Average Throughput: 132.97 TFLOP/s
Check Correctness: GEMM + RMSNorm Scale + SwiGLU
abs mean:     0.100724
abs max:         6.875
err mean:   1.4971e-07
err max:    0.00390625
rel mean:  2.45748e-06
rel max:    0.00775194

Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + SwiGLU on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 198.787 W min 198.787 W max 198.787 W (1 samples)
Temp: avg 33 C min 33 C max 33 C (1 samples)
Throttle: none
Average Runtime: 25.3846 us
Average Throughput: 676.782 TFLOP/s
Check Correctness: GEMM + RMSNorm Scale + SwiGLU
abs mean:     0.203381
abs max:         12.75
err mean:  7.55943e-07
err max:       0.03125
rel mean:   5.4085e-06
rel max:     0.0078125

Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + SwiGLU on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (36 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (36 samples)
Power: avg 222.719 W min 222.719 W max 222.719 W (36 samples)
Temp: avg 33 C min 33 C max 33 C (36 samples)
Throttle: none
Average Runtime: 99.9318 us
Average Throughput: 1375.33 TFLOP/s
Check Correctness: GEMM + RMSNorm Scale + SwiGLU
abs mean:     0.407181
abs max:          33.5
err mean:  2.96486e-06
err max:        0.0625
rel mean:  1.29369e-05
rel max:      0.011236

Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + SwiGLU on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 473 J
SM Clock: avg 1590.49 MHz min 1425 MHz max 1965 MHz (330 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (330 samples)
Power: avg 444.344 W min 315.859 W max 620.408 W (330 samples)
Temp: avg 44.2333 C min 35 C max 48 C (330 samples)
Throttle: SwPowerCap
Average Runtime: 762.308 us
Average Throughput: 1442.35 TFLOP/s
Check Correctness: GEMM + RMSNorm Scale + SwiGLU
abs mean:     0.813209
abs max:            90
err mean:  1.27968e-05
err max:          0.25
rel mean:  3.12139e-05
rel max:       0.09375

Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + SwiGLU on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3552 J
SM Clock: avg 1409.46 MHz min 1357 MHz max 1965 MHz (2773 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (2773 samples)
Power: avg 893.505 W min 324.083 W max 1020.34 W (2773 samples)
Temp: avg 50.8435 C min 37 C max 53 C (2773 samples)
Throttle: SwPowerCap
Average Runtime: 5967.28 us
Average Throughput: 1474.05 TFLOP/s
Check Correctness: GEMM + RMSNorm Scale + SwiGLU
abs mean:      1.62045
abs max:           154
err mean:  5.45384e-05
err max:           0.5
rel mean:  7.39484e-05
rel max:      0.323308

```

### Run 3 — Sample Output
```
Shape: 1024 * 1024 * 1024
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + SwiGLU on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 24 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 209.805 W min 209.805 W max 209.805 W (1 samples)
Temp: avg 34 C min 34 C max 34 C (1 samples)
Throttle: none
Average Runtime: 16.1888 us
Average Throughput: 132.652 TFLOP/s
Check Correctness: GEMM + RMSNorm Scale + SwiGLU
abs mean:     0.100724
abs max:         6.875
err mean:   1.4971e-07
err max:    0.00390625
rel mean:  2.45748e-06
rel max:    0.00775194

Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + SwiGLU on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (2 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (2 samples)
Power: avg 247.225 W min 247.225 W max 247.225 W (2 samples)
Temp: avg 34 C min 34 C max 34 C (2 samples)
Throttle: none
Average Runtime: 25.631 us
Average Throughput: 670.276 TFLOP/s
Check Correctness: GEMM + RMSNorm Scale + SwiGLU
abs mean:     0.203381
abs max:         12.75
err mean:  7.55943e-07
err max:       0.03125
rel mean:   5.4085e-06
rel max:     0.0078125

Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + SwiGLU on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 45 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (43 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (43 samples)
Power: avg 272.215 W min 264.032 W max 289.166 W (43 samples)
Temp: avg 35.6047 C min 35 C max 37 C (43 samples)
Throttle: none
Average Runtime: 95.5299 us
Average Throughput: 1438.7 TFLOP/s
Check Correctness: GEMM + RMSNorm Scale + SwiGLU
abs mean:     0.407181
abs max:          33.5
err mean:  2.96486e-06
err max:        0.0625
rel mean:  1.29369e-05
rel max:      0.011236

Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + SwiGLU on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 482 J
SM Clock: avg 1580.7 MHz min 1387 MHz max 1965 MHz (406 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (406 samples)
Power: avg 490.626 W min 368.043 W max 604.196 W (406 samples)
Temp: avg 44.67 C min 37 C max 48 C (406 samples)
Throttle: SwPowerCap
Average Runtime: 754.913 us
Average Throughput: 1456.47 TFLOP/s
Check Correctness: GEMM + RMSNorm Scale + SwiGLU
abs mean:     0.813209
abs max:            90
err mean:  1.27968e-05
err max:          0.25
rel mean:  3.12139e-05
rel max:       0.09375

Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + SwiGLU on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3776 J
SM Clock: avg 1306.55 MHz min 1215 MHz max 1965 MHz (3529 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (3529 samples)
Power: avg 906.966 W min 368.97 W max 1014.82 W (3529 samples)
Temp: avg 50.5248 C min 38 C max 53 C (3529 samples)
Throttle: SwPowerCap
Average Runtime: 6673.02 us
Average Throughput: 1318.16 TFLOP/s
Check Correctness: GEMM + RMSNorm Scale + SwiGLU
abs mean:      1.62045
abs max:           154
err mean:  5.45384e-05
err max:           0.5
rel mean:  7.39484e-05
rel max:      0.323308

```

### Run 4 — Sample Output
```
Shape: 1024 * 1024 * 1024
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + SwiGLU on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 26 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 256.22 W min 256.22 W max 256.22 W (1 samples)
Temp: avg 36 C min 36 C max 36 C (1 samples)
Throttle: none
Average Runtime: 16.169 us
Average Throughput: 132.815 TFLOP/s
Check Correctness: GEMM + RMSNorm Scale + SwiGLU
abs mean:     0.100724
abs max:         6.875
err mean:   1.4971e-07
err max:    0.00390625
rel mean:  2.45748e-06
rel max:    0.00775194

Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + SwiGLU on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 259.343 W min 259.343 W max 259.343 W (1 samples)
Temp: avg 36 C min 36 C max 36 C (1 samples)
Throttle: none
Average Runtime: 25.5283 us
Average Throughput: 672.973 TFLOP/s
Check Correctness: GEMM + RMSNorm Scale + SwiGLU
abs mean:     0.203381
abs max:         12.75
err mean:  7.55943e-07
err max:       0.03125
rel mean:   5.4085e-06
rel max:     0.0078125

Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + SwiGLU on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 62 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (4 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (4 samples)
Power: avg 298.226 W min 279.807 W max 304.366 W (4 samples)
Temp: avg 40.25 C min 38 C max 41 C (4 samples)
Throttle: none
Average Runtime: 100.752 us
Average Throughput: 1364.14 TFLOP/s
Check Correctness: GEMM + RMSNorm Scale + SwiGLU
abs mean:     0.407181
abs max:          33.5
err mean:  2.96486e-06
err max:        0.0625
rel mean:  1.29369e-05
rel max:      0.011236

Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + SwiGLU on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 474 J
SM Clock: avg 1486.5 MHz min 1357 MHz max 1965 MHz (366 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (366 samples)
Power: avg 510.001 W min 382.137 W max 653.586 W (366 samples)
Temp: avg 46.459 C min 38 C max 50 C (366 samples)
Throttle: SwPowerCap
Average Runtime: 775.67 us
Average Throughput: 1417.5 TFLOP/s
Check Correctness: GEMM + RMSNorm Scale + SwiGLU
abs mean:     0.813209
abs max:            90
err mean:  1.27968e-05
err max:          0.25
rel mean:  3.12139e-05
rel max:       0.09375

Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + SwiGLU on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3751 J
SM Clock: avg 1325.16 MHz min 1170 MHz max 1965 MHz (3512 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (3512 samples)
Power: avg 913.436 W min 381.695 W max 1019.38 W (3512 samples)
Temp: avg 52.154 C min 39 C max 54 C (3512 samples)
Throttle: SwPowerCap
Average Runtime: 6324.9 us
Average Throughput: 1390.71 TFLOP/s
Check Correctness: GEMM + RMSNorm Scale + SwiGLU
abs mean:      1.62045
abs max:           154
err mean:  5.45384e-05
err max:           0.5
rel mean:  7.39484e-05
rel max:      0.323308


```

### Run 5 — Sample Output
```
Shape: 1024 * 1024 * 1024
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + SwiGLU on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (2 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (2 samples)
Power: avg 213.785 W min 213.785 W max 213.785 W (2 samples)
Temp: avg 30 C min 30 C max 30 C (2 samples)
Throttle: none
Average Runtime: 16.2099 us
Average Throughput: 132.48 TFLOP/s
Check Correctness: GEMM + RMSNorm Scale + SwiGLU
abs mean:     0.100724
abs max:         6.875
err mean:   1.4971e-07
err max:    0.00390625
rel mean:  2.45748e-06
rel max:    0.00775194

Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + SwiGLU on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (6 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (6 samples)
Power: avg 252.597 W min 252.597 W max 252.597 W (6 samples)
Temp: avg 30 C min 30 C max 30 C (6 samples)
Throttle: none
Average Runtime: 25.6102 us
Average Throughput: 670.82 TFLOP/s
Check Correctness: GEMM + RMSNorm Scale + SwiGLU
abs mean:     0.203381
abs max:         12.75
err mean:  7.55943e-07
err max:       0.03125
rel mean:   5.4085e-06
rel max:     0.0078125

Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + SwiGLU on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 72 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (52 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (52 samples)
Power: avg 270.876 W min 270.876 W max 270.876 W (52 samples)
Temp: avg 31 C min 31 C max 31 C (52 samples)
Throttle: none
Average Runtime: 105.646 us
Average Throughput: 1300.94 TFLOP/s
Check Correctness: GEMM + RMSNorm Scale + SwiGLU
abs mean:     0.407181
abs max:          33.5
err mean:  2.96486e-06
err max:        0.0625
rel mean:  1.29369e-05
rel max:      0.011236

Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + SwiGLU on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 477 J
SM Clock: avg 1532.31 MHz min 1245 MHz max 1965 MHz (435 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (435 samples)
Power: avg 500.831 W min 372.586 W max 630.722 W (435 samples)
Temp: avg 40.2644 C min 33 C max 44 C (435 samples)
Throttle: SwPowerCap
Average Runtime: 834.161 us
Average Throughput: 1318.11 TFLOP/s
Check Correctness: GEMM + RMSNorm Scale + SwiGLU
abs mean:     0.813209
abs max:            90
err mean:  1.27968e-05
err max:          0.25
rel mean:  3.12139e-05
rel max:       0.09375

Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + SwiGLU on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3979 J
SM Clock: avg 1173.31 MHz min 1110 MHz max 1965 MHz (3716 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (3716 samples)
Power: avg 916.726 W min 381.723 W max 1011.86 W (3716 samples)
Temp: avg 46.0616 C min 34 C max 48 C (3716 samples)
Throttle: SwPowerCap
Average Runtime: 6659.91 us
Average Throughput: 1320.75 TFLOP/s
Check Correctness: GEMM + RMSNorm Scale + SwiGLU
abs mean:      1.62045
abs max:           154
err mean:  5.45384e-05
err max:           0.5
rel mean:  7.39484e-05
rel max:      0.323308

```
