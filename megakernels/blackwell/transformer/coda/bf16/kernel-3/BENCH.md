# GEMM + RMSNorm Scale + SwiGLU Bench

## Overview

This kernel fuses an RMSNorm scale and SwiGLU into the bf16 GEMM epilogue. Throughput is reported in TFLOP/s (`2·M·N·K / runtime`), averaged over 100 benchmark iterations per run on a single B200 (Modal). Each row reports 5 runs of `make bench` plus their average, at a fixed warmup-iteration count. Inputs are drawn from a uniform distribution [-1, 1]; correctness is checked against a reference GEMM + RMSNorm Scale + SwiGLU.

### 10 Warmup Iterations

| Matrix Size | Run 1   | Run 2   | Run 3   | Run 4   | Run 5   | Avg      |
|-------------|---------|---------|---------|---------|---------|----------|
| 1024        | 131.899 | 133.057 | 132.902 | 133.071 | 132.062 | 132.598  |
| 2048        | 659.223 | 668.407 | 656.129 | 661.049 | 657.930 | 660.548  |
| 4096        | 1502.83 | 1523.28 | 1487.01 | 1501.48 | 1488.66 | 1500.652 |
| 8192        | 1554.81 | 1607.49 | 1568.72 | 1645.33 | 1538.88 | 1583.046 |
| 16384       | 1380.93 | 1453.73 | 1401.64 | 1360.60 | 1292.01 | 1377.782 |

### 500 Warmup Iterations

| Matrix Size | Run 1   | Run 2   | Run 3   | Run 4   | Run 5   | Avg      |
|-------------|---------|---------|---------|---------|---------|----------|
| 1024        | 132.312 | 132.807 | 132.650 | 132.984 | 133.153 | 132.781  |
| 2048        | 668.091 | 671.895 | 670.820 | 670.820 | 674.063 | 671.138  |
| 4096        | 1360.13 | 1486.34 | 1440.06 | 1412.35 | 1330.33 | 1405.842 |
| 8192        | 1433.93 | 1490.67 | 1496.90 | 1421.55 | 1372.76 | 1443.162 |
| 16384       | 1280.06 | 1425.58 | 1444.62 | 1381.09 | 1277.44 | 1361.758 |

## 10 Warmup Iterations

Averaged over 5 runs (`make bench`), 10 warmup iterations, uniform distribution [-1, 1].

| Matrix Size | Run 1   | Run 2   | Run 3   | Run 4   | Run 5   | Avg      |
|-------------|---------|---------|---------|---------|---------|----------|
| 1024        | 131.899 | 133.057 | 132.902 | 133.071 | 132.062 | 132.598  |
| 2048        | 659.223 | 668.407 | 656.129 | 661.049 | 657.930 | 660.548  |
| 4096        | 1502.83 | 1523.28 | 1487.01 | 1501.48 | 1488.66 | 1500.652 |
| 8192        | 1554.81 | 1607.49 | 1568.72 | 1645.33 | 1538.88 | 1583.046 |
| 16384       | 1380.93 | 1453.73 | 1401.64 | 1360.60 | 1292.01 | 1377.782 |

### Run 1 — Sample Output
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
Power: avg 211.373 W min 211.373 W max 211.373 W (1 samples)
Temp: avg 28 C min 28 C max 28 C (1 samples)
Throttle: none
Average Runtime: 16.2813 us
Average Throughput: 131.899 TFLOP/s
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
Power: avg 237.274 W min 237.274 W max 237.274 W (1 samples)
Temp: avg 28 C min 28 C max 28 C (1 samples)
Throttle: none
Average Runtime: 26.0608 us
Average Throughput: 659.223 TFLOP/s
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
Power: avg 255.268 W min 255.268 W max 255.268 W (4 samples)
Temp: avg 29 C min 29 C max 29 C (4 samples)
Throttle: none
Average Runtime: 91.4534 us
Average Throughput: 1502.83 TFLOP/s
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
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (64 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (64 samples)
Power: avg 364.81 W min 364.81 W max 364.81 W (64 samples)
Temp: avg 31 C min 31 C max 31 C (64 samples)
Throttle: none
Average Runtime: 707.166 us
Average Throughput: 1554.81 TFLOP/s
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
Energy Draw: 684 J
SM Clock: avg 1443.13 MHz min 1170 MHz max 1965 MHz (584 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (584 samples)
Power: avg 572.553 W min 369.467 W max 801.392 W (584 samples)
Temp: avg 40.9486 C min 32 C max 44 C (584 samples)
Throttle: SwPowerCap
Average Runtime: 6369.7 us
Average Throughput: 1380.93 TFLOP/s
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
Energy Draw: 24 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 227.768 W min 227.768 W max 227.768 W (1 samples)
Temp: avg 34 C min 34 C max 34 C (1 samples)
Throttle: none
Average Runtime: 16.1395 us
Average Throughput: 133.057 TFLOP/s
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
Power: avg 240.172 W min 240.172 W max 240.172 W (1 samples)
Temp: avg 34 C min 34 C max 34 C (1 samples)
Throttle: none
Average Runtime: 25.7027 us
Average Throughput: 668.407 TFLOP/s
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
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (6 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (6 samples)
Power: avg 252.372 W min 252.372 W max 252.372 W (6 samples)
Temp: avg 36 C min 36 C max 36 C (6 samples)
Throttle: none
Average Runtime: 90.2259 us
Average Throughput: 1523.28 TFLOP/s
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
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (67 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (67 samples)
Power: avg 353.457 W min 353.457 W max 353.457 W (67 samples)
Temp: avg 37 C min 37 C max 37 C (67 samples)
Throttle: none
Average Runtime: 683.994 us
Average Throughput: 1607.49 TFLOP/s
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
Energy Draw: 607 J
SM Clock: avg 1528.6 MHz min 1312 MHz max 1965 MHz (611 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (611 samples)
Power: avg 544.369 W min 358.057 W max 745.673 W (611 samples)
Temp: avg 47.5925 C min 38 C max 51 C (611 samples)
Throttle: SwPowerCap
Average Runtime: 6050.69 us
Average Throughput: 1453.73 TFLOP/s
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
Power: avg 253.629 W min 253.629 W max 253.629 W (1 samples)
Temp: avg 28 C min 28 C max 28 C (1 samples)
Throttle: none
Average Runtime: 16.1584 us
Average Throughput: 132.902 TFLOP/s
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
Power: avg 255.534 W min 255.534 W max 255.534 W (1 samples)
Temp: avg 28 C min 28 C max 28 C (1 samples)
Throttle: none
Average Runtime: 26.1837 us
Average Throughput: 656.129 TFLOP/s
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
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (2 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (2 samples)
Power: avg 265.573 W min 265.573 W max 265.573 W (2 samples)
Temp: avg 29 C min 29 C max 29 C (2 samples)
Throttle: none
Average Runtime: 92.4262 us
Average Throughput: 1487.01 TFLOP/s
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
Energy Draw: 52 J
SM Clock: avg 1951.06 MHz min 1807 MHz max 1965 MHz (34 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (34 samples)
Power: avg 378.467 W min 374.987 W max 434.15 W (34 samples)
Temp: avg 31.2059 C min 31 C max 38 C (34 samples)
Throttle: none
Average Runtime: 700.899 us
Average Throughput: 1568.72 TFLOP/s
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
Energy Draw: 695 J
SM Clock: avg 1397.6 MHz min 1267 MHz max 1965 MHz (624 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (624 samples)
Power: avg 577.198 W min 380.794 W max 779.171 W (624 samples)
Temp: avg 40.7724 C min 32 C max 44 C (624 samples)
Throttle: SwPowerCap
Average Runtime: 6275.57 us
Average Throughput: 1401.64 TFLOP/s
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
Power: avg 250.438 W min 250.438 W max 250.438 W (1 samples)
Temp: avg 31 C min 31 C max 31 C (1 samples)
Throttle: none
Average Runtime: 16.1379 us
Average Throughput: 133.071 TFLOP/s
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
Power: avg 252.436 W min 252.436 W max 252.436 W (1 samples)
Temp: avg 31 C min 31 C max 31 C (1 samples)
Throttle: none
Average Runtime: 25.9888 us
Average Throughput: 661.049 TFLOP/s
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
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 265.58 W min 265.58 W max 265.58 W (1 samples)
Temp: avg 32 C min 32 C max 32 C (1 samples)
Throttle: none
Average Runtime: 91.5354 us
Average Throughput: 1501.48 TFLOP/s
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
Energy Draw: 39 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (55 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (55 samples)
Power: avg 358.046 W min 358.046 W max 358.046 W (55 samples)
Temp: avg 33 C min 33 C max 33 C (55 samples)
Throttle: none
Average Runtime: 668.262 us
Average Throughput: 1645.33 TFLOP/s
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
Energy Draw: 701 J
SM Clock: avg 1384.11 MHz min 1155 MHz max 1965 MHz (587 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (587 samples)
Power: avg 570.961 W min 372.437 W max 788.762 W (587 samples)
Temp: avg 42.2794 C min 35 C max 46 C (587 samples)
Throttle: SwPowerCap
Average Runtime: 6464.86 us
Average Throughput: 1360.6 TFLOP/s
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
Power: avg 249.198 W min 249.198 W max 249.198 W (1 samples)
Temp: avg 33 C min 33 C max 33 C (1 samples)
Throttle: none
Average Runtime: 16.2611 us
Average Throughput: 132.062 TFLOP/s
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
Power: avg 252.249 W min 252.249 W max 252.249 W (1 samples)
Temp: avg 33 C min 33 C max 33 C (1 samples)
Throttle: none
Average Runtime: 26.112 us
Average Throughput: 657.93 TFLOP/s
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
Power: avg 264.544 W min 264.544 W max 264.544 W (4 samples)
Temp: avg 35 C min 35 C max 35 C (4 samples)
Throttle: none
Average Runtime: 92.3238 us
Average Throughput: 1488.66 TFLOP/s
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
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (56 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (56 samples)
Power: avg 363.906 W min 363.906 W max 363.906 W (56 samples)
Temp: avg 36 C min 36 C max 36 C (56 samples)
Throttle: none
Average Runtime: 714.488 us
Average Throughput: 1538.88 TFLOP/s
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
Energy Draw: 778 J
SM Clock: avg 1257.8 MHz min 1087 MHz max 1965 MHz (689 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (689 samples)
Power: avg 589.414 W min 377.456 W max 840.385 W (689 samples)
Temp: avg 46.4412 C min 37 C max 49 C (689 samples)
Throttle: SwPowerCap
Average Runtime: 6808.09 us
Average Throughput: 1292.01 TFLOP/s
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

| Matrix Size | Run 1   | Run 2   | Run 3   | Run 4   | Run 5   | Avg      |
|-------------|---------|---------|---------|---------|---------|----------|
| 1024        | 132.312 | 132.807 | 132.650 | 132.984 | 133.153 | 132.781  |
| 2048        | 668.091 | 671.895 | 670.820 | 670.820 | 674.063 | 671.138  |
| 4096        | 1360.13 | 1486.34 | 1440.06 | 1412.35 | 1330.33 | 1405.842 |
| 8192        | 1433.93 | 1490.67 | 1496.90 | 1421.55 | 1372.76 | 1443.162 |
| 16384       | 1280.06 | 1425.58 | 1444.62 | 1381.09 | 1277.44 | 1361.758 |

### Run 1 — Sample Output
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
Power: avg 258.098 W min 258.098 W max 258.098 W (1 samples)
Temp: avg 49 C min 49 C max 49 C (1 samples)
Throttle: none
Average Runtime: 16.2304 us
Average Throughput: 132.312 TFLOP/s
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
Power: avg 262.697 W min 262.697 W max 262.697 W (1 samples)
Temp: avg 49 C min 49 C max 49 C (1 samples)
Throttle: none
Average Runtime: 25.7149 us
Average Throughput: 668.091 TFLOP/s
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
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (34 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (34 samples)
Power: avg 283.216 W min 283.216 W max 283.216 W (34 samples)
Temp: avg 50 C min 50 C max 50 C (34 samples)
Throttle: none
Average Runtime: 101.049 us
Average Throughput: 1360.13 TFLOP/s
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
Energy Draw: 398 J
SM Clock: avg 1445 MHz min 1365 MHz max 1965 MHz (400 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (400 samples)
Power: avg 505.575 W min 382.609 W max 627.822 W (400 samples)
Temp: avg 59.215 C min 52 C max 63 C (400 samples)
Throttle: SwPowerCap
Average Runtime: 766.781 us
Average Throughput: 1433.93 TFLOP/s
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
Energy Draw: 3968 J
SM Clock: avg 1178.57 MHz min 997 MHz max 1965 MHz (3715 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (3715 samples)
Power: avg 914.464 W min 341.545 W max 1007.25 W (3715 samples)
Temp: avg 66.4891 C min 51 C max 70 C (3715 samples)
Throttle: SwPowerCap
Average Runtime: 6871.63 us
Average Throughput: 1280.06 TFLOP/s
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
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (3 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (3 samples)
Power: avg 222.044 W min 222.044 W max 222.044 W (3 samples)
Temp: avg 35 C min 35 C max 35 C (3 samples)
Throttle: none
Average Runtime: 16.1699 us
Average Throughput: 132.807 TFLOP/s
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
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (10 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (10 samples)
Power: avg 240.494 W min 240.494 W max 240.494 W (10 samples)
Temp: avg 35 C min 35 C max 35 C (10 samples)
Throttle: none
Average Runtime: 25.5693 us
Average Throughput: 671.895 TFLOP/s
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
Energy Draw: 40 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (45 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (45 samples)
Power: avg 261.507 W min 261.507 W max 261.507 W (45 samples)
Temp: avg 36 C min 36 C max 36 C (45 samples)
Throttle: none
Average Runtime: 92.4682 us
Average Throughput: 1486.34 TFLOP/s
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
Energy Draw: 387 J
SM Clock: avg 1550.33 MHz min 1380 MHz max 1965 MHz (384 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (384 samples)
Power: avg 475.733 W min 352.43 W max 632.323 W (384 samples)
Temp: avg 44.3438 C min 38 C max 49 C (384 samples)
Throttle: SwPowerCap
Average Runtime: 737.597 us
Average Throughput: 1490.67 TFLOP/s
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
Energy Draw: 3656 J
SM Clock: avg 1347.27 MHz min 1260 MHz max 1965 MHz (3437 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (3437 samples)
Power: avg 902.735 W min 356.321 W max 1019.15 W (3437 samples)
Temp: avg 52.0419 C min 39 C max 54 C (3437 samples)
Throttle: SwPowerCap
Average Runtime: 6170.2 us
Average Throughput: 1425.58 TFLOP/s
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
Power: avg 201.041 W min 201.041 W max 201.041 W (1 samples)
Temp: avg 37 C min 37 C max 37 C (1 samples)
Throttle: none
Average Runtime: 16.1891 us
Average Throughput: 132.65 TFLOP/s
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
Power: avg 202.123 W min 202.123 W max 202.123 W (1 samples)
Temp: avg 37 C min 37 C max 37 C (1 samples)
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
Energy Draw: 26 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (6 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (6 samples)
Power: avg 225.423 W min 225.423 W max 225.423 W (6 samples)
Temp: avg 38 C min 38 C max 38 C (6 samples)
Throttle: none
Average Runtime: 95.4397 us
Average Throughput: 1440.06 TFLOP/s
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
Energy Draw: 397 J
SM Clock: avg 1599.82 MHz min 1455 MHz max 1965 MHz (377 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (377 samples)
Power: avg 449.785 W min 324.595 W max 562.456 W (377 samples)
Temp: avg 47.2175 C min 39 C max 52 C (377 samples)
Throttle: SwPowerCap
Average Runtime: 734.527 us
Average Throughput: 1496.9 TFLOP/s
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
Energy Draw: 3557 J
SM Clock: avg 1374.73 MHz min 1282 MHz max 1965 MHz (3382 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (3382 samples)
Power: avg 900.063 W min 327.406 W max 1014.83 W (3382 samples)
Temp: avg 55.4914 C min 40 C max 58 C (3382 samples)
Throttle: SwPowerCap
Average Runtime: 6088.87 us
Average Throughput: 1444.62 TFLOP/s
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
Power: avg 232.178 W min 232.178 W max 232.178 W (1 samples)
Temp: avg 28 C min 28 C max 28 C (1 samples)
Throttle: none
Average Runtime: 16.1485 us
Average Throughput: 132.984 TFLOP/s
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
Energy Draw: 29 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 254.332 W min 254.332 W max 254.332 W (1 samples)
Temp: avg 29 C min 29 C max 29 C (1 samples)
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
Energy Draw: 64 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (23 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (23 samples)
Power: avg 277.041 W min 277.041 W max 277.041 W (23 samples)
Temp: avg 29 C min 29 C max 29 C (23 samples)
Throttle: none
Average Runtime: 97.312 us
Average Throughput: 1412.35 TFLOP/s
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
Energy Draw: 453 J
SM Clock: avg 1422.29 MHz min 1365 MHz max 1965 MHz (404 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (404 samples)
Power: avg 495.273 W min 374.695 W max 603.421 W (404 samples)
Temp: avg 40.3094 C min 31 C max 43 C (404 samples)
Throttle: SwPowerCap
Average Runtime: 773.458 us
Average Throughput: 1421.55 TFLOP/s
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
Energy Draw: 3799 J
SM Clock: avg 1317.83 MHz min 1237 MHz max 1965 MHz (3539 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (3539 samples)
Power: avg 914.941 W min 379.912 W max 1012.73 W (3539 samples)
Temp: avg 45.3586 C min 32 C max 47 C (3539 samples)
Throttle: SwPowerCap
Average Runtime: 6368.96 us
Average Throughput: 1381.09 TFLOP/s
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
Energy Draw: 26 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (2 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (2 samples)
Power: avg 217.576 W min 217.576 W max 217.576 W (2 samples)
Temp: avg 31 C min 31 C max 31 C (2 samples)
Throttle: none
Average Runtime: 16.128 us
Average Throughput: 133.153 TFLOP/s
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
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (10 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (10 samples)
Power: avg 256.265 W min 256.265 W max 256.265 W (10 samples)
Temp: avg 32 C min 32 C max 32 C (10 samples)
Throttle: none
Average Runtime: 25.487 us
Average Throughput: 674.063 TFLOP/s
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
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (49 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (49 samples)
Power: avg 287.309 W min 275.118 W max 314.941 W (49 samples)
Temp: avg 33 C min 33 C max 33 C (49 samples)
Throttle: none
Average Runtime: 103.312 us
Average Throughput: 1330.33 TFLOP/s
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
Energy Draw: 466 J
SM Clock: avg 1502.24 MHz min 1222 MHz max 1965 MHz (443 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (443 samples)
Power: avg 512.191 W min 378.7 W max 681.703 W (443 samples)
Temp: avg 41.1354 C min 34 C max 45 C (443 samples)
Throttle: SwPowerCap
Average Runtime: 800.952 us
Average Throughput: 1372.76 TFLOP/s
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
Energy Draw: 4048 J
SM Clock: avg 1158.67 MHz min 1050 MHz max 1965 MHz (3857 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (3857 samples)
Power: avg 913.778 W min 380.929 W max 1012.33 W (3857 samples)
Temp: avg 48.2357 C min 36 C max 50 C (3857 samples)
Throttle: SwPowerCap
Average Runtime: 6885.7 us
Average Throughput: 1277.44 TFLOP/s
Check Correctness: GEMM + RMSNorm Scale + SwiGLU
abs mean:      1.62045
abs max:           154
err mean:  5.45384e-05
err max:           0.5
rel mean:  7.39484e-05
rel max:      0.323308


```
