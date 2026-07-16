# BF16 Single Accumulate Kernel

## Overview

`% cuBLAS` and `% cuBLASLt` are the 5-run average throughput as a percentage of the respective bf16 baseline (`baselines/cublas`, `baselines/cublaslt`) for the matching warmup config.

### 10 Warmup Iterations

| Matrix Size | Run 1   | Run 2   | Run 3   | Run 4   | Run 5   | Avg      | % cuBLAS | % cuBLASLt |
|-------------|---------|---------|---------|---------|---------|----------|----------|------------|
| 1024        | 228.939 | 229.943 | 230.964 | 228.947 | 229.197 | 229.598  | 47.4     | 47.5       |
| 2048        | 1090.93 | 1097.83 | 1111.83 | 1121.45 | 1132.85 | 1110.978 | 90.2     | 90.2       |
| 4096        | 1553.07 | 1539.73 | 1496.8  | 1493.8  | 1494.47 | 1515.574 | 100.8    | 100.9      |
| 8192        | 1569.72 | 1584.83 | 1527.63 | 1556.57 | 1510.22 | 1549.794 | 101.8    | 100.6      |
| 16384       | 1377.51 | 1328.95 | 1331.34 | 1248.69 | 1341.37 | 1325.572 | 92.1     | 92.5       |

### 500 Warmup Iterations

| Matrix Size | Run 1   | Run 2   | Run 3   | Run 4   | Run 5   | Avg      | % cuBLAS | % cuBLASLt |
|-------------|---------|---------|---------|---------|---------|----------|----------|------------|
| 1024        | 231.179 | 232.492 | 231.234 | 233.796 | 233.276 | 232.395  | 47.6     | 47.7       |
| 2048        | 1175.62 | 1154.69 | 1159.5  | 1183.97 | 1182.33 | 1171.222 | 92.7     | 93.6       |
| 4096        | 1472.97 | 1365.22 | 1340.96 | 1336.42 | 1308.02 | 1364.718 | 99.6     | 101.6      |
| 8192        | 1286.21 | 1324.67 | 1346.64 | 1357.31 | 1242.51 | 1311.468 | 96.8     | 96.9       |
| 16384       | 1251.7  | 1225.35 | 1261.57 | 1209.97 | 1154.49 | 1220.616 | 87.7     | 87.1       |

## 10 Warmup Iterations

Averaged over 5 runs (`make bench`), 10 warmup iterations, uniform distribution [-1, 1].

| Matrix Size | Run 1   | Run 2   | Run 3   | Run 4   | Run 5   | Avg      | % cuBLAS | % cuBLASLt |
|-------------|---------|---------|---------|---------|---------|----------|----------|------------|
| 1024        | 228.939 | 229.943 | 230.964 | 228.947 | 229.197 | 229.598  | 47.4     | 47.5       |
| 2048        | 1090.93 | 1097.83 | 1111.83 | 1121.45 | 1132.85 | 1110.978 | 90.2     | 90.2       |
| 4096        | 1553.07 | 1539.73 | 1496.8  | 1493.8  | 1494.47 | 1515.574 | 100.8    | 100.9      |
| 8192        | 1569.72 | 1584.83 | 1527.63 | 1556.57 | 1510.22 | 1549.794 | 101.8    | 100.6      |
| 16384       | 1377.51 | 1328.95 | 1331.34 | 1248.69 | 1341.37 | 1325.572 | 92.1     | 92.5       |

### Run 1 — Sample Output
```
Shape: 1024 * 1024 * 1024
Allocated device memory
Initialized device memory
Computed reference GEMM on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: (no samples)
Mem Clock: (no samples)
Power: (no samples)
Temp: (no samples)
Throttle: none
Average Runtime: 9.38016 us
Average Throughput: 228.939 TFLOP/s
abs mean:      8.50736
abs max:          53.5
err mean:  7.13508e-06
err max:         0.125

Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Computed reference GEMM on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 197.65 W min 197.65 W max 197.65 W (1 samples)
Temp: avg 30 C min 30 C max 30 C (1 samples)
Throttle: none
Average Runtime: 15.7478 us
Average Throughput: 1090.93 TFLOP/s
abs mean:      12.0312
abs max:            77
err mean:  2.11148e-05
err max:          0.25

Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
Computed reference GEMM on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 207.945 W min 207.945 W max 207.945 W (1 samples)
Temp: avg 31 C min 31 C max 31 C (1 samples)
Throttle: none
Average Runtime: 88.495 us
Average Throughput: 1553.07 TFLOP/s
abs mean:      17.0206
abs max:         118.5
err mean:  6.48835e-05
err max:           0.5

Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
Computed reference GEMM on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 64 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (25 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (25 samples)
Power: avg 293.854 W min 293.854 W max 293.854 W (25 samples)
Temp: avg 31 C min 31 C max 31 C (25 samples)
Throttle: none
Average Runtime: 700.449 us
Average Throughput: 1569.72 TFLOP/s
abs mean:      24.0706
abs max:           191
err mean:  0.000198728
err max:             1

Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
Computed reference GEMM on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 668 J
SM Clock: avg 1334.62 MHz min 1102 MHz max 1965 MHz (397 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (397 samples)
Power: avg 521.677 W min 290.91 W max 802.401 W (397 samples)
Temp: avg 41.3652 C min 33 C max 46 C (397 samples)
Throttle: SwPowerCap
Average Runtime: 6385.48 us
Average Throughput: 1377.51 TFLOP/s
abs mean:      34.0417
abs max:           243
err mean:  0.000591705
err max:             1
```

### Run 2 — Sample Output
```
Shape: 1024 * 1024 * 1024
Allocated device memory
Initialized device memory
Computed reference GEMM on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 197.648 W min 197.648 W max 197.648 W (1 samples)
Temp: avg 30 C min 30 C max 30 C (1 samples)
Throttle: none
Average Runtime: 9.3392 us
Average Throughput: 229.943 TFLOP/s
abs mean:      8.50736
abs max:          53.5
err mean:  7.13508e-06
err max:         0.125

Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Computed reference GEMM on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 200.63 W min 200.63 W max 200.63 W (1 samples)
Temp: avg 30 C min 30 C max 30 C (1 samples)
Throttle: none
Average Runtime: 15.649 us
Average Throughput: 1097.83 TFLOP/s
abs mean:      12.0312
abs max:            77
err mean:  2.11148e-05
err max:          0.25

Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
Computed reference GEMM on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 213.566 W min 213.566 W max 213.566 W (1 samples)
Temp: avg 31 C min 31 C max 31 C (1 samples)
Throttle: none
Average Runtime: 89.2618 us
Average Throughput: 1539.73 TFLOP/s
abs mean:      17.0206
abs max:         118.5
err mean:  6.48835e-05
err max:           0.5

Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
Computed reference GEMM on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 68 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (49 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (49 samples)
Power: avg 302.302 W min 295.751 W max 304.667 W (49 samples)
Temp: avg 32 C min 32 C max 32 C (49 samples)
Throttle: none
Average Runtime: 693.772 us
Average Throughput: 1584.83 TFLOP/s
abs mean:      24.0706
abs max:           191
err mean:  0.000198728
err max:             1

Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
Computed reference GEMM on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 678 J
SM Clock: avg 1326.74 MHz min 997 MHz max 1965 MHz (556 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (556 samples)
Power: avg 523.358 W min 298.36 W max 747.844 W (556 samples)
Temp: avg 41.6619 C min 33 C max 45 C (556 samples)
Throttle: SwPowerCap
Average Runtime: 6618.84 us
Average Throughput: 1328.95 TFLOP/s
abs mean:      34.0417
abs max:           243
err mean:  0.000591705
err max:             1
```

### Run 3 — Sample Output
```
Shape: 1024 * 1024 * 1024
Allocated device memory
Initialized device memory
Computed reference GEMM on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 189.34 W min 189.34 W max 189.34 W (1 samples)
Temp: avg 33 C min 33 C max 33 C (1 samples)
Throttle: none
Average Runtime: 9.29792 us
Average Throughput: 230.964 TFLOP/s
abs mean:      8.50736
abs max:          53.5
err mean:  7.13508e-06
err max:         0.125

Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Computed reference GEMM on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 19 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 190.746 W min 190.746 W max 190.746 W (1 samples)
Temp: avg 33 C min 33 C max 33 C (1 samples)
Throttle: none
Average Runtime: 15.4518 us
Average Throughput: 1111.83 TFLOP/s
abs mean:      12.0312
abs max:            77
err mean:  2.11148e-05
err max:          0.25

Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
Computed reference GEMM on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (5 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (5 samples)
Power: avg 203.153 W min 203.153 W max 203.153 W (5 samples)
Temp: avg 34 C min 34 C max 34 C (5 samples)
Throttle: none
Average Runtime: 91.8221 us
Average Throughput: 1496.8 TFLOP/s
abs mean:      17.0206
abs max:         118.5
err mean:  6.48835e-05
err max:           0.5

Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
Computed reference GEMM on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 62 J
SM Clock: avg 1953.33 MHz min 1440 MHz max 1965 MHz (45 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (45 samples)
Power: avg 288.908 W min 288.908 W max 288.908 W (45 samples)
Temp: avg 35 C min 35 C max 35 C (45 samples)
Throttle: none
Average Runtime: 719.751 us
Average Throughput: 1527.63 TFLOP/s
abs mean:      24.0706
abs max:           191
err mean:  0.000198728
err max:             1

Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
Computed reference GEMM on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 696 J
SM Clock: avg 1318.62 MHz min 960 MHz max 1965 MHz (459 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (459 samples)
Power: avg 526.054 W min 289.256 W max 798.171 W (459 samples)
Temp: avg 45.4379 C min 36 C max 48 C (459 samples)
Throttle: SwPowerCap
Average Runtime: 6606.96 us
Average Throughput: 1331.34 TFLOP/s
abs mean:      34.0417
abs max:           243
err mean:  0.000591705
err max:             1
```

### Run 4 — Sample Output
```
Shape: 1024 * 1024 * 1024
Allocated device memory
Initialized device memory
Computed reference GEMM on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 24 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 212.6 W min 212.6 W max 212.6 W (1 samples)
Temp: avg 27 C min 27 C max 27 C (1 samples)
Throttle: none
Average Runtime: 9.37984 us
Average Throughput: 228.947 TFLOP/s
abs mean:      8.50736
abs max:          53.5
err mean:  7.13508e-06
err max:         0.125

Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Computed reference GEMM on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 25 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 240.009 W min 240.009 W max 240.009 W (1 samples)
Temp: avg 27 C min 27 C max 27 C (1 samples)
Throttle: none
Average Runtime: 15.3194 us
Average Throughput: 1121.45 TFLOP/s
abs mean:      12.0312
abs max:            77
err mean:  2.11148e-05
err max:          0.25

Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
Computed reference GEMM on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 31 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (8 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (8 samples)
Power: avg 256.075 W min 256.075 W max 256.075 W (8 samples)
Temp: avg 28 C min 28 C max 28 C (8 samples)
Throttle: none
Average Runtime: 92.0064 us
Average Throughput: 1493.8 TFLOP/s
abs mean:      17.0206
abs max:         118.5
err mean:  6.48835e-05
err max:           0.5

Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
Computed reference GEMM on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 49 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (71 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (71 samples)
Power: avg 339.715 W min 339.715 W max 339.715 W (71 samples)
Temp: avg 30 C min 30 C max 30 C (71 samples)
Throttle: none
Average Runtime: 706.367 us
Average Throughput: 1556.57 TFLOP/s
abs mean:      24.0706
abs max:           191
err mean:  0.000198728
err max:             1

Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
Computed reference GEMM on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 790 J
SM Clock: avg 1222.44 MHz min 1005 MHz max 1965 MHz (710 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (710 samples)
Power: avg 576.418 W min 341.851 W max 830.987 W (710 samples)
Temp: avg 38.2254 C min 30 C max 41 C (710 samples)
Throttle: SwPowerCap
Average Runtime: 7044.27 us
Average Throughput: 1248.69 TFLOP/s
abs mean:      34.0417
abs max:           243
err mean:  0.000591705
err max:             1
```

### Run 5 — Sample Output
```
Shape: 1024 * 1024 * 1024
Allocated device memory
Initialized device memory
Computed reference GEMM on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 227.511 W min 227.511 W max 227.511 W (1 samples)
Temp: avg 34 C min 34 C max 34 C (1 samples)
Throttle: none
Average Runtime: 9.3696 us
Average Throughput: 229.197 TFLOP/s
abs mean:      8.50736
abs max:          53.5
err mean:  7.13508e-06
err max:         0.125

Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Computed reference GEMM on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 246.307 W min 246.307 W max 246.307 W (1 samples)
Temp: avg 35 C min 35 C max 35 C (1 samples)
Throttle: none
Average Runtime: 15.1651 us
Average Throughput: 1132.85 TFLOP/s
abs mean:      12.0312
abs max:            77
err mean:  2.11148e-05
err max:          0.25

Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
Computed reference GEMM on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 35 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (4 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (4 samples)
Power: avg 255.204 W min 255.204 W max 255.204 W (4 samples)
Temp: avg 35 C min 35 C max 35 C (4 samples)
Throttle: none
Average Runtime: 91.9651 us
Average Throughput: 1494.47 TFLOP/s
abs mean:      17.0206
abs max:         118.5
err mean:  6.48835e-05
err max:           0.5

Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
Computed reference GEMM on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (68 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (68 samples)
Power: avg 357.055 W min 341.842 W max 373.189 W (68 samples)
Temp: avg 37 C min 37 C max 37 C (68 samples)
Throttle: none
Average Runtime: 728.046 us
Average Throughput: 1510.22 TFLOP/s
abs mean:      24.0706
abs max:           191
err mean:  0.000198728
err max:             1

Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
Computed reference GEMM on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 682 J
SM Clock: avg 1369.14 MHz min 1027 MHz max 1965 MHz (649 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (649 samples)
Power: avg 560.096 W min 342.738 W max 808.916 W (649 samples)
Temp: avg 45.0401 C min 37 C max 49 C (649 samples)
Throttle: SwPowerCap
Average Runtime: 6557.52 us
Average Throughput: 1341.37 TFLOP/s
abs mean:      34.0417
abs max:           243
err mean:  0.000591705
err max:             1
```

---

## 500 Warmup Iterations

Averaged over 5 runs (`make bench`), 500 warmup iterations, uniform distribution [-1, 1].

| Matrix Size | Run 1   | Run 2   | Run 3   | Run 4   | Run 5   | Avg      | % cuBLAS | % cuBLASLt |
|-------------|---------|---------|---------|---------|---------|----------|----------|------------|
| 1024        | 231.179 | 232.492 | 231.234 | 233.796 | 233.276 | 232.395  | 47.6     | 47.7       |
| 2048        | 1175.62 | 1154.69 | 1159.5  | 1183.97 | 1182.33 | 1171.222 | 92.7     | 93.6       |
| 4096        | 1472.97 | 1365.22 | 1340.96 | 1336.42 | 1308.02 | 1364.718 | 99.6     | 101.6      |
| 8192        | 1286.21 | 1324.67 | 1346.64 | 1357.31 | 1242.51 | 1311.468 | 96.8     | 96.9       |
| 16384       | 1251.7  | 1225.35 | 1261.57 | 1209.97 | 1154.49 | 1220.616 | 87.7     | 87.1       |

### Run 1 — Sample Output
```
Shape: 1024 * 1024 * 1024
Allocated device memory
Initialized device memory
Computed reference GEMM on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 248.346 W min 248.346 W max 248.346 W (1 samples)
Temp: avg 36 C min 36 C max 36 C (1 samples)
Throttle: none
Average Runtime: 9.28928 us
Average Throughput: 231.179 TFLOP/s
abs mean:      8.50736
abs max:          53.5
err mean:  7.13508e-06
err max:         0.125

Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Computed reference GEMM on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 33 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 251.133 W min 251.133 W max 251.133 W (1 samples)
Temp: avg 36 C min 36 C max 36 C (1 samples)
Throttle: none
Average Runtime: 14.6134 us
Average Throughput: 1175.62 TFLOP/s
abs mean:      12.0312
abs max:            77
err mean:  2.11148e-05
err max:          0.25

Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
Computed reference GEMM on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 61 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (15 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (15 samples)
Power: avg 257.254 W min 257.254 W max 257.254 W (15 samples)
Temp: avg 36 C min 36 C max 36 C (15 samples)
Throttle: none
Average Runtime: 93.3072 us
Average Throughput: 1472.97 TFLOP/s
abs mean:      17.0206
abs max:         118.5
err mean:  6.48835e-05
err max:           0.5

Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
Computed reference GEMM on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 452 J
SM Clock: avg 1384.09 MHz min 1155 MHz max 1965 MHz (293 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (293 samples)
Power: avg 471.895 W min 345.95 W max 640.733 W (293 samples)
Temp: avg 44.7474 C min 37 C max 49 C (293 samples)
Throttle: SwPowerCap
Average Runtime: 854.846 us
Average Throughput: 1286.21 TFLOP/s
abs mean:      24.0706
abs max:           191
err mean:  0.000198728
err max:             1

Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
Computed reference GEMM on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4155 J
SM Clock: avg 1095.87 MHz min 960 MHz max 1965 MHz (3903 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (3903 samples)
Power: avg 913.122 W min 349.808 W max 1007.14 W (3903 samples)
Temp: avg 52.0297 C min 39 C max 55 C (3903 samples)
Throttle: SwPowerCap
Average Runtime: 7027.32 us
Average Throughput: 1251.7 TFLOP/s
abs mean:      34.0417
abs max:           243
err mean:  0.000591705
err max:             1
```

### Run 2 — Sample Output
```
Shape: 1024 * 1024 * 1024
Allocated device memory
Initialized device memory
Computed reference GEMM on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (2 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (2 samples)
Power: avg 225.535 W min 225.535 W max 225.535 W (2 samples)
Temp: avg 28 C min 28 C max 28 C (2 samples)
Throttle: none
Average Runtime: 9.2368 us
Average Throughput: 232.492 TFLOP/s
abs mean:      8.50736
abs max:          53.5
err mean:  7.13508e-06
err max:         0.125

Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Computed reference GEMM on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 33 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 248.949 W min 248.949 W max 248.949 W (1 samples)
Temp: avg 28 C min 28 C max 28 C (1 samples)
Throttle: none
Average Runtime: 14.8784 us
Average Throughput: 1154.69 TFLOP/s
abs mean:      12.0312
abs max:            77
err mean:  2.11148e-05
err max:          0.25

Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
Computed reference GEMM on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (50 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (50 samples)
Power: avg 272.731 W min 264.279 W max 290.69 W (50 samples)
Temp: avg 29 C min 29 C max 29 C (50 samples)
Throttle: none
Average Runtime: 100.671 us
Average Throughput: 1365.22 TFLOP/s
abs mean:      17.0206
abs max:         118.5
err mean:  6.48835e-05
err max:           0.5

Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
Computed reference GEMM on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 500 J
SM Clock: avg 1369.33 MHz min 1170 MHz max 1965 MHz (368 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (368 samples)
Power: avg 456.031 W min 342.673 W max 650.845 W (368 samples)
Temp: avg 36.2201 C min 30 C max 42 C (368 samples)
Throttle: SwPowerCap
Average Runtime: 830.029 us
Average Throughput: 1324.67 TFLOP/s
abs mean:      24.0706
abs max:           191
err mean:  0.000198728
err max:             1

Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
Computed reference GEMM on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4345 J
SM Clock: avg 1086.74 MHz min 780 MHz max 1965 MHz (3900 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (3900 samples)
Power: avg 913.332 W min 341.983 W max 1008.84 W (3900 samples)
Temp: avg 43.4477 C min 31 C max 46 C (3900 samples)
Throttle: SwPowerCap
Average Runtime: 7178.42 us
Average Throughput: 1225.35 TFLOP/s
abs mean:      34.0417
abs max:           243
err mean:  0.000591705
err max:             1
```

### Run 3 — Sample Output
```
Shape: 1024 * 1024 * 1024
Allocated device memory
Initialized device memory
Computed reference GEMM on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 244.211 W min 244.211 W max 244.211 W (1 samples)
Temp: avg 32 C min 32 C max 32 C (1 samples)
Throttle: none
Average Runtime: 9.28704 us
Average Throughput: 231.234 TFLOP/s
abs mean:      8.50736
abs max:          53.5
err mean:  7.13508e-06
err max:         0.125

Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Computed reference GEMM on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 248.108 W min 248.108 W max 248.108 W (1 samples)
Temp: avg 32 C min 32 C max 32 C (1 samples)
Throttle: none
Average Runtime: 14.8166 us
Average Throughput: 1159.5 TFLOP/s
abs mean:      12.0312
abs max:            77
err mean:  2.11148e-05
err max:          0.25

Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
Computed reference GEMM on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (32 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (32 samples)
Power: avg 275.835 W min 264.926 W max 284.319 W (32 samples)
Temp: avg 32.4375 C min 32 C max 33 C (32 samples)
Throttle: none
Average Runtime: 102.493 us
Average Throughput: 1340.96 TFLOP/s
abs mean:      17.0206
abs max:         118.5
err mean:  6.48835e-05
err max:           0.5

Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
Computed reference GEMM on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 407 J
SM Clock: avg 1448.37 MHz min 1252 MHz max 1965 MHz (268 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (268 samples)
Power: avg 472.014 W min 342.244 W max 630.116 W (268 samples)
Temp: avg 41.347 C min 34 C max 46 C (268 samples)
Throttle: SwPowerCap
Average Runtime: 816.486 us
Average Throughput: 1346.64 TFLOP/s
abs mean:      24.0706
abs max:           191
err mean:  0.000198728
err max:             1

Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
Computed reference GEMM on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4142 J
SM Clock: avg 1118.37 MHz min 967 MHz max 1965 MHz (2672 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (2672 samples)
Power: avg 907.894 W min 345.309 W max 1014.38 W (2672 samples)
Temp: avg 48.7687 C min 35 C max 52 C (2672 samples)
Throttle: SwPowerCap
Average Runtime: 6972.33 us
Average Throughput: 1261.57 TFLOP/s
abs mean:      34.0417
abs max:           243
err mean:  0.000591705
err max:             1
```

### Run 4 — Sample Output
```
Shape: 1024 * 1024 * 1024
Allocated device memory
Initialized device memory
Computed reference GEMM on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (2 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (2 samples)
Power: avg 220.544 W min 220.544 W max 220.544 W (2 samples)
Temp: avg 35 C min 35 C max 35 C (2 samples)
Throttle: none
Average Runtime: 9.18528 us
Average Throughput: 233.796 TFLOP/s
abs mean:      8.50736
abs max:          53.5
err mean:  7.13508e-06
err max:         0.125

Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Computed reference GEMM on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 26 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (3 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (3 samples)
Power: avg 248.516 W min 248.516 W max 248.516 W (3 samples)
Temp: avg 35 C min 35 C max 35 C (3 samples)
Throttle: none
Average Runtime: 14.5104 us
Average Throughput: 1183.97 TFLOP/s
abs mean:      12.0312
abs max:            77
err mean:  2.11148e-05
err max:          0.25

Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
Computed reference GEMM on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 31 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (49 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (49 samples)
Power: avg 264.973 W min 264.973 W max 264.973 W (49 samples)
Temp: avg 36 C min 36 C max 36 C (49 samples)
Throttle: none
Average Runtime: 102.841 us
Average Throughput: 1336.42 TFLOP/s
abs mean:      17.0206
abs max:         118.5
err mean:  6.48835e-05
err max:           0.5

Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
Computed reference GEMM on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 488 J
SM Clock: avg 1337.7 MHz min 1102 MHz max 1965 MHz (449 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (449 samples)
Power: avg 480.845 W min 343.782 W max 640.733 W (449 samples)
Temp: avg 45.4967 C min 37 C max 49 C (449 samples)
Throttle: SwPowerCap
Average Runtime: 810.066 us
Average Throughput: 1357.31 TFLOP/s
abs mean:      24.0706
abs max:           191
err mean:  0.000198728
err max:             1

Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
Computed reference GEMM on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4319 J
SM Clock: avg 1071.27 MHz min 855 MHz max 1965 MHz (4032 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (4032 samples)
Power: avg 912.548 W min 346.64 W max 1059.79 W (4032 samples)
Temp: avg 51.2354 C min 39 C max 54 C (4032 samples)
Throttle: SwPowerCap
Average Runtime: 7269.65 us
Average Throughput: 1209.97 TFLOP/s
abs mean:      34.0417
abs max:           243
err mean:  0.000591705
err max:             1
```

### Run 5 — Sample Output
```
Shape: 1024 * 1024 * 1024
Allocated device memory
Initialized device memory
Computed reference GEMM on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 248.608 W min 248.608 W max 248.608 W (1 samples)
Temp: avg 37 C min 37 C max 37 C (1 samples)
Throttle: none
Average Runtime: 9.20576 us
Average Throughput: 233.276 TFLOP/s
abs mean:      8.50736
abs max:          53.5
err mean:  7.13508e-06
err max:         0.125

Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Computed reference GEMM on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (6 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (6 samples)
Power: avg 250.507 W min 250.507 W max 250.507 W (6 samples)
Temp: avg 37 C min 37 C max 37 C (6 samples)
Throttle: none
Average Runtime: 14.5306 us
Average Throughput: 1182.33 TFLOP/s
abs mean:      12.0312
abs max:            77
err mean:  2.11148e-05
err max:          0.25

Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
Computed reference GEMM on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 79 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (51 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (51 samples)
Power: avg 267.443 W min 267.443 W max 267.443 W (51 samples)
Temp: avg 38 C min 38 C max 38 C (51 samples)
Throttle: none
Average Runtime: 105.074 us
Average Throughput: 1308.02 TFLOP/s
abs mean:      17.0206
abs max:         118.5
err mean:  6.48835e-05
err max:           0.5

Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
Computed reference GEMM on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 499 J
SM Clock: avg 1427.54 MHz min 1027 MHz max 1965 MHz (449 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (449 samples)
Power: avg 484.069 W min 343.597 W max 676.084 W (449 samples)
Temp: avg 46.9087 C min 39 C max 50 C (449 samples)
Throttle: SwPowerCap
Average Runtime: 884.91 us
Average Throughput: 1242.51 TFLOP/s
abs mean:      24.0706
abs max:           191
err mean:  0.000198728
err max:             1

Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
Computed reference GEMM on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4336 J
SM Clock: avg 1054.65 MHz min 832 MHz max 1965 MHz (4091 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (4091 samples)
Power: avg 915.307 W min 347.901 W max 1008.08 W (4091 samples)
Temp: avg 51.782 C min 39 C max 54 C (4091 samples)
Throttle: SwPowerCap
Average Runtime: 7619.03 us
Average Throughput: 1154.49 TFLOP/s
abs mean:      34.0417
abs max:           243
err mean:  0.000591705
err max:             1
```
