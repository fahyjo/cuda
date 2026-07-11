# cuBLAS BF16 Baseline

## Overview

Per-run throughput (TFLOPS), all `make bench` invocations.

### 10 Warmup Iterations

| Matrix Size | Run 1   | Run 2   | Run 3   | Run 4   | Run 5   | Avg      |
|-------------|---------|---------|---------|---------|---------|----------|
| 1024        | 440.752 | 394.944 | 431.346 | 270.502 | 381.93  | 383.895  |
| 2048        | 1179.83 | 1177.4  | 1176.78 | 1228.57 | 1150.7  | 1182.656 |
| 4096        | 1470.24 | 1446    | 1498.38 | 1508.52 | 1504.04 | 1485.436 |
| 8192        | 1539.13 | 1521.18 | 1621.53 | 1568.34 | 1536.33 | 1557.302 |
| 16384       | 1393.3  | 1421.44 | 1427.27 | 1466.53 | 1420.25 | 1425.758 |

### 500 Warmup Iterations

| Matrix Size | Run 1   | Run 2   | Run 3   | Run 4   | Run 5   | Avg      |
|-------------|---------|---------|---------|---------|---------|----------|
| 1024        | 380.544 | 446.41  | 378.569 | 440.897 | 443.021 | 417.888  |
| 2048        | 1180.14 | 1199.85 | 1194.91 | 1201.56 | 1158.5  | 1186.992 |
| 4096        | 1343.52 | 1533.37 | 1514.86 | 1394.45 | 1348.22 | 1426.884 |
| 8192        | 1304.54 | 1390.93 | 1395.37 | 1346.84 | 1326.79 | 1352.894 |
| 16384       | 1418.68 | 1428.98 | 1406.96 | 1434.84 | 1401.67 | 1418.226 |

## 10 Warmup Iterations

Averaged over 5 runs (`make bench`), 10 warmup iterations, uniform distribution [-1, 1].

| Matrix Size | Run 1   | Run 2   | Run 3   | Run 4   | Run 5   | Avg      |
|-------------|---------|---------|---------|---------|---------|----------|
| 1024        | 440.752 | 394.944 | 431.346 | 270.502 | 381.93  | 383.895  |
| 2048        | 1179.83 | 1177.4  | 1176.78 | 1228.57 | 1150.7  | 1182.656 |
| 4096        | 1470.24 | 1446    | 1498.38 | 1508.52 | 1504.04 | 1485.436 |
| 8192        | 1539.13 | 1521.18 | 1621.53 | 1568.34 | 1536.33 | 1557.302 |
| 16384       | 1393.3  | 1421.44 | 1427.27 | 1466.53 | 1420.25 | 1425.758 |

### Run 1 — Sample Output
```
Shape: 1024 * 1024 * 1024
Allocated device memory
Initialized device memory
Computed reference GEMM on device
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 24 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (28 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (28 samples)
[warmup] Power: avg 218.7 W min 218.7 W max 218.7 W (28 samples)
[warmup] Temp: avg 28 C min 28 C max 28 C (28 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 218.7 W min 218.7 W max 218.7 W (1 samples)
[benchmark] Temp: avg 28 C min 28 C max 28 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 4.87232 us
Average Throughput: 440.752 TFLOP/s
abs mean:      8.50736
abs max:          53.5
err mean:  7.13508e-06
err max:         0.125

Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Computed reference GEMM on device
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 0 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 246.874 W min 246.874 W max 246.874 W (1 samples)
[warmup] Temp: avg 29 C min 29 C max 29 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (2 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (2 samples)
[benchmark] Power: avg 246.874 W min 246.874 W max 246.874 W (2 samples)
[benchmark] Temp: avg 29 C min 29 C max 29 C (2 samples)
[benchmark] Throttle: none
Average Runtime: 14.5613 us
Average Throughput: 1179.83 TFLOP/s
abs mean:      12.0312
abs max:            77
err mean:  2.11148e-05
err max:          0.25

Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
Computed reference GEMM on device
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 0 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 256.981 W min 256.981 W max 256.981 W (1 samples)
[warmup] Temp: avg 30 C min 30 C max 30 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (9 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (9 samples)
[benchmark] Power: avg 256.981 W min 256.981 W max 256.981 W (9 samples)
[benchmark] Temp: avg 30 C min 30 C max 30 C (9 samples)
[benchmark] Throttle: none
Average Runtime: 93.4806 us
Average Throughput: 1470.24 TFLOP/s
abs mean:      17.0206
abs max:         118.5
err mean:  6.48835e-05
err max:           0.5

Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
Computed reference GEMM on device
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 0 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 349.05 W min 349.05 W max 349.05 W (1 samples)
[warmup] Temp: avg 31 C min 31 C max 31 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 68 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (67 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (67 samples)
[benchmark] Power: avg 357.311 W min 349.05 W max 366.346 W (67 samples)
[benchmark] Temp: avg 34.2388 C min 31 C max 38 C (67 samples)
[benchmark] Throttle: none
Average Runtime: 714.372 us
Average Throughput: 1539.13 TFLOP/s
abs mean:      24.0706
abs max:           191
err mean:  0.000198728
err max:             1

Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
Computed reference GEMM on device
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 0 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 349.458 W min 349.458 W max 349.458 W (1 samples)
[warmup] Temp: avg 31 C min 31 C max 31 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 702 J
[benchmark] SM Clock: avg 1372.96 MHz min 1267 MHz max 1965 MHz (591 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (591 samples)
[benchmark] Power: avg 562.966 W min 349.458 W max 738.956 W (591 samples)
[benchmark] Temp: avg 41.6701 C min 31 C max 44 C (591 samples)
[benchmark] Throttle: SwPowerCap
Average Runtime: 6313.15 us
Average Throughput: 1393.3 TFLOP/s
abs mean:      34.0417
abs max:           243
err mean:  0.000591705
err max:             1
```

### Run 2 — Sample Output
```

```

### Run 3 — Sample Output
```
Shape: 1024 * 1024 * 1024
Allocated device memory
Initialized device memory
Computed reference GEMM on device
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 25 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (72 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (72 samples)
[warmup] Power: avg 226.913 W min 225.023 W max 229.412 W (72 samples)
[warmup] Temp: avg 35 C min 35 C max 35 C (72 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 229.412 W min 229.412 W max 229.412 W (1 samples)
[benchmark] Temp: avg 35 C min 35 C max 35 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 4.97856 us
Average Throughput: 431.346 TFLOP/s
abs mean:      8.50736
abs max:          53.5
err mean:  7.13508e-06
err max:         0.125

Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Computed reference GEMM on device
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 0 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 255.882 W min 255.882 W max 255.882 W (1 samples)
[warmup] Temp: avg 36 C min 36 C max 36 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (2 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (2 samples)
[benchmark] Power: avg 255.882 W min 255.882 W max 255.882 W (2 samples)
[benchmark] Temp: avg 36 C min 36 C max 36 C (2 samples)
[benchmark] Throttle: none
Average Runtime: 14.599 us
Average Throughput: 1176.78 TFLOP/s
abs mean:      12.0312
abs max:            77
err mean:  2.11148e-05
err max:          0.25

Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
Computed reference GEMM on device
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 0 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 266.092 W min 266.092 W max 266.092 W (1 samples)
[warmup] Temp: avg 37 C min 37 C max 37 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (10 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (10 samples)
[benchmark] Power: avg 266.092 W min 266.092 W max 266.092 W (10 samples)
[benchmark] Temp: avg 37 C min 37 C max 37 C (10 samples)
[benchmark] Throttle: none
Average Runtime: 91.7248 us
Average Throughput: 1498.38 TFLOP/s
abs mean:      17.0206
abs max:         118.5
err mean:  6.48835e-05
err max:           0.5

Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
Computed reference GEMM on device
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 0 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 356.854 W min 356.854 W max 356.854 W (1 samples)
[warmup] Temp: avg 38 C min 38 C max 38 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 58 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (64 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (64 samples)
[benchmark] Power: avg 362.694 W min 356.854 W max 366.69 W (64 samples)
[benchmark] Temp: avg 41.4688 C min 38 C max 44 C (64 samples)
[benchmark] Throttle: none
Average Runtime: 678.07 us
Average Throughput: 1621.53 TFLOP/s
abs mean:      24.0706
abs max:           191
err mean:  0.000198728
err max:             1

Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
Computed reference GEMM on device
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 0 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 359.178 W min 359.178 W max 359.178 W (1 samples)
[warmup] Temp: avg 39 C min 39 C max 39 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 600 J
[benchmark] SM Clock: avg 1423.14 MHz min 1275 MHz max 1965 MHz (622 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (622 samples)
[benchmark] Power: avg 551.509 W min 359.178 W max 749.315 W (622 samples)
[benchmark] Temp: avg 48.0386 C min 39 C max 51 C (622 samples)
[benchmark] Throttle: SwPowerCap
Average Runtime: 6162.87 us
Average Throughput: 1427.27 TFLOP/s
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
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 24 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (96 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (96 samples)
[warmup] Power: avg 220.429 W min 219.428 W max 223.794 W (96 samples)
[warmup] Temp: avg 37 C min 37 C max 37 C (96 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (2 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (2 samples)
[benchmark] Power: avg 223.794 W min 223.794 W max 223.794 W (2 samples)
[benchmark] Temp: avg 37 C min 37 C max 37 C (2 samples)
[benchmark] Throttle: none
Average Runtime: 7.93888 us
Average Throughput: 270.502 TFLOP/s
abs mean:      8.50736
abs max:          53.5
err mean:  7.13508e-06
err max:         0.125

Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Computed reference GEMM on device
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 0 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 245.859 W min 245.859 W max 245.859 W (1 samples)
[warmup] Temp: avg 37 C min 37 C max 37 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (2 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (2 samples)
[benchmark] Power: avg 245.859 W min 245.859 W max 245.859 W (2 samples)
[benchmark] Temp: avg 37 C min 37 C max 37 C (2 samples)
[benchmark] Throttle: none
Average Runtime: 13.9837 us
Average Throughput: 1228.57 TFLOP/s
abs mean:      12.0312
abs max:            77
err mean:  2.11148e-05
err max:          0.25

Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
Computed reference GEMM on device
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 0 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 258.573 W min 258.573 W max 258.573 W (1 samples)
[warmup] Temp: avg 38 C min 38 C max 38 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (9 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (9 samples)
[benchmark] Power: avg 258.573 W min 258.573 W max 258.573 W (9 samples)
[benchmark] Temp: avg 38 C min 38 C max 38 C (9 samples)
[benchmark] Throttle: none
Average Runtime: 91.1085 us
Average Throughput: 1508.52 TFLOP/s
abs mean:      17.0206
abs max:         118.5
err mean:  6.48835e-05
err max:           0.5

Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
Computed reference GEMM on device
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 0 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 342.061 W min 342.061 W max 342.061 W (1 samples)
[warmup] Temp: avg 40 C min 40 C max 40 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (66 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (66 samples)
[benchmark] Power: avg 360.603 W min 342.061 W max 378.055 W (66 samples)
[benchmark] Temp: avg 39.4848 C min 39 C max 40 C (66 samples)
[benchmark] Throttle: none
Average Runtime: 701.067 us
Average Throughput: 1568.34 TFLOP/s
abs mean:      24.0706
abs max:           191
err mean:  0.000198728
err max:             1

Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
Computed reference GEMM on device
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 0 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 343.105 W min 343.105 W max 343.105 W (1 samples)
[warmup] Temp: avg 41 C min 41 C max 41 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 686 J
[benchmark] SM Clock: avg 1373.64 MHz min 1222 MHz max 1965 MHz (594 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (594 samples)
[benchmark] Power: avg 541.722 W min 343.105 W max 757.809 W (594 samples)
[benchmark] Temp: avg 49.8939 C min 41 C max 53 C (594 samples)
[benchmark] Throttle: SwPowerCap
Average Runtime: 5997.9 us
Average Throughput: 1466.53 TFLOP/s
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
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 0 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (37 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (37 samples)
[warmup] Power: avg 237.255 W min 237.255 W max 237.255 W (37 samples)
[warmup] Temp: avg 28 C min 28 C max 28 C (37 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 237.255 W min 237.255 W max 237.255 W (1 samples)
[benchmark] Temp: avg 28 C min 28 C max 28 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 5.62272 us
Average Throughput: 381.93 TFLOP/s
abs mean:      8.50736
abs max:          53.5
err mean:  7.13508e-06
err max:         0.125

Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Computed reference GEMM on device
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 0 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 252.395 W min 252.395 W max 252.395 W (1 samples)
[warmup] Temp: avg 28 C min 28 C max 28 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (2 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (2 samples)
[benchmark] Power: avg 253.67 W min 253.67 W max 253.67 W (2 samples)
[benchmark] Temp: avg 29 C min 29 C max 29 C (2 samples)
[benchmark] Throttle: none
Average Runtime: 14.9299 us
Average Throughput: 1150.7 TFLOP/s
abs mean:      12.0312
abs max:            77
err mean:  2.11148e-05
err max:          0.25

Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
Computed reference GEMM on device
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 0 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 258.13 W min 258.13 W max 258.13 W (1 samples)
[warmup] Temp: avg 29 C min 29 C max 29 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (9 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (9 samples)
[benchmark] Power: avg 264.795 W min 258.13 W max 266.699 W (9 samples)
[benchmark] Temp: avg 29.7778 C min 29 C max 30 C (9 samples)
[benchmark] Throttle: none
Average Runtime: 91.3798 us
Average Throughput: 1504.04 TFLOP/s
abs mean:      17.0206
abs max:         118.5
err mean:  6.48835e-05
err max:           0.5

Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
Computed reference GEMM on device
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 33 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 353.59 W min 353.59 W max 353.59 W (1 samples)
[warmup] Temp: avg 31 C min 31 C max 31 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (67 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (67 samples)
[benchmark] Power: avg 369.613 W min 353.59 W max 379.15 W (67 samples)
[benchmark] Temp: avg 30.3881 C min 30 C max 31 C (67 samples)
[benchmark] Throttle: none
Average Runtime: 715.675 us
Average Throughput: 1536.33 TFLOP/s
abs mean:      24.0706
abs max:           191
err mean:  0.000198728
err max:             1

Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
Computed reference GEMM on device
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 36 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 355.298 W min 355.298 W max 355.298 W (1 samples)
[warmup] Temp: avg 32 C min 32 C max 32 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 622 J
[benchmark] SM Clock: avg 1430.9 MHz min 1222 MHz max 1965 MHz (600 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (600 samples)
[benchmark] Power: avg 569.081 W min 355.298 W max 800.278 W (600 samples)
[benchmark] Temp: avg 40.9533 C min 32 C max 44 C (600 samples)
[benchmark] Throttle: SwPowerCap
Average Runtime: 6193.33 us
Average Throughput: 1420.25 TFLOP/s
abs mean:      34.0417
abs max:           243
err mean:  0.000591705
err max:             1
```

---

## 500 Warmup Iterations

Averaged over 5 runs (`make bench`), 500 warmup iterations, uniform distribution [-1, 1].

| Matrix Size | Run 1   | Run 2   | Run 3   | Run 4   | Run 5   | Avg      |
|-------------|---------|---------|---------|---------|---------|----------|
| 1024        | 380.544 | 446.41  | 378.569 | 440.897 | 443.021 | 417.888  |
| 2048        | 1180.14 | 1199.85 | 1194.91 | 1201.56 | 1158.5  | 1186.992 |
| 4096        | 1343.52 | 1533.37 | 1514.86 | 1394.45 | 1348.22 | 1426.884 |
| 8192        | 1304.54 | 1390.93 | 1395.37 | 1346.84 | 1326.79 | 1352.894 |
| 16384       | 1418.68 | 1428.98 | 1406.96 | 1434.84 | 1401.67 | 1418.226 |

### Run 1 — Sample Output
```
Shape: 1024 * 1024 * 1024
Allocated device memory
Initialized device memory
Computed reference GEMM on device
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 0 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (34 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (34 samples)
[warmup] Power: avg 225.027 W min 222.602 W max 226.942 W (34 samples)
[warmup] Temp: avg 30 C min 30 C max 30 C (34 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 226.942 W min 226.942 W max 226.942 W (1 samples)
[benchmark] Temp: avg 30 C min 30 C max 30 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 5.6432 us
Average Throughput: 380.544 TFLOP/s
abs mean:      8.50736
abs max:          53.5
err mean:  7.13508e-06
err max:         0.125

Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Computed reference GEMM on device
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 0 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 247.466 W min 247.466 W max 247.466 W (1 samples)
[warmup] Temp: avg 30 C min 30 C max 30 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 247.466 W min 247.466 W max 247.466 W (1 samples)
[benchmark] Temp: avg 30 C min 30 C max 30 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 14.5574 us
Average Throughput: 1180.14 TFLOP/s
abs mean:      12.0312
abs max:            77
err mean:  2.11148e-05
err max:          0.25

Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
Computed reference GEMM on device
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 0 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 263.558 W min 263.558 W max 263.558 W (1 samples)
[warmup] Temp: avg 31 C min 31 C max 31 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (44 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (44 samples)
[benchmark] Power: avg 271.998 W min 263.558 W max 274.48 W (44 samples)
[benchmark] Temp: avg 31 C min 31 C max 31 C (44 samples)
[benchmark] Throttle: none
Average Runtime: 102.298 us
Average Throughput: 1343.52 TFLOP/s
abs mean:      17.0206
abs max:         118.5
err mean:  6.48835e-05
err max:           0.5

Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
Computed reference GEMM on device
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 0 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 348.349 W min 348.349 W max 348.349 W (1 samples)
[warmup] Temp: avg 32 C min 32 C max 32 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 473 J
[benchmark] SM Clock: avg 1434.32 MHz min 1200 MHz max 1965 MHz (441 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (441 samples)
[benchmark] Power: avg 483.451 W min 348.349 W max 615.197 W (441 samples)
[benchmark] Temp: avg 39.4671 C min 32 C max 43 C (441 samples)
[benchmark] Throttle: SwPowerCap
Average Runtime: 842.836 us
Average Throughput: 1304.54 TFLOP/s
abs mean:      24.0706
abs max:           191
err mean:  0.000198728
err max:             1

Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
Computed reference GEMM on device
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 0 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 351.115 W min 351.115 W max 351.115 W (1 samples)
[warmup] Temp: avg 33 C min 33 C max 33 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 3679 J
[benchmark] SM Clock: avg 1354.07 MHz min 1297 MHz max 1965 MHz (3489 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (3489 samples)
[benchmark] Power: avg 903.971 W min 351.115 W max 1005.39 W (3489 samples)
[benchmark] Temp: avg 46.4021 C min 33 C max 49 C (3489 samples)
[benchmark] Throttle: SwPowerCap
Average Runtime: 6200.21 us
Average Throughput: 1418.68 TFLOP/s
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
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 0 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (36 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (36 samples)
[warmup] Power: avg 225.413 W min 220.041 W max 225.566 W (36 samples)
[warmup] Temp: avg 32 C min 32 C max 32 C (36 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 225.566 W min 225.566 W max 225.566 W (1 samples)
[benchmark] Temp: avg 32 C min 32 C max 32 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 4.81056 us
Average Throughput: 446.41 TFLOP/s
abs mean:      8.50736
abs max:          53.5
err mean:  7.13508e-06
err max:         0.125

Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Computed reference GEMM on device
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 0 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 256.922 W min 256.922 W max 256.922 W (1 samples)
[warmup] Temp: avg 32 C min 32 C max 32 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (2 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (2 samples)
[benchmark] Power: avg 256.922 W min 256.922 W max 256.922 W (2 samples)
[benchmark] Temp: avg 32 C min 32 C max 32 C (2 samples)
[benchmark] Throttle: none
Average Runtime: 14.3184 us
Average Throughput: 1199.85 TFLOP/s
abs mean:      12.0312
abs max:            77
err mean:  2.11148e-05
err max:          0.25

Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
Computed reference GEMM on device
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 34 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 269.211 W min 269.211 W max 269.211 W (1 samples)
[warmup] Temp: avg 33 C min 33 C max 33 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (9 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (9 samples)
[benchmark] Power: avg 301.011 W min 269.211 W max 310.097 W (9 samples)
[benchmark] Temp: avg 36.8889 C min 33 C max 38 C (9 samples)
[benchmark] Throttle: none
Average Runtime: 89.632 us
Average Throughput: 1533.37 TFLOP/s
abs mean:      17.0206
abs max:         118.5
err mean:  6.48835e-05
err max:           0.5

Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
Computed reference GEMM on device
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 0 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 355.729 W min 355.729 W max 355.729 W (1 samples)
[warmup] Temp: avg 35 C min 35 C max 35 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 400 J
[benchmark] SM Clock: avg 1433.32 MHz min 1275 MHz max 1965 MHz (428 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (428 samples)
[benchmark] Power: avg 482.068 W min 354.027 W max 633.423 W (428 samples)
[benchmark] Temp: avg 42.1752 C min 35 C max 46 C (428 samples)
[benchmark] Throttle: SwPowerCap
Average Runtime: 790.489 us
Average Throughput: 1390.93 TFLOP/s
abs mean:      24.0706
abs max:           191
err mean:  0.000198728
err max:             1

Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
Computed reference GEMM on device
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 0 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 357.243 W min 357.243 W max 357.243 W (1 samples)
[warmup] Temp: avg 36 C min 36 C max 36 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 3663 J
[benchmark] SM Clock: avg 1363.53 MHz min 1267 MHz max 1965 MHz (3434 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (3434 samples)
[benchmark] Power: avg 908.981 W min 357.243 W max 1022.02 W (3434 samples)
[benchmark] Temp: avg 49.0384 C min 36 C max 51 C (3434 samples)
[benchmark] Throttle: SwPowerCap
Average Runtime: 6155.51 us
Average Throughput: 1428.98 TFLOP/s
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
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 0 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (78 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (78 samples)
[warmup] Power: avg 223.766 W min 222.318 W max 227.697 W (78 samples)
[warmup] Temp: avg 35 C min 35 C max 35 C (78 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 26 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 227.697 W min 227.697 W max 227.697 W (1 samples)
[benchmark] Temp: avg 35 C min 35 C max 35 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 5.67264 us
Average Throughput: 378.569 TFLOP/s
abs mean:      8.50736
abs max:          53.5
err mean:  7.13508e-06
err max:         0.125

Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Computed reference GEMM on device
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 0 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 257.661 W min 257.661 W max 257.661 W (1 samples)
[warmup] Temp: avg 36 C min 36 C max 36 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (2 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (2 samples)
[benchmark] Power: avg 257.661 W min 257.661 W max 257.661 W (2 samples)
[benchmark] Temp: avg 36 C min 36 C max 36 C (2 samples)
[benchmark] Throttle: none
Average Runtime: 14.3776 us
Average Throughput: 1194.91 TFLOP/s
abs mean:      12.0312
abs max:            77
err mean:  2.11148e-05
err max:          0.25

Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
Computed reference GEMM on device
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 36 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 272.709 W min 272.709 W max 272.709 W (1 samples)
[warmup] Temp: avg 36 C min 36 C max 36 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (16 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (16 samples)
[benchmark] Power: avg 272.709 W min 272.709 W max 272.709 W (16 samples)
[benchmark] Temp: avg 36 C min 36 C max 36 C (16 samples)
[benchmark] Throttle: none
Average Runtime: 90.727 us
Average Throughput: 1514.86 TFLOP/s
abs mean:      17.0206
abs max:         118.5
err mean:  6.48835e-05
err max:           0.5

Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
Computed reference GEMM on device
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 0 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 357.879 W min 357.879 W max 357.879 W (1 samples)
[warmup] Temp: avg 38 C min 38 C max 38 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 490 J
[benchmark] SM Clock: avg 1452.89 MHz min 1252 MHz max 1965 MHz (427 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (427 samples)
[benchmark] Power: avg 487.811 W min 357.879 W max 649.809 W (427 samples)
[benchmark] Temp: avg 44.7681 C min 38 C max 49 C (427 samples)
[benchmark] Throttle: SwPowerCap
Average Runtime: 787.971 us
Average Throughput: 1395.37 TFLOP/s
abs mean:      24.0706
abs max:           191
err mean:  0.000198728
err max:             1

Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
Computed reference GEMM on device
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 0 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (2 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (2 samples)
[warmup] Power: avg 359.768 W min 359.768 W max 359.768 W (2 samples)
[warmup] Temp: avg 39 C min 39 C max 39 C (2 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 3661 J
[benchmark] SM Clock: avg 1334.04 MHz min 1252 MHz max 1965 MHz (3483 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (3483 samples)
[benchmark] Power: avg 903.211 W min 359.768 W max 1015.42 W (3483 samples)
[benchmark] Temp: avg 51.7399 C min 39 C max 54 C (3483 samples)
[benchmark] Throttle: SwPowerCap
Average Runtime: 6251.85 us
Average Throughput: 1406.96 TFLOP/s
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
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 24 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (39 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (39 samples)
[warmup] Power: avg 220.273 W min 219.166 W max 223.485 W (39 samples)
[warmup] Temp: avg 29 C min 29 C max 29 C (39 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 223.485 W min 223.485 W max 223.485 W (1 samples)
[benchmark] Temp: avg 29 C min 29 C max 29 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 4.87072 us
Average Throughput: 440.897 TFLOP/s
abs mean:      8.50736
abs max:          53.5
err mean:  7.13508e-06
err max:         0.125

Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Computed reference GEMM on device
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 0 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 246.809 W min 246.809 W max 246.809 W (1 samples)
[warmup] Temp: avg 29 C min 29 C max 29 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (2 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (2 samples)
[benchmark] Power: avg 246.809 W min 246.809 W max 246.809 W (2 samples)
[benchmark] Temp: avg 29 C min 29 C max 29 C (2 samples)
[benchmark] Throttle: none
Average Runtime: 14.2979 us
Average Throughput: 1201.56 TFLOP/s
abs mean:      12.0312
abs max:            77
err mean:  2.11148e-05
err max:          0.25

Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
Computed reference GEMM on device
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 0 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 264.275 W min 264.275 W max 264.275 W (1 samples)
[warmup] Temp: avg 30 C min 30 C max 30 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (40 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (40 samples)
[benchmark] Power: avg 264.275 W min 264.275 W max 264.275 W (40 samples)
[benchmark] Temp: avg 30 C min 30 C max 30 C (40 samples)
[benchmark] Throttle: none
Average Runtime: 98.5616 us
Average Throughput: 1394.45 TFLOP/s
abs mean:      17.0206
abs max:         118.5
err mean:  6.48835e-05
err max:           0.5

Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
Computed reference GEMM on device
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 0 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 347.859 W min 347.859 W max 347.859 W (1 samples)
[warmup] Temp: avg 32 C min 32 C max 32 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 481 J
[benchmark] SM Clock: avg 1467.38 MHz min 1215 MHz max 1965 MHz (424 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (424 samples)
[benchmark] Power: avg 487.279 W min 347.859 W max 662.568 W (424 samples)
[benchmark] Temp: avg 39.2948 C min 32 C max 43 C (424 samples)
[benchmark] Throttle: SwPowerCap
Average Runtime: 816.364 us
Average Throughput: 1346.84 TFLOP/s
abs mean:      24.0706
abs max:           191
err mean:  0.000198728
err max:             1

Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
Computed reference GEMM on device
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 33 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 350.24 W min 350.24 W max 350.24 W (1 samples)
[warmup] Temp: avg 33 C min 33 C max 33 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 3687 J
[benchmark] SM Clock: avg 1347.71 MHz min 1305 MHz max 1965 MHz (3409 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (3409 samples)
[benchmark] Power: avg 906.208 W min 349.324 W max 1015.6 W (3409 samples)
[benchmark] Temp: avg 45.995 C min 33 C max 48 C (3409 samples)
[benchmark] Throttle: SwPowerCap
Average Runtime: 6130.38 us
Average Throughput: 1434.84 TFLOP/s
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
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 25 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (67 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (67 samples)
[warmup] Power: avg 226.473 W min 220.494 W max 226.753 W (67 samples)
[warmup] Temp: avg 27 C min 27 C max 27 C (67 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 226.753 W min 226.753 W max 226.753 W (1 samples)
[benchmark] Temp: avg 27 C min 27 C max 27 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 4.84736 us
Average Throughput: 443.021 TFLOP/s
abs mean:      8.50736
abs max:          53.5
err mean:  7.13508e-06
err max:         0.125

Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Computed reference GEMM on device
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 0 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 258.805 W min 258.805 W max 258.805 W (1 samples)
[warmup] Temp: avg 27 C min 27 C max 27 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (2 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (2 samples)
[benchmark] Power: avg 258.805 W min 258.805 W max 258.805 W (2 samples)
[benchmark] Temp: avg 27 C min 27 C max 27 C (2 samples)
[benchmark] Throttle: none
Average Runtime: 14.8294 us
Average Throughput: 1158.5 TFLOP/s
abs mean:      12.0312
abs max:            77
err mean:  2.11148e-05
err max:          0.25

Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
Computed reference GEMM on device
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 0 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 274.713 W min 274.713 W max 274.713 W (1 samples)
[warmup] Temp: avg 28 C min 28 C max 28 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 77 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (11 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (11 samples)
[benchmark] Power: avg 274.713 W min 274.713 W max 274.713 W (11 samples)
[benchmark] Temp: avg 28 C min 28 C max 28 C (11 samples)
[benchmark] Throttle: none
Average Runtime: 101.941 us
Average Throughput: 1348.22 TFLOP/s
abs mean:      17.0206
abs max:         118.5
err mean:  6.48835e-05
err max:           0.5

Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
Computed reference GEMM on device
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 0 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 356.109 W min 356.109 W max 356.109 W (1 samples)
[warmup] Temp: avg 29 C min 29 C max 29 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 411 J
[benchmark] SM Clock: avg 1363.04 MHz min 1222 MHz max 1965 MHz (407 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (407 samples)
[benchmark] Power: avg 493.091 W min 356.109 W max 615.303 W (407 samples)
[benchmark] Temp: avg 38.145 C min 29 C max 41 C (407 samples)
[benchmark] Throttle: SwPowerCap
Average Runtime: 828.703 us
Average Throughput: 1326.79 TFLOP/s
abs mean:      24.0706
abs max:           191
err mean:  0.000198728
err max:             1

Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
Computed reference GEMM on device
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 0 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 356.814 W min 356.814 W max 356.814 W (1 samples)
[warmup] Temp: avg 30 C min 30 C max 30 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 3689 J
[benchmark] SM Clock: avg 1327.83 MHz min 1282 MHz max 1965 MHz (3490 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (3490 samples)
[benchmark] Power: avg 911.106 W min 356.814 W max 1011.96 W (3490 samples)
[benchmark] Temp: avg 43.5341 C min 30 C max 45 C (3490 samples)
[benchmark] Throttle: SwPowerCap
Average Runtime: 6275.45 us
Average Throughput: 1401.67 TFLOP/s
abs mean:      34.0417
abs max:           243
err mean:  0.000591705
err max:             1
```
