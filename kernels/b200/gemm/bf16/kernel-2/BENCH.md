# GEMM Double Accumulate Bench

## Overview

`% cuBLAS` and `% cuBLASLt` are the 5-run average throughput as a percentage of the respective bf16 baseline (`baselines/cublas`, `baselines/cublaslt`) for the matching warmup config.

### 10 Warmup Iterations

| Matrix Size | Run 1   | Run 2   | Run 3   | Run 4   | Run 5   | Avg      | % cuBLAS | % cuBLASLt |
|-------------|---------|---------|---------|---------|---------|----------|----------|------------|
| 1024        | 142.276 | 141.508 | 142.083 | 142.660 | 142.858 | 142.277  | 29.4     | 29.4       |
| 2048        | 678.390 | 685.335 | 682.816 | 697.597 | 696.439 | 688.115  | 55.9     | 55.9       |
| 4096        | 1547.18 | 1541.14 | 1521.57 | 1553.99 | 1463.03 | 1525.382 | 101.4    | 101.5      |
| 8192        | 1658.62 | 1644.95 | 1704.89 | 1740.99 | 1580.21 | 1665.932 | 109.4    | 108.1      |
| 16384       | 1531.04 | 1459.92 | 1493.90 | 1485.28 | 1337.62 | 1461.552 | 101.6    | 102.0      |

### 500 Warmup Iterations

| Matrix Size | Run 1   | Run 2   | Run 3   | Run 4   | Run 5   | Avg      | % cuBLAS | % cuBLASLt |
|-------------|---------|---------|---------|---------|---------|----------|----------|------------|
| 1024        | 142.183 | 142.177 | 142.186 | 142.367 | 142.569 | 142.296  | 29.2     | 29.2       |
| 2048        | 702.867 | 701.976 | 703.410 | 706.112 | 705.231 | 703.919  | 55.7     | 56.3       |
| 4096        | 1521.57 | 1346.61 | 1462.23 | 1447.38 | 1335.90 | 1422.738 | 103.9    | 105.9      |
| 8192        | 1424.12 | 1462.41 | 1416.45 | 1546.47 | 1391.58 | 1448.206 | 106.9    | 107.0      |
| 16384       | 1337.88 | 1398.79 | 1347.23 | 1474.11 | 1320.29 | 1375.660 | 98.9     | 98.1       |

## 10 Warmup Iterations

Averaged over 5 runs (`make bench`), 10 warmup iterations, uniform distribution [-1, 1].

| Matrix Size | Run 1   | Run 2   | Run 3   | Run 4   | Run 5   | Avg      | % cuBLAS | % cuBLASLt |
|-------------|---------|---------|---------|---------|---------|----------|----------|------------|
| 1024        | 142.276 | 141.508 | 142.083 | 142.660 | 142.858 | 142.277  | 29.4     | 29.4       |
| 2048        | 678.390 | 685.335 | 682.816 | 697.597 | 696.439 | 688.115  | 55.9     | 55.9       |
| 4096        | 1547.18 | 1541.14 | 1521.57 | 1553.99 | 1463.03 | 1525.382 | 101.4    | 101.5      |
| 8192        | 1658.62 | 1644.95 | 1704.89 | 1740.99 | 1580.21 | 1665.932 | 109.4    | 108.1      |
| 16384       | 1531.04 | 1459.92 | 1493.90 | 1485.28 | 1337.62 | 1461.552 | 101.6    | 102.0      |

### Run 1 — Sample Output
```
Shape: 1024 * 1024 * 1024
Allocated device memory
Initialized device memory
Computed reference GEMM on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 21 J
SM Clock: (no samples)
Mem Clock: (no samples)
Power: (no samples)
Temp: (no samples)
Throttle: none
Average Runtime: 15.0938 us
Average Throughput: 142.276 TFLOP/s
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
Power: avg 204.015 W min 204.015 W max 204.015 W (1 samples)
Temp: avg 29 C min 29 C max 29 C (1 samples)
Throttle: none
Average Runtime: 25.3245 us
Average Throughput: 678.39 TFLOP/s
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
Power: avg 217.325 W min 217.325 W max 217.325 W (1 samples)
Temp: avg 30 C min 30 C max 30 C (1 samples)
Throttle: none
Average Runtime: 88.832 us
Average Throughput: 1547.18 TFLOP/s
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
Energy Draw: 65 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (39 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (39 samples)
Power: avg 330.013 W min 326.829 W max 330.278 W (39 samples)
Temp: avg 31.1026 C min 31 C max 32 C (39 samples)
Throttle: none
Average Runtime: 662.908 us
Average Throughput: 1658.62 TFLOP/s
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
Energy Draw: 583 J
SM Clock: avg 1511.32 MHz min 1327 MHz max 1965 MHz (502 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (502 samples)
Power: avg 523.078 W min 328.77 W max 708.295 W (502 samples)
Temp: avg 41.3805 C min 33 C max 45 C (502 samples)
Throttle: SwPowerCap
Average Runtime: 5745.17 us
Average Throughput: 1531.04 TFLOP/s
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
Power: avg 237.258 W min 237.258 W max 237.258 W (1 samples)
Temp: avg 36 C min 36 C max 36 C (1 samples)
Throttle: none
Average Runtime: 15.1757 us
Average Throughput: 141.508 TFLOP/s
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
Power: avg 238.967 W min 238.967 W max 238.967 W (1 samples)
Temp: avg 36 C min 36 C max 36 C (1 samples)
Throttle: none
Average Runtime: 25.0678 us
Average Throughput: 685.335 TFLOP/s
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
Energy Draw: 32 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 254.486 W min 254.486 W max 254.486 W (1 samples)
Temp: avg 37 C min 37 C max 37 C (1 samples)
Throttle: none
Average Runtime: 89.1802 us
Average Throughput: 1541.14 TFLOP/s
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
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (21 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (21 samples)
Power: avg 375.972 W min 357.105 W max 376.915 W (21 samples)
Temp: avg 39 C min 39 C max 39 C (21 samples)
Throttle: none
Average Runtime: 668.418 us
Average Throughput: 1644.95 TFLOP/s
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
Energy Draw: 604 J
SM Clock: avg 1486.91 MHz min 1290 MHz max 1965 MHz (496 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (496 samples)
Power: avg 522.042 W min 360.004 W max 775.54 W (496 samples)
Temp: avg 47.5343 C min 40 C max 52 C (496 samples)
Throttle: SwPowerCap
Average Runtime: 6025.06 us
Average Throughput: 1459.92 TFLOP/s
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
Power: avg 235.724 W min 235.724 W max 235.724 W (1 samples)
Temp: avg 46 C min 46 C max 46 C (1 samples)
Throttle: none
Average Runtime: 15.1142 us
Average Throughput: 142.083 TFLOP/s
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
Power: avg 250.871 W min 250.871 W max 250.871 W (1 samples)
Temp: avg 46 C min 46 C max 46 C (1 samples)
Throttle: none
Average Runtime: 25.1603 us
Average Throughput: 682.816 TFLOP/s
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
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (2 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (2 samples)
Power: avg 267.481 W min 267.481 W max 267.481 W (2 samples)
Temp: avg 47 C min 47 C max 47 C (2 samples)
Throttle: none
Average Runtime: 90.3274 us
Average Throughput: 1521.57 TFLOP/s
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
Energy Draw: 40 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (61 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (61 samples)
Power: avg 369.808 W min 369.808 W max 369.808 W (61 samples)
Temp: avg 49 C min 49 C max 49 C (61 samples)
Throttle: none
Average Runtime: 644.917 us
Average Throughput: 1704.89 TFLOP/s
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
Energy Draw: 631 J
SM Clock: avg 1460.49 MHz min 1372 MHz max 1965 MHz (592 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (592 samples)
Power: avg 556.614 W min 372.815 W max 749.256 W (592 samples)
Temp: avg 59.451 C min 50 C max 62 C (592 samples)
Throttle: SwPowerCap
Average Runtime: 5888.02 us
Average Throughput: 1493.9 TFLOP/s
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
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 197.226 W min 197.226 W max 197.226 W (1 samples)
Temp: avg 33 C min 33 C max 33 C (1 samples)
Throttle: none
Average Runtime: 15.0531 us
Average Throughput: 142.66 TFLOP/s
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
Power: avg 199.327 W min 199.327 W max 199.327 W (1 samples)
Temp: avg 33 C min 33 C max 33 C (1 samples)
Throttle: none
Average Runtime: 24.6272 us
Average Throughput: 697.597 TFLOP/s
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
Power: avg 214.185 W min 214.185 W max 214.185 W (1 samples)
Temp: avg 34 C min 34 C max 34 C (1 samples)
Throttle: none
Average Runtime: 88.4429 us
Average Throughput: 1553.99 TFLOP/s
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
Energy Draw: 79 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (41 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (41 samples)
Power: avg 321.622 W min 313.48 W max 339.158 W (41 samples)
Temp: avg 35.3659 C min 34 C max 36 C (41 samples)
Throttle: none
Average Runtime: 631.544 us
Average Throughput: 1740.99 TFLOP/s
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
Energy Draw: 611 J
SM Clock: avg 1381.73 MHz min 1132 MHz max 1965 MHz (509 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (509 samples)
Power: avg 528.113 W min 317.45 W max 740.519 W (509 samples)
Temp: avg 47.0196 C min 36 C max 50 C (509 samples)
Throttle: SwPowerCap
Average Runtime: 5922.16 us
Average Throughput: 1485.28 TFLOP/s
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
Energy Draw: 25 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 247.178 W min 247.178 W max 247.178 W (1 samples)
Temp: avg 31 C min 31 C max 31 C (1 samples)
Throttle: none
Average Runtime: 15.0323 us
Average Throughput: 142.858 TFLOP/s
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
Energy Draw: 27 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 247.906 W min 247.906 W max 247.906 W (1 samples)
Temp: avg 31 C min 31 C max 31 C (1 samples)
Throttle: none
Average Runtime: 24.6682 us
Average Throughput: 696.439 TFLOP/s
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
Power: avg 265.839 W min 265.839 W max 265.839 W (1 samples)
Temp: avg 31 C min 31 C max 31 C (1 samples)
Throttle: none
Average Runtime: 93.9414 us
Average Throughput: 1463.03 TFLOP/s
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
Energy Draw: 94 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (9 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (9 samples)
Power: avg 360.138 W min 358.179 W max 366.994 W (9 samples)
Temp: avg 32.8889 C min 32 C max 33 C (9 samples)
Throttle: SwPowerCap
Average Runtime: 695.8 us
Average Throughput: 1580.21 TFLOP/s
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
Energy Draw: 762 J
SM Clock: avg 1336.16 MHz min 1087 MHz max 1965 MHz (663 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (663 samples)
Power: avg 582.392 W min 374.25 W max 809.827 W (663 samples)
Temp: avg 42.9367 C min 35 C max 47 C (663 samples)
Throttle: SwPowerCap
Average Runtime: 6575.91 us
Average Throughput: 1337.62 TFLOP/s
abs mean:      34.0417
abs max:           243
err mean:  0.000591705
err max:             1

```

## 500 Warmup Iterations

Averaged over 5 runs (`make bench`), 500 warmup iterations, uniform distribution [-1, 1].

| Matrix Size | Run 1   | Run 2   | Run 3   | Run 4   | Run 5   | Avg      | % cuBLAS | % cuBLASLt |
|-------------|---------|---------|---------|---------|---------|----------|----------|------------|
| 1024        | 142.183 | 142.177 | 142.186 | 142.367 | 142.569 | 142.296  | 29.2     | 29.2       |
| 2048        | 702.867 | 701.976 | 703.410 | 706.112 | 705.231 | 703.919  | 55.7     | 56.3       |
| 4096        | 1521.57 | 1346.61 | 1462.23 | 1447.38 | 1335.90 | 1422.738 | 103.9    | 105.9      |
| 8192        | 1424.12 | 1462.41 | 1416.45 | 1546.47 | 1391.58 | 1448.206 | 106.9    | 107.0      |
| 16384       | 1337.88 | 1398.79 | 1347.23 | 1474.11 | 1320.29 | 1375.660 | 98.9     | 98.1       |

### Run 1 — Sample Output
```
Shape: 1024 * 1024 * 1024
Allocated device memory
Initialized device memory
Computed reference GEMM on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (3 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (3 samples)
Power: avg 222.353 W min 222.353 W max 222.353 W (3 samples)
Temp: avg 30 C min 30 C max 30 C (3 samples)
Throttle: none
Average Runtime: 15.1037 us
Average Throughput: 142.183 TFLOP/s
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
Energy Draw: 32 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (9 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (9 samples)
Power: avg 248.331 W min 248.331 W max 248.331 W (9 samples)
Temp: avg 30 C min 30 C max 30 C (9 samples)
Throttle: none
Average Runtime: 24.4426 us
Average Throughput: 702.867 TFLOP/s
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
Energy Draw: 42 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (47 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (47 samples)
Power: avg 274.883 W min 267.373 W max 276.424 W (47 samples)
Temp: avg 35.234 C min 32 C max 36 C (47 samples)
Throttle: none
Average Runtime: 90.327 us
Average Throughput: 1521.57 TFLOP/s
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
Energy Draw: 468 J
SM Clock: avg 1397.12 MHz min 1170 MHz max 1965 MHz (416 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (416 samples)
Power: avg 495.781 W min 372.958 W max 646.509 W (416 samples)
Temp: avg 40.7163 C min 33 C max 45 C (416 samples)
Throttle: SwPowerCap
Average Runtime: 772.065 us
Average Throughput: 1424.12 TFLOP/s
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
Energy Draw: 3866 J
SM Clock: avg 1181.07 MHz min 1102 MHz max 1965 MHz (3631 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (3631 samples)
Power: avg 910.063 W min 378.568 W max 998.403 W (3631 samples)
Temp: avg 47.6965 C min 35 C max 50 C (3631 samples)
Throttle: SwPowerCap
Average Runtime: 6574.65 us
Average Throughput: 1337.88 TFLOP/s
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
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (8 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (8 samples)
Power: avg 238.658 W min 238.658 W max 238.658 W (8 samples)
Temp: avg 32 C min 32 C max 32 C (8 samples)
Throttle: none
Average Runtime: 15.1043 us
Average Throughput: 142.177 TFLOP/s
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
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (11 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (11 samples)
Power: avg 240.612 W min 240.612 W max 240.612 W (11 samples)
Temp: avg 33 C min 33 C max 33 C (11 samples)
Throttle: none
Average Runtime: 24.4736 us
Average Throughput: 701.976 TFLOP/s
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
Energy Draw: 70 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (49 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (49 samples)
Power: avg 266.343 W min 254.134 W max 273.432 W (49 samples)
Temp: avg 38.4286 C min 34 C max 41 C (49 samples)
Throttle: none
Average Runtime: 102.063 us
Average Throughput: 1346.61 TFLOP/s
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
Energy Draw: 405 J
SM Clock: avg 1441.99 MHz min 1372 MHz max 1965 MHz (376 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (376 samples)
Power: avg 451.538 W min 331.202 W max 558.362 W (376 samples)
Temp: avg 45.641 C min 35 C max 48 C (376 samples)
Throttle: SwPowerCap
Average Runtime: 751.852 us
Average Throughput: 1462.41 TFLOP/s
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
Energy Draw: 3764 J
SM Clock: avg 1303.15 MHz min 1147 MHz max 1965 MHz (3482 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (3482 samples)
Power: avg 900.515 W min 345.979 W max 1013.85 W (3482 samples)
Temp: avg 52.7358 C min 36 C max 55 C (3482 samples)
Throttle: SwPowerCap
Average Runtime: 6288.36 us
Average Throughput: 1398.79 TFLOP/s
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
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (2 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (2 samples)
Power: avg 221.804 W min 221.804 W max 221.804 W (2 samples)
Temp: avg 31 C min 31 C max 31 C (2 samples)
Throttle: none
Average Runtime: 15.1034 us
Average Throughput: 142.186 TFLOP/s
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
Power: avg 256.106 W min 256.106 W max 256.106 W (1 samples)
Temp: avg 31 C min 31 C max 31 C (1 samples)
Throttle: none
Average Runtime: 24.4237 us
Average Throughput: 703.41 TFLOP/s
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
Energy Draw: 64 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (47 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (47 samples)
Power: avg 287.599 W min 273.433 W max 296.392 W (47 samples)
Temp: avg 32.1915 C min 31 C max 33 C (47 samples)
Throttle: none
Average Runtime: 93.993 us
Average Throughput: 1462.23 TFLOP/s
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
Energy Draw: 467 J
SM Clock: avg 1510.86 MHz min 1162 MHz max 1965 MHz (422 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (422 samples)
Power: avg 503.818 W min 373.955 W max 650.498 W (422 samples)
Temp: avg 39.8033 C min 34 C max 45 C (422 samples)
Throttle: SwPowerCap
Average Runtime: 776.242 us
Average Throughput: 1416.45 TFLOP/s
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
Energy Draw: 3884 J
SM Clock: avg 1186.19 MHz min 1110 MHz max 1965 MHz (3669 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (3669 samples)
Power: avg 909.939 W min 380.534 W max 1003.53 W (3669 samples)
Temp: avg 47.7059 C min 35 C max 50 C (3669 samples)
Throttle: SwPowerCap
Average Runtime: 6529.02 us
Average Throughput: 1347.23 TFLOP/s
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
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 202.549 W min 202.549 W max 202.549 W (1 samples)
Temp: avg 33 C min 33 C max 33 C (1 samples)
Throttle: none
Average Runtime: 15.0842 us
Average Throughput: 142.367 TFLOP/s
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
Energy Draw: 20 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 204.184 W min 204.184 W max 204.184 W (1 samples)
Temp: avg 33 C min 33 C max 33 C (1 samples)
Throttle: none
Average Runtime: 24.3302 us
Average Throughput: 706.112 TFLOP/s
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
Power: avg 214.824 W min 214.824 W max 214.824 W (1 samples)
Temp: avg 33 C min 33 C max 33 C (1 samples)
Throttle: none
Average Runtime: 94.9568 us
Average Throughput: 1447.38 TFLOP/s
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
Energy Draw: 388 J
SM Clock: avg 1659.04 MHz min 1387 MHz max 1965 MHz (291 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (291 samples)
Power: avg 426.959 W min 325.221 W max 567.733 W (291 samples)
Temp: avg 45.4708 C min 36 C max 49 C (291 samples)
Throttle: SwPowerCap
Average Runtime: 710.984 us
Average Throughput: 1546.47 TFLOP/s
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
Energy Draw: 3519 J
SM Clock: avg 1399.58 MHz min 1320 MHz max 1965 MHz (2824 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (2824 samples)
Power: avg 896.774 W min 327.989 W max 1005.54 W (2824 samples)
Temp: avg 52.8637 C min 37 C max 55 C (2824 samples)
Throttle: SwPowerCap
Average Runtime: 5967.07 us
Average Throughput: 1474.11 TFLOP/s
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
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (4 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (4 samples)
Power: avg 251.038 W min 251.038 W max 251.038 W (4 samples)
Temp: avg 36 C min 36 C max 36 C (4 samples)
Throttle: none
Average Runtime: 15.0627 us
Average Throughput: 142.569 TFLOP/s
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
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (12 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (12 samples)
Power: avg 253.219 W min 253.219 W max 253.219 W (12 samples)
Temp: avg 36 C min 36 C max 36 C (12 samples)
Throttle: none
Average Runtime: 24.3606 us
Average Throughput: 705.231 TFLOP/s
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
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (45 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (45 samples)
Power: avg 276.391 W min 273.747 W max 277.246 W (45 samples)
Temp: avg 36.2667 C min 36 C max 37 C (45 samples)
Throttle: none
Average Runtime: 102.881 us
Average Throughput: 1335.9 TFLOP/s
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
Energy Draw: 482 J
SM Clock: avg 1557.71 MHz min 1290 MHz max 1965 MHz (375 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (375 samples)
Power: avg 497.347 W min 350.863 W max 603.037 W (375 samples)
Temp: avg 45.504 C min 37 C max 50 C (375 samples)
Throttle: SwPowerCap
Average Runtime: 790.118 us
Average Throughput: 1391.58 TFLOP/s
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
Energy Draw: 4053 J
SM Clock: avg 1154.78 MHz min 1072 MHz max 1965 MHz (3700 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (3700 samples)
Power: avg 913.811 W min 353.357 W max 1009.28 W (3700 samples)
Temp: avg 51.3078 C min 38 C max 53 C (3700 samples)
Throttle: SwPowerCap
Average Runtime: 6662.27 us
Average Throughput: 1320.29 TFLOP/s
abs mean:      34.0417
abs max:           243
err mean:  0.000591705
err max:             1

```
