# BF16 Kernel 2-1

config<128, 256, 64, 64, 32, 64, 16, 4, 2, TASK_MODE, GROUP_SIZE>

1024/2048/4096 use raster order (TASK_MODE=0); 8192 uses CTA swizzle (TASK_MODE=1, GROUP_SIZE=4); 16384 uses CTA swizzle (TASK_MODE=1, GROUP_SIZE=8).

## Overview

Per-run throughput (TFLOPS), all `make bench` invocations.

`% cuBLAS` and `% cuBLASLt` are the 5-run average throughput as a percentage of the respective bf16 baseline (`baselines/cublas`, `baselines/cublaslt`) for the matching warmup config.

### 10 Warmup Iterations

| Matrix Size | Run 1   | Run 2   | Run 3   | Run 4   | Run 5   | Avg      | % cuBLAS | % cuBLASLt |
|-------------|---------|---------|---------|---------|---------|----------|----------|------------|
| 1024        | 143.441 | 143.742 | 141.702 | 143.444 | 141.511 | 142.768  | 29.5     | 29.5       |
| 2048        | 694.988 | 692.933 | 683.677 | 692.442 | 683.964 | 689.601  | 56.0     | 56.0       |
| 4096        | 1494.96 | 1515.73 | 1515.55 | 1492.8  | 1515.39 | 1506.886 | 100.2    | 100.3      |
| 8192        | 1560.19 | 1582.45 | 1574.84 | 1539.06 | 1559.74 | 1563.256 | 102.7    | 101.5      |
| 16384       | 1347.24 | 1412.89 | 1419.19 | 1253.97 | 1407.12 | 1368.082 | 95.1     | 95.5       |

### 500 Warmup Iterations

| Matrix Size | Run 1   | Run 2   | Run 3   | Run 4   | Run 5   | Avg      | % cuBLAS | % cuBLASLt |
|-------------|---------|---------|---------|---------|---------|----------|----------|------------|
| 1024        | 143.739 | 144.731 | 144.329 | 143.936 | 144.333 | 144.214  | 29.5     | 29.6       |
| 2048        | 705.805 | 711.172 | 706.409 | 705.87  | 708.806 | 707.612  | 56.0     | 56.6       |
| 4096        | 1520.71 | 1525.88 | 1450.83 | 1352.58 | 1390.43 | 1448.086 | 105.7    | 107.8      |
| 8192        | 1475.28 | 1471.26 | 1402.94 | 1421.74 | 1448.24 | 1443.892 | 106.6    | 106.7      |
| 16384       | 1384.84 | 1390.8  | 1331.87 | 1353.97 | 1365.79 | 1365.454 | 98.2     | 97.4       |

## 10 Warmup Iterations

Averaged over 5 runs (`make bench`), 10 warmup iterations, uniform distribution [-1, 1].

| Matrix Size | Run 1   | Run 2   | Run 3   | Run 4   | Run 5   | Avg      | % cuBLAS | % cuBLASLt |
|-------------|---------|---------|---------|---------|---------|----------|----------|------------|
| 1024        | 143.441 | 143.742 | 141.702 | 143.444 | 141.511 | 142.768  | 29.5     | 29.5       |
| 2048        | 694.988 | 692.933 | 683.677 | 692.442 | 683.964 | 689.601  | 56.0     | 56.0       |
| 4096        | 1494.96 | 1515.73 | 1515.55 | 1492.8  | 1515.39 | 1506.886 | 100.2    | 100.3      |
| 8192        | 1560.19 | 1582.45 | 1574.84 | 1539.06 | 1559.74 | 1563.256 | 102.7    | 101.5      |
| 16384       | 1347.24 | 1412.89 | 1419.19 | 1253.97 | 1407.12 | 1368.082 | 95.1     | 95.5       |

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
Power: avg 214.159 W min 214.159 W max 214.159 W (1 samples)
Temp: avg 33 C min 33 C max 33 C (1 samples)
Throttle: none
Average Runtime: 14.9712 us
Average Throughput: 143.441 TFLOP/s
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
Power: avg 246.978 W min 246.978 W max 246.978 W (1 samples)
Temp: avg 33 C min 33 C max 33 C (1 samples)
Throttle: none
Average Runtime: 24.7197 us
Average Throughput: 694.988 TFLOP/s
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
Power: avg 257.497 W min 257.497 W max 257.497 W (1 samples)
Temp: avg 34 C min 34 C max 34 C (1 samples)
Throttle: none
Average Runtime: 91.9347 us
Average Throughput: 1494.96 TFLOP/s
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
Energy Draw: 93 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (62 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (62 samples)
Power: avg 340.895 W min 340.895 W max 340.895 W (62 samples)
Temp: avg 35 C min 35 C max 35 C (62 samples)
Throttle: none
Average Runtime: 704.731 us
Average Throughput: 1560.19 TFLOP/s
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
Energy Draw: 716 J
SM Clock: avg 1374.19 MHz min 1095 MHz max 1965 MHz (650 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (650 samples)
Power: avg 555.599 W min 344.197 W max 770.667 W (650 samples)
Temp: avg 44.9615 C min 36 C max 48 C (650 samples)
Throttle: SwPowerCap
Average Runtime: 6528.97 us
Average Throughput: 1347.24 TFLOP/s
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
Power: avg 222.495 W min 222.495 W max 222.495 W (1 samples)
Temp: avg 34 C min 34 C max 34 C (1 samples)
Throttle: none
Average Runtime: 14.9398 us
Average Throughput: 143.742 TFLOP/s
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
Power: avg 246.368 W min 246.368 W max 246.368 W (1 samples)
Temp: avg 35 C min 35 C max 35 C (1 samples)
Throttle: none
Average Runtime: 24.793 us
Average Throughput: 692.933 TFLOP/s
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
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (6 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (6 samples)
Power: avg 256.582 W min 256.582 W max 256.582 W (6 samples)
Temp: avg 35 C min 35 C max 35 C (6 samples)
Throttle: none
Average Runtime: 90.6752 us
Average Throughput: 1515.73 TFLOP/s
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
Energy Draw: 95 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (68 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (68 samples)
Power: avg 352.221 W min 342.934 W max 357.62 W (68 samples)
Temp: avg 41.0588 C min 36 C max 44 C (68 samples)
Throttle: none
Average Runtime: 694.817 us
Average Throughput: 1582.45 TFLOP/s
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
Energy Draw: 610 J
SM Clock: avg 1443.37 MHz min 1177 MHz max 1965 MHz (627 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (627 samples)
Power: avg 552.299 W min 344.893 W max 778.661 W (627 samples)
Temp: avg 47.4067 C min 37 C max 50 C (627 samples)
Throttle: SwPowerCap
Average Runtime: 6225.62 us
Average Throughput: 1412.89 TFLOP/s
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
Power: avg 216.389 W min 216.389 W max 216.389 W (1 samples)
Temp: avg 30 C min 30 C max 30 C (1 samples)
Throttle: none
Average Runtime: 15.1549 us
Average Throughput: 141.702 TFLOP/s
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
Power: avg 242.348 W min 242.348 W max 242.348 W (1 samples)
Temp: avg 30 C min 30 C max 30 C (1 samples)
Throttle: none
Average Runtime: 25.1286 us
Average Throughput: 683.677 TFLOP/s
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
Power: avg 257.315 W min 257.315 W max 257.315 W (1 samples)
Temp: avg 30 C min 30 C max 30 C (1 samples)
Throttle: none
Average Runtime: 90.6858 us
Average Throughput: 1515.55 TFLOP/s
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
Energy Draw: 70 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (63 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (63 samples)
Power: avg 339.76 W min 339.76 W max 339.76 W (63 samples)
Temp: avg 32 C min 32 C max 32 C (63 samples)
Throttle: none
Average Runtime: 698.175 us
Average Throughput: 1574.84 TFLOP/s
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
Energy Draw: 663 J
SM Clock: avg 1455.51 MHz min 1245 MHz max 1965 MHz (626 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (626 samples)
Power: avg 545.432 W min 343.196 W max 795.455 W (626 samples)
Temp: avg 42.099 C min 33 C max 46 C (626 samples)
Throttle: SwPowerCap
Average Runtime: 6197.99 us
Average Throughput: 1419.19 TFLOP/s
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
Power: avg 228.998 W min 228.998 W max 228.998 W (1 samples)
Temp: avg 38 C min 38 C max 38 C (1 samples)
Throttle: none
Average Runtime: 14.9709 us
Average Throughput: 143.444 TFLOP/s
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
Power: avg 252.684 W min 252.684 W max 252.684 W (1 samples)
Temp: avg 39 C min 39 C max 39 C (1 samples)
Throttle: none
Average Runtime: 24.8106 us
Average Throughput: 692.442 TFLOP/s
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
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 268.833 W min 268.833 W max 268.833 W (1 samples)
Temp: avg 39 C min 39 C max 39 C (1 samples)
Throttle: none
Average Runtime: 92.0678 us
Average Throughput: 1492.8 TFLOP/s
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
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (64 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (64 samples)
Power: avg 365.588 W min 355.101 W max 388.659 W (64 samples)
Temp: avg 42.7812 C min 41 C max 47 C (64 samples)
Throttle: none
Average Runtime: 714.406 us
Average Throughput: 1539.06 TFLOP/s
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
Energy Draw: 754 J
SM Clock: avg 1287.31 MHz min 997 MHz max 1965 MHz (667 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (667 samples)
Power: avg 567.363 W min 349.673 W max 816.3 W (667 samples)
Temp: avg 49.7076 C min 41 C max 53 C (667 samples)
Throttle: SwPowerCap
Average Runtime: 7014.62 us
Average Throughput: 1253.97 TFLOP/s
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
Power: avg 214.493 W min 214.493 W max 214.493 W (1 samples)
Temp: avg 30 C min 30 C max 30 C (1 samples)
Throttle: none
Average Runtime: 15.1754 us
Average Throughput: 141.511 TFLOP/s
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
Power: avg 243.11 W min 243.11 W max 243.11 W (1 samples)
Temp: avg 30 C min 30 C max 30 C (1 samples)
Throttle: none
Average Runtime: 25.1181 us
Average Throughput: 683.964 TFLOP/s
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
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (3 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (3 samples)
Power: avg 257.949 W min 257.949 W max 257.949 W (3 samples)
Temp: avg 31 C min 31 C max 31 C (3 samples)
Throttle: none
Average Runtime: 90.6957 us
Average Throughput: 1515.39 TFLOP/s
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
Energy Draw: 81 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (66 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (66 samples)
Power: avg 352.485 W min 340.744 W max 358.765 W (66 samples)
Temp: avg 32 C min 32 C max 32 C (66 samples)
Throttle: none
Average Runtime: 704.934 us
Average Throughput: 1559.74 TFLOP/s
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
Energy Draw: 652 J
SM Clock: avg 1367.03 MHz min 1170 MHz max 1965 MHz (631 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (631 samples)
Power: avg 550.215 W min 342.963 W max 737.672 W (631 samples)
Temp: avg 41.6022 C min 33 C max 45 C (631 samples)
Throttle: SwPowerCap
Average Runtime: 6251.14 us
Average Throughput: 1407.12 TFLOP/s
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
| 1024        | 143.739 | 144.731 | 144.329 | 143.936 | 144.333 | 144.214  | 29.5     | 29.6       |
| 2048        | 705.805 | 711.172 | 706.409 | 705.87  | 708.806 | 707.612  | 56.0     | 56.6       |
| 4096        | 1520.71 | 1525.88 | 1450.83 | 1352.58 | 1390.43 | 1448.086 | 105.7    | 107.8      |
| 8192        | 1475.28 | 1471.26 | 1402.94 | 1421.74 | 1448.24 | 1443.892 | 106.6    | 106.7      |
| 16384       | 1384.84 | 1390.8  | 1331.87 | 1353.97 | 1365.79 | 1365.454 | 98.2     | 97.4       |

### Run 1 — Sample Output
```
Shape: 1024 * 1024 * 1024
Allocated device memory
Initialized device memory
Computed reference GEMM on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (5 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (5 samples)
Power: avg 224.033 W min 224.033 W max 224.033 W (5 samples)
Temp: avg 42 C min 42 C max 42 C (5 samples)
Throttle: none
Average Runtime: 14.9402 us
Average Throughput: 143.739 TFLOP/s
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
Power: avg 247.022 W min 243.499 W max 247.374 W (11 samples)
Temp: avg 42 C min 42 C max 42 C (11 samples)
Throttle: none
Average Runtime: 24.3408 us
Average Throughput: 705.805 TFLOP/s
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
Energy Draw: 36 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (43 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (43 samples)
Power: avg 265.177 W min 265.177 W max 265.177 W (43 samples)
Temp: avg 43 C min 43 C max 43 C (43 samples)
Throttle: none
Average Runtime: 90.3782 us
Average Throughput: 1520.71 TFLOP/s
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
Energy Draw: 483 J
SM Clock: avg 1536.94 MHz min 1350 MHz max 1965 MHz (406 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (406 samples)
Power: avg 470.864 W min 341.644 W max 625.569 W (406 samples)
Temp: avg 52.3621 C min 44 C max 56 C (406 samples)
Throttle: SwPowerCap
Average Runtime: 745.288 us
Average Throughput: 1475.28 TFLOP/s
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
Energy Draw: 3847 J
SM Clock: avg 1300.99 MHz min 1252 MHz max 1965 MHz (3442 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (3442 samples)
Power: avg 904.209 W min 344.101 W max 1014.18 W (3442 samples)
Temp: avg 57.4248 C min 44 C max 60 C (3442 samples)
Throttle: SwPowerCap
Average Runtime: 6351.72 us
Average Throughput: 1384.84 TFLOP/s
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
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (4 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (4 samples)
Power: avg 223.539 W min 223.539 W max 223.539 W (4 samples)
Temp: avg 36 C min 36 C max 36 C (4 samples)
Throttle: none
Average Runtime: 14.8378 us
Average Throughput: 144.731 TFLOP/s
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
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (10 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (10 samples)
Power: avg 241.27 W min 241.27 W max 241.27 W (10 samples)
Temp: avg 36 C min 36 C max 36 C (10 samples)
Throttle: none
Average Runtime: 24.1571 us
Average Throughput: 711.172 TFLOP/s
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
Energy Draw: 30 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (48 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (48 samples)
Power: avg 259.472 W min 251.235 W max 261.64 W (48 samples)
Temp: avg 37 C min 37 C max 37 C (48 samples)
Throttle: none
Average Runtime: 90.072 us
Average Throughput: 1525.88 TFLOP/s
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
Energy Draw: 455 J
SM Clock: avg 1481.23 MHz min 1267 MHz max 1965 MHz (385 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (385 samples)
Power: avg 446.714 W min 334.713 W max 631.291 W (385 samples)
Temp: avg 45.7221 C min 38 C max 50 C (385 samples)
Throttle: SwPowerCap
Average Runtime: 747.325 us
Average Throughput: 1471.26 TFLOP/s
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
Energy Draw: 3738 J
SM Clock: avg 1225.01 MHz min 1102 MHz max 1965 MHz (3493 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (3493 samples)
Power: avg 905.964 W min 337.819 W max 1019.83 W (3493 samples)
Temp: avg 53.0338 C min 39 C max 56 C (3493 samples)
Throttle: SwPowerCap
Average Runtime: 6324.5 us
Average Throughput: 1390.8 TFLOP/s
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
Power: avg 210.942 W min 210.942 W max 210.942 W (1 samples)
Temp: avg 25 C min 25 C max 25 C (1 samples)
Throttle: none
Average Runtime: 14.879 us
Average Throughput: 144.329 TFLOP/s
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
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (9 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (9 samples)
Power: avg 238.767 W min 238.767 W max 238.767 W (9 samples)
Temp: avg 25 C min 25 C max 25 C (9 samples)
Throttle: none
Average Runtime: 24.32 us
Average Throughput: 706.409 TFLOP/s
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
Energy Draw: 44 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (49 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (49 samples)
Power: avg 263.43 W min 253.819 W max 279.981 W (49 samples)
Temp: avg 28.4286 C min 26 C max 33 C (49 samples)
Throttle: none
Average Runtime: 94.7315 us
Average Throughput: 1450.83 TFLOP/s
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
Energy Draw: 456 J
SM Clock: avg 1450.44 MHz min 1305 MHz max 1965 MHz (388 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (388 samples)
Power: avg 474.661 W min 336.859 W max 627.784 W (388 samples)
Temp: avg 36.0155 C min 27 C max 40 C (388 samples)
Throttle: SwPowerCap
Average Runtime: 783.718 us
Average Throughput: 1402.94 TFLOP/s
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
Energy Draw: 3951 J
SM Clock: avg 1222.88 MHz min 1057 MHz max 1965 MHz (3699 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (3699 samples)
Power: avg 905.281 W min 340.07 W max 1004.8 W (3699 samples)
Temp: avg 42.2176 C min 29 C max 44 C (3699 samples)
Throttle: SwPowerCap
Average Runtime: 6604.32 us
Average Throughput: 1331.87 TFLOP/s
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
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (7 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (7 samples)
Power: avg 232.655 W min 232.655 W max 232.655 W (7 samples)
Temp: avg 33 C min 33 C max 33 C (7 samples)
Throttle: none
Average Runtime: 14.9197 us
Average Throughput: 143.936 TFLOP/s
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
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (7 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (7 samples)
Power: avg 257.098 W min 257.098 W max 257.098 W (7 samples)
Temp: avg 34 C min 34 C max 34 C (7 samples)
Throttle: none
Average Runtime: 24.3386 us
Average Throughput: 705.87 TFLOP/s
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
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (47 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (47 samples)
Power: avg 272.832 W min 272.832 W max 272.832 W (47 samples)
Temp: avg 35 C min 35 C max 35 C (47 samples)
Throttle: none
Average Runtime: 101.612 us
Average Throughput: 1352.58 TFLOP/s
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
Energy Draw: 473 J
SM Clock: avg 1457.02 MHz min 1207 MHz max 1965 MHz (424 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (424 samples)
Power: avg 483.836 W min 355.595 W max 659.021 W (424 samples)
Temp: avg 44.4127 C min 36 C max 48 C (424 samples)
Throttle: SwPowerCap
Average Runtime: 773.355 us
Average Throughput: 1421.74 TFLOP/s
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
Energy Draw: 3850 J
SM Clock: avg 1198.86 MHz min 1110 MHz max 1965 MHz (3591 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (3591 samples)
Power: avg 911.435 W min 356.41 W max 1028.27 W (3591 samples)
Temp: avg 49.1111 C min 36 C max 51 C (3591 samples)
Throttle: SwPowerCap
Average Runtime: 6496.52 us
Average Throughput: 1353.97 TFLOP/s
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
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (7 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (7 samples)
Power: avg 220.246 W min 220.246 W max 220.246 W (7 samples)
Temp: avg 33 C min 33 C max 33 C (7 samples)
Throttle: none
Average Runtime: 14.8787 us
Average Throughput: 144.333 TFLOP/s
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
Power: avg 250.867 W min 250.867 W max 250.867 W (11 samples)
Temp: avg 33 C min 33 C max 33 C (11 samples)
Throttle: none
Average Runtime: 24.2378 us
Average Throughput: 708.806 TFLOP/s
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
SM Clock: avg 1959.67 MHz min 1950 MHz max 1965 MHz (45 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (45 samples)
Power: avg 279.728 W min 267.983 W max 303.219 W (45 samples)
Temp: avg 34.3333 C min 34 C max 35 C (45 samples)
Throttle: none
Average Runtime: 98.8464 us
Average Throughput: 1390.43 TFLOP/s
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
Energy Draw: 473 J
SM Clock: avg 1567.03 MHz min 1267 MHz max 1965 MHz (412 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (412 samples)
Power: avg 475.802 W min 347.827 W max 625.39 W (412 samples)
Temp: avg 43.0922 C min 36 C max 48 C (412 samples)
Throttle: SwPowerCap
Average Runtime: 759.204 us
Average Throughput: 1448.24 TFLOP/s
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
Energy Draw: 3839 J
SM Clock: avg 1193.56 MHz min 1095 MHz max 1965 MHz (3582 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (3582 samples)
Power: avg 907.536 W min 350.205 W max 1010.82 W (3582 samples)
Temp: avg 50.0701 C min 36 C max 52 C (3582 samples)
Throttle: SwPowerCap
Average Runtime: 6440.31 us
Average Throughput: 1365.79 TFLOP/s
abs mean:      34.0417
abs max:           243
err mean:  0.000591705
err max:             1
```
