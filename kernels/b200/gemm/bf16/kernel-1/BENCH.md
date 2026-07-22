# BF16 Single Accumulate Kernel Bench

## Overview

`% cuBLAS` and `% cuBLASLt` are the 5-run average throughput as a percentage of the respective bf16 baseline (`baselines/cublas`, `baselines/cublaslt`).

### 10 Warmup Iterations

| Matrix Size | Run 1   | Run 2   | Run 3   | Run 4   | Run 5   | Avg      | % cuBLAS | % cuBLASLt |
|-------------|---------|---------|---------|---------|---------|----------|----------|------------|
| 1024        | 229.959 | 232.251 | 230.956 | 231.474 | 231.986 | 231.325  | 47.8     | 47.9       |
| 2048        | 1118.48 | 1122.25 | 1098.01 | 1111.07 | 1124.64 | 1114.890 | 90.5     | 90.6       |
| 4096        | 1500.81 | 1487.18 | 1486.02 | 1486.02 | 1487.5  | 1489.506 | 99.0     | 99.1       |
| 8192        | 1539.94 | 1507.87 | 1469.97 | 1571.24 | 1490.91 | 1515.986 | 99.6     | 98.4       |
| 16384       | 1282.93 | 1228.8  | 1330.59 | 1235.22 | 1192.33 | 1253.974 | 87.1     | 87.5       |

### 500 Warmup Iterations

| Matrix Size | Run 1   | Run 2   | Run 3   | Run 4   | Run 5   | Avg      | % cuBLAS | % cuBLASLt |
|-------------|---------|---------|---------|---------|---------|----------|----------|------------|
| 1024        | 232.5   | 232.734 | 230.964 | 232.791 | 232.782 | 232.354  | 47.6     | 47.7       |
| 2048        | 1160.95 | 1187.27 | 1174.05 | 1168.99 | 1172.44 | 1172.740 | 92.9     | 93.8       |
| 4096        | 1312.88 | 1395.63 | 1391.83 | 1298.66 | 1378.42 | 1355.484 | 99.0     | 100.9      |
| 8192        | 1314.96 | 1398.03 | 1302.96 | 1272.64 | 1406.77 | 1339.072 | 98.8     | 98.9       |
| 16384       | 1258.74 | 1331.39 | 1153.82 | 1166.12 | 1295.27 | 1241.068 | 89.2     | 88.5       |

## 10 Warmup Iterations

Averaged over 5 runs (`make bench`), 10 warmup iterations, uniform distribution [-1, 1].

| Matrix Size | Run 1   | Run 2   | Run 3   | Run 4   | Run 5   | Avg      | % cuBLAS | % cuBLASLt |
|-------------|---------|---------|---------|---------|---------|----------|----------|------------|
| 1024        | 229.959 | 232.251 | 230.956 | 231.474 | 231.986 | 231.325  | 47.8     | 47.9       |
| 2048        | 1118.48 | 1122.25 | 1098.01 | 1111.07 | 1124.64 | 1114.890 | 90.5     | 90.6       |
| 4096        | 1500.81 | 1487.18 | 1486.02 | 1486.02 | 1487.5  | 1489.506 | 99.0     | 99.1       |
| 8192        | 1539.94 | 1507.87 | 1469.97 | 1571.24 | 1490.91 | 1515.986 | 99.6     | 98.4       |
| 16384       | 1282.93 | 1228.8  | 1330.59 | 1235.22 | 1192.33 | 1253.974 | 87.1     | 87.5       |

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
Power: avg 227.605 W min 227.605 W max 227.605 W (1 samples)
Temp: avg 34 C min 34 C max 34 C (1 samples)
Throttle: none
Average Runtime: 9.33856 us
Average Throughput: 229.959 TFLOP/s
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
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 248.349 W min 248.349 W max 248.349 W (1 samples)
Temp: avg 35 C min 35 C max 35 C (1 samples)
Throttle: none
Average Runtime: 15.36 us
Average Throughput: 1118.48 TFLOP/s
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
Power: avg 264.167 W min 264.167 W max 264.167 W (1 samples)
Temp: avg 36 C min 36 C max 36 C (1 samples)
Throttle: none
Average Runtime: 91.5766 us
Average Throughput: 1500.81 TFLOP/s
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
Energy Draw: 48 J
SM Clock: avg 1943.75 MHz min 1905 MHz max 1965 MHz (48 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (48 samples)
Power: avg 378.811 W min 366.181 W max 404.07 W (48 samples)
Temp: avg 38.5625 C min 37 C max 42 C (48 samples)
Throttle: none
Average Runtime: 713.996 us
Average Throughput: 1539.94 TFLOP/s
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
Energy Draw: 686 J
SM Clock: avg 1229.44 MHz min 937 MHz max 1965 MHz (479 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (479 samples)
Power: avg 589.76 W min 376.412 W max 813.224 W (479 samples)
Temp: avg 52.0104 C min 45 C max 56 C (479 samples)
Throttle: SwPowerCap
Average Runtime: 6856.26 us
Average Throughput: 1282.93 TFLOP/s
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
Power: avg 217.07 W min 217.07 W max 217.07 W (1 samples)
Temp: avg 35 C min 35 C max 35 C (1 samples)
Throttle: none
Average Runtime: 9.2464 us
Average Throughput: 232.251 TFLOP/s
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
Power: avg 241.181 W min 241.181 W max 241.181 W (1 samples)
Temp: avg 35 C min 35 C max 35 C (1 samples)
Throttle: none
Average Runtime: 15.3085 us
Average Throughput: 1122.25 TFLOP/s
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
Power: avg 251.982 W min 251.982 W max 251.982 W (5 samples)
Temp: avg 37 C min 37 C max 37 C (5 samples)
Throttle: none
Average Runtime: 92.4157 us
Average Throughput: 1487.18 TFLOP/s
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
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (70 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (70 samples)
Power: avg 374.2 W min 358.723 W max 397.415 W (70 samples)
Temp: avg 41.0857 C min 38 C max 46 C (70 samples)
Throttle: none
Average Runtime: 729.182 us
Average Throughput: 1507.87 TFLOP/s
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
Energy Draw: 714 J
SM Clock: avg 1184.44 MHz min 945 MHz max 1965 MHz (713 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (713 samples)
Power: avg 596.441 W min 363.228 W max 813.208 W (713 samples)
Temp: avg 45.0827 C min 37 C max 48 C (713 samples)
Throttle: SwPowerCap
Average Runtime: 7158.25 us
Average Throughput: 1228.8 TFLOP/s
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
Power: avg 245.984 W min 245.984 W max 245.984 W (1 samples)
Temp: avg 29 C min 29 C max 29 C (1 samples)
Throttle: none
Average Runtime: 9.29824 us
Average Throughput: 230.956 TFLOP/s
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
Power: avg 248.591 W min 248.591 W max 248.591 W (1 samples)
Temp: avg 30 C min 30 C max 30 C (1 samples)
Throttle: none
Average Runtime: 15.6464 us
Average Throughput: 1098.01 TFLOP/s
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
Power: avg 257.012 W min 257.012 W max 257.012 W (1 samples)
Temp: avg 30 C min 30 C max 30 C (1 samples)
Throttle: none
Average Runtime: 92.4877 us
Average Throughput: 1486.02 TFLOP/s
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
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (39 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (39 samples)
Power: avg 370.478 W min 366.78 W max 370.575 W (39 samples)
Temp: avg 31 C min 31 C max 31 C (39 samples)
Throttle: none
Average Runtime: 747.983 us
Average Throughput: 1469.97 TFLOP/s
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
Energy Draw: 768 J
SM Clock: avg 1350.44 MHz min 1087 MHz max 1965 MHz (670 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (670 samples)
Power: avg 593.424 W min 377.421 W max 813.718 W (670 samples)
Temp: avg 47.0672 C min 39 C max 50 C (670 samples)
Throttle: SwPowerCap
Average Runtime: 6610.67 us
Average Throughput: 1330.59 TFLOP/s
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
Power: avg 215.37 W min 215.37 W max 215.37 W (1 samples)
Temp: avg 26 C min 26 C max 26 C (1 samples)
Throttle: none
Average Runtime: 9.27744 us
Average Throughput: 231.474 TFLOP/s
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
Power: avg 240.733 W min 240.733 W max 240.733 W (1 samples)
Temp: avg 26 C min 26 C max 26 C (1 samples)
Throttle: none
Average Runtime: 15.4624 us
Average Throughput: 1111.07 TFLOP/s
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
Power: avg 254.225 W min 254.225 W max 254.225 W (1 samples)
Temp: avg 27 C min 27 C max 27 C (1 samples)
Throttle: none
Average Runtime: 92.4877 us
Average Throughput: 1486.02 TFLOP/s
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
Energy Draw: 38 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (63 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (63 samples)
Power: avg 362.654 W min 362.654 W max 362.654 W (63 samples)
Temp: avg 29 C min 29 C max 29 C (63 samples)
Throttle: none
Average Runtime: 699.773 us
Average Throughput: 1571.24 TFLOP/s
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
Energy Draw: 781 J
SM Clock: avg 1132.3 MHz min 885 MHz max 1965 MHz (714 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (714 samples)
Power: avg 589.735 W min 365.296 W max 852.515 W (714 samples)
Temp: avg 39.5924 C min 31 C max 42 C (714 samples)
Throttle: SwPowerCap
Average Runtime: 7121.07 us
Average Throughput: 1235.22 TFLOP/s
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
Energy Draw: 24 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 219.396 W min 219.396 W max 219.396 W (1 samples)
Temp: avg 31 C min 31 C max 31 C (1 samples)
Throttle: none
Average Runtime: 9.25696 us
Average Throughput: 231.986 TFLOP/s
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
Power: avg 245.679 W min 245.679 W max 245.679 W (1 samples)
Temp: avg 32 C min 32 C max 32 C (1 samples)
Throttle: none
Average Runtime: 15.2758 us
Average Throughput: 1124.64 TFLOP/s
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
Energy Draw: 34 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (9 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (9 samples)
Power: avg 250.837 W min 250.837 W max 250.837 W (9 samples)
Temp: avg 33 C min 33 C max 33 C (9 samples)
Throttle: none
Average Runtime: 92.3958 us
Average Throughput: 1487.5 TFLOP/s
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
SM Clock: avg 1798.73 MHz min 1387 MHz max 1965 MHz (73 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (73 samples)
Power: avg 374.493 W min 363.293 W max 406.326 W (73 samples)
Temp: avg 36.0822 C min 34 C max 42 C (73 samples)
Throttle: none
Average Runtime: 737.477 us
Average Throughput: 1490.91 TFLOP/s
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
Energy Draw: 777 J
SM Clock: avg 1198.08 MHz min 832 MHz max 1965 MHz (565 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (565 samples)
Power: avg 590.9 W min 368.513 W max 812.575 W (565 samples)
Temp: avg 48.2301 C min 41 C max 52 C (565 samples)
Throttle: SwPowerCap
Average Runtime: 7377.21 us
Average Throughput: 1192.33 TFLOP/s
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
| 1024        | 232.5   | 232.734 | 230.964 | 232.791 | 232.782 | 232.354  | 47.6     | 47.7       |
| 2048        | 1160.95 | 1187.27 | 1174.05 | 1168.99 | 1172.44 | 1172.740 | 92.9     | 93.8       |
| 4096        | 1312.88 | 1395.63 | 1391.83 | 1298.66 | 1378.42 | 1355.484 | 99.0     | 100.9      |
| 8192        | 1314.96 | 1398.03 | 1302.96 | 1272.64 | 1406.77 | 1339.072 | 98.8     | 98.9       |
| 16384       | 1258.74 | 1331.39 | 1153.82 | 1166.12 | 1295.27 | 1241.068 | 89.2     | 88.5       |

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
Power: avg 225.668 W min 225.668 W max 225.668 W (1 samples)
Temp: avg 33 C min 33 C max 33 C (1 samples)
Throttle: none
Average Runtime: 9.23648 us
Average Throughput: 232.5 TFLOP/s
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
Power: avg 257.436 W min 257.436 W max 257.436 W (1 samples)
Temp: avg 33 C min 33 C max 33 C (1 samples)
Throttle: none
Average Runtime: 14.7981 us
Average Throughput: 1160.95 TFLOP/s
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
SM Clock: avg 1908 MHz min 1642 MHz max 1965 MHz (51 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (51 samples)
Power: avg 281.398 W min 275.62 W max 317.715 W (51 samples)
Temp: avg 34.1373 C min 34 C max 35 C (51 samples)
Throttle: none
Average Runtime: 104.685 us
Average Throughput: 1312.88 TFLOP/s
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
Energy Draw: 411 J
SM Clock: avg 1393.61 MHz min 1260 MHz max 1965 MHz (448 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (448 samples)
Power: avg 509.265 W min 382.282 W max 682.477 W (448 samples)
Temp: avg 42.7277 C min 37 C max 48 C (448 samples)
Throttle: SwPowerCap
Average Runtime: 836.158 us
Average Throughput: 1314.96 TFLOP/s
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
Energy Draw: 4173 J
SM Clock: avg 1116.94 MHz min 975 MHz max 1965 MHz (3921 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (3921 samples)
Power: avg 918.543 W min 386.023 W max 1023.13 W (3921 samples)
Temp: avg 49.9214 C min 38 C max 52 C (3921 samples)
Throttle: SwPowerCap
Average Runtime: 6987.99 us
Average Throughput: 1258.74 TFLOP/s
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
Energy Draw: 24 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 240.092 W min 240.092 W max 240.092 W (1 samples)
Temp: avg 29 C min 29 C max 29 C (1 samples)
Throttle: none
Average Runtime: 9.2272 us
Average Throughput: 232.734 TFLOP/s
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
Power: avg 242.192 W min 242.192 W max 242.192 W (1 samples)
Temp: avg 29 C min 29 C max 29 C (1 samples)
Throttle: none
Average Runtime: 14.4701 us
Average Throughput: 1187.27 TFLOP/s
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
SM Clock: avg 1920 MHz min 1635 MHz max 1965 MHz (22 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (22 samples)
Power: avg 270.214 W min 266.414 W max 308.215 W (22 samples)
Temp: avg 30 C min 30 C max 30 C (22 samples)
Throttle: none
Average Runtime: 98.4784 us
Average Throughput: 1395.63 TFLOP/s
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
Energy Draw: 401 J
SM Clock: avg 1400.6 MHz min 1275 MHz max 1965 MHz (284 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (284 samples)
Power: avg 473.242 W min 347.341 W max 587.493 W (284 samples)
Temp: avg 37.7394 C min 30 C max 43 C (284 samples)
Throttle: SwPowerCap
Average Runtime: 786.472 us
Average Throughput: 1398.03 TFLOP/s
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
Energy Draw: 3853 J
SM Clock: avg 1229.93 MHz min 1050 MHz max 1965 MHz (2486 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (2486 samples)
Power: avg 908.771 W min 354.682 W max 1013.04 W (2486 samples)
Temp: avg 45.8721 C min 32 C max 48 C (2486 samples)
Throttle: SwPowerCap
Average Runtime: 6606.68 us
Average Throughput: 1331.39 TFLOP/s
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
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (3 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (3 samples)
Power: avg 232.829 W min 232.829 W max 232.829 W (3 samples)
Temp: avg 35 C min 35 C max 35 C (3 samples)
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
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (3 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (3 samples)
Power: avg 258.183 W min 258.183 W max 258.183 W (3 samples)
Temp: avg 36 C min 36 C max 36 C (3 samples)
Throttle: none
Average Runtime: 14.633 us
Average Throughput: 1174.05 TFLOP/s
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
Energy Draw: 73 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (46 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (46 samples)
Power: avg 296.316 W min 277.664 W max 311.984 W (46 samples)
Temp: avg 40.8043 C min 37 C max 44 C (46 samples)
Throttle: none
Average Runtime: 98.7472 us
Average Throughput: 1391.83 TFLOP/s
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
Energy Draw: 478 J
SM Clock: avg 1296.96 MHz min 1072 MHz max 1965 MHz (445 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (445 samples)
Power: avg 520.334 W min 374.296 W max 662.067 W (445 samples)
Temp: avg 46.6045 C min 38 C max 50 C (445 samples)
Throttle: SwPowerCap
Average Runtime: 843.858 us
Average Throughput: 1302.96 TFLOP/s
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
Energy Draw: 4446 J
SM Clock: avg 1011.4 MHz min 817 MHz max 1965 MHz (4209 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (4209 samples)
Power: avg 916.013 W min 381.084 W max 1001.88 W (4209 samples)
Temp: avg 51.3024 C min 39 C max 54 C (4209 samples)
Throttle: SwPowerCap
Average Runtime: 7623.42 us
Average Throughput: 1153.82 TFLOP/s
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
Energy Draw: 26 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 236.161 W min 236.161 W max 236.161 W (1 samples)
Temp: avg 34 C min 34 C max 34 C (1 samples)
Throttle: none
Average Runtime: 9.22496 us
Average Throughput: 232.791 TFLOP/s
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
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (4 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (4 samples)
Power: avg 258.043 W min 258.043 W max 258.043 W (4 samples)
Temp: avg 34 C min 34 C max 34 C (4 samples)
Throttle: none
Average Runtime: 14.6963 us
Average Throughput: 1168.99 TFLOP/s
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
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (49 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (49 samples)
Power: avg 282.308 W min 272.366 W max 295.564 W (49 samples)
Temp: avg 35 C min 35 C max 35 C (49 samples)
Throttle: none
Average Runtime: 105.831 us
Average Throughput: 1298.66 TFLOP/s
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
Energy Draw: 507 J
SM Clock: avg 1423.18 MHz min 1245 MHz max 1965 MHz (439 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (439 samples)
Power: avg 505.615 W min 376.241 W max 649.791 W (439 samples)
Temp: avg 43.9248 C min 37 C max 48 C (439 samples)
Throttle: SwPowerCap
Average Runtime: 863.959 us
Average Throughput: 1272.64 TFLOP/s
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
Energy Draw: 4363 J
SM Clock: avg 1029.29 MHz min 907 MHz max 1965 MHz (4127 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (4127 samples)
Power: avg 924.267 W min 374.967 W max 1023.81 W (4127 samples)
Temp: avg 49.3567 C min 37 C max 51 C (4127 samples)
Throttle: SwPowerCap
Average Runtime: 7543.05 us
Average Throughput: 1166.12 TFLOP/s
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
Energy Draw: 20 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 190.936 W min 190.936 W max 190.936 W (1 samples)
Temp: avg 29 C min 29 C max 29 C (1 samples)
Throttle: none
Average Runtime: 9.22528 us
Average Throughput: 232.782 TFLOP/s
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
Power: avg 193.828 W min 193.828 W max 193.828 W (1 samples)
Temp: avg 30 C min 30 C max 30 C (1 samples)
Throttle: none
Average Runtime: 14.6531 us
Average Throughput: 1172.44 TFLOP/s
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
Energy Draw: 66 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (35 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (35 samples)
Power: avg 211.096 W min 211.096 W max 211.096 W (35 samples)
Temp: avg 31 C min 31 C max 31 C (35 samples)
Throttle: none
Average Runtime: 99.7075 us
Average Throughput: 1378.42 TFLOP/s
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
Energy Draw: 466 J
SM Clock: avg 1505.06 MHz min 1170 MHz max 1965 MHz (330 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (330 samples)
Power: avg 438.815 W min 310.705 W max 572.991 W (330 samples)
Temp: avg 40.4455 C min 32 C max 44 C (330 samples)
Throttle: SwPowerCap
Average Runtime: 781.589 us
Average Throughput: 1406.77 TFLOP/s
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
Energy Draw: 3944 J
SM Clock: avg 1157.97 MHz min 907 MHz max 1965 MHz (2914 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (2914 samples)
Power: avg 903.4 W min 313.288 W max 1010.61 W (2914 samples)
Temp: avg 46.9684 C min 33 C max 50 C (2914 samples)
Throttle: SwPowerCap
Average Runtime: 6790.92 us
Average Throughput: 1295.27 TFLOP/s
abs mean:      34.0417
abs max:           243
err mean:  0.000591705
err max:             1
```
