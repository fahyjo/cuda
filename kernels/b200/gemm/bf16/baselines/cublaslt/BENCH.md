# cuBLASLt BF16 Baseline

## Overview

Per-run throughput (TFLOPS), all `make bench` invocations.

### 10 Warmup Iterations

| Matrix Size | Run 1   | Run 2   | Run 3   | Run 4   | Run 5   | Avg      |
|-------------|---------|---------|---------|---------|---------|----------|
| 1024        | 419.011 | 365.258 | 146.689 | 451.031 | 445.108 | 365.419  |
| 2048        | 1163.67 | 1184.07 | 1195.86 | 1189.43 | 1192.46 | 1185.098 |
| 4096        | 1483.47 | 1551.92 | 1493.97 | 1505.77 | 1492.26 | 1505.478 |
| 8192        | 1529.38 | 1653.44 | 1530.91 | 1527.71 | 1597.05 | 1567.698 |
| 16384       | 1411.32 | 1533.13 | 1439.12 | 1445.55 | 1461.39 | 1458.102 |

### 500 Warmup Iterations

| Matrix Size | Run 1   | Run 2   | Run 3   | Run 4   | Run 5   | Avg      |
|-------------|---------|---------|---------|---------|---------|----------|
| 1024        | 347.732 | 302.292 | 357.628 | 355.732 | 407.907 | 354.258  |
| 2048        | 1167.11 | 1169.81 | 1167.72 | 1167.97 | 1198.85 | 1174.292 |
| 4096        | 1347.17 | 1406.61 | 1343.91 | 1397.05 | 1484.03 | 1395.754 |
| 8192        | 1325.92 | 1456.55 | 1324.33 | 1419.19 | 1388.16 | 1382.830 |
| 16384       | 1374.9  | 1486.7  | 1398.69 | 1485.7  | 1396.74 | 1428.546 |

## 10 Warmup Iterations

Averaged over 5 runs (`make bench`), 10 warmup iterations, uniform distribution [-1, 1].

| Matrix Size | Run 1   | Run 2   | Run 3   | Run 4   | Run 5   | Avg      |
|-------------|---------|---------|---------|---------|---------|----------|
| 1024        | 419.011 | 365.258 | 146.689 | 451.031 | 445.108 | 365.419  |
| 2048        | 1163.67 | 1184.07 | 1195.86 | 1189.43 | 1192.46 | 1185.098 |
| 4096        | 1483.47 | 1551.92 | 1493.97 | 1505.77 | 1492.26 | 1505.478 |
| 8192        | 1529.38 | 1653.44 | 1530.91 | 1527.71 | 1597.05 | 1567.698 |
| 16384       | 1411.32 | 1533.13 | 1439.12 | 1445.55 | 1461.39 | 1458.102 |

### Run 1 — Sample Output
```
Shape: 1024 * 1024 * 1024
Allocated device memory
Initialized device memory
Computed reference GEMM on device
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 0 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 218.539 W min 218.539 W max 218.539 W (1 samples)
[warmup] Temp: avg 30 C min 30 C max 30 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 26 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 218.539 W min 218.539 W max 218.539 W (1 samples)
[benchmark] Temp: avg 30 C min 30 C max 30 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 5.12512 us
Average Throughput: 419.011 TFLOPs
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
[warmup] Power: avg 255.687 W min 255.687 W max 255.687 W (1 samples)
[warmup] Temp: avg 31 C min 31 C max 31 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (2 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (2 samples)
[benchmark] Power: avg 255.687 W min 255.687 W max 255.687 W (2 samples)
[benchmark] Temp: avg 31 C min 31 C max 31 C (2 samples)
[benchmark] Throttle: none
Average Runtime: 14.7635 us
Average Throughput: 1163.67 TFLOPs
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
[warmup] Power: avg 271.254 W min 271.254 W max 271.254 W (1 samples)
[warmup] Temp: avg 31 C min 31 C max 31 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (9 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (9 samples)
[benchmark] Power: avg 271.254 W min 271.254 W max 271.254 W (9 samples)
[benchmark] Temp: avg 31 C min 31 C max 31 C (9 samples)
[benchmark] Throttle: none
Average Runtime: 92.647 us
Average Throughput: 1483.47 TFLOPs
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
[warmup] Power: avg 357.066 W min 357.066 W max 357.066 W (1 samples)
[warmup] Temp: avg 32 C min 32 C max 32 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (68 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (68 samples)
[benchmark] Power: avg 357.066 W min 357.066 W max 357.066 W (68 samples)
[benchmark] Temp: avg 32 C min 32 C max 32 C (68 samples)
[benchmark] Throttle: none
Average Runtime: 718.924 us
Average Throughput: 1529.38 TFLOPs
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
[warmup] Power: avg 361.729 W min 361.729 W max 361.729 W (1 samples)
[warmup] Temp: avg 34 C min 34 C max 34 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 671 J
[benchmark] SM Clock: avg 1455.02 MHz min 1282 MHz max 1965 MHz (601 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (601 samples)
[benchmark] Power: avg 554.17 W min 361.729 W max 786.03 W (601 samples)
[benchmark] Temp: avg 43.797 C min 34 C max 46 C (601 samples)
[benchmark] Throttle: SwPowerCap
Average Runtime: 6232.54 us
Average Throughput: 1411.32 TFLOPs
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
[warmup] Energy Draw: 20 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 191.16 W min 191.16 W max 191.16 W (1 samples)
[warmup] Temp: avg 32 C min 32 C max 32 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 196.371 W min 196.371 W max 196.371 W (1 samples)
[benchmark] Temp: avg 32 C min 32 C max 32 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 5.87936 us
Average Throughput: 365.258 TFLOPs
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
[warmup] Power: avg 203.463 W min 203.463 W max 203.463 W (1 samples)
[warmup] Temp: avg 32 C min 32 C max 32 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 203.463 W min 203.463 W max 203.463 W (1 samples)
[benchmark] Temp: avg 32 C min 32 C max 32 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 14.5091 us
Average Throughput: 1184.07 TFLOPs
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
[warmup] Power: avg 214.536 W min 214.536 W max 214.536 W (1 samples)
[warmup] Temp: avg 33 C min 33 C max 33 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (7 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (7 samples)
[benchmark] Power: avg 214.536 W min 214.536 W max 214.536 W (7 samples)
[benchmark] Temp: avg 33 C min 33 C max 33 C (7 samples)
[benchmark] Throttle: none
Average Runtime: 88.5606 us
Average Throughput: 1551.92 TFLOPs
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
[warmup] Energy Draw: 28 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 300.825 W min 300.825 W max 300.825 W (1 samples)
[warmup] Temp: avg 34 C min 34 C max 34 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (35 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (35 samples)
[benchmark] Power: avg 300.621 W min 300.621 W max 300.621 W (35 samples)
[benchmark] Temp: avg 34 C min 34 C max 34 C (35 samples)
[benchmark] Throttle: none
Average Runtime: 664.983 us
Average Throughput: 1653.44 TFLOPs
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
[warmup] Energy Draw: 29 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 305.186 W min 305.186 W max 305.186 W (1 samples)
[warmup] Temp: avg 35 C min 35 C max 35 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 618 J
[benchmark] SM Clock: avg 1494.25 MHz min 1305 MHz max 1965 MHz (406 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (406 samples)
[benchmark] Power: avg 506.746 W min 305.186 W max 680.427 W (406 samples)
[benchmark] Temp: avg 44.7537 C min 34 C max 48 C (406 samples)
[benchmark] Throttle: SwPowerCap
Average Runtime: 5737.33 us
Average Throughput: 1533.13 TFLOPs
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
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 253.038 W min 253.038 W max 253.038 W (1 samples)
[warmup] Temp: avg 31 C min 31 C max 31 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (2 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (2 samples)
[benchmark] Power: avg 253.086 W min 253.086 W max 253.086 W (2 samples)
[benchmark] Temp: avg 31 C min 31 C max 31 C (2 samples)
[benchmark] Throttle: none
Average Runtime: 14.6397 us
Average Throughput: 146.689 TFLOPs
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
[warmup] Energy Draw: 25 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 255.091 W min 255.091 W max 255.091 W (1 samples)
[warmup] Temp: avg 31 C min 31 C max 31 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (2 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (2 samples)
[benchmark] Power: avg 255.091 W min 255.091 W max 255.091 W (2 samples)
[benchmark] Temp: avg 31 C min 31 C max 31 C (2 samples)
[benchmark] Throttle: none
Average Runtime: 14.3661 us
Average Throughput: 1195.86 TFLOPs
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
[warmup] Energy Draw: 26 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 265.474 W min 265.474 W max 265.474 W (1 samples)
[warmup] Temp: avg 32 C min 32 C max 32 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (8 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (8 samples)
[benchmark] Power: avg 265.474 W min 265.474 W max 265.474 W (8 samples)
[benchmark] Temp: avg 32 C min 32 C max 32 C (8 samples)
[benchmark] Throttle: none
Average Runtime: 91.9955 us
Average Throughput: 1493.97 TFLOPs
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
[warmup] Energy Draw: 30 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 346.77 W min 346.77 W max 346.77 W (1 samples)
[warmup] Temp: avg 33 C min 33 C max 33 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 90 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (45 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (45 samples)
[benchmark] Power: avg 357.491 W min 346.77 W max 366.067 W (45 samples)
[benchmark] Temp: avg 32.4444 C min 32 C max 33 C (45 samples)
[benchmark] Throttle: none
Average Runtime: 718.209 us
Average Throughput: 1530.91 TFLOPs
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
[warmup] Power: avg 346.856 W min 346.856 W max 346.856 W (1 samples)
[warmup] Temp: avg 41 C min 41 C max 41 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 671 J
[benchmark] SM Clock: avg 1357.3 MHz min 1192 MHz max 1965 MHz (377 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (377 samples)
[benchmark] Power: avg 540.349 W min 358.184 W max 745.436 W (377 samples)
[benchmark] Temp: avg 44.3342 C min 41 C max 47 C (377 samples)
[benchmark] Throttle: SwPowerCap
Average Runtime: 6112.11 us
Average Throughput: 1439.12 TFLOPs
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
[warmup] Energy Draw: 0 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 226.668 W min 226.668 W max 226.668 W (1 samples)
[warmup] Temp: avg 32 C min 32 C max 32 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 226.668 W min 226.668 W max 226.668 W (1 samples)
[benchmark] Temp: avg 32 C min 32 C max 32 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 4.76128 us
Average Throughput: 451.031 TFLOPs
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
[warmup] Power: avg 256.293 W min 256.293 W max 256.293 W (1 samples)
[warmup] Temp: avg 32 C min 32 C max 32 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (2 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (2 samples)
[benchmark] Power: avg 256.293 W min 256.293 W max 256.293 W (2 samples)
[benchmark] Temp: avg 32 C min 32 C max 32 C (2 samples)
[benchmark] Throttle: none
Average Runtime: 14.4438 us
Average Throughput: 1189.43 TFLOPs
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
[warmup] Power: avg 266.812 W min 266.812 W max 266.812 W (1 samples)
[warmup] Temp: avg 33 C min 33 C max 33 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 34 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (9 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (9 samples)
[benchmark] Power: avg 266.812 W min 266.812 W max 266.812 W (9 samples)
[benchmark] Temp: avg 33 C min 33 C max 33 C (9 samples)
[benchmark] Throttle: none
Average Runtime: 91.2749 us
Average Throughput: 1505.77 TFLOPs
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
[warmup] Power: avg 353.119 W min 353.119 W max 353.119 W (1 samples)
[warmup] Temp: avg 35 C min 35 C max 35 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 74 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (68 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (68 samples)
[benchmark] Power: avg 357.389 W min 357.389 W max 357.389 W (68 samples)
[benchmark] Temp: avg 35 C min 35 C max 35 C (68 samples)
[benchmark] Throttle: none
Average Runtime: 719.713 us
Average Throughput: 1527.71 TFLOPs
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
[warmup] Power: avg 356.078 W min 356.078 W max 356.078 W (1 samples)
[warmup] Temp: avg 35 C min 35 C max 35 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 621 J
[benchmark] SM Clock: avg 1465.26 MHz min 1260 MHz max 1965 MHz (609 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (609 samples)
[benchmark] Power: avg 563.665 W min 356.078 W max 800.393 W (609 samples)
[benchmark] Temp: avg 44.3859 C min 35 C max 47 C (609 samples)
[benchmark] Throttle: SwPowerCap
Average Runtime: 6084.94 us
Average Throughput: 1445.55 TFLOPs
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
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 219.1 W min 219.1 W max 219.1 W (1 samples)
[warmup] Temp: avg 32 C min 32 C max 32 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 219.1 W min 219.1 W max 219.1 W (1 samples)
[benchmark] Temp: avg 32 C min 32 C max 32 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 4.82464 us
Average Throughput: 445.108 TFLOPs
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
[warmup] Power: avg 246.936 W min 246.936 W max 246.936 W (1 samples)
[warmup] Temp: avg 32 C min 32 C max 32 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 26 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (2 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (2 samples)
[benchmark] Power: avg 246.936 W min 246.936 W max 246.936 W (2 samples)
[benchmark] Temp: avg 32 C min 32 C max 32 C (2 samples)
[benchmark] Throttle: none
Average Runtime: 14.407 us
Average Throughput: 1192.46 TFLOPs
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
[warmup] Power: avg 263.18 W min 263.18 W max 263.18 W (1 samples)
[warmup] Temp: avg 33 C min 33 C max 33 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (9 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (9 samples)
[benchmark] Power: avg 263.18 W min 263.18 W max 263.18 W (9 samples)
[benchmark] Temp: avg 33 C min 33 C max 33 C (9 samples)
[benchmark] Throttle: none
Average Runtime: 92.1011 us
Average Throughput: 1492.26 TFLOPs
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
[warmup] Power: avg 353.372 W min 353.372 W max 353.372 W (1 samples)
[warmup] Temp: avg 34 C min 34 C max 34 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 43 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (65 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (65 samples)
[benchmark] Power: avg 369.714 W min 353.372 W max 390 W (65 samples)
[benchmark] Temp: avg 35.3385 C min 34 C max 37 C (65 samples)
[benchmark] Throttle: none
Average Runtime: 688.465 us
Average Throughput: 1597.05 TFLOPs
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
[warmup] Power: avg 355.908 W min 355.908 W max 355.908 W (1 samples)
[warmup] Temp: avg 35 C min 35 C max 35 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 599 J
[benchmark] SM Clock: avg 1464.86 MHz min 1305 MHz max 1965 MHz (608 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (608 samples)
[benchmark] Power: avg 547.036 W min 354.446 W max 761.395 W (608 samples)
[benchmark] Temp: avg 43.8684 C min 35 C max 47 C (608 samples)
[benchmark] Throttle: SwPowerCap
Average Runtime: 6018.98 us
Average Throughput: 1461.39 TFLOPs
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
| 1024        | 347.732 | 302.292 | 357.628 | 355.732 | 407.907 | 354.258  |
| 2048        | 1167.11 | 1169.81 | 1167.72 | 1167.97 | 1198.85 | 1174.292 |
| 4096        | 1347.17 | 1406.61 | 1343.91 | 1397.05 | 1484.03 | 1395.754 |
| 8192        | 1325.92 | 1456.55 | 1324.33 | 1419.19 | 1388.16 | 1382.830 |
| 16384       | 1374.9  | 1486.7  | 1398.69 | 1485.7  | 1396.74 | 1428.546 |

### Run 1 — Sample Output
```
Shape: 1024 * 1024 * 1024
Allocated device memory
Initialized device memory
Computed reference GEMM on device
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 0 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 225.321 W min 225.321 W max 225.321 W (1 samples)
[warmup] Temp: avg 30 C min 30 C max 30 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 225.321 W min 225.321 W max 225.321 W (1 samples)
[benchmark] Temp: avg 30 C min 30 C max 30 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 6.17568 us
Average Throughput: 347.732 TFLOPs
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
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (2 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (2 samples)
[warmup] Power: avg 251.07 W min 251.07 W max 251.07 W (2 samples)
[warmup] Temp: avg 30 C min 30 C max 30 C (2 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 251.07 W min 251.07 W max 251.07 W (1 samples)
[benchmark] Temp: avg 30 C min 30 C max 30 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 14.72 us
Average Throughput: 1167.11 TFLOPs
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
[warmup] Power: avg 265.472 W min 265.472 W max 265.472 W (1 samples)
[warmup] Temp: avg 31 C min 31 C max 31 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (25 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (25 samples)
[benchmark] Power: avg 292.068 W min 265.472 W max 302.411 W (25 samples)
[benchmark] Temp: avg 36.04 C min 31 C max 38 C (25 samples)
[benchmark] Throttle: none
Average Runtime: 102.02 us
Average Throughput: 1347.17 TFLOPs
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
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (2 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (2 samples)
[warmup] Power: avg 351.301 W min 351.301 W max 351.301 W (2 samples)
[warmup] Temp: avg 32 C min 32 C max 32 C (2 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 420 J
[benchmark] SM Clock: avg 1255.4 MHz min 1147 MHz max 1965 MHz (434 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (434 samples)
[benchmark] Power: avg 485.992 W min 351.301 W max 669.246 W (434 samples)
[benchmark] Temp: avg 40.3779 C min 32 C max 44 C (434 samples)
[benchmark] Throttle: SwPowerCap
Average Runtime: 829.246 us
Average Throughput: 1325.92 TFLOPs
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
[warmup] Energy Draw: 32 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (2 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (2 samples)
[warmup] Power: avg 353.416 W min 353.416 W max 353.416 W (2 samples)
[warmup] Temp: avg 34 C min 34 C max 34 C (2 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 3796 J
[benchmark] SM Clock: avg 1209.01 MHz min 1110 MHz max 1965 MHz (3534 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (3534 samples)
[benchmark] Power: avg 907.274 W min 353.416 W max 1005.69 W (3534 samples)
[benchmark] Temp: avg 46.3475 C min 34 C max 48 C (3534 samples)
[benchmark] Throttle: SwPowerCap
Average Runtime: 6397.63 us
Average Throughput: 1374.9 TFLOPs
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
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 186.561 W min 186.561 W max 186.561 W (1 samples)
[warmup] Temp: avg 32 C min 32 C max 32 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 193.247 W min 193.247 W max 193.247 W (1 samples)
[benchmark] Temp: avg 32 C min 32 C max 32 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 7.104 us
Average Throughput: 302.292 TFLOPs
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
[warmup] Power: avg 205.009 W min 205.009 W max 205.009 W (1 samples)
[warmup] Temp: avg 32 C min 32 C max 32 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 205.009 W min 205.009 W max 205.009 W (1 samples)
[benchmark] Temp: avg 32 C min 32 C max 32 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 14.6861 us
Average Throughput: 1169.81 TFLOPs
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
[warmup] Power: avg 217.222 W min 217.222 W max 217.222 W (1 samples)
[warmup] Temp: avg 33 C min 33 C max 33 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (17 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (17 samples)
[benchmark] Power: avg 255.678 W min 217.222 W max 258.082 W (17 samples)
[benchmark] Temp: avg 33 C min 33 C max 33 C (17 samples)
[benchmark] Throttle: none
Average Runtime: 97.7094 us
Average Throughput: 1406.61 TFLOPs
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
[warmup] Power: avg 300.42 W min 300.42 W max 300.42 W (1 samples)
[warmup] Temp: avg 34 C min 34 C max 34 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 414 J
[benchmark] SM Clock: avg 1476.5 MHz min 1222 MHz max 1965 MHz (327 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (327 samples)
[benchmark] Power: avg 440.058 W min 300.42 W max 566.048 W (327 samples)
[benchmark] Temp: avg 41.0887 C min 34 C max 46 C (327 samples)
[benchmark] Throttle: SwPowerCap
Average Runtime: 754.872 us
Average Throughput: 1456.55 TFLOPs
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
[warmup] Power: avg 300.311 W min 300.311 W max 300.311 W (1 samples)
[warmup] Temp: avg 35 C min 35 C max 35 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 3463 J
[benchmark] SM Clock: avg 1307.69 MHz min 1252 MHz max 1965 MHz (2592 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (2592 samples)
[benchmark] Power: avg 892.714 W min 300.311 W max 1021.86 W (2592 samples)
[benchmark] Temp: avg 50.3785 C min 35 C max 53 C (2592 samples)
[benchmark] Throttle: SwPowerCap
Average Runtime: 5916.53 us
Average Throughput: 1486.7 TFLOPs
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
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 216.787 W min 216.787 W max 216.787 W (1 samples)
[warmup] Temp: avg 31 C min 31 C max 31 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 216.787 W min 216.787 W max 216.787 W (1 samples)
[benchmark] Temp: avg 31 C min 31 C max 31 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 6.0048 us
Average Throughput: 357.628 TFLOPs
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
[warmup] Energy Draw: 29 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 244.448 W min 244.448 W max 244.448 W (1 samples)
[warmup] Temp: avg 32 C min 32 C max 32 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (2 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (2 samples)
[benchmark] Power: avg 244.448 W min 244.448 W max 244.448 W (2 samples)
[benchmark] Temp: avg 32 C min 32 C max 32 C (2 samples)
[benchmark] Throttle: none
Average Runtime: 14.7123 us
Average Throughput: 1167.72 TFLOPs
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
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (2 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (2 samples)
[warmup] Power: avg 263.203 W min 263.203 W max 263.203 W (2 samples)
[warmup] Temp: avg 32 C min 32 C max 32 C (2 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 75 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (42 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (42 samples)
[benchmark] Power: avg 267.06 W min 263.203 W max 267.831 W (42 samples)
[benchmark] Temp: avg 36.0476 C min 32 C max 37 C (42 samples)
[benchmark] Throttle: none
Average Runtime: 102.268 us
Average Throughput: 1343.91 TFLOPs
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
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (2 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (2 samples)
[warmup] Power: avg 342.699 W min 342.699 W max 342.699 W (2 samples)
[warmup] Temp: avg 34 C min 34 C max 34 C (2 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 417 J
[benchmark] SM Clock: avg 1297.96 MHz min 1162 MHz max 1965 MHz (421 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (421 samples)
[benchmark] Power: avg 476.302 W min 342.699 W max 668.48 W (421 samples)
[benchmark] Temp: avg 42.361 C min 34 C max 45 C (421 samples)
[benchmark] Throttle: SwPowerCap
Average Runtime: 830.24 us
Average Throughput: 1324.33 TFLOPs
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
[warmup] Power: avg 345.333 W min 345.333 W max 345.333 W (1 samples)
[warmup] Temp: avg 34 C min 34 C max 34 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 3765 J
[benchmark] SM Clock: avg 1272.7 MHz min 1155 MHz max 1965 MHz (3481 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (3481 samples)
[benchmark] Power: avg 908.354 W min 342.805 W max 1020.25 W (3481 samples)
[benchmark] Temp: avg 47.2634 C min 34 C max 49 C (3481 samples)
[benchmark] Throttle: SwPowerCap
Average Runtime: 6288.79 us
Average Throughput: 1398.69 TFLOPs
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
[warmup] Energy Draw: 0 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (2 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (2 samples)
[warmup] Power: avg 195.42 W min 195.42 W max 195.42 W (2 samples)
[warmup] Temp: avg 32 C min 32 C max 32 C (2 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 195.42 W min 195.42 W max 195.42 W (1 samples)
[benchmark] Temp: avg 32 C min 32 C max 32 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 6.0368 us
Average Throughput: 355.732 TFLOPs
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
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (2 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (2 samples)
[warmup] Power: avg 204.026 W min 204.026 W max 204.026 W (2 samples)
[warmup] Temp: avg 32 C min 32 C max 32 C (2 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 27 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (2 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (2 samples)
[benchmark] Power: avg 204.026 W min 204.026 W max 204.026 W (2 samples)
[benchmark] Temp: avg 32 C min 32 C max 32 C (2 samples)
[benchmark] Throttle: none
Average Runtime: 14.7091 us
Average Throughput: 1167.97 TFLOPs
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
[warmup] Power: avg 219.736 W min 219.736 W max 219.736 W (1 samples)
[warmup] Temp: avg 33 C min 33 C max 33 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (30 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (30 samples)
[benchmark] Power: avg 219.736 W min 219.736 W max 219.736 W (30 samples)
[benchmark] Temp: avg 33 C min 33 C max 33 C (30 samples)
[benchmark] Throttle: none
Average Runtime: 98.3779 us
Average Throughput: 1397.05 TFLOPs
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
[warmup] Energy Draw: 26 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 297.34 W min 297.34 W max 297.34 W (1 samples)
[warmup] Temp: avg 34 C min 34 C max 34 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 426 J
[benchmark] SM Clock: avg 1325.07 MHz min 1200 MHz max 1965 MHz (288 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (288 samples)
[benchmark] Power: avg 442.91 W min 297.34 W max 588.089 W (288 samples)
[benchmark] Temp: avg 43.8299 C min 34 C max 47 C (288 samples)
[benchmark] Throttle: SwPowerCap
Average Runtime: 774.748 us
Average Throughput: 1419.19 TFLOPs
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
[warmup] Power: avg 302.204 W min 302.204 W max 302.204 W (1 samples)
[warmup] Temp: avg 36 C min 36 C max 36 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 3475 J
[benchmark] SM Clock: avg 1298.28 MHz min 1147 MHz max 1965 MHz (2670 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (2670 samples)
[benchmark] Power: avg 894.724 W min 302.204 W max 1006.66 W (2670 samples)
[benchmark] Temp: avg 51.0453 C min 36 C max 53 C (2670 samples)
[benchmark] Throttle: SwPowerCap
Average Runtime: 5920.52 us
Average Throughput: 1485.7 TFLOPs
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
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 227.39 W min 227.39 W max 227.39 W (1 samples)
[warmup] Temp: avg 28 C min 28 C max 28 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 227.39 W min 227.39 W max 227.39 W (1 samples)
[benchmark] Temp: avg 28 C min 28 C max 28 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 5.26464 us
Average Throughput: 407.907 TFLOPs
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
[warmup] Power: avg 250.955 W min 250.955 W max 250.955 W (1 samples)
[warmup] Temp: avg 29 C min 29 C max 29 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (2 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (2 samples)
[benchmark] Power: avg 250.955 W min 250.955 W max 250.955 W (2 samples)
[benchmark] Temp: avg 29 C min 29 C max 29 C (2 samples)
[benchmark] Throttle: none
Average Runtime: 14.3302 us
Average Throughput: 1198.85 TFLOPs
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
[warmup] Power: avg 265.56 W min 265.56 W max 265.56 W (1 samples)
[warmup] Temp: avg 29 C min 29 C max 29 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 52 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (40 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (40 samples)
[benchmark] Power: avg 276.855 W min 265.56 W max 282.294 W (40 samples)
[benchmark] Temp: avg 29.675 C min 29 C max 30 C (40 samples)
[benchmark] Throttle: none
Average Runtime: 92.6118 us
Average Throughput: 1484.03 TFLOPs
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
[warmup] Power: avg 355.631 W min 355.631 W max 355.631 W (1 samples)
[warmup] Temp: avg 31 C min 31 C max 31 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 419 J
[benchmark] SM Clock: avg 1378.45 MHz min 1200 MHz max 1965 MHz (427 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (427 samples)
[benchmark] Power: avg 485.302 W min 355.631 W max 618.507 W (427 samples)
[benchmark] Temp: avg 37.8806 C min 31 C max 42 C (427 samples)
[benchmark] Throttle: SwPowerCap
Average Runtime: 792.066 us
Average Throughput: 1388.16 TFLOPs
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
[warmup] Power: avg 357.825 W min 357.825 W max 357.825 W (1 samples)
[warmup] Temp: avg 32 C min 32 C max 32 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 3676 J
[benchmark] SM Clock: avg 1320.14 MHz min 1260 MHz max 1965 MHz (3498 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (3498 samples)
[benchmark] Power: avg 908.169 W min 357.825 W max 1008.78 W (3498 samples)
[benchmark] Temp: avg 45.757 C min 32 C max 48 C (3498 samples)
[benchmark] Throttle: SwPowerCap
Average Runtime: 6297.58 us
Average Throughput: 1396.74 TFLOPs
abs mean:      34.0417
abs max:           243
err mean:  0.000591705
err max:             1
```
