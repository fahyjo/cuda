# BF16 Kernel 2-1

## Overview

### 10 Warmup Iterations

| Matrix Size | Run 1   | Run 2   | Run 3   | Run 4   | Run 5   | Avg      |
|-------------|---------|---------|---------|---------|---------|----------|
| 1024        | 142.873 | 143.444 | 143.248 | 143.248 | 144.432 | 143.449  |
| 2048        | 680.066 | 692.415 | 693.264 | 691.577 | 698.696 | 691.204  |
| 4096        | 1515.39 | 1560.13 | 1515.04 | 1521.01 | 1500.31 | 1522.376 |
| 8192        | 1563.74 | 1652.08 | 1564.33 | 1642.66 | 1583.9  | 1601.342 |
| 16384       | 1364.36 | 1519.82 | 1389.83 | 1409.2  | 1393.5  | 1415.342 |

### 500 Warmup Iterations

| Matrix Size | Run 1   | Run 2   | Run 3   | Run 4   | Run 5   | Avg      |
|-------------|---------|---------|---------|---------|---------|----------|
| 1024        | 143.542 | 143.163 | 142.946 | 143.542 | 144.336 | 143.506  |
| 2048        | 703.456 | 703.152 | 703.217 | 697.67  | 705.212 | 702.541  |
| 4096        | 1520.71 | 1545.21 | 1478.98 | 1358.05 | 1358.88 | 1452.366 |
| 8192        | 1475.45 | 1542.95 | 1367.69 | 1433.28 | 1395.56 | 1442.986 |
| 16384       | 1396.88 | 1494.96 | 1389.51 | 1386.73 | 1311.24 | 1395.864 |

## 10 Warmup Iterations

Averaged over 5 runs (`make bench`), 10 warmup iterations, uniform distribution [-1, 1].

| Matrix Size | Run 1   | Run 2   | Run 3   | Run 4   | Run 5   | Avg      |
|-------------|---------|---------|---------|---------|---------|----------|
| 1024        | 142.873 | 143.444 | 143.248 | 143.248 | 144.432 | 143.449  |
| 2048        | 680.066 | 692.415 | 693.264 | 691.577 | 698.696 | 691.204  |
| 4096        | 1515.39 | 1560.13 | 1515.04 | 1521.01 | 1500.31 | 1522.376 |
| 8192        | 1563.74 | 1652.08 | 1564.33 | 1642.66 | 1583.9  | 1601.342 |
| 16384       | 1364.36 | 1519.82 | 1389.83 | 1409.2  | 1393.5  | 1415.342 |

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
Power: avg 215.342 W min 215.342 W max 215.342 W (1 samples)
Temp: avg 29 C min 29 C max 29 C (1 samples)
Throttle: none
Average Runtime: 15.0307 us
Average Throughput: 142.873 TFLOP/s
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
Power: avg 242.167 W min 242.167 W max 242.167 W (1 samples)
Temp: avg 29 C min 29 C max 29 C (1 samples)
Throttle: none
Average Runtime: 25.2621 us
Average Throughput: 680.066 TFLOP/s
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
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (8 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (8 samples)
Power: avg 250.584 W min 249.205 W max 254.72 W (8 samples)
Temp: avg 30 C min 30 C max 30 C (8 samples)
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
Energy Draw: 91 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (67 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (67 samples)
Power: avg 337.862 W min 337.862 W max 337.862 W (67 samples)
Temp: avg 31 C min 31 C max 31 C (67 samples)
Throttle: none
Average Runtime: 703.131 us
Average Throughput: 1563.74 TFLOP/s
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
Energy Draw: 667 J
SM Clock: avg 1364.54 MHz min 1132 MHz max 1965 MHz (648 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (648 samples)
Power: avg 550.108 W min 340.201 W max 789.714 W (648 samples)
Temp: avg 41.3488 C min 32 C max 45 C (648 samples)
Throttle: SwPowerCap
Average Runtime: 6447.05 us
Average Throughput: 1364.36 TFLOP/s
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
Power: avg 182.383 W min 182.383 W max 182.383 W (1 samples)
Temp: avg 27 C min 27 C max 27 C (1 samples)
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
Power: avg 192.566 W min 192.566 W max 192.566 W (1 samples)
Temp: avg 28 C min 28 C max 28 C (1 samples)
Throttle: none
Average Runtime: 24.8115 us
Average Throughput: 692.415 TFLOP/s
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
Energy Draw: 24 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 205.511 W min 205.511 W max 205.511 W (1 samples)
Temp: avg 29 C min 29 C max 29 C (1 samples)
Throttle: none
Average Runtime: 88.0947 us
Average Throughput: 1560.13 TFLOP/s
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
Energy Draw: 72 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (50 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (50 samples)
Power: avg 297.67 W min 287.478 W max 299.06 W (50 samples)
Temp: avg 30 C min 30 C max 30 C (50 samples)
Throttle: none
Average Runtime: 665.532 us
Average Throughput: 1652.08 TFLOP/s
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
Energy Draw: 598 J
SM Clock: avg 1502.94 MHz min 1282 MHz max 1965 MHz (500 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (500 samples)
Power: avg 491.35 W min 289.409 W max 749.761 W (500 samples)
Temp: avg 41.142 C min 31 C max 46 C (500 samples)
Throttle: SwPowerCap
Average Runtime: 5787.59 us
Average Throughput: 1519.82 TFLOP/s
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
Power: avg 219.712 W min 219.712 W max 219.712 W (1 samples)
Temp: avg 29 C min 29 C max 29 C (1 samples)
Throttle: none
Average Runtime: 14.9914 us
Average Throughput: 143.248 TFLOP/s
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
Power: avg 247.042 W min 247.042 W max 247.042 W (1 samples)
Temp: avg 29 C min 29 C max 29 C (1 samples)
Throttle: none
Average Runtime: 24.7811 us
Average Throughput: 693.264 TFLOP/s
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
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (7 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (7 samples)
Power: avg 263.976 W min 263.976 W max 263.976 W (7 samples)
Temp: avg 30 C min 30 C max 30 C (7 samples)
Throttle: none
Average Runtime: 90.7162 us
Average Throughput: 1515.04 TFLOP/s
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
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (68 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (68 samples)
Power: avg 346.715 W min 344.995 W max 353.349 W (68 samples)
Temp: avg 31 C min 31 C max 31 C (68 samples)
Throttle: none
Average Runtime: 702.865 us
Average Throughput: 1564.33 TFLOP/s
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
Energy Draw: 673 J
SM Clock: avg 1460.37 MHz min 1260 MHz max 1965 MHz (636 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (636 samples)
Power: avg 556.686 W min 355.106 W max 816.556 W (636 samples)
Temp: avg 40.7091 C min 32 C max 44 C (636 samples)
Throttle: SwPowerCap
Average Runtime: 6328.88 us
Average Throughput: 1389.83 TFLOP/s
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
Power: avg 210.201 W min 210.201 W max 210.201 W (1 samples)
Temp: avg 26 C min 26 C max 26 C (1 samples)
Throttle: none
Average Runtime: 14.9914 us
Average Throughput: 143.248 TFLOP/s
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
Power: avg 247.085 W min 247.085 W max 247.085 W (1 samples)
Temp: avg 27 C min 27 C max 27 C (1 samples)
Throttle: none
Average Runtime: 24.8416 us
Average Throughput: 691.577 TFLOP/s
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
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 261.325 W min 261.325 W max 261.325 W (1 samples)
Temp: avg 27 C min 27 C max 27 C (1 samples)
Throttle: none
Average Runtime: 90.3603 us
Average Throughput: 1521.01 TFLOP/s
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
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (60 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (60 samples)
Power: avg 351.583 W min 347.495 W max 352.946 W (60 samples)
Temp: avg 34.25 C min 29 C max 36 C (60 samples)
Throttle: none
Average Runtime: 669.35 us
Average Throughput: 1642.66 TFLOP/s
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
Energy Draw: 613 J
SM Clock: avg 1395 MHz min 1267 MHz max 1965 MHz (618 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (618 samples)
Power: avg 557.749 W min 350.068 W max 741.3 W (618 samples)
Temp: avg 39.4304 C min 30 C max 42 C (618 samples)
Throttle: SwPowerCap
Average Runtime: 6241.91 us
Average Throughput: 1409.2 TFLOP/s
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
Power: avg 220.428 W min 220.428 W max 220.428 W (1 samples)
Temp: avg 35 C min 35 C max 35 C (1 samples)
Throttle: none
Average Runtime: 14.8685 us
Average Throughput: 144.432 TFLOP/s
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
Power: avg 248.794 W min 248.794 W max 248.794 W (1 samples)
Temp: avg 36 C min 36 C max 36 C (1 samples)
Throttle: none
Average Runtime: 24.5885 us
Average Throughput: 698.696 TFLOP/s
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
Power: avg 262.532 W min 262.532 W max 262.532 W (6 samples)
Temp: avg 37 C min 37 C max 37 C (6 samples)
Throttle: none
Average Runtime: 91.607 us
Average Throughput: 1500.31 TFLOP/s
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
SM Clock: avg 1962.67 MHz min 1927 MHz max 1965 MHz (49 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (49 samples)
Power: avg 357.104 W min 354.674 W max 414.213 W (49 samples)
Temp: avg 38.1837 C min 38 C max 47 C (49 samples)
Throttle: none
Average Runtime: 694.182 us
Average Throughput: 1583.9 TFLOP/s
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
Energy Draw: 666 J
SM Clock: avg 1390.38 MHz min 1125 MHz max 1965 MHz (640 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (640 samples)
Power: avg 561.798 W min 356.733 W max 767.313 W (640 samples)
Temp: avg 48.4469 C min 39 C max 51 C (640 samples)
Throttle: SwPowerCap
Average Runtime: 6312.23 us
Average Throughput: 1393.5 TFLOP/s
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
| 1024        | 143.542 | 143.163 | 142.946 | 143.542 | 144.336 | 143.506  |
| 2048        | 703.456 | 703.152 | 703.217 | 697.67  | 705.212 | 702.541  |
| 4096        | 1520.71 | 1545.21 | 1478.98 | 1358.05 | 1358.88 | 1452.366 |
| 8192        | 1475.45 | 1542.95 | 1367.69 | 1433.28 | 1395.56 | 1442.986 |
| 16384       | 1396.88 | 1494.96 | 1389.51 | 1386.73 | 1311.24 | 1395.864 |

### Run 1 — Sample Output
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
Power: avg 175.337 W min 175.337 W max 175.337 W (2 samples)
Temp: avg 29 C min 29 C max 29 C (2 samples)
Throttle: none
Average Runtime: 14.9606 us
Average Throughput: 143.542 TFLOP/s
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
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (8 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (8 samples)
Power: avg 202.138 W min 202.138 W max 202.138 W (8 samples)
Temp: avg 29 C min 29 C max 29 C (8 samples)
Throttle: none
Average Runtime: 24.4221 us
Average Throughput: 703.456 TFLOP/s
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
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (39 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (39 samples)
Power: avg 216.212 W min 216.212 W max 216.212 W (39 samples)
Temp: avg 30 C min 30 C max 30 C (39 samples)
Throttle: none
Average Runtime: 90.3779 us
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
Energy Draw: 480 J
SM Clock: avg 1523.05 MHz min 1237 MHz max 1965 MHz (353 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (353 samples)
Power: avg 433.155 W min 297.537 W max 603.466 W (353 samples)
Temp: avg 38.6204 C min 31 C max 43 C (353 samples)
Throttle: SwPowerCap
Average Runtime: 745.206 us
Average Throughput: 1475.45 TFLOP/s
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
Energy Draw: 3708 J
SM Clock: avg 1229.71 MHz min 1117 MHz max 1965 MHz (3014 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (3014 samples)
Power: avg 895.096 W min 301.758 W max 1001.68 W (3014 samples)
Temp: avg 44.5554 C min 31 C max 46 C (3014 samples)
Throttle: SwPowerCap
Average Runtime: 6296.97 us
Average Throughput: 1396.88 TFLOP/s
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
Power: avg 175.792 W min 175.792 W max 175.792 W (1 samples)
Temp: avg 33 C min 33 C max 33 C (1 samples)
Throttle: none
Average Runtime: 15.0003 us
Average Throughput: 143.163 TFLOP/s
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
Power: avg 194.87 W min 194.87 W max 194.87 W (3 samples)
Temp: avg 33 C min 33 C max 33 C (3 samples)
Throttle: none
Average Runtime: 24.4326 us
Average Throughput: 703.152 TFLOP/s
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
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (30 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (30 samples)
Power: avg 218.799 W min 211.257 W max 256.512 W (30 samples)
Temp: avg 34.3333 C min 34 C max 36 C (30 samples)
Throttle: none
Average Runtime: 88.945 us
Average Throughput: 1545.21 TFLOP/s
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
Energy Draw: 371 J
SM Clock: avg 1634.86 MHz min 1410 MHz max 1965 MHz (327 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (327 samples)
Power: avg 422.85 W min 289.845 W max 562.261 W (327 samples)
Temp: avg 44.3364 C min 36 C max 48 C (327 samples)
Throttle: SwPowerCap
Average Runtime: 712.601 us
Average Throughput: 1542.95 TFLOP/s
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
Energy Draw: 3480 J
SM Clock: avg 1342.95 MHz min 1237 MHz max 1965 MHz (2789 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (2789 samples)
Power: avg 889.649 W min 289.183 W max 1018.41 W (2789 samples)
Temp: avg 50.6561 C min 36 C max 52 C (2789 samples)
Throttle: SwPowerCap
Average Runtime: 5883.83 us
Average Throughput: 1494.96 TFLOP/s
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
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (4 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (4 samples)
Power: avg 226.49 W min 226.49 W max 226.49 W (4 samples)
Temp: avg 28 C min 28 C max 28 C (4 samples)
Throttle: none
Average Runtime: 15.023 us
Average Throughput: 142.946 TFLOP/s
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
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (2 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (2 samples)
Power: avg 255.64 W min 255.64 W max 255.64 W (2 samples)
Temp: avg 28 C min 28 C max 28 C (2 samples)
Throttle: none
Average Runtime: 24.4304 us
Average Throughput: 703.217 TFLOP/s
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
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (30 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (30 samples)
Power: avg 277.178 W min 271.035 W max 317.106 W (30 samples)
Temp: avg 29.5333 C min 29 C max 33 C (30 samples)
Throttle: none
Average Runtime: 92.928 us
Average Throughput: 1478.98 TFLOP/s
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
Energy Draw: 451 J
SM Clock: avg 1490.88 MHz min 1170 MHz max 1965 MHz (403 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (403 samples)
Power: avg 479.69 W min 354.184 W max 647.988 W (403 samples)
Temp: avg 36.7395 C min 29 C max 42 C (403 samples)
Throttle: SwPowerCap
Average Runtime: 803.921 us
Average Throughput: 1367.69 TFLOP/s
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
Energy Draw: 3668 J
SM Clock: avg 1218.27 MHz min 1110 MHz max 1965 MHz (3511 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (3511 samples)
Power: avg 904.784 W min 355.05 W max 1014.43 W (3511 samples)
Temp: avg 44.4762 C min 31 C max 47 C (3511 samples)
Throttle: SwPowerCap
Average Runtime: 6330.34 us
Average Throughput: 1389.51 TFLOP/s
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
Power: avg 229.061 W min 229.061 W max 229.061 W (1 samples)
Temp: avg 26 C min 26 C max 26 C (1 samples)
Throttle: none
Average Runtime: 14.9606 us
Average Throughput: 143.542 TFLOP/s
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
Power: avg 252.003 W min 252.003 W max 252.003 W (1 samples)
Temp: avg 26 C min 26 C max 26 C (1 samples)
Throttle: none
Average Runtime: 24.6246 us
Average Throughput: 697.67 TFLOP/s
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
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (19 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (19 samples)
Power: avg 291.756 W min 262.698 W max 293.37 W (19 samples)
Temp: avg 27 C min 27 C max 27 C (19 samples)
Throttle: none
Average Runtime: 101.203 us
Average Throughput: 1358.05 TFLOP/s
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
Energy Draw: 446 J
SM Clock: avg 1541.81 MHz min 1297 MHz max 1965 MHz (365 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (365 samples)
Power: avg 475.146 W min 337.688 W max 649.562 W (365 samples)
Temp: avg 35.3315 C min 28 C max 41 C (365 samples)
Throttle: SwPowerCap
Average Runtime: 767.13 us
Average Throughput: 1433.28 TFLOP/s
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
Energy Draw: 3735 J
SM Clock: avg 1304.92 MHz min 1222 MHz max 1965 MHz (3527 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (3527 samples)
Power: avg 904.844 W min 338.178 W max 1014.97 W (3527 samples)
Temp: avg 43.4117 C min 29 C max 46 C (3527 samples)
Throttle: SwPowerCap
Average Runtime: 6343.07 us
Average Throughput: 1386.73 TFLOP/s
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
Power: avg 223.867 W min 222.074 W max 228.348 W (7 samples)
Temp: avg 33 C min 33 C max 33 C (7 samples)
Throttle: none
Average Runtime: 14.8784 us
Average Throughput: 144.336 TFLOP/s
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
Power: avg 254.384 W min 254.384 W max 254.384 W (7 samples)
Temp: avg 33 C min 33 C max 33 C (7 samples)
Throttle: none
Average Runtime: 24.3613 us
Average Throughput: 705.212 TFLOP/s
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
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (30 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (30 samples)
Power: avg 277.025 W min 277.025 W max 277.025 W (30 samples)
Temp: avg 34 C min 34 C max 34 C (30 samples)
Throttle: none
Average Runtime: 101.141 us
Average Throughput: 1358.88 TFLOP/s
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
Energy Draw: 481 J
SM Clock: avg 1493.01 MHz min 1305 MHz max 1965 MHz (429 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (429 samples)
Power: avg 488.262 W min 359.917 W max 664.74 W (429 samples)
Temp: avg 44.021 C min 36 C max 47 C (429 samples)
Throttle: SwPowerCap
Average Runtime: 787.866 us
Average Throughput: 1395.56 TFLOP/s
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
Energy Draw: 3954 J
SM Clock: avg 1194.4 MHz min 1095 MHz max 1965 MHz (3756 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (3756 samples)
Power: avg 917.278 W min 362.696 W max 1029.33 W (3756 samples)
Temp: avg 48.651 C min 37 C max 51 C (3756 samples)
Throttle: SwPowerCap
Average Runtime: 6708.2 us
Average Throughput: 1311.24 TFLOP/s
abs mean:      34.0417
abs max:           243
err mean:  0.000591705
err max:             1
```
