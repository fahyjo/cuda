# cuBLAS BF16 Baseline

## Overview

### 10 Warmup Iterations

| Matrix Size | Run 1   | Run 2   | Run 3   | Run 4   | Run 5   | Avg      |
|-------------|---------|---------|---------|---------|---------|----------|
| 1024        | 477.711 | 485.592 | 487.674 | 485.487 | 483.25  | 483.943  |
| 2048        | 1221.91 | 1245.55 | 1243.68 | 1249.23 | 1196.66 | 1231.406 |
| 4096        | 1487.5  | 1475.56 | 1521.92 | 1522.27 | 1512    | 1503.850 |
| 8192        | 1541.04 | 1501.38 | 1533.43 | 1526.93 | 1508.36 | 1522.228 |
| 16384       | 1452.95 | 1425.9  | 1443.45 | 1434.81 | 1438.99 | 1439.220 |

### 500 Warmup Iterations

| Matrix Size | Run 1   | Run 2   | Run 3   | Run 4   | Run 5   | Avg      |
|-------------|---------|---------|---------|---------|---------|----------|
| 1024        | 489.989 | 487.71  | 486.613 | 486.331 | 490.025 | 488.134  |
| 2048        | 1244.6  | 1253.9  | 1287.58 | 1288.7  | 1239.2  | 1262.796 |
| 4096        | 1360.67 | 1310.33 | 1438.85 | 1388.68 | 1349.6  | 1369.626 |
| 8192        | 1260.2  | 1324.53 | 1414.21 | 1408.54 | 1367.06 | 1354.908 |
| 16384       | 1340.33 | 1381.81 | 1428.64 | 1428.77 | 1376.05 | 1391.120 |

## 10 Warmup Iterations

Averaged over 5 runs (`make bench`), 10 warmup iterations, uniform distribution [-1, 1].

| Matrix Size | Run 1   | Run 2   | Run 3   | Run 4   | Run 5   | Avg      |
|-------------|---------|---------|---------|---------|---------|----------|
| 1024        | 477.711 | 485.592 | 487.674 | 485.487 | 483.25  | 483.943  |
| 2048        | 1221.91 | 1245.55 | 1243.68 | 1249.23 | 1196.66 | 1231.406 |
| 4096        | 1487.5  | 1475.56 | 1521.92 | 1522.27 | 1512    | 1503.850 |
| 8192        | 1541.04 | 1501.38 | 1533.43 | 1526.93 | 1508.36 | 1522.228 |
| 16384       | 1452.95 | 1425.9  | 1443.45 | 1434.81 | 1438.99 | 1439.220 |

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
Power: avg 264.582 W min 264.582 W max 264.582 W (1 samples)
Temp: avg 59 C min 59 C max 59 C (1 samples)
Throttle: none
Average Runtime: 4.49536 us
Average Throughput: 477.711 TFLOP/s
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
Power: avg 284.225 W min 284.225 W max 284.225 W (1 samples)
Temp: avg 59 C min 59 C max 59 C (1 samples)
Throttle: none
Average Runtime: 14.0598 us
Average Throughput: 1221.91 TFLOP/s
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
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (7 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (7 samples)
Power: avg 295.128 W min 295.128 W max 295.128 W (7 samples)
Temp: avg 59 C min 59 C max 59 C (7 samples)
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
Energy Draw: 84 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (70 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (70 samples)
Power: avg 388.464 W min 386.339 W max 388.663 W (70 samples)
Temp: avg 61 C min 61 C max 61 C (70 samples)
Throttle: none
Average Runtime: 713.485 us
Average Throughput: 1541.04 TFLOP/s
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
Energy Draw: 683 J
SM Clock: avg 1488.1 MHz min 1237 MHz max 1965 MHz (608 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (608 samples)
Power: avg 580.107 W min 391.995 W max 765.376 W (608 samples)
Temp: avg 70.4671 C min 62 C max 75 C (608 samples)
Throttle: SwPowerCap
Average Runtime: 6053.94 us
Average Throughput: 1452.95 TFLOP/s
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
Power: avg 267.356 W min 267.356 W max 267.356 W (1 samples)
Temp: avg 51 C min 51 C max 51 C (1 samples)
Throttle: none
Average Runtime: 4.4224 us
Average Throughput: 485.592 TFLOP/s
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
Power: avg 273.305 W min 273.305 W max 273.305 W (1 samples)
Temp: avg 51 C min 51 C max 51 C (1 samples)
Throttle: none
Average Runtime: 13.793 us
Average Throughput: 1245.55 TFLOP/s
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
Power: avg 284.119 W min 284.119 W max 284.119 W (6 samples)
Temp: avg 52 C min 52 C max 52 C (6 samples)
Throttle: none
Average Runtime: 93.1437 us
Average Throughput: 1475.56 TFLOP/s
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
Energy Draw: 73 J
SM Clock: avg 1839.26 MHz min 1740 MHz max 1965 MHz (68 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (68 samples)
Power: avg 391.053 W min 377.099 W max 402.744 W (68 samples)
Temp: avg 53.4706 C min 53 C max 54 C (68 samples)
Throttle: SwPowerCap
Average Runtime: 732.336 us
Average Throughput: 1501.38 TFLOP/s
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
Energy Draw: 680 J
SM Clock: avg 1444.29 MHz min 1260 MHz max 1965 MHz (617 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (617 samples)
Power: avg 569.907 W min 380.891 W max 787.518 W (617 samples)
Temp: avg 63.6353 C min 55 C max 68 C (617 samples)
Throttle: SwPowerCap
Average Runtime: 6168.78 us
Average Throughput: 1425.9 TFLOP/s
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
Power: avg 225.401 W min 225.401 W max 225.401 W (1 samples)
Temp: avg 40 C min 40 C max 40 C (1 samples)
Throttle: none
Average Runtime: 4.40352 us
Average Throughput: 487.674 TFLOP/s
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
Power: avg 246.661 W min 246.661 W max 246.661 W (1 samples)
Temp: avg 40 C min 40 C max 40 C (1 samples)
Throttle: none
Average Runtime: 13.8138 us
Average Throughput: 1243.68 TFLOP/s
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
Power: avg 259.285 W min 253.644 W max 260.225 W (7 samples)
Temp: avg 40.8571 C min 40 C max 41 C (7 samples)
Throttle: none
Average Runtime: 90.3066 us
Average Throughput: 1521.92 TFLOP/s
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
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (70 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (70 samples)
Power: avg 350.529 W min 344.009 W max 389.65 W (70 samples)
Temp: avg 42.7714 C min 42 C max 48 C (70 samples)
Throttle: none
Average Runtime: 717.028 us
Average Throughput: 1533.43 TFLOP/s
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
Energy Draw: 655 J
SM Clock: avg 1434.1 MHz min 1237 MHz max 1965 MHz (574 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (574 samples)
Power: avg 542.133 W min 346.673 W max 770.442 W (574 samples)
Temp: avg 51.8397 C min 43 C max 56 C (574 samples)
Throttle: SwPowerCap
Average Runtime: 6093.81 us
Average Throughput: 1443.45 TFLOP/s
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
Power: avg 236.762 W min 236.762 W max 236.762 W (1 samples)
Temp: avg 40 C min 40 C max 40 C (1 samples)
Throttle: none
Average Runtime: 4.42336 us
Average Throughput: 485.487 TFLOP/s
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
Power: avg 246.891 W min 246.891 W max 246.891 W (1 samples)
Temp: avg 40 C min 40 C max 40 C (1 samples)
Throttle: none
Average Runtime: 13.7523 us
Average Throughput: 1249.23 TFLOP/s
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
Power: avg 261.303 W min 261.303 W max 261.303 W (6 samples)
Temp: avg 41 C min 41 C max 41 C (6 samples)
Throttle: none
Average Runtime: 90.2858 us
Average Throughput: 1522.27 TFLOP/s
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
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (67 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (67 samples)
Power: avg 352.837 W min 344.751 W max 386.423 W (67 samples)
Temp: avg 43.9701 C min 43 C max 48 C (67 samples)
Throttle: none
Average Runtime: 720.08 us
Average Throughput: 1526.93 TFLOP/s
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
Energy Draw: 605 J
SM Clock: avg 1481.49 MHz min 1237 MHz max 1965 MHz (601 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (601 samples)
Power: avg 546.137 W min 344.445 W max 761.36 W (601 samples)
Temp: avg 52.396 C min 43 C max 55 C (601 samples)
Throttle: SwPowerCap
Average Runtime: 6130.47 us
Average Throughput: 1434.81 TFLOP/s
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
Power: avg 223.034 W min 223.034 W max 223.034 W (1 samples)
Temp: avg 33 C min 33 C max 33 C (1 samples)
Throttle: none
Average Runtime: 4.44384 us
Average Throughput: 483.25 TFLOP/s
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
Power: avg 250.638 W min 250.638 W max 250.638 W (1 samples)
Temp: avg 33 C min 33 C max 33 C (1 samples)
Throttle: none
Average Runtime: 14.3565 us
Average Throughput: 1196.66 TFLOP/s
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
Power: avg 260.633 W min 260.633 W max 260.633 W (7 samples)
Temp: avg 34 C min 34 C max 34 C (7 samples)
Throttle: none
Average Runtime: 90.8989 us
Average Throughput: 1512 TFLOP/s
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
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (72 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (72 samples)
Power: avg 349.322 W min 349.322 W max 349.322 W (72 samples)
Temp: avg 35 C min 35 C max 35 C (72 samples)
Throttle: none
Average Runtime: 728.946 us
Average Throughput: 1508.36 TFLOP/s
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
Energy Draw: 615 J
SM Clock: avg 1430.92 MHz min 1237 MHz max 1965 MHz (621 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (621 samples)
Power: avg 547.174 W min 349.23 W max 758.17 W (621 samples)
Temp: avg 45.2335 C min 36 C max 49 C (621 samples)
Throttle: SwPowerCap
Average Runtime: 6112.7 us
Average Throughput: 1438.99 TFLOP/s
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
| 1024        | 489.989 | 487.71  | 486.613 | 486.331 | 490.025 | 488.134  |
| 2048        | 1244.6  | 1253.9  | 1287.58 | 1288.7  | 1239.2  | 1262.796 |
| 4096        | 1360.67 | 1310.33 | 1438.85 | 1388.68 | 1349.6  | 1369.626 |
| 8192        | 1260.2  | 1324.53 | 1414.21 | 1408.54 | 1367.06 | 1354.908 |
| 16384       | 1340.33 | 1381.81 | 1428.64 | 1428.77 | 1376.05 | 1391.120 |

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
Power: avg 222.904 W min 222.904 W max 222.904 W (1 samples)
Temp: avg 31 C min 31 C max 31 C (1 samples)
Throttle: none
Average Runtime: 4.38272 us
Average Throughput: 489.989 TFLOP/s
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
Energy Draw: 28 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 248.323 W min 248.323 W max 248.323 W (1 samples)
Temp: avg 32 C min 32 C max 32 C (1 samples)
Throttle: none
Average Runtime: 13.8035 us
Average Throughput: 1244.6 TFLOP/s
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
Power: avg 277.13 W min 268.387 W max 277.312 W (49 samples)
Temp: avg 32.0204 C min 32 C max 33 C (49 samples)
Throttle: none
Average Runtime: 101.008 us
Average Throughput: 1360.67 TFLOP/s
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
Energy Draw: 501 J
SM Clock: avg 1430.53 MHz min 1050 MHz max 1965 MHz (458 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (458 samples)
Power: avg 485.261 W min 351.58 W max 682.604 W (458 samples)
Temp: avg 41.714 C min 34 C max 45 C (458 samples)
Throttle: SwPowerCap
Average Runtime: 872.489 us
Average Throughput: 1260.2 TFLOP/s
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
Energy Draw: 3920 J
SM Clock: avg 1192.47 MHz min 1072 MHz max 1965 MHz (3673 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (3673 samples)
Power: avg 904.074 W min 354.23 W max 1016.71 W (3673 samples)
Temp: avg 48.486 C min 35 C max 51 C (3673 samples)
Throttle: SwPowerCap
Average Runtime: 6562.64 us
Average Throughput: 1340.33 TFLOP/s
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
Power: avg 232.43 W min 232.43 W max 232.43 W (1 samples)
Temp: avg 31 C min 31 C max 31 C (1 samples)
Throttle: none
Average Runtime: 4.4032 us
Average Throughput: 487.71 TFLOP/s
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
Power: avg 249.719 W min 249.719 W max 249.719 W (3 samples)
Temp: avg 31 C min 31 C max 31 C (3 samples)
Throttle: none
Average Runtime: 13.7011 us
Average Throughput: 1253.9 TFLOP/s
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
Energy Draw: 69 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (47 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (47 samples)
Power: avg 269.393 W min 269.393 W max 269.393 W (47 samples)
Temp: avg 32 C min 32 C max 32 C (47 samples)
Throttle: none
Average Runtime: 104.889 us
Average Throughput: 1310.33 TFLOP/s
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
SM Clock: avg 1419.09 MHz min 1252 MHz max 1965 MHz (439 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (439 samples)
Power: avg 476.938 W min 342.057 W max 629.139 W (439 samples)
Temp: avg 40.7267 C min 33 C max 45 C (439 samples)
Throttle: SwPowerCap
Average Runtime: 830.116 us
Average Throughput: 1324.53 TFLOP/s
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
Energy Draw: 3763 J
SM Clock: avg 1319.8 MHz min 1282 MHz max 1965 MHz (3527 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (3527 samples)
Power: avg 903.554 W min 343.795 W max 1019.19 W (3527 samples)
Temp: avg 46.5293 C min 33 C max 49 C (3527 samples)
Throttle: SwPowerCap
Average Runtime: 6365.61 us
Average Throughput: 1381.81 TFLOP/s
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
Power: avg 250.601 W min 250.601 W max 250.601 W (1 samples)
Temp: avg 35 C min 35 C max 35 C (1 samples)
Throttle: none
Average Runtime: 4.41312 us
Average Throughput: 486.613 TFLOP/s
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
Power: avg 252.204 W min 252.204 W max 252.204 W (1 samples)
Temp: avg 35 C min 35 C max 35 C (1 samples)
Throttle: none
Average Runtime: 13.3427 us
Average Throughput: 1287.58 TFLOP/s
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
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (27 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (27 samples)
Power: avg 277.245 W min 277.245 W max 277.245 W (27 samples)
Temp: avg 35 C min 35 C max 35 C (27 samples)
Throttle: none
Average Runtime: 95.5197 us
Average Throughput: 1438.85 TFLOP/s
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
Energy Draw: 395 J
SM Clock: avg 1332.85 MHz min 1170 MHz max 1965 MHz (225 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (225 samples)
Power: avg 494.82 W min 343.259 W max 633.264 W (225 samples)
Temp: avg 44.8933 C min 36 C max 48 C (225 samples)
Throttle: SwPowerCap
Average Runtime: 777.473 us
Average Throughput: 1414.21 TFLOP/s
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
Energy Draw: 3590 J
SM Clock: avg 1255.55 MHz min 1170 MHz max 1965 MHz (2348 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (2348 samples)
Power: avg 909.474 W min 350.895 W max 1015.17 W (2348 samples)
Temp: avg 51.2027 C min 37 C max 53 C (2348 samples)
Throttle: SwPowerCap
Average Runtime: 6156.98 us
Average Throughput: 1428.64 TFLOP/s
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
Energy Draw: 25 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 250.95 W min 250.95 W max 250.95 W (1 samples)
Temp: avg 34 C min 34 C max 34 C (1 samples)
Throttle: none
Average Runtime: 4.41568 us
Average Throughput: 486.331 TFLOP/s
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
Power: avg 253.584 W min 253.584 W max 253.584 W (1 samples)
Temp: avg 34 C min 34 C max 34 C (1 samples)
Throttle: none
Average Runtime: 13.3312 us
Average Throughput: 1288.7 TFLOP/s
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
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (34 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (34 samples)
Power: avg 273.805 W min 273.805 W max 273.805 W (34 samples)
Temp: avg 35 C min 35 C max 35 C (34 samples)
Throttle: none
Average Runtime: 98.9709 us
Average Throughput: 1388.68 TFLOP/s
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
SM Clock: avg 1423.74 MHz min 1185 MHz max 1965 MHz (328 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (328 samples)
Power: avg 477.698 W min 349.226 W max 643.424 W (328 samples)
Temp: avg 42.9482 C min 36 C max 48 C (328 samples)
Throttle: SwPowerCap
Average Runtime: 780.605 us
Average Throughput: 1408.54 TFLOP/s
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
Energy Draw: 3651 J
SM Clock: avg 1265.8 MHz min 1215 MHz max 1965 MHz (2293 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (2293 samples)
Power: avg 908.973 W min 350.491 W max 1016.32 W (2293 samples)
Temp: avg 51.5456 C min 37 C max 54 C (2293 samples)
Throttle: SwPowerCap
Average Runtime: 6156.41 us
Average Throughput: 1428.77 TFLOP/s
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
Power: avg 244.026 W min 244.026 W max 244.026 W (1 samples)
Temp: avg 27 C min 27 C max 27 C (1 samples)
Throttle: none
Average Runtime: 4.3824 us
Average Throughput: 490.025 TFLOP/s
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
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (5 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (5 samples)
Power: avg 261.558 W min 261.558 W max 261.558 W (5 samples)
Temp: avg 28 C min 28 C max 28 C (5 samples)
Throttle: none
Average Runtime: 13.8637 us
Average Throughput: 1239.2 TFLOP/s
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
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (52 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (52 samples)
Power: avg 278.016 W min 271.544 W max 279.023 W (52 samples)
Temp: avg 28 C min 28 C max 28 C (52 samples)
Throttle: none
Average Runtime: 101.837 us
Average Throughput: 1349.6 TFLOP/s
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
Energy Draw: 400 J
SM Clock: avg 1363.49 MHz min 1147 MHz max 1965 MHz (452 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (452 samples)
Power: avg 490.043 W min 359.897 W max 634.16 W (452 samples)
Temp: avg 36.9115 C min 29 C max 41 C (452 samples)
Throttle: SwPowerCap
Average Runtime: 804.291 us
Average Throughput: 1367.06 TFLOP/s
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
Energy Draw: 3747 J
SM Clock: avg 1264.76 MHz min 1170 MHz max 1965 MHz (3603 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (3603 samples)
Power: avg 904.669 W min 362.668 W max 996.463 W (3603 samples)
Temp: avg 44.1776 C min 31 C max 46 C (3603 samples)
Throttle: SwPowerCap
Average Runtime: 6392.29 us
Average Throughput: 1376.05 TFLOP/s
abs mean:      34.0417
abs max:           243
err mean:  0.000591705
err max:             1
```
