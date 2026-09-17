# cuBLASLt BF16 Baseline

## Overview

### 10 Warmup Iterations

| Matrix Size | Run 1   | Run 2   | Run 3   | Run 4   | Run 5   | Avg      |
|-------------|---------|---------|---------|---------|---------|----------|
| 1024        | 477.711 | 487.745 | 480.998 | 483.25  | 486.472 | 483.235  |
| 2048        | 1221.97 | 1240.89 | 1237.29 | 1217.48 | 1238.23 | 1231.172 |
| 4096        | 1482.74 | 1541.32 | 1518.48 | 1466.37 | 1503.83 | 1502.548 |
| 8192        | 1565.6  | 1614.36 | 1489.38 | 1521.22 | 1512.23 | 1540.558 |
| 16384       | 1425.54 | 1459.91 | 1439.99 | 1414.57 | 1424.15 | 1432.832 |

### 500 Warmup Iterations

| Matrix Size | Run 1   | Run 2   | Run 3   | Run 4   | Run 5   | Avg      |
|-------------|---------|---------|---------|---------|---------|----------|
| 1024        | 486.684 | 492.832 | 484.296 | 485.417 | 488.775 | 487.601  |
| 2048        | 1297.54 | 1239.97 | 1235.46 | 1252.06 | 1229.1  | 1250.826 |
| 4096        | 1420.89 | 1335.11 | 1359.71 | 1333.27 | 1266.33 | 1343.062 |
| 8192        | 1474.82 | 1376.35 | 1280.41 | 1369.48 | 1267.63 | 1353.738 |
| 16384       | 1476.71 | 1411.84 | 1387.56 | 1389.86 | 1344.75 | 1402.144 |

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
| 1024        | 477.711 | 487.745 | 480.998 | 483.25  | 486.472 | 483.235  |
| 2048        | 1221.97 | 1240.89 | 1237.29 | 1217.48 | 1238.23 | 1231.172 |
| 4096        | 1482.74 | 1541.32 | 1518.48 | 1466.37 | 1503.83 | 1502.548 |
| 8192        | 1565.6  | 1614.36 | 1489.38 | 1521.22 | 1512.23 | 1540.558 |
| 16384       | 1425.54 | 1459.91 | 1439.99 | 1414.57 | 1424.15 | 1432.832 |

### Run 1 — Sample Output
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
Power: avg 247.301 W min 247.301 W max 247.301 W (1 samples)
Temp: avg 34 C min 34 C max 34 C (1 samples)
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
Power: avg 249.137 W min 249.137 W max 249.137 W (1 samples)
Temp: avg 34 C min 34 C max 34 C (1 samples)
Throttle: none
Average Runtime: 14.0592 us
Average Throughput: 1221.97 TFLOP/s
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
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (4 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (4 samples)
Power: avg 260.246 W min 260.246 W max 260.246 W (4 samples)
Temp: avg 35 C min 35 C max 35 C (4 samples)
Throttle: none
Average Runtime: 92.6928 us
Average Throughput: 1482.74 TFLOP/s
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
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (47 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (47 samples)
Power: avg 343.278 W min 343.278 W max 343.278 W (47 samples)
Temp: avg 37 C min 37 C max 37 C (47 samples)
Throttle: none
Average Runtime: 702.292 us
Average Throughput: 1565.6 TFLOP/s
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
Energy Draw: 659 J
SM Clock: avg 1502.93 MHz min 1312 MHz max 1965 MHz (440 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (440 samples)
Power: avg 542.549 W min 345.811 W max 731.895 W (440 samples)
Temp: avg 45.7136 C min 37 C max 49 C (440 samples)
Throttle: SwPowerCap
Average Runtime: 6170.38 us
Average Throughput: 1425.54 TFLOP/s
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
Power: avg 229.639 W min 229.639 W max 229.639 W (1 samples)
Temp: avg 31 C min 31 C max 31 C (1 samples)
Throttle: none
Average Runtime: 4.40288 us
Average Throughput: 487.745 TFLOP/s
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
Power: avg 250.643 W min 250.643 W max 250.643 W (1 samples)
Temp: avg 31 C min 31 C max 31 C (1 samples)
Throttle: none
Average Runtime: 13.8448 us
Average Throughput: 1240.89 TFLOP/s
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
Power: avg 262.387 W min 262.387 W max 262.387 W (1 samples)
Temp: avg 32 C min 32 C max 32 C (1 samples)
Throttle: none
Average Runtime: 89.1699 us
Average Throughput: 1541.32 TFLOP/s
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
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (61 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (61 samples)
Power: avg 345.722 W min 345.722 W max 345.722 W (61 samples)
Temp: avg 33 C min 33 C max 33 C (61 samples)
Throttle: none
Average Runtime: 681.084 us
Average Throughput: 1614.36 TFLOP/s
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
Energy Draw: 685 J
SM Clock: avg 1470.83 MHz min 1282 MHz max 1965 MHz (610 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (610 samples)
Power: avg 546.605 W min 351.187 W max 769.028 W (610 samples)
Temp: avg 42.7557 C min 34 C max 46 C (610 samples)
Throttle: SwPowerCap
Average Runtime: 6025.08 us
Average Throughput: 1459.91 TFLOP/s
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
Power: avg 217.548 W min 217.548 W max 217.548 W (1 samples)
Temp: avg 26 C min 26 C max 26 C (1 samples)
Throttle: none
Average Runtime: 4.46464 us
Average Throughput: 480.998 TFLOP/s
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
Power: avg 237.941 W min 237.941 W max 237.941 W (1 samples)
Temp: avg 26 C min 26 C max 26 C (1 samples)
Throttle: none
Average Runtime: 13.8851 us
Average Throughput: 1237.29 TFLOP/s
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
Power: avg 255.701 W min 255.701 W max 255.701 W (5 samples)
Temp: avg 27 C min 27 C max 27 C (5 samples)
Throttle: none
Average Runtime: 90.511 us
Average Throughput: 1518.48 TFLOP/s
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
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (72 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (72 samples)
Power: avg 347.038 W min 338.791 W max 351.699 W (72 samples)
Temp: avg 29 C min 29 C max 29 C (72 samples)
Throttle: none
Average Runtime: 738.234 us
Average Throughput: 1489.38 TFLOP/s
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
SM Clock: avg 1500.71 MHz min 1305 MHz max 1965 MHz (614 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (614 samples)
Power: avg 538.723 W min 341.135 W max 733.507 W (614 samples)
Temp: avg 38.2622 C min 30 C max 42 C (614 samples)
Throttle: SwPowerCap
Average Runtime: 6108.44 us
Average Throughput: 1439.99 TFLOP/s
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
Power: avg 230.432 W min 230.432 W max 230.432 W (1 samples)
Temp: avg 29 C min 29 C max 29 C (1 samples)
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
Energy Draw: 27 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 252.019 W min 252.019 W max 252.019 W (1 samples)
Temp: avg 29 C min 29 C max 29 C (1 samples)
Throttle: none
Average Runtime: 14.111 us
Average Throughput: 1217.48 TFLOP/s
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
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (8 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (8 samples)
Power: avg 264.074 W min 264.074 W max 264.074 W (8 samples)
Temp: avg 30 C min 30 C max 30 C (8 samples)
Throttle: none
Average Runtime: 93.727 us
Average Throughput: 1466.37 TFLOP/s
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
Energy Draw: 59 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (68 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (68 samples)
Power: avg 361.048 W min 350.549 W max 363.074 W (68 samples)
Temp: avg 31 C min 31 C max 31 C (68 samples)
Throttle: none
Average Runtime: 722.782 us
Average Throughput: 1521.22 TFLOP/s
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
SM Clock: avg 1454.69 MHz min 1237 MHz max 1965 MHz (613 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (613 samples)
Power: avg 556.867 W min 352.717 W max 793.013 W (613 samples)
Temp: avg 39.7357 C min 32 C max 44 C (613 samples)
Throttle: SwPowerCap
Average Runtime: 6218.19 us
Average Throughput: 1414.57 TFLOP/s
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
Power: avg 259.622 W min 259.622 W max 259.622 W (1 samples)
Temp: avg 37 C min 37 C max 37 C (1 samples)
Throttle: none
Average Runtime: 4.4144 us
Average Throughput: 486.472 TFLOP/s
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
Power: avg 261.865 W min 261.865 W max 261.865 W (1 samples)
Temp: avg 37 C min 37 C max 37 C (1 samples)
Throttle: none
Average Runtime: 13.8746 us
Average Throughput: 1238.23 TFLOP/s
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
Power: avg 275.8 W min 275.8 W max 275.8 W (1 samples)
Temp: avg 38 C min 38 C max 38 C (1 samples)
Throttle: none
Average Runtime: 91.3923 us
Average Throughput: 1503.83 TFLOP/s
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
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (61 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (61 samples)
Power: avg 362.84 W min 362.84 W max 362.84 W (61 samples)
Temp: avg 39 C min 39 C max 39 C (61 samples)
Throttle: none
Average Runtime: 727.08 us
Average Throughput: 1512.23 TFLOP/s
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
Energy Draw: 657 J
SM Clock: avg 1509.06 MHz min 1110 MHz max 1965 MHz (449 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (449 samples)
Power: avg 558.957 W min 366.076 W max 786.896 W (449 samples)
Temp: avg 48.4165 C min 39 C max 52 C (449 samples)
Throttle: SwPowerCap
Average Runtime: 6176.38 us
Average Throughput: 1424.15 TFLOP/s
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
| 1024        | 486.684 | 492.832 | 484.296 | 485.417 | 488.775 | 487.601  |
| 2048        | 1297.54 | 1239.97 | 1235.46 | 1252.06 | 1229.1  | 1250.826 |
| 4096        | 1420.89 | 1335.11 | 1359.71 | 1333.27 | 1266.33 | 1343.062 |
| 8192        | 1474.82 | 1376.35 | 1280.41 | 1369.48 | 1267.63 | 1353.738 |
| 16384       | 1476.71 | 1411.84 | 1387.56 | 1389.86 | 1344.75 | 1402.144 |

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
Power: avg 228.781 W min 228.781 W max 228.781 W (1 samples)
Temp: avg 41 C min 41 C max 41 C (1 samples)
Throttle: none
Average Runtime: 4.41248 us
Average Throughput: 486.684 TFLOP/s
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
Power: avg 242.687 W min 242.687 W max 242.687 W (5 samples)
Temp: avg 40 C min 40 C max 40 C (5 samples)
Throttle: none
Average Runtime: 13.2403 us
Average Throughput: 1297.54 TFLOP/s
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
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (46 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (46 samples)
Power: avg 266.115 W min 257.732 W max 275.261 W (46 samples)
Temp: avg 44.3478 C min 41 C max 48 C (46 samples)
Throttle: none
Average Runtime: 96.7274 us
Average Throughput: 1420.89 TFLOP/s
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
Energy Draw: 412 J
SM Clock: avg 1439.37 MHz min 1320 MHz max 1965 MHz (413 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (413 samples)
Power: avg 463.484 W min 336.315 W max 577.369 W (413 samples)
Temp: avg 50.7167 C min 42 C max 54 C (413 samples)
Throttle: SwPowerCap
Average Runtime: 745.524 us
Average Throughput: 1474.82 TFLOP/s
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
Energy Draw: 3557 J
SM Clock: avg 1399.4 MHz min 1335 MHz max 1965 MHz (3326 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (3326 samples)
Power: avg 896.131 W min 337.401 W max 1009.63 W (3326 samples)
Temp: avg 56.8551 C min 43 C max 59 C (3326 samples)
Throttle: SwPowerCap
Average Runtime: 5956.55 us
Average Throughput: 1476.71 TFLOP/s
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
Power: avg 253.003 W min 253.003 W max 253.003 W (1 samples)
Temp: avg 57 C min 57 C max 57 C (1 samples)
Throttle: none
Average Runtime: 4.35744 us
Average Throughput: 492.832 TFLOP/s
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
Power: avg 281.915 W min 281.915 W max 281.915 W (6 samples)
Temp: avg 57 C min 57 C max 57 C (6 samples)
Throttle: none
Average Runtime: 13.855 us
Average Throughput: 1239.97 TFLOP/s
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
SM Clock: avg 1910.31 MHz min 1590 MHz max 1965 MHz (48 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (48 samples)
Power: avg 301.439 W min 296.889 W max 333.292 W (48 samples)
Temp: avg 58.8333 C min 58 C max 66 C (48 samples)
Throttle: none
Average Runtime: 102.942 us
Average Throughput: 1335.11 TFLOP/s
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
SM Clock: avg 1567.59 MHz min 1252 MHz max 1965 MHz (390 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (390 samples)
Power: avg 514.425 W min 384.886 W max 641.945 W (390 samples)
Temp: avg 65.9487 C min 58 C max 69 C (390 samples)
Throttle: SwPowerCap
Average Runtime: 798.863 us
Average Throughput: 1376.35 TFLOP/s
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
Energy Draw: 3700 J
SM Clock: avg 1340.78 MHz min 1282 MHz max 1965 MHz (3442 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (3442 samples)
Power: avg 907.333 W min 378.695 W max 1016.96 W (3442 samples)
Temp: avg 70.7682 C min 57 C max 73 C (3442 samples)
Throttle: SwPowerCap
Average Runtime: 6230.25 us
Average Throughput: 1411.84 TFLOP/s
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
Energy Draw: 26 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 230.628 W min 230.628 W max 230.628 W (1 samples)
Temp: avg 27 C min 27 C max 27 C (1 samples)
Throttle: none
Average Runtime: 4.43424 us
Average Throughput: 484.296 TFLOP/s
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
Power: avg 255.616 W min 255.616 W max 255.616 W (3 samples)
Temp: avg 27 C min 27 C max 27 C (3 samples)
Throttle: none
Average Runtime: 13.9056 us
Average Throughput: 1235.46 TFLOP/s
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
Energy Draw: 50 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (43 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (43 samples)
Power: avg 273.663 W min 273.663 W max 273.663 W (43 samples)
Temp: avg 29 C min 29 C max 29 C (43 samples)
Throttle: none
Average Runtime: 101.079 us
Average Throughput: 1359.71 TFLOP/s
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
Energy Draw: 493 J
SM Clock: avg 1417.82 MHz min 1185 MHz max 1965 MHz (443 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (443 samples)
Power: avg 485.278 W min 357.344 W max 644.448 W (443 samples)
Temp: avg 36.5688 C min 30 C max 41 C (443 samples)
Throttle: SwPowerCap
Average Runtime: 858.716 us
Average Throughput: 1280.41 TFLOP/s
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
Energy Draw: 3782 J
SM Clock: avg 1328.09 MHz min 1275 MHz max 1965 MHz (3545 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (3545 samples)
Power: avg 905.387 W min 359.18 W max 1013.82 W (3545 samples)
Temp: avg 43.9563 C min 30 C max 46 C (3545 samples)
Throttle: SwPowerCap
Average Runtime: 6339.26 us
Average Throughput: 1387.56 TFLOP/s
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
Power: avg 216.961 W min 216.961 W max 216.961 W (1 samples)
Temp: avg 32 C min 32 C max 32 C (1 samples)
Throttle: none
Average Runtime: 4.424 us
Average Throughput: 485.417 TFLOP/s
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
Power: avg 249.711 W min 249.711 W max 249.711 W (1 samples)
Temp: avg 32 C min 32 C max 32 C (1 samples)
Throttle: none
Average Runtime: 13.7213 us
Average Throughput: 1252.06 TFLOP/s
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
Power: avg 269.042 W min 269.042 W max 269.042 W (52 samples)
Temp: avg 33 C min 33 C max 33 C (52 samples)
Throttle: none
Average Runtime: 103.084 us
Average Throughput: 1333.27 TFLOP/s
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
Energy Draw: 487 J
SM Clock: avg 1464.46 MHz min 1245 MHz max 1965 MHz (440 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (440 samples)
Power: avg 478.042 W min 345.443 W max 639.402 W (440 samples)
Temp: avg 40.8909 C min 34 C max 45 C (440 samples)
Throttle: SwPowerCap
Average Runtime: 802.867 us
Average Throughput: 1369.48 TFLOP/s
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
Energy Draw: 3682 J
SM Clock: avg 1327.59 MHz min 1267 MHz max 1965 MHz (3478 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (3478 samples)
Power: avg 903.555 W min 347.353 W max 1012.85 W (3478 samples)
Temp: avg 48.3071 C min 35 C max 51 C (3478 samples)
Throttle: SwPowerCap
Average Runtime: 6328.77 us
Average Throughput: 1389.86 TFLOP/s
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
Power: avg 229.82 W min 229.82 W max 229.82 W (1 samples)
Temp: avg 27 C min 27 C max 27 C (1 samples)
Throttle: none
Average Runtime: 4.3936 us
Average Throughput: 488.775 TFLOP/s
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
Power: avg 259.709 W min 259.709 W max 259.709 W (1 samples)
Temp: avg 28 C min 28 C max 28 C (1 samples)
Throttle: none
Average Runtime: 13.9776 us
Average Throughput: 1229.1 TFLOP/s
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
Energy Draw: 75 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (44 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (44 samples)
Power: avg 275.32 W min 275.32 W max 275.32 W (44 samples)
Temp: avg 28 C min 28 C max 28 C (44 samples)
Throttle: none
Average Runtime: 108.533 us
Average Throughput: 1266.33 TFLOP/s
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
Energy Draw: 449 J
SM Clock: avg 1345.32 MHz min 1042 MHz max 1965 MHz (459 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (459 samples)
Power: avg 495.341 W min 359.087 W max 647.733 W (459 samples)
Temp: avg 36.4161 C min 29 C max 41 C (459 samples)
Throttle: SwPowerCap
Average Runtime: 867.379 us
Average Throughput: 1267.63 TFLOP/s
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
Energy Draw: 3852 J
SM Clock: avg 1201.24 MHz min 1132 MHz max 1965 MHz (3582 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (3582 samples)
Power: avg 907.943 W min 360.127 W max 1003.8 W (3582 samples)
Temp: avg 44.1686 C min 31 C max 46 C (3582 samples)
Throttle: SwPowerCap
Average Runtime: 6541.07 us
Average Throughput: 1344.75 TFLOP/s
abs mean:      34.0417
abs max:           243
err mean:  0.000591705
err max:             1
```
