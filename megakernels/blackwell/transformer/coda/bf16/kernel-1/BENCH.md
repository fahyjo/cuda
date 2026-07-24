# GEMM + RMSNorm Scale + RoPe Bench

## Overview

This kernel fuses an RMSNorm scale and RoPe into the bf16 GEMM epilogue. Throughput is reported in TFLOP/s (`2·M·N·K / runtime`), averaged over 100 benchmark iterations per run on a single B200 (Modal). Each row reports 5 runs of `make bench` plus their average, at a fixed warmup-iteration count. Inputs are drawn from a uniform distribution [-1, 1]; correctness is checked against a reference GEMM + RMSNorm Scale + RoPe.

`% cuBLAS` and `% cuBLASLt` are the 5-run average throughput as a percentage of the respective bf16 plain-GEMM baseline (`kernels/b200/gemm/bf16/baselines/cublas`, `kernels/b200/gemm/bf16/baselines/cublaslt`). This kernel fuses an RMSNorm scale + RoPe into the GEMM epilogue, and therefore the plain-GEMM baseline is a throughput upper bound.

### 10 Warmup Iterations

| Matrix Size | Run 1   | Run 2   | Run 3   | Run 4   | Run 5   | Avg      | % cuBLAS | % cuBLASLt |
|-------------|---------|---------|---------|---------|---------|----------|----------|------------|
| 1024        | 123.799 | 123.664 | 123.799 | 122.638 | 122.926 | 123.365  | 25.5     | 25.5       |
| 2048        | 635.02  | 631.197 | 628.125 | 628.118 | 624.341 | 629.360  | 51.1     | 51.1       |
| 4096        | 1470.37 | 1497.28 | 1486.55 | 1469.27 | 1471.85 | 1479.064 | 98.4     | 98.4       |
| 8192        | 1615.62 | 1593.63 | 1575.44 | 1548.42 | 1544.41 | 1575.504 | 103.5    | 102.3      |
| 16384       | 1409.94 | 1447.32 | 1428.83 | 1323.10 | 1432.83 | 1408.404 | 97.9     | 98.3       |

### 500 Warmup Iterations

| Matrix Size | Run 1   | Run 2   | Run 3   | Run 4   | Run 5   | Avg      | % cuBLAS | % cuBLASLt |
|-------------|---------|---------|---------|---------|---------|----------|----------|------------|
| 1024        | 123.439 | 123.872 | 123.580 | 123.726 | 123.653 | 123.654  | 25.3     | 25.4       |
| 2048        | 641.086 | 641.584 | 643.052 | 641.086 | 641.093 | 641.580  | 50.8     | 51.3       |
| 4096        | 1476.86 | 1337.23 | 1386.39 | 1375.61 | 1299.42 | 1375.102 | 100.4    | 102.4      |
| 8192        | 1451.94 | 1404.81 | 1420.24 | 1408.02 | 1411.46 | 1419.294 | 104.8    | 104.8      |
| 16384       | 1418.60 | 1372.57 | 1400.72 | 1344.22 | 1380.38 | 1383.298 | 99.4     | 98.7       |

## 10 Warmup Iterations

Averaged over 5 runs (`make bench`), 10 warmup iterations, uniform distribution [-1, 1].

| Matrix Size | Run 1   | Run 2   | Run 3   | Run 4   | Run 5   | Avg      | % cuBLAS | % cuBLASLt |
|-------------|---------|---------|---------|---------|---------|----------|----------|------------|
| 1024        | 123.799 | 123.664 | 123.799 | 122.638 | 122.926 | 123.365  | 25.5     | 25.5       |
| 2048        | 635.02  | 631.197 | 628.125 | 628.118 | 624.341 | 629.360  | 51.1     | 51.1       |
| 4096        | 1470.37 | 1497.28 | 1486.55 | 1469.27 | 1471.85 | 1479.064 | 98.4     | 98.4       |
| 8192        | 1615.62 | 1593.63 | 1575.44 | 1548.42 | 1544.41 | 1575.504 | 103.5    | 102.3      |
| 16384       | 1409.94 | 1447.32 | 1428.83 | 1323.10 | 1432.83 | 1408.404 | 97.9     | 98.3       |

### Run 1 — Sample Output
```
Shape: 1024 * 1024 * 1024
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + RoPe on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 224.416 W min 224.416 W max 224.416 W (1 samples)
Temp: avg 35 C min 35 C max 35 C (1 samples)
Throttle: none
Average Runtime: 17.3466 us
Average Throughput: 123.799 TFLOP/s
Check Correctness: GEMM + RMSNorm Scale + RoPe
abs mean:     0.425329
abs max:       2.57812
err mean:  2.98505e-07
err max:     0.0078125

Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + RoPe on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 256.515 W min 256.515 W max 256.515 W (1 samples)
Temp: avg 36 C min 36 C max 36 C (1 samples)
Throttle: none
Average Runtime: 27.0541 us
Average Throughput: 635.02 TFLOP/s
Check Correctness: GEMM + RMSNorm Scale + RoPe
abs mean:     0.601592
abs max:         4.125
err mean:  1.04533e-06
err max:      0.015625

Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + RoPe on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (6 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (6 samples)
Power: avg 272.478 W min 272.478 W max 272.478 W (6 samples)
Temp: avg 36 C min 36 C max 36 C (6 samples)
Throttle: none
Average Runtime: 93.4726 us
Average Throughput: 1470.37 TFLOP/s
Check Correctness: GEMM + RMSNorm Scale + RoPe
abs mean:     0.850988
abs max:        5.6875
err mean:  3.29203e-06
err max:       0.03125

Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + RoPe on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 39 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (66 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (66 samples)
Power: avg 377.692 W min 343.532 W max 378.379 W (66 samples)
Temp: avg 38 C min 38 C max 38 C (66 samples)
Throttle: none
Average Runtime: 680.552 us
Average Throughput: 1615.62 TFLOP/s
Check Correctness: GEMM + RMSNorm Scale + RoPe
abs mean:      1.20354
abs max:        8.4375
err mean:  1.00802e-05
err max:       0.03125

Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + RoPe on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 703 J
SM Clock: avg 1398.74 MHz min 1110 MHz max 1965 MHz (624 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (624 samples)
Power: avg 564.72 W min 372.531 W max 754.969 W (624 samples)
Temp: avg 47.8926 C min 38 C max 51 C (624 samples)
Throttle: SwPowerCap
Average Runtime: 6238.64 us
Average Throughput: 1409.94 TFLOP/s
Check Correctness: GEMM + RMSNorm Scale + RoPe
abs mean:      1.70211
abs max:       13.0625
err mean:  2.98528e-05
err max:        0.0625

```

### Run 2 — Sample Output
```
Shape: 1024 * 1024 * 1024
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + RoPe on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 195.201 W min 195.201 W max 195.201 W (1 samples)
Temp: avg 30 C min 30 C max 30 C (1 samples)
Throttle: none
Average Runtime: 17.3654 us
Average Throughput: 123.664 TFLOP/s
Check Correctness: GEMM + RMSNorm Scale + RoPe
abs mean:     0.425329
abs max:       2.57812
err mean:  2.98505e-07
err max:     0.0078125

Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + RoPe on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 197.578 W min 197.578 W max 197.578 W (1 samples)
Temp: avg 31 C min 31 C max 31 C (1 samples)
Throttle: none
Average Runtime: 27.2179 us
Average Throughput: 631.197 TFLOP/s
Check Correctness: GEMM + RMSNorm Scale + RoPe
abs mean:     0.601592
abs max:         4.125
err mean:  1.04533e-06
err max:      0.015625

Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + RoPe on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 214.063 W min 214.063 W max 214.063 W (1 samples)
Temp: avg 31 C min 31 C max 31 C (1 samples)
Throttle: none
Average Runtime: 91.7926 us
Average Throughput: 1497.28 TFLOP/s
Check Correctness: GEMM + RMSNorm Scale + RoPe
abs mean:     0.850988
abs max:        5.6875
err mean:  3.29203e-06
err max:       0.03125

Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + RoPe on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 76 J
SM Clock: avg 1881.74 MHz min 1582 MHz max 1965 MHz (23 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (23 samples)
Power: avg 323.399 W min 312.911 W max 361.158 W (23 samples)
Temp: avg 34.1739 C min 32 C max 42 C (23 samples)
Throttle: none
Average Runtime: 689.942 us
Average Throughput: 1593.63 TFLOP/s
Check Correctness: GEMM + RMSNorm Scale + RoPe
abs mean:      1.20354
abs max:        8.4375
err mean:  1.00802e-05
err max:       0.03125

Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + RoPe on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 678 J
SM Clock: avg 1445.3 MHz min 1177 MHz max 1965 MHz (458 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (458 samples)
Power: avg 525.006 W min 323.357 W max 780.951 W (458 samples)
Temp: avg 45.9258 C min 35 C max 49 C (458 samples)
Throttle: SwPowerCap
Average Runtime: 6077.51 us
Average Throughput: 1447.32 TFLOP/s
Check Correctness: GEMM + RMSNorm Scale + RoPe
abs mean:      1.70211
abs max:       13.0625
err mean:  2.98528e-05
err max:        0.0625


```

### Run 3 — Sample Output
```
Shape: 1024 * 1024 * 1024
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + RoPe on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 25 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 239.972 W min 239.972 W max 239.972 W (1 samples)
Temp: avg 41 C min 41 C max 41 C (1 samples)
Throttle: none
Average Runtime: 17.3466 us
Average Throughput: 123.799 TFLOP/s
Check Correctness: GEMM + RMSNorm Scale + RoPe
abs mean:     0.425329
abs max:       2.57812
err mean:  2.98505e-07
err max:     0.0078125

Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + RoPe on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 250.485 W min 250.485 W max 250.485 W (1 samples)
Temp: avg 41 C min 41 C max 41 C (1 samples)
Throttle: none
Average Runtime: 27.351 us
Average Throughput: 628.125 TFLOP/s
Check Correctness: GEMM + RMSNorm Scale + RoPe
abs mean:     0.601592
abs max:         4.125
err mean:  1.04533e-06
err max:      0.015625

Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + RoPe on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 37 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (6 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (6 samples)
Power: avg 260.804 W min 260.804 W max 260.804 W (6 samples)
Temp: avg 42 C min 42 C max 42 C (6 samples)
Throttle: none
Average Runtime: 92.455 us
Average Throughput: 1486.55 TFLOP/s
Check Correctness: GEMM + RMSNorm Scale + RoPe
abs mean:     0.850988
abs max:        5.6875
err mean:  3.29203e-06
err max:       0.03125

Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + RoPe on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (66 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (66 samples)
Power: avg 374.536 W min 368.382 W max 375.508 W (66 samples)
Temp: avg 44 C min 44 C max 44 C (66 samples)
Throttle: none
Average Runtime: 697.909 us
Average Throughput: 1575.44 TFLOP/s
Check Correctness: GEMM + RMSNorm Scale + RoPe
abs mean:      1.20354
abs max:        8.4375
err mean:  1.00802e-05
err max:       0.03125

Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + RoPe on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 672 J
SM Clock: avg 1444.05 MHz min 1215 MHz max 1965 MHz (618 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (618 samples)
Power: avg 572.204 W min 374.33 W max 789.942 W (618 samples)
Temp: avg 52.6197 C min 44 C max 56 C (618 samples)
Throttle: SwPowerCap
Average Runtime: 6156.14 us
Average Throughput: 1428.83 TFLOP/s
Check Correctness: GEMM + RMSNorm Scale + RoPe
abs mean:      1.70211
abs max:       13.0625
err mean:  2.98528e-05
err max:        0.0625


```

### Run 4 — Sample Output
```
Shape: 1024 * 1024 * 1024
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + RoPe on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 230.401 W min 230.401 W max 230.401 W (1 samples)
Temp: avg 37 C min 37 C max 37 C (1 samples)
Throttle: none
Average Runtime: 17.5107 us
Average Throughput: 122.638 TFLOP/s
Check Correctness: GEMM + RMSNorm Scale + RoPe
abs mean:     0.425329
abs max:       2.57812
err mean:  2.98505e-07
err max:     0.0078125

Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + RoPe on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 243.124 W min 243.124 W max 243.124 W (1 samples)
Temp: avg 37 C min 37 C max 37 C (1 samples)
Throttle: none
Average Runtime: 27.3514 us
Average Throughput: 628.118 TFLOP/s
Check Correctness: GEMM + RMSNorm Scale + RoPe
abs mean:     0.601592
abs max:         4.125
err mean:  1.04533e-06
err max:      0.015625

Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + RoPe on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (5 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (5 samples)
Power: avg 254.878 W min 254.878 W max 254.878 W (5 samples)
Temp: avg 38 C min 38 C max 38 C (5 samples)
Throttle: none
Average Runtime: 93.5424 us
Average Throughput: 1469.27 TFLOP/s
Check Correctness: GEMM + RMSNorm Scale + RoPe
abs mean:     0.850988
abs max:        5.6875
err mean:  3.29203e-06
err max:       0.03125

Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + RoPe on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 92 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (69 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (69 samples)
Power: avg 371.862 W min 361.92 W max 404.797 W (69 samples)
Temp: avg 41.6232 C min 40 C max 47 C (69 samples)
Throttle: none
Average Runtime: 710.084 us
Average Throughput: 1548.42 TFLOP/s
Check Correctness: GEMM + RMSNorm Scale + RoPe
abs mean:      1.20354
abs max:        8.4375
err mean:  1.00802e-05
err max:       0.03125

Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + RoPe on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 755 J
SM Clock: avg 1370.53 MHz min 1155 MHz max 1965 MHz (663 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (663 samples)
Power: avg 568.633 W min 359.664 W max 821.894 W (663 samples)
Temp: avg 48.9774 C min 40 C max 52 C (663 samples)
Throttle: SwPowerCap
Average Runtime: 6648.09 us
Average Throughput: 1323.1 TFLOP/s
Check Correctness: GEMM + RMSNorm Scale + RoPe
abs mean:      1.70211
abs max:       13.0625
err mean:  2.98528e-05
err max:        0.0625


```

### Run 5 — Sample Output
```
Shape: 1024 * 1024 * 1024
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + RoPe on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 251.555 W min 251.555 W max 251.555 W (1 samples)
Temp: avg 42 C min 42 C max 42 C (1 samples)
Throttle: none
Average Runtime: 17.4698 us
Average Throughput: 122.926 TFLOP/s
Check Correctness: GEMM + RMSNorm Scale + RoPe
abs mean:     0.425329
abs max:       2.57812
err mean:  2.98505e-07
err max:     0.0078125

Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + RoPe on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 257.357 W min 257.357 W max 257.357 W (1 samples)
Temp: avg 42 C min 42 C max 42 C (1 samples)
Throttle: none
Average Runtime: 27.5168 us
Average Throughput: 624.341 TFLOP/s
Check Correctness: GEMM + RMSNorm Scale + RoPe
abs mean:     0.601592
abs max:         4.125
err mean:  1.04533e-06
err max:      0.015625

Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + RoPe on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (5 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (5 samples)
Power: avg 273.73 W min 273.73 W max 273.73 W (5 samples)
Temp: avg 43 C min 43 C max 43 C (5 samples)
Throttle: none
Average Runtime: 93.3786 us
Average Throughput: 1471.85 TFLOP/s
Check Correctness: GEMM + RMSNorm Scale + RoPe
abs mean:     0.850988
abs max:        5.6875
err mean:  3.29203e-06
err max:       0.03125

Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + RoPe on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 29 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (66 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (66 samples)
Power: avg 370.31 W min 370.31 W max 370.31 W (66 samples)
Temp: avg 44 C min 44 C max 44 C (66 samples)
Throttle: none
Average Runtime: 711.928 us
Average Throughput: 1544.41 TFLOP/s
Check Correctness: GEMM + RMSNorm Scale + RoPe
abs mean:      1.20354
abs max:        8.4375
err mean:  1.00802e-05
err max:       0.03125

Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + RoPe on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 689 J
SM Clock: avg 1478.35 MHz min 1275 MHz max 1965 MHz (605 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (605 samples)
Power: avg 566.134 W min 381.247 W max 789.202 W (605 samples)
Temp: avg 55.5339 C min 46 C max 58 C (605 samples)
Throttle: SwPowerCap
Average Runtime: 6138.96 us
Average Throughput: 1432.83 TFLOP/s
Check Correctness: GEMM + RMSNorm Scale + RoPe
abs mean:      1.70211
abs max:       13.0625
err mean:  2.98528e-05
err max:        0.0625


```

---

## 500 Warmup Iterations

Averaged over 5 runs (`make bench`), 500 warmup iterations, uniform distribution [-1, 1].

| Matrix Size | Run 1   | Run 2   | Run 3   | Run 4   | Run 5   | Avg      | % cuBLAS | % cuBLASLt |
|-------------|---------|---------|---------|---------|---------|----------|----------|------------|
| 1024        | 123.439 | 123.872 | 123.580 | 123.726 | 123.653 | 123.654  | 25.3     | 25.4       |
| 2048        | 641.086 | 641.584 | 643.052 | 641.086 | 641.093 | 641.580  | 50.8     | 51.3       |
| 4096        | 1476.86 | 1337.23 | 1386.39 | 1375.61 | 1299.42 | 1375.102 | 100.4    | 102.4      |
| 8192        | 1451.94 | 1404.81 | 1420.24 | 1408.02 | 1411.46 | 1419.294 | 104.8    | 104.8      |
| 16384       | 1418.60 | 1372.57 | 1400.72 | 1344.22 | 1380.38 | 1383.298 | 99.4     | 98.7       |

### Run 1 — Sample Output
```
Shape: 1024 * 1024 * 1024
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + RoPe on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 245.291 W min 245.291 W max 245.291 W (1 samples)
Temp: avg 37 C min 37 C max 37 C (1 samples)
Throttle: none
Average Runtime: 17.3971 us
Average Throughput: 123.439 TFLOP/s
Check Correctness: GEMM + RMSNorm Scale + RoPe
abs mean:     0.425329
abs max:       2.57812
err mean:  2.98505e-07
err max:     0.0078125

Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + RoPe on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (11 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (11 samples)
Power: avg 251.883 W min 251.883 W max 251.883 W (11 samples)
Temp: avg 37 C min 37 C max 37 C (11 samples)
Throttle: none
Average Runtime: 26.7981 us
Average Throughput: 641.086 TFLOP/s
Check Correctness: GEMM + RMSNorm Scale + RoPe
abs mean:     0.601592
abs max:         4.125
err mean:  1.04533e-06
err max:      0.015625

Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + RoPe on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 36 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (49 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (49 samples)
Power: avg 282.515 W min 266.871 W max 287.044 W (49 samples)
Temp: avg 38 C min 38 C max 38 C (49 samples)
Throttle: none
Average Runtime: 93.0614 us
Average Throughput: 1476.86 TFLOP/s
Check Correctness: GEMM + RMSNorm Scale + RoPe
abs mean:     0.850988
abs max:        5.6875
err mean:  3.29203e-06
err max:       0.03125

Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + RoPe on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 419 J
SM Clock: avg 1521.85 MHz min 1357 MHz max 1965 MHz (408 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (408 samples)
Power: avg 487.039 W min 361.694 W max 616.195 W (408 samples)
Temp: avg 47.299 C min 39 C max 52 C (408 samples)
Throttle: SwPowerCap
Average Runtime: 757.268 us
Average Throughput: 1451.94 TFLOP/s
Check Correctness: GEMM + RMSNorm Scale + RoPe
abs mean:      1.20354
abs max:        8.4375
err mean:  1.00802e-05
err max:       0.03125

Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + RoPe on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3748 J
SM Clock: avg 1295.09 MHz min 1132 MHz max 1965 MHz (3470 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (3470 samples)
Power: avg 905.429 W min 373.68 W max 1020.8 W (3470 samples)
Temp: avg 53.7424 C min 40 C max 56 C (3470 samples)
Throttle: SwPowerCap
Average Runtime: 6200.55 us
Average Throughput: 1418.6 TFLOP/s
Check Correctness: GEMM + RMSNorm Scale + RoPe
abs mean:      1.70211
abs max:       13.0625
err mean:  2.98528e-05
err max:        0.0625


```

### Run 2 — Sample Output
```
Shape: 1024 * 1024 * 1024
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + RoPe on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (3 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (3 samples)
Power: avg 230.104 W min 230.104 W max 230.104 W (3 samples)
Temp: avg 27 C min 27 C max 27 C (3 samples)
Throttle: none
Average Runtime: 17.3363 us
Average Throughput: 123.872 TFLOP/s
Check Correctness: GEMM + RMSNorm Scale + RoPe
abs mean:     0.425329
abs max:       2.57812
err mean:  2.98505e-07
err max:     0.0078125

Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + RoPe on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (7 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (7 samples)
Power: avg 245.544 W min 245.285 W max 247.098 W (7 samples)
Temp: avg 27 C min 27 C max 27 C (7 samples)
Throttle: none
Average Runtime: 26.7773 us
Average Throughput: 641.584 TFLOP/s
Check Correctness: GEMM + RMSNorm Scale + RoPe
abs mean:     0.601592
abs max:         4.125
err mean:  1.04533e-06
err max:      0.015625

Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + RoPe on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (52 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (52 samples)
Power: avg 274.94 W min 270.094 W max 298.096 W (52 samples)
Temp: avg 28.8462 C min 28 C max 29 C (52 samples)
Throttle: none
Average Runtime: 102.779 us
Average Throughput: 1337.23 TFLOP/s
Check Correctness: GEMM + RMSNorm Scale + RoPe
abs mean:     0.850988
abs max:        5.6875
err mean:  3.29203e-06
err max:       0.03125

Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + RoPe on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 496 J
SM Clock: avg 1496.25 MHz min 1305 MHz max 1965 MHz (432 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (432 samples)
Power: avg 476.078 W min 361.364 W max 629.914 W (432 samples)
Temp: avg 36.2847 C min 29 C max 41 C (432 samples)
Throttle: SwPowerCap
Average Runtime: 782.674 us
Average Throughput: 1404.81 TFLOP/s
Check Correctness: GEMM + RMSNorm Scale + RoPe
abs mean:      1.20354
abs max:        8.4375
err mean:  1.00802e-05
err max:       0.03125

Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + RoPe on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3851 J
SM Clock: avg 1205.38 MHz min 1080 MHz max 1965 MHz (3640 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (3640 samples)
Power: avg 907.061 W min 343.983 W max 1013.3 W (3640 samples)
Temp: avg 44.2962 C min 30 C max 47 C (3640 samples)
Throttle: SwPowerCap
Average Runtime: 6408.49 us
Average Throughput: 1372.57 TFLOP/s
Check Correctness: GEMM + RMSNorm Scale + RoPe
abs mean:      1.70211
abs max:       13.0625
err mean:  2.98528e-05
err max:        0.0625

```

### Run 3 — Sample Output
```
Shape: 1024 * 1024 * 1024
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + RoPe on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (7 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (7 samples)
Power: avg 255.112 W min 255.112 W max 255.112 W (7 samples)
Temp: avg 41 C min 41 C max 41 C (7 samples)
Throttle: none
Average Runtime: 17.3773 us
Average Throughput: 123.58 TFLOP/s
Check Correctness: GEMM + RMSNorm Scale + RoPe
abs mean:     0.425329
abs max:       2.57812
err mean:  2.98505e-07
err max:     0.0078125

Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + RoPe on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (12 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (12 samples)
Power: avg 258.166 W min 257.256 W max 259.076 W (12 samples)
Temp: avg 41 C min 41 C max 41 C (12 samples)
Throttle: none
Average Runtime: 26.7162 us
Average Throughput: 643.052 TFLOP/s
Check Correctness: GEMM + RMSNorm Scale + RoPe
abs mean:     0.601592
abs max:         4.125
err mean:  1.04533e-06
err max:      0.015625

Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + RoPe on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 63 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (46 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (46 samples)
Power: avg 278.005 W min 278.005 W max 278.005 W (46 samples)
Temp: avg 43 C min 43 C max 43 C (46 samples)
Throttle: none
Average Runtime: 99.1341 us
Average Throughput: 1386.39 TFLOP/s
Check Correctness: GEMM + RMSNorm Scale + RoPe
abs mean:     0.850988
abs max:        5.6875
err mean:  3.29203e-06
err max:       0.03125

Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + RoPe on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 397 J
SM Clock: avg 1526.62 MHz min 1350 MHz max 1965 MHz (410 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (410 samples)
Power: avg 497.506 W min 373.771 W max 650.294 W (410 samples)
Temp: avg 51.5439 C min 44 C max 56 C (410 samples)
Throttle: SwPowerCap
Average Runtime: 774.175 us
Average Throughput: 1420.24 TFLOP/s
Check Correctness: GEMM + RMSNorm Scale + RoPe
abs mean:      1.20354
abs max:        8.4375
err mean:  1.00802e-05
err max:       0.03125

Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + RoPe on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3678 J
SM Clock: avg 1333.58 MHz min 1230 MHz max 1965 MHz (3499 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (3499 samples)
Power: avg 909.791 W min 383.465 W max 1012.86 W (3499 samples)
Temp: avg 58.4613 C min 45 C max 61 C (3499 samples)
Throttle: SwPowerCap
Average Runtime: 6279.71 us
Average Throughput: 1400.72 TFLOP/s
Check Correctness: GEMM + RMSNorm Scale + RoPe
abs mean:      1.70211
abs max:       13.0625
err mean:  2.98528e-05
err max:        0.0625

```

### Run 4 — Sample Output
```
Shape: 1024 * 1024 * 1024
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + RoPe on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (6 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (6 samples)
Power: avg 242.932 W min 242.932 W max 242.932 W (6 samples)
Temp: avg 48 C min 48 C max 48 C (6 samples)
Throttle: none
Average Runtime: 17.3568 us
Average Throughput: 123.726 TFLOP/s
Check Correctness: GEMM + RMSNorm Scale + RoPe
abs mean:     0.425329
abs max:       2.57812
err mean:  2.98505e-07
err max:     0.0078125

Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + RoPe on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (11 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (11 samples)
Power: avg 256.289 W min 256.289 W max 256.289 W (11 samples)
Temp: avg 48 C min 48 C max 48 C (11 samples)
Throttle: none
Average Runtime: 26.7981 us
Average Throughput: 641.086 TFLOP/s
Check Correctness: GEMM + RMSNorm Scale + RoPe
abs mean:     0.601592
abs max:         4.125
err mean:  1.04533e-06
err max:      0.015625

Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + RoPe on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 64 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (50 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (50 samples)
Power: avg 278.103 W min 278.103 W max 278.103 W (50 samples)
Temp: avg 50 C min 50 C max 50 C (50 samples)
Throttle: none
Average Runtime: 99.9114 us
Average Throughput: 1375.61 TFLOP/s
Check Correctness: GEMM + RMSNorm Scale + RoPe
abs mean:     0.850988
abs max:        5.6875
err mean:  3.29203e-06
err max:       0.03125

Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + RoPe on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 417 J
SM Clock: avg 1572.39 MHz min 1372 MHz max 1965 MHz (423 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (423 samples)
Power: avg 485.64 W min 367.771 W max 672.316 W (423 samples)
Temp: avg 59.3688 C min 50 C max 63 C (423 samples)
Throttle: SwPowerCap
Average Runtime: 780.892 us
Average Throughput: 1408.02 TFLOP/s
Check Correctness: GEMM + RMSNorm Scale + RoPe
abs mean:      1.20354
abs max:        8.4375
err mean:  1.00802e-05
err max:       0.03125

Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + RoPe on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3863 J
SM Clock: avg 1294.6 MHz min 1162 MHz max 1965 MHz (3592 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (3592 samples)
Power: avg 915.575 W min 378.328 W max 1024.38 W (3592 samples)
Temp: avg 64.456 C min 53 C max 66 C (3592 samples)
Throttle: SwPowerCap
Average Runtime: 6543.65 us
Average Throughput: 1344.22 TFLOP/s
Check Correctness: GEMM + RMSNorm Scale + RoPe
abs mean:      1.70211
abs max:       13.0625
err mean:  2.98528e-05
err max:        0.0625


```

### Run 5 — Sample Output
```
Shape: 1024 * 1024 * 1024
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + RoPe on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 228.298 W min 228.298 W max 228.298 W (1 samples)
Temp: avg 28 C min 28 C max 28 C (1 samples)
Throttle: none
Average Runtime: 17.367 us
Average Throughput: 123.653 TFLOP/s
Check Correctness: GEMM + RMSNorm Scale + RoPe
abs mean:     0.425329
abs max:       2.57812
err mean:  2.98505e-07
err max:     0.0078125

Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + RoPe on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 254.804 W min 254.804 W max 254.804 W (1 samples)
Temp: avg 28 C min 28 C max 28 C (1 samples)
Throttle: none
Average Runtime: 26.7978 us
Average Throughput: 641.093 TFLOP/s
Check Correctness: GEMM + RMSNorm Scale + RoPe
abs mean:     0.601592
abs max:         4.125
err mean:  1.04533e-06
err max:      0.015625

Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + RoPe on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (27 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (27 samples)
Power: avg 272.513 W min 272.513 W max 272.513 W (27 samples)
Temp: avg 29 C min 29 C max 29 C (27 samples)
Throttle: none
Average Runtime: 105.769 us
Average Throughput: 1299.42 TFLOP/s
Check Correctness: GEMM + RMSNorm Scale + RoPe
abs mean:     0.850988
abs max:        5.6875
err mean:  3.29203e-06
err max:       0.03125

Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + RoPe on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 425 J
SM Clock: avg 1501.77 MHz min 1365 MHz max 1965 MHz (389 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (389 samples)
Power: avg 501.272 W min 371.937 W max 670.055 W (389 samples)
Temp: avg 38.5707 C min 30 C max 43 C (389 samples)
Throttle: SwPowerCap
Average Runtime: 778.987 us
Average Throughput: 1411.46 TFLOP/s
Check Correctness: GEMM + RMSNorm Scale + RoPe
abs mean:      1.20354
abs max:        8.4375
err mean:  1.00802e-05
err max:       0.03125

Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
Computed reference GEMM + RMSNorm Scale + RoPe on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3799 J
SM Clock: avg 1328.37 MHz min 1267 MHz max 1965 MHz (3541 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (3541 samples)
Power: avg 915.846 W min 374.643 W max 1023.69 W (3541 samples)
Temp: avg 45.3214 C min 31 C max 47 C (3541 samples)
Throttle: SwPowerCap
Average Runtime: 6372.23 us
Average Throughput: 1380.38 TFLOP/s
Check Correctness: GEMM + RMSNorm Scale + RoPe
abs mean:      1.70211
abs max:       13.0625
err mean:  2.98528e-05
err max:        0.0625

```
