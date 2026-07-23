# CODA BF16 GEMM + Residual + Partial Norm Bench

config<128, 256, 64, 64, 64, 16, 5, 2, TASK_MODE, GROUP_SIZE>

1024/2048/4096 use raster order (TASK_MODE=0); 8192/16384 use CTA swizzle (TASK_MODE=1, GROUP_SIZE=8).

## Overview

Per-run throughput (TFLOPS), all `make bench` invocations.

`% cuBLAS` and `% cuBLASLt` are the 5-run average throughput as a percentage of the respective bf16 plain-GEMM baseline (`gemm/bf16/baselines/cublas`, `gemm/bf16/baselines/cublaslt`) for the matching warmup config. Since this kernel fuses residual + partial RMSNorm on top of the GEMM, the plain-GEMM baseline is a throughput upper bound.

### 10 Warmup Iterations

| Matrix Size | Run 1   | Run 2   | Run 3   | Run 4   | Run 5   | Avg      | % cuBLAS | % cuBLASLt |
|-------------|---------|---------|---------|---------|---------|----------|----------|------------|
| 1024        | 171.898 | 170.804 | 170.774 | 170.509 | 170.921 | 170.981  | 35.3     | 35.4       |
| 2048        | 927.943 | 894.293 | 902.061 | 901.971 | 902.425 | 905.739  | 73.6     | 73.6       |
| 4096        | 1392.87 | 1426.79 | 1425.55 | 1412.97 | 1408.17 | 1413.270 | 94.0     | 94.1       |
| 8192        | 1459.44 | 1545.61 | 1485.22 | 1555.6  | 1547.09 | 1518.592 | 99.8     | 98.6       |
| 16384       | 1293.22 | 1208.73 | 1060.28 | 1189.75 | 1308.63 | 1212.122 | 84.2     | 84.6       |

### 500 Warmup Iterations

| Matrix Size | Run 1   | Run 2   | Run 3   | Run 4   | Run 5   | Avg      | % cuBLAS | % cuBLASLt |
|-------------|---------|---------|---------|---------|---------|----------|----------|------------|
| 1024        | 169.827 | 170.223 | 170.357 | 171.192 | 170.917 | 170.503  | 34.9     | 35.0       |
| 2048        | 912.301 | 916.24  | 907.382 | 916.271 | 917.32  | 913.903  | 72.4     | 73.1       |
| 4096        | 1348.79 | 1321.16 | 1427.23 | 1412.22 | 1277.9  | 1357.460 | 99.1     | 101.1      |
| 8192        | 1415.07 | 1300.06 | 1374.3  | 1333    | 1263.51 | 1337.188 | 98.7     | 98.8       |
| 16384       | 1315.44 | 1295.07 | 1318.76 | 1272.08 | 1302.52 | 1300.774 | 93.5     | 92.8       |

## 10 Warmup Iterations

Averaged over 5 runs (`make bench`), 10 warmup iterations, uniform distribution [-1, 1].

| Matrix Size | Run 1   | Run 2   | Run 3   | Run 4   | Run 5   | Avg      | % cuBLAS | % cuBLASLt |
|-------------|---------|---------|---------|---------|---------|----------|----------|------------|
| 1024        | 171.898 | 170.804 | 170.774 | 170.509 | 170.921 | 170.981  | 35.3     | 35.4       |
| 2048        | 927.943 | 894.293 | 902.061 | 901.971 | 902.425 | 905.739  | 73.6     | 73.6       |
| 4096        | 1392.87 | 1426.79 | 1425.55 | 1412.97 | 1408.17 | 1413.270 | 94.0     | 94.1       |
| 8192        | 1459.44 | 1545.61 | 1485.22 | 1555.6  | 1547.09 | 1518.592 | 99.8     | 98.6       |
| 16384       | 1293.22 | 1208.73 | 1060.28 | 1189.75 | 1308.63 | 1212.122 | 84.2     | 84.6       |

### Run 1 — Sample Output
```
Shape: 1024 * 1024 * 1024
Allocated device memory
Initialized device memory
Computed reference GEMM + Residual + Partial RMSNorm on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 220.003 W min 220.003 W max 220.003 W (1 samples)
Temp: avg 45 C min 45 C max 45 C (1 samples)
Throttle: none
Average Runtime: 12.4928 us
Average Throughput: 171.898 TFLOP/s
Check Correctness: GEMM + Residual + Partial Norm
abs mean:      12.2336
abs max:            90
err mean:  7.49735e-06
err max:          0.25
Check Correctness: RMS Squared Sums
abs mean:      58206.3
abs max:       79091.5
err mean:    0.0425129
err max:       0.09375

Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Computed reference GEMM + Residual + Partial RMSNorm on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 250.163 W min 250.163 W max 250.163 W (1 samples)
Temp: avg 45 C min 45 C max 45 C (1 samples)
Throttle: none
Average Runtime: 18.5139 us
Average Throughput: 927.943 TFLOP/s
Check Correctness: GEMM + Residual + Partial Norm
abs mean:      17.2217
abs max:           131
err mean:  2.03588e-05
err max:           0.5
Check Correctness: RMS Squared Sums
abs mean:       116441
abs max:        160563
err mean:     0.187199
err max:      0.359375

Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
Computed reference GEMM + Residual + Partial RMSNorm on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (7 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (7 samples)
Power: avg 264.685 W min 264.685 W max 264.685 W (7 samples)
Temp: avg 47 C min 47 C max 47 C (7 samples)
Throttle: none
Average Runtime: 98.673 us
Average Throughput: 1392.87 TFLOP/s
Check Correctness: GEMM + Residual + Partial Norm
abs mean:      24.3124
abs max:           194
err mean:  6.44053e-05
err max:           0.5
Check Correctness: RMS Squared Sums
abs mean:       233048
abs max:        315752
err mean:     0.814703
err max:       1.40625

Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
Computed reference GEMM + Residual + Partial RMSNorm on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 81 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (74 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (74 samples)
Power: avg 389.74 W min 375.13 W max 406.929 W (74 samples)
Temp: avg 49.8378 C min 48 C max 52 C (74 samples)
Throttle: none
Average Runtime: 753.38 us
Average Throughput: 1459.44 TFLOP/s
Check Correctness: GEMM + Residual + Partial Norm
abs mean:      34.4194
abs max:           274
err mean:  0.000196732
err max:             1
Check Correctness: RMS Squared Sums
abs mean:       465939
abs max:        667530
err mean:      3.46043
err max:        5.9375

Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
Computed reference GEMM + Residual + Partial RMSNorm on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 701 J
SM Clock: avg 1303.84 MHz min 1012 MHz max 1965 MHz (689 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (689 samples)
Power: avg 596.263 W min 378.098 W max 810.194 W (689 samples)
Temp: avg 57.701 C min 49 C max 60 C (689 samples)
Throttle: SwPowerCap
Average Runtime: 6801.72 us
Average Throughput: 1293.22 TFLOP/s
Check Correctness: GEMM + Residual + Partial Norm
abs mean:      48.7855
abs max:           422
err mean:  0.000589715
err max:             2
Check Correctness: RMS Squared Sums
abs mean:       931970
abs max:   1.32439e+06
err mean:      14.4854
err max:        25.625
```

### Run 2 — Sample Output
```
Shape: 1024 * 1024 * 1024
Allocated device memory
Initialized device memory
Computed reference GEMM + Residual + Partial RMSNorm on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 25 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 245.435 W min 245.435 W max 245.435 W (1 samples)
Temp: avg 35 C min 35 C max 35 C (1 samples)
Throttle: none
Average Runtime: 12.5728 us
Average Throughput: 170.804 TFLOP/s
Check Correctness: GEMM + Residual + Partial Norm
abs mean:      12.2336
abs max:            90
err mean:  7.49735e-06
err max:          0.25
Check Correctness: RMS Squared Sums
abs mean:      58206.3
abs max:       79091.5
err mean:    0.0425129
err max:       0.09375

Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Computed reference GEMM + Residual + Partial RMSNorm on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 247.925 W min 247.925 W max 247.925 W (1 samples)
Temp: avg 35 C min 35 C max 35 C (1 samples)
Throttle: none
Average Runtime: 19.2106 us
Average Throughput: 894.293 TFLOP/s
Check Correctness: GEMM + Residual + Partial Norm
abs mean:      17.2217
abs max:           131
err mean:  2.03588e-05
err max:           0.5
Check Correctness: RMS Squared Sums
abs mean:       116441
abs max:        160563
err mean:     0.187199
err max:      0.359375

Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
Computed reference GEMM + Residual + Partial RMSNorm on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (4 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (4 samples)
Power: avg 256.435 W min 256.435 W max 256.435 W (4 samples)
Temp: avg 36 C min 36 C max 36 C (4 samples)
Throttle: none
Average Runtime: 96.3277 us
Average Throughput: 1426.79 TFLOP/s
Check Correctness: GEMM + Residual + Partial Norm
abs mean:      24.3124
abs max:           194
err mean:  6.44053e-05
err max:           0.5
Check Correctness: RMS Squared Sums
abs mean:       233048
abs max:        315752
err mean:     0.814703
err max:       1.40625

Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
Computed reference GEMM + Residual + Partial RMSNorm on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 38 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (71 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (71 samples)
Power: avg 365.064 W min 365.064 W max 365.064 W (71 samples)
Temp: avg 38 C min 38 C max 38 C (71 samples)
Throttle: none
Average Runtime: 711.375 us
Average Throughput: 1545.61 TFLOP/s
Check Correctness: GEMM + Residual + Partial Norm
abs mean:      34.4194
abs max:           274
err mean:  0.000196732
err max:             1
Check Correctness: RMS Squared Sums
abs mean:       465939
abs max:        667530
err mean:      3.46043
err max:        5.9375

Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
Computed reference GEMM + Residual + Partial RMSNorm on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 796 J
SM Clock: avg 1216.73 MHz min 960 MHz max 1965 MHz (732 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (732 samples)
Power: avg 605.49 W min 369.139 W max 862.812 W (732 samples)
Temp: avg 46.2773 C min 39 C max 49 C (732 samples)
Throttle: SwPowerCap
Average Runtime: 7277.15 us
Average Throughput: 1208.73 TFLOP/s
Check Correctness: GEMM + Residual + Partial Norm
abs mean:      48.7855
abs max:           422
err mean:  0.000589715
err max:             2
Check Correctness: RMS Squared Sums
abs mean:       931970
abs max:   1.32439e+06
err mean:      14.4854
err max:        25.625
```

### Run 3 — Sample Output
```
Shape: 1024 * 1024 * 1024
Allocated device memory
Initialized device memory
Computed reference GEMM + Residual + Partial RMSNorm on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 248.318 W min 248.318 W max 248.318 W (1 samples)
Temp: avg 35 C min 35 C max 35 C (1 samples)
Throttle: none
Average Runtime: 12.575 us
Average Throughput: 170.774 TFLOP/s
Check Correctness: GEMM + Residual + Partial Norm
abs mean:      12.2336
abs max:            90
err mean:  7.49735e-06
err max:          0.25
Check Correctness: RMS Squared Sums
abs mean:      58206.3
abs max:       79091.5
err mean:    0.0425129
err max:       0.09375

Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Computed reference GEMM + Residual + Partial RMSNorm on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 26 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 251.084 W min 251.084 W max 251.084 W (1 samples)
Temp: avg 35 C min 35 C max 35 C (1 samples)
Throttle: none
Average Runtime: 19.0451 us
Average Throughput: 902.061 TFLOP/s
Check Correctness: GEMM + Residual + Partial Norm
abs mean:      17.2217
abs max:           131
err mean:  2.03588e-05
err max:           0.5
Check Correctness: RMS Squared Sums
abs mean:       116441
abs max:        160563
err mean:     0.187199
err max:      0.359375

Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
Computed reference GEMM + Residual + Partial RMSNorm on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (8 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (8 samples)
Power: avg 258.921 W min 258.921 W max 258.921 W (8 samples)
Temp: avg 35 C min 35 C max 35 C (8 samples)
Throttle: none
Average Runtime: 96.4109 us
Average Throughput: 1425.55 TFLOP/s
Check Correctness: GEMM + Residual + Partial Norm
abs mean:      24.3124
abs max:           194
err mean:  6.44053e-05
err max:           0.5
Check Correctness: RMS Squared Sums
abs mean:       233048
abs max:        315752
err mean:     0.814703
err max:       1.40625

Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
Computed reference GEMM + Residual + Partial RMSNorm on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 36 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (68 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (68 samples)
Power: avg 382.582 W min 368.85 W max 411.295 W (68 samples)
Temp: avg 38 C min 38 C max 38 C (68 samples)
Throttle: none
Average Runtime: 740.303 us
Average Throughput: 1485.22 TFLOP/s
Check Correctness: GEMM + Residual + Partial Norm
abs mean:      34.4194
abs max:           274
err mean:  0.000196732
err max:             1
Check Correctness: RMS Squared Sums
abs mean:       465939
abs max:        667530
err mean:      3.46043
err max:        5.9375

Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
Computed reference GEMM + Residual + Partial RMSNorm on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 872 J
SM Clock: avg 1060.49 MHz min 832 MHz max 1965 MHz (810 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (810 samples)
Power: avg 636.958 W min 372.566 W max 876.428 W (810 samples)
Temp: avg 45.8432 C min 38 C max 49 C (810 samples)
Throttle: SwPowerCap
Average Runtime: 8296.05 us
Average Throughput: 1060.28 TFLOP/s
Check Correctness: GEMM + Residual + Partial Norm
abs mean:      48.7855
abs max:           422
err mean:  0.000589715
err max:             2
Check Correctness: RMS Squared Sums
abs mean:       931970
abs max:   1.32439e+06
err mean:      14.4854
err max:        25.625
```

### Run 4 — Sample Output
```
Shape: 1024 * 1024 * 1024
Allocated device memory
Initialized device memory
Computed reference GEMM + Residual + Partial RMSNorm on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 222.626 W min 222.626 W max 222.626 W (1 samples)
Temp: avg 30 C min 30 C max 30 C (1 samples)
Throttle: none
Average Runtime: 12.5946 us
Average Throughput: 170.509 TFLOP/s
Check Correctness: GEMM + Residual + Partial Norm
abs mean:      12.2336
abs max:            90
err mean:  7.49735e-06
err max:          0.25
Check Correctness: RMS Squared Sums
abs mean:      58206.3
abs max:       79091.5
err mean:    0.0425129
err max:       0.09375

Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Computed reference GEMM + Residual + Partial RMSNorm on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 250.281 W min 250.281 W max 250.281 W (1 samples)
Temp: avg 31 C min 31 C max 31 C (1 samples)
Throttle: none
Average Runtime: 19.047 us
Average Throughput: 901.971 TFLOP/s
Check Correctness: GEMM + Residual + Partial Norm
abs mean:      17.2217
abs max:           131
err mean:  2.03588e-05
err max:           0.5
Check Correctness: RMS Squared Sums
abs mean:       116441
abs max:        160563
err mean:     0.187199
err max:      0.359375

Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
Computed reference GEMM + Residual + Partial RMSNorm on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 39 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (8 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (8 samples)
Power: avg 264.087 W min 264.087 W max 264.087 W (8 samples)
Temp: avg 32 C min 32 C max 32 C (8 samples)
Throttle: none
Average Runtime: 97.2698 us
Average Throughput: 1412.97 TFLOP/s
Check Correctness: GEMM + Residual + Partial Norm
abs mean:      24.3124
abs max:           194
err mean:  6.44053e-05
err max:           0.5
Check Correctness: RMS Squared Sums
abs mean:       233048
abs max:        315752
err mean:     0.814703
err max:       1.40625

Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
Computed reference GEMM + Residual + Partial RMSNorm on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 63 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (68 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (68 samples)
Power: avg 372.872 W min 372.872 W max 372.872 W (68 samples)
Temp: avg 34 C min 34 C max 34 C (68 samples)
Throttle: none
Average Runtime: 706.809 us
Average Throughput: 1555.6 TFLOP/s
Check Correctness: GEMM + Residual + Partial Norm
abs mean:      34.4194
abs max:           274
err mean:  0.000196732
err max:             1
Check Correctness: RMS Squared Sums
abs mean:       465939
abs max:        667530
err mean:      3.46043
err max:        5.9375

Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
Computed reference GEMM + Residual + Partial RMSNorm on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 799 J
SM Clock: avg 1183.83 MHz min 930 MHz max 1965 MHz (746 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (746 samples)
Power: avg 616.95 W min 377.297 W max 855.382 W (746 samples)
Temp: avg 41.8003 C min 35 C max 45 C (746 samples)
Throttle: SwPowerCap
Average Runtime: 7393.25 us
Average Throughput: 1189.75 TFLOP/s
Check Correctness: GEMM + Residual + Partial Norm
abs mean:      48.7855
abs max:           422
err mean:  0.000589715
err max:             2
Check Correctness: RMS Squared Sums
abs mean:       931970
abs max:   1.32439e+06
err mean:      14.4854
err max:        25.625
```

### Run 5 — Sample Output
```
Shape: 1024 * 1024 * 1024
Allocated device memory
Initialized device memory
Computed reference GEMM + Residual + Partial RMSNorm on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 245.847 W min 245.847 W max 245.847 W (1 samples)
Temp: avg 30 C min 30 C max 30 C (1 samples)
Throttle: none
Average Runtime: 12.5642 us
Average Throughput: 170.921 TFLOP/s
Check Correctness: GEMM + Residual + Partial Norm
abs mean:      12.2336
abs max:            90
err mean:  7.49735e-06
err max:          0.25
Check Correctness: RMS Squared Sums
abs mean:      58206.3
abs max:       79091.5
err mean:    0.0425129
err max:       0.09375

Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Computed reference GEMM + Residual + Partial RMSNorm on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 249.501 W min 249.501 W max 249.501 W (1 samples)
Temp: avg 30 C min 30 C max 30 C (1 samples)
Throttle: none
Average Runtime: 19.0374 us
Average Throughput: 902.425 TFLOP/s
Check Correctness: GEMM + Residual + Partial Norm
abs mean:      17.2217
abs max:           131
err mean:  2.03588e-05
err max:           0.5
Check Correctness: RMS Squared Sums
abs mean:       116441
abs max:        160563
err mean:     0.187199
err max:      0.359375

Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
Computed reference GEMM + Residual + Partial RMSNorm on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 34 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (2 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (2 samples)
Power: avg 261.198 W min 261.198 W max 261.198 W (2 samples)
Temp: avg 31 C min 31 C max 31 C (2 samples)
Throttle: none
Average Runtime: 97.6013 us
Average Throughput: 1408.17 TFLOP/s
Check Correctness: GEMM + Residual + Partial Norm
abs mean:      24.3124
abs max:           194
err mean:  6.44053e-05
err max:           0.5
Check Correctness: RMS Squared Sums
abs mean:       233048
abs max:        315752
err mean:     0.814703
err max:       1.40625

Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
Computed reference GEMM + Residual + Partial RMSNorm on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 86 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (51 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (51 samples)
Power: avg 369.478 W min 369.478 W max 369.478 W (51 samples)
Temp: avg 33 C min 33 C max 33 C (51 samples)
Throttle: none
Average Runtime: 710.699 us
Average Throughput: 1547.09 TFLOP/s
Check Correctness: GEMM + Residual + Partial Norm
abs mean:      34.4194
abs max:           274
err mean:  0.000196732
err max:             1
Check Correctness: RMS Squared Sums
abs mean:       465939
abs max:        667530
err mean:      3.46043
err max:        5.9375

Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
Computed reference GEMM + Residual + Partial RMSNorm on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 680 J
SM Clock: avg 1261.83 MHz min 930 MHz max 1965 MHz (513 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (513 samples)
Power: avg 572.817 W min 372.547 W max 810.431 W (513 samples)
Temp: avg 41.8635 C min 34 C max 45 C (513 samples)
Throttle: SwPowerCap
Average Runtime: 6721.61 us
Average Throughput: 1308.63 TFLOP/s
Check Correctness: GEMM + Residual + Partial Norm
abs mean:      48.7855
abs max:           422
err mean:  0.000589715
err max:             2
Check Correctness: RMS Squared Sums
abs mean:       931970
abs max:   1.32439e+06
err mean:      14.4854
err max:        25.625
```

---

## 500 Warmup Iterations

Averaged over 5 runs (`make bench`), 500 warmup iterations, uniform distribution [-1, 1].

| Matrix Size | Run 1   | Run 2   | Run 3   | Run 4   | Run 5   | Avg      | % cuBLAS | % cuBLASLt |
|-------------|---------|---------|---------|---------|---------|----------|----------|------------|
| 1024        | 169.827 | 170.223 | 170.357 | 171.192 | 170.917 | 170.503  | 34.9     | 35.0       |
| 2048        | 912.301 | 916.24  | 907.382 | 916.271 | 917.32  | 913.903  | 72.4     | 73.1       |
| 4096        | 1348.79 | 1321.16 | 1427.23 | 1412.22 | 1277.9  | 1357.460 | 99.1     | 101.1      |
| 8192        | 1415.07 | 1300.06 | 1374.3  | 1333    | 1263.51 | 1337.188 | 98.7     | 98.8       |
| 16384       | 1315.44 | 1295.07 | 1318.76 | 1272.08 | 1302.52 | 1300.774 | 93.5     | 92.8       |

### Run 1 — Sample Output
```
Shape: 1024 * 1024 * 1024
Allocated device memory
Initialized device memory
Computed reference GEMM + Residual + Partial RMSNorm on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 197.385 W min 197.385 W max 197.385 W (1 samples)
Temp: avg 29 C min 29 C max 29 C (1 samples)
Throttle: none
Average Runtime: 12.6451 us
Average Throughput: 169.827 TFLOP/s
Check Correctness: GEMM + Residual + Partial Norm
abs mean:      12.2336
abs max:            90
err mean:  7.49735e-06
err max:          0.25
Check Correctness: RMS Squared Sums
abs mean:      58206.3
abs max:       79091.5
err mean:    0.0425129
err max:       0.09375

Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Computed reference GEMM + Residual + Partial RMSNorm on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (6 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (6 samples)
Power: avg 199.723 W min 199.723 W max 199.723 W (6 samples)
Temp: avg 29 C min 29 C max 29 C (6 samples)
Throttle: none
Average Runtime: 18.8314 us
Average Throughput: 912.301 TFLOP/s
Check Correctness: GEMM + Residual + Partial Norm
abs mean:      17.2217
abs max:           131
err mean:  2.03588e-05
err max:           0.5
Check Correctness: RMS Squared Sums
abs mean:       116441
abs max:        160563
err mean:     0.187199
err max:      0.359375

Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
Computed reference GEMM + Residual + Partial RMSNorm on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 45 J
SM Clock: avg 1962.33 MHz min 1957 MHz max 1965 MHz (33 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (33 samples)
Power: avg 230.052 W min 222.498 W max 247.425 W (33 samples)
Temp: avg 32.1818 C min 30 C max 38 C (33 samples)
Throttle: none
Average Runtime: 101.898 us
Average Throughput: 1348.79 TFLOP/s
Check Correctness: GEMM + Residual + Partial Norm
abs mean:      24.3124
abs max:           194
err mean:  6.44053e-05
err max:           0.5
Check Correctness: RMS Squared Sums
abs mean:       233048
abs max:        315752
err mean:     0.814703
err max:       1.40625

Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
Computed reference GEMM + Residual + Partial RMSNorm on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 394 J
SM Clock: avg 1428.72 MHz min 1335 MHz max 1965 MHz (298 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (298 samples)
Power: avg 443.848 W min 295.593 W max 563.406 W (298 samples)
Temp: avg 40.9195 C min 30 C max 44 C (298 samples)
Throttle: SwPowerCap
Average Runtime: 777.001 us
Average Throughput: 1415.07 TFLOP/s
Check Correctness: GEMM + Residual + Partial Norm
abs mean:      34.4194
abs max:           274
err mean:  0.000196732
err max:             1
Check Correctness: RMS Squared Sums
abs mean:       465939
abs max:        667530
err mean:      3.46043
err max:        5.9375

Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
Computed reference GEMM + Residual + Partial RMSNorm on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3874 J
SM Clock: avg 1191.29 MHz min 967 MHz max 1965 MHz (2996 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (2996 samples)
Power: avg 909.832 W min 321.542 W max 1004.14 W (2996 samples)
Temp: avg 46.994 C min 33 C max 49 C (2996 samples)
Throttle: SwPowerCap
Average Runtime: 6686.79 us
Average Throughput: 1315.44 TFLOP/s
Check Correctness: GEMM + Residual + Partial Norm
abs mean:      48.7855
abs max:           422
err mean:  0.000589715
err max:             2
Check Correctness: RMS Squared Sums
abs mean:       931970
abs max:   1.32439e+06
err mean:      14.4854
err max:        25.625



✓ App completed. View run at 
https://modal.com/apps/johnfahy05/main/ap-J2TdkmRmzc49mW8SSzLTgA
```

### Run 2 — Sample Output
```
Shape: 1024 * 1024 * 1024
Allocated device memory
Initialized device memory
Computed reference GEMM + Residual + Partial RMSNorm on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 235.941 W min 235.941 W max 235.941 W (1 samples)
Temp: avg 29 C min 29 C max 29 C (1 samples)
Throttle: none
Average Runtime: 12.6157 us
Average Throughput: 170.223 TFLOP/s
Check Correctness: GEMM + Residual + Partial Norm
abs mean:      12.2336
abs max:            90
err mean:  7.49735e-06
err max:          0.25
Check Correctness: RMS Squared Sums
abs mean:      58206.3
abs max:       79091.5
err mean:    0.0425129
err max:       0.09375

Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Computed reference GEMM + Residual + Partial RMSNorm on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (8 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (8 samples)
Power: avg 250.416 W min 249.836 W max 251.383 W (8 samples)
Temp: avg 29 C min 29 C max 29 C (8 samples)
Throttle: none
Average Runtime: 18.7504 us
Average Throughput: 916.24 TFLOP/s
Check Correctness: GEMM + Residual + Partial Norm
abs mean:      17.2217
abs max:           131
err mean:  2.03588e-05
err max:           0.5
Check Correctness: RMS Squared Sums
abs mean:       116441
abs max:        160563
err mean:     0.187199
err max:      0.359375

Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
Computed reference GEMM + Residual + Partial RMSNorm on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 65 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (52 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (52 samples)
Power: avg 273.057 W min 265.434 W max 273.868 W (52 samples)
Temp: avg 30.8077 C min 29 C max 31 C (52 samples)
Throttle: none
Average Runtime: 104.029 us
Average Throughput: 1321.16 TFLOP/s
Check Correctness: GEMM + Residual + Partial Norm
abs mean:      24.3124
abs max:           194
err mean:  6.44053e-05
err max:           0.5
Check Correctness: RMS Squared Sums
abs mean:       233048
abs max:        315752
err mean:     0.814703
err max:       1.40625

Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
Computed reference GEMM + Residual + Partial RMSNorm on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 484 J
SM Clock: avg 1518.02 MHz min 1222 MHz max 1965 MHz (445 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (445 samples)
Power: avg 509.294 W min 367.18 W max 649.216 W (445 samples)
Temp: avg 39.2921 C min 32 C max 43 C (445 samples)
Throttle: SwPowerCap
Average Runtime: 845.742 us
Average Throughput: 1300.06 TFLOP/s
Check Correctness: GEMM + Residual + Partial Norm
abs mean:      34.4194
abs max:           274
err mean:  0.000196732
err max:             1
Check Correctness: RMS Squared Sums
abs mean:       465939
abs max:        667530
err mean:      3.46043
err max:        5.9375

Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
Computed reference GEMM + Residual + Partial RMSNorm on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4083 J
SM Clock: avg 1176.19 MHz min 1080 MHz max 1965 MHz (3750 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (3750 samples)
Power: avg 919.787 W min 372.016 W max 1029.51 W (3750 samples)
Temp: avg 45.7304 C min 33 C max 48 C (3750 samples)
Throttle: SwPowerCap
Average Runtime: 6791.99 us
Average Throughput: 1295.07 TFLOP/s
Check Correctness: GEMM + Residual + Partial Norm
abs mean:      48.7855
abs max:           422
err mean:  0.000589715
err max:             2
Check Correctness: RMS Squared Sums
abs mean:       931970
abs max:   1.32439e+06
err mean:      14.4854
err max:        25.625
```

### Run 3 — Sample Output
```
Shape: 1024 * 1024 * 1024
Allocated device memory
Initialized device memory
Computed reference GEMM + Residual + Partial RMSNorm on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 21 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 205.912 W min 205.912 W max 205.912 W (1 samples)
Temp: avg 31 C min 31 C max 31 C (1 samples)
Throttle: none
Average Runtime: 12.6058 us
Average Throughput: 170.357 TFLOP/s
Check Correctness: GEMM + Residual + Partial Norm
abs mean:      12.2336
abs max:            90
err mean:  7.49735e-06
err max:          0.25
Check Correctness: RMS Squared Sums
abs mean:      58206.3
abs max:       79091.5
err mean:    0.0425129
err max:       0.09375

Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Computed reference GEMM + Residual + Partial RMSNorm on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (5 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (5 samples)
Power: avg 205.744 W min 205.744 W max 205.744 W (5 samples)
Temp: avg 32 C min 32 C max 32 C (5 samples)
Throttle: none
Average Runtime: 18.9334 us
Average Throughput: 907.382 TFLOP/s
Check Correctness: GEMM + Residual + Partial Norm
abs mean:      17.2217
abs max:           131
err mean:  2.03588e-05
err max:           0.5
Check Correctness: RMS Squared Sums
abs mean:       116441
abs max:        160563
err mean:     0.187199
err max:      0.359375

Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
Computed reference GEMM + Residual + Partial RMSNorm on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 36 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (35 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (35 samples)
Power: avg 231.041 W min 231.041 W max 231.041 W (35 samples)
Temp: avg 33 C min 33 C max 33 C (35 samples)
Throttle: none
Average Runtime: 96.2979 us
Average Throughput: 1427.23 TFLOP/s
Check Correctness: GEMM + Residual + Partial Norm
abs mean:      24.3124
abs max:           194
err mean:  6.44053e-05
err max:           0.5
Check Correctness: RMS Squared Sums
abs mean:       233048
abs max:        315752
err mean:     0.814703
err max:       1.40625

Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
Computed reference GEMM + Residual + Partial RMSNorm on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 476 J
SM Clock: avg 1498.51 MHz min 1230 MHz max 1965 MHz (321 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (321 samples)
Power: avg 474.527 W min 326.634 W max 618.893 W (321 samples)
Temp: avg 42.7414 C min 35 C max 46 C (321 samples)
Throttle: SwPowerCap
Average Runtime: 800.051 us
Average Throughput: 1374.3 TFLOP/s
Check Correctness: GEMM + Residual + Partial Norm
abs mean:      34.4194
abs max:           274
err mean:  0.000196732
err max:             1
Check Correctness: RMS Squared Sums
abs mean:       465939
abs max:        667530
err mean:      3.46043
err max:        5.9375

Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
Computed reference GEMM + Residual + Partial RMSNorm on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 3954 J
SM Clock: avg 1170.82 MHz min 1072 MHz max 1965 MHz (3230 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (3230 samples)
Power: avg 909.044 W min 328.716 W max 1014.32 W (3230 samples)
Temp: avg 48.291 C min 36 C max 50 C (3230 samples)
Throttle: SwPowerCap
Average Runtime: 6669.97 us
Average Throughput: 1318.76 TFLOP/s
Check Correctness: GEMM + Residual + Partial Norm
abs mean:      48.7855
abs max:           422
err mean:  0.000589715
err max:             2
Check Correctness: RMS Squared Sums
abs mean:       931970
abs max:   1.32439e+06
err mean:      14.4854
err max:        25.625
```

### Run 4 — Sample Output
```
Shape: 1024 * 1024 * 1024
Allocated device memory
Initialized device memory
Computed reference GEMM + Residual + Partial RMSNorm on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 26 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 245.762 W min 245.762 W max 245.762 W (1 samples)
Temp: avg 30 C min 30 C max 30 C (1 samples)
Throttle: none
Average Runtime: 12.5443 us
Average Throughput: 171.192 TFLOP/s
Check Correctness: GEMM + Residual + Partial Norm
abs mean:      12.2336
abs max:            90
err mean:  7.49735e-06
err max:          0.25
Check Correctness: RMS Squared Sums
abs mean:      58206.3
abs max:       79091.5
err mean:    0.0425129
err max:       0.09375

Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Computed reference GEMM + Residual + Partial RMSNorm on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 249.623 W min 249.623 W max 249.623 W (1 samples)
Temp: avg 30 C min 30 C max 30 C (1 samples)
Throttle: none
Average Runtime: 18.7498 us
Average Throughput: 916.271 TFLOP/s
Check Correctness: GEMM + Residual + Partial Norm
abs mean:      17.2217
abs max:           131
err mean:  2.03588e-05
err max:           0.5
Check Correctness: RMS Squared Sums
abs mean:       116441
abs max:        160563
err mean:     0.187199
err max:      0.359375

Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
Computed reference GEMM + Residual + Partial RMSNorm on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 37 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (29 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (29 samples)
Power: avg 272.215 W min 272.215 W max 272.215 W (29 samples)
Temp: avg 31 C min 31 C max 31 C (29 samples)
Throttle: none
Average Runtime: 97.321 us
Average Throughput: 1412.22 TFLOP/s
Check Correctness: GEMM + Residual + Partial Norm
abs mean:      24.3124
abs max:           194
err mean:  6.44053e-05
err max:           0.5
Check Correctness: RMS Squared Sums
abs mean:       233048
abs max:        315752
err mean:     0.814703
err max:       1.40625

Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
Computed reference GEMM + Residual + Partial RMSNorm on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 490 J
SM Clock: avg 1427.03 MHz min 1267 MHz max 1965 MHz (402 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (402 samples)
Power: avg 517.256 W min 365.802 W max 648.218 W (402 samples)
Temp: avg 40.4726 C min 33 C max 44 C (402 samples)
Throttle: SwPowerCap
Average Runtime: 824.842 us
Average Throughput: 1333 TFLOP/s
Check Correctness: GEMM + Residual + Partial Norm
abs mean:      34.4194
abs max:           274
err mean:  0.000196732
err max:             1
Check Correctness: RMS Squared Sums
abs mean:       465939
abs max:        667530
err mean:      3.46043
err max:        5.9375

Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
Computed reference GEMM + Residual + Partial RMSNorm on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4154 J
SM Clock: avg 1106.44 MHz min 960 MHz max 1965 MHz (3825 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (3825 samples)
Power: avg 920.455 W min 355.935 W max 1029.01 W (3825 samples)
Temp: avg 46.1281 C min 33 C max 48 C (3825 samples)
Throttle: SwPowerCap
Average Runtime: 6914.75 us
Average Throughput: 1272.08 TFLOP/s
Check Correctness: GEMM + Residual + Partial Norm
abs mean:      48.7855
abs max:           422
err mean:  0.000589715
err max:             2
Check Correctness: RMS Squared Sums
abs mean:       931970
abs max:   1.32439e+06
err mean:      14.4854
err max:        25.625
```

### Run 5 — Sample Output
```
Shape: 1024 * 1024 * 1024
Allocated device memory
Initialized device memory
Computed reference GEMM + Residual + Partial RMSNorm on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (3 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (3 samples)
Power: avg 253.248 W min 253.248 W max 253.248 W (3 samples)
Temp: avg 35 C min 35 C max 35 C (3 samples)
Throttle: none
Average Runtime: 12.5645 us
Average Throughput: 170.917 TFLOP/s
Check Correctness: GEMM + Residual + Partial Norm
abs mean:      12.2336
abs max:            90
err mean:  7.49735e-06
err max:          0.25
Check Correctness: RMS Squared Sums
abs mean:      58206.3
abs max:       79091.5
err mean:    0.0425129
err max:       0.09375

Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Computed reference GEMM + Residual + Partial RMSNorm on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (6 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (6 samples)
Power: avg 257.406 W min 257.406 W max 257.406 W (6 samples)
Temp: avg 35 C min 35 C max 35 C (6 samples)
Throttle: none
Average Runtime: 18.7283 us
Average Throughput: 917.32 TFLOP/s
Check Correctness: GEMM + Residual + Partial Norm
abs mean:      17.2217
abs max:           131
err mean:  2.03588e-05
err max:           0.5
Check Correctness: RMS Squared Sums
abs mean:       116441
abs max:        160563
err mean:     0.187199
err max:      0.359375

Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
Computed reference GEMM + Residual + Partial RMSNorm on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 67 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (42 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (42 samples)
Power: avg 281.242 W min 281.242 W max 281.242 W (42 samples)
Temp: avg 36 C min 36 C max 36 C (42 samples)
Throttle: none
Average Runtime: 107.551 us
Average Throughput: 1277.9 TFLOP/s
Check Correctness: GEMM + Residual + Partial Norm
abs mean:      24.3124
abs max:           194
err mean:  6.44053e-05
err max:           0.5
Check Correctness: RMS Squared Sums
abs mean:       233048
abs max:        315752
err mean:     0.814703
err max:       1.40625

Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
Computed reference GEMM + Residual + Partial RMSNorm on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 499 J
SM Clock: avg 1403.06 MHz min 1020 MHz max 1965 MHz (426 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (426 samples)
Power: avg 507.333 W min 374.834 W max 689.995 W (426 samples)
Temp: avg 44.5516 C min 38 C max 49 C (426 samples)
Throttle: SwPowerCap
Average Runtime: 870.206 us
Average Throughput: 1263.51 TFLOP/s
Check Correctness: GEMM + Residual + Partial Norm
abs mean:      34.4194
abs max:           274
err mean:  0.000196732
err max:             1
Check Correctness: RMS Squared Sums
abs mean:       465939
abs max:        667530
err mean:      3.46043
err max:        5.9375

Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
Computed reference GEMM + Residual + Partial RMSNorm on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 4134 J
SM Clock: avg 1150.96 MHz min 1012 MHz max 1965 MHz (3806 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (3806 samples)
Power: avg 917.848 W min 379.618 W max 1020.69 W (3806 samples)
Temp: avg 51.623 C min 38 C max 55 C (3806 samples)
Throttle: SwPowerCap
Average Runtime: 6753.14 us
Average Throughput: 1302.52 TFLOP/s
Check Correctness: GEMM + Residual + Partial Norm
abs mean:      48.7855
abs max:           422
err mean:  0.000589715
err max:             2
Check Correctness: RMS Squared Sums
abs mean:       931970
abs max:   1.32439e+06
err mean:      14.4854
err max:        25.625
```
