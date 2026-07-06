# cuBLASLt NVFP4 Baseline

## Overview

Per-run throughput (TFLOPS), all `make bench` invocations.

### 10 Warmup Iterations

| Matrix Size | Run 1   | Run 2   | Run 3   | Run 4   | Run 5   | Avg      |
|-------------|---------|---------|---------|---------|---------|----------|
| 1024        | 359.833 | 587.129 | 244.923 | 281.391 | 336.621 | 361.979  |
| 2048        | 2353.87 | 2332.09 | 2413.12 | 2451.91 | 2448.89 | 2399.976 |
| 4096        | 5021.59 | 4952.23 | 4967.98 | 4967.18 | 4959.43 | 4973.682 |
| 8192        | 6150.22 | 6011.63 | 6156.96 | 6029.43 | 6067.56 | 6083.160 |
| 16384       | 6134.61 | 6200.61 | 5934.00 | 5790.63 | 5811.78 | 5974.326 |

### 500 Warmup Iterations

| Matrix Size | Run 1   | Run 2   | Run 3   | Run 4   | Run 5   | Avg      |
|-------------|---------|---------|---------|---------|---------|----------|
| 1024        | 303.619 | 338.968 | 420.561 | 318.444 | 495.232 | 375.365  |
| 2048        | 2459.21 | 2548.88 | 2499.40 | 2453.59 | 2442.21 | 2480.658 |
| 4096        | 5048.09 | 4992.87 | 5032.48 | 4961.72 | 5023.41 | 5011.714 |
| 8192        | 5717.08 | 5348.86 | 5241.27 | 5459.58 | 5021.70 | 5357.698 |
| 16384       | 5719.87 | 5406.65 | 5482.32 | 5445.87 | 5376.77 | 5486.296 |

## 10 Warmup Iterations

Averaged over 5 runs (`make bench`), 10 warmup iterations, uniform distribution [-1, 1].

| Matrix Size | Run 1   | Run 2   | Run 3   | Run 4   | Run 5   | Avg      |
|-------------|---------|---------|---------|---------|---------|----------|
| 1024        | 359.833 | 587.129 | 244.923 | 281.391 | 336.621 | 361.979  |
| 2048        | 2353.87 | 2332.09 | 2413.12 | 2451.91 | 2448.89 | 2399.976 |
| 4096        | 5021.59 | 4952.23 | 4967.98 | 4967.18 | 4959.43 | 4973.682 |
| 8192        | 6150.22 | 6011.63 | 6156.96 | 6029.43 | 6067.56 | 6083.160 |
| 16384       | 6134.61 | 6200.61 | 5934.00 | 5790.63 | 5811.78 | 5974.326 |

### Run 1 — Sample Output
```
Shape: 1024 * 1024 * 1024
Allocated device memory
Initialized device memory
Quantized inputs
Computed reference GEMM on device
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 0 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 181.795 W min 181.795 W max 181.795 W (1 samples)
[warmup] Temp: avg 29 C min 29 C max 29 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 181.795 W min 181.795 W max 181.795 W (1 samples)
[benchmark] Temp: avg 29 C min 29 C max 29 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 5.968 us
Average Throughput: 359.833 TFLOPs
abs mean:      8.68347
abs max:         53.75
err mean:  2.38419e-07
err max:         0.125

Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Quantized inputs
Computed reference GEMM on device
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 0 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (2 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (2 samples)
[warmup] Power: avg 196.716 W min 196.716 W max 196.716 W (2 samples)
[warmup] Temp: avg 29 C min 29 C max 29 C (2 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 196.716 W min 196.716 W max 196.716 W (1 samples)
[benchmark] Temp: avg 29 C min 29 C max 29 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 7.29856 us
Average Throughput: 2353.87 TFLOPs
abs mean:      12.2792
abs max:          81.5
err mean:            0
err max:             0

Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
Quantized inputs
Computed reference GEMM on device
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 0 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 219.418 W min 219.418 W max 219.418 W (1 samples)
[warmup] Temp: avg 31 C min 31 C max 31 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (2 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (2 samples)
[benchmark] Power: avg 219.418 W min 219.418 W max 219.418 W (2 samples)
[benchmark] Temp: avg 31 C min 31 C max 31 C (2 samples)
[benchmark] Throttle: none
Average Runtime: 27.3696 us
Average Throughput: 5021.59 TFLOPs
abs mean:      17.3713
abs max:           127
err mean:            0
err max:             0

Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
Quantized inputs
Computed reference GEMM on device
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 0 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 370.885 W min 370.885 W max 370.885 W (1 samples)
[warmup] Temp: avg 34 C min 34 C max 34 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (15 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (15 samples)
[benchmark] Power: avg 370.885 W min 370.885 W max 370.885 W (15 samples)
[benchmark] Temp: avg 34 C min 34 C max 34 C (15 samples)
[benchmark] Throttle: none
Average Runtime: 178.776 us
Average Throughput: 6150.22 TFLOPs
abs mean:       24.568
abs max:           192
err mean:            0
err max:             0

Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
Quantized inputs
Computed reference GEMM on device
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 0 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 380.452 W min 380.452 W max 380.452 W (1 samples)
[warmup] Temp: avg 35 C min 35 C max 35 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 94 J
[benchmark] SM Clock: avg 1943.4 MHz min 1425 MHz max 1965 MHz (100 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (100 samples)
[benchmark] Power: avg 397.76 W min 380.452 W max 475.616 W (100 samples)
[benchmark] Temp: avg 34.55 C min 34 C max 43 C (100 samples)
[benchmark] Throttle: SwPowerCap
Average Runtime: 1433.85 us
Average Throughput: 6134.61 TFLOPs
abs mean:      34.7452
abs max:           251
err mean:            0
err max:             0

```

### Run 2 — Sample Output
```
Shape: 1024 * 1024 * 1024
Allocated device memory
Initialized device memory
Quantized inputs
Computed reference GEMM on device
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 25 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 227.454 W min 227.454 W max 227.454 W (1 samples)
[warmup] Temp: avg 31 C min 31 C max 31 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 227.454 W min 227.454 W max 227.454 W (1 samples)
[benchmark] Temp: avg 31 C min 31 C max 31 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 3.6576 us
Average Throughput: 587.129 TFLOPs
abs mean:      8.68347
abs max:         53.75
err mean:  2.38419e-07
err max:         0.125

Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Quantized inputs
Computed reference GEMM on device
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 0 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 246.371 W min 246.371 W max 246.371 W (1 samples)
[warmup] Temp: avg 31 C min 31 C max 31 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 246.371 W min 246.371 W max 246.371 W (1 samples)
[benchmark] Temp: avg 31 C min 31 C max 31 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 7.36672 us
Average Throughput: 2332.09 TFLOPs
abs mean:      12.2792
abs max:          81.5
err mean:            0
err max:             0

Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
Quantized inputs
Computed reference GEMM on device
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 40 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 273.155 W min 273.155 W max 273.155 W (1 samples)
[warmup] Temp: avg 34 C min 34 C max 34 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (3 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (3 samples)
[benchmark] Power: avg 273.155 W min 273.155 W max 273.155 W (3 samples)
[benchmark] Temp: avg 34 C min 34 C max 34 C (3 samples)
[benchmark] Throttle: none
Average Runtime: 27.753 us
Average Throughput: 4952.23 TFLOPs
abs mean:      17.3713
abs max:           127
err mean:            0
err max:             0

Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
Quantized inputs
Computed reference GEMM on device
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 0 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 421.622 W min 421.622 W max 421.622 W (1 samples)
[warmup] Temp: avg 36 C min 36 C max 36 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 50 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (17 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (17 samples)
[benchmark] Power: avg 419.029 W min 418.683 W max 421.622 W (17 samples)
[benchmark] Temp: avg 36 C min 36 C max 36 C (17 samples)
[benchmark] Throttle: none
Average Runtime: 182.897 us
Average Throughput: 6011.63 TFLOPs
abs mean:       24.568
abs max:           192
err mean:            0
err max:             0

Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
Quantized inputs
Computed reference GEMM on device
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 0 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 431.506 W min 431.506 W max 431.506 W (1 samples)
[warmup] Temp: avg 37 C min 37 C max 37 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 189 J
[benchmark] SM Clock: avg 1829.76 MHz min 1432 MHz max 1965 MHz (134 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (134 samples)
[benchmark] Power: avg 455.189 W min 431.506 W max 516.537 W (134 samples)
[benchmark] Temp: avg 38.194 C min 37 C max 42 C (134 samples)
[benchmark] Throttle: none
Average Runtime: 1418.58 us
Average Throughput: 6200.61 TFLOPs
abs mean:      34.7452
abs max:           251
err mean:            0
err max:             0



```

### Run 3 — Sample Output
```
Shape: 1024 * 1024 * 1024
Allocated device memory
Initialized device memory
Quantized inputs
Computed reference GEMM on device
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 0 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 194.668 W min 194.668 W max 194.668 W (1 samples)
[warmup] Temp: avg 32 C min 32 C max 32 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: (no samples)
[benchmark] Mem Clock: (no samples)
[benchmark] Power: (no samples)
[benchmark] Temp: (no samples)
[benchmark] Throttle: none
Average Runtime: 8.768 us
Average Throughput: 244.923 TFLOPs
abs mean:      8.68347
abs max:         53.75
err mean:  2.38419e-07
err max:         0.125

Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Quantized inputs
Computed reference GEMM on device
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 0 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 214.503 W min 214.503 W max 214.503 W (1 samples)
[warmup] Temp: avg 32 C min 32 C max 32 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 214.503 W min 214.503 W max 214.503 W (1 samples)
[benchmark] Temp: avg 32 C min 32 C max 32 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 7.11936 us
Average Throughput: 2413.12 TFLOPs
abs mean:      12.2792
abs max:          81.5
err mean:            0
err max:             0

Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
Quantized inputs
Computed reference GEMM on device
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 0 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 241.637 W min 241.637 W max 241.637 W (1 samples)
[warmup] Temp: avg 35 C min 35 C max 35 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (2 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (2 samples)
[benchmark] Power: avg 241.637 W min 241.637 W max 241.637 W (2 samples)
[benchmark] Temp: avg 35 C min 35 C max 35 C (2 samples)
[benchmark] Throttle: none
Average Runtime: 27.665 us
Average Throughput: 4967.98 TFLOPs
abs mean:      17.3713
abs max:           127
err mean:            0
err max:             0

Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
Quantized inputs
Computed reference GEMM on device
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 0 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 387.363 W min 387.363 W max 387.363 W (1 samples)
[warmup] Temp: avg 37 C min 37 C max 37 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (14 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (14 samples)
[benchmark] Power: avg 379.66 W min 379.067 W max 387.363 W (14 samples)
[benchmark] Temp: avg 36.0714 C min 36 C max 37 C (14 samples)
[benchmark] Throttle: none
Average Runtime: 178.58 us
Average Throughput: 6156.96 TFLOPs
abs mean:       24.568
abs max:           192
err mean:            0
err max:             0

Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
Quantized inputs
Computed reference GEMM on device
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 0 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 390.515 W min 390.515 W max 390.515 W (1 samples)
[warmup] Temp: avg 38 C min 38 C max 38 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 174 J
[benchmark] SM Clock: avg 1880.87 MHz min 1762 MHz max 1965 MHz (111 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (111 samples)
[benchmark] Power: avg 421.778 W min 390.515 W max 469.382 W (111 samples)
[benchmark] Temp: avg 39.982 C min 38 C max 43 C (111 samples)
[benchmark] Throttle: none
Average Runtime: 1482.32 us
Average Throughput: 5934 TFLOPs
abs mean:      34.7452
abs max:           251
err mean:            0
err max:             0

```

### Run 4 — Sample Output
```
Shape: 1024 * 1024 * 1024
Allocated device memory
Initialized device memory
Quantized inputs
Computed reference GEMM on device
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 0 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 223.623 W min 223.623 W max 223.623 W (1 samples)
[warmup] Temp: avg 37 C min 37 C max 37 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (2 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (2 samples)
[benchmark] Power: avg 223.623 W min 223.623 W max 223.623 W (2 samples)
[benchmark] Temp: avg 37 C min 37 C max 37 C (2 samples)
[benchmark] Throttle: none
Average Runtime: 7.63168 us
Average Throughput: 281.391 TFLOPs
abs mean:      8.68347
abs max:         53.75
err mean:  2.38419e-07
err max:         0.125

Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Quantized inputs
Computed reference GEMM on device
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 0 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (2 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (2 samples)
[warmup] Power: avg 250.43 W min 248.644 W max 252.216 W (2 samples)
[warmup] Temp: avg 37 C min 37 C max 37 C (2 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 252.216 W min 252.216 W max 252.216 W (1 samples)
[benchmark] Temp: avg 37 C min 37 C max 37 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 7.00672 us
Average Throughput: 2451.91 TFLOPs
abs mean:      12.2792
abs max:          81.5
err mean:            0
err max:             0

Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
Quantized inputs
Computed reference GEMM on device
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 0 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (2 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (2 samples)
[warmup] Power: avg 272.345 W min 272.345 W max 272.345 W (2 samples)
[warmup] Temp: avg 39 C min 39 C max 39 C (2 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (3 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (3 samples)
[benchmark] Power: avg 272.345 W min 272.345 W max 272.345 W (3 samples)
[benchmark] Temp: avg 39 C min 39 C max 39 C (3 samples)
[benchmark] Throttle: none
Average Runtime: 27.6694 us
Average Throughput: 4967.18 TFLOPs
abs mean:      17.3713
abs max:           127
err mean:            0
err max:             0

Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
Quantized inputs
Computed reference GEMM on device
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 0 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 423.806 W min 423.806 W max 423.806 W (1 samples)
[warmup] Temp: avg 42 C min 42 C max 42 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (18 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (18 samples)
[benchmark] Power: avg 423.806 W min 423.806 W max 423.806 W (18 samples)
[benchmark] Temp: avg 42 C min 42 C max 42 C (18 samples)
[benchmark] Throttle: none
Average Runtime: 182.357 us
Average Throughput: 6029.43 TFLOPs
abs mean:       24.568
abs max:           192
err mean:            0
err max:             0

Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
Quantized inputs
Computed reference GEMM on device
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 0 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 432.291 W min 432.291 W max 432.291 W (1 samples)
[warmup] Temp: avg 43 C min 43 C max 43 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 90 J
[benchmark] SM Clock: avg 1810.11 MHz min 1237 MHz max 1965 MHz (141 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (141 samples)
[benchmark] Power: avg 460.994 W min 432.291 W max 519.954 W (141 samples)
[benchmark] Temp: avg 48.5887 C min 43 C max 51 C (141 samples)
[benchmark] Throttle: SwPowerCap
Average Runtime: 1519.02 us
Average Throughput: 5790.63 TFLOPs
abs mean:      34.7452
abs max:           251
err mean:            0
err max:             0



```

### Run 5 — Sample Output
```
Shape: 1024 * 1024 * 1024
Allocated device memory
Initialized device memory
Quantized inputs
Computed reference GEMM on device
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 0 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 177.417 W min 177.417 W max 177.417 W (1 samples)
[warmup] Temp: avg 36 C min 36 C max 36 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 177.417 W min 177.417 W max 177.417 W (1 samples)
[benchmark] Temp: avg 36 C min 36 C max 36 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 6.37952 us
Average Throughput: 336.621 TFLOPs
abs mean:      8.68347
abs max:         53.75
err mean:  2.38419e-07
err max:         0.125

Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Quantized inputs
Computed reference GEMM on device
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 0 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 206.654 W min 206.654 W max 206.654 W (1 samples)
[warmup] Temp: avg 36 C min 36 C max 36 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 206.654 W min 206.654 W max 206.654 W (1 samples)
[benchmark] Temp: avg 36 C min 36 C max 36 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 7.01536 us
Average Throughput: 2448.89 TFLOPs
abs mean:      12.2792
abs max:          81.5
err mean:            0
err max:             0

Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
Quantized inputs
Computed reference GEMM on device
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 0 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 231.862 W min 231.862 W max 231.862 W (1 samples)
[warmup] Temp: avg 38 C min 38 C max 38 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (3 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (3 samples)
[benchmark] Power: avg 231.862 W min 231.862 W max 231.862 W (3 samples)
[benchmark] Temp: avg 38 C min 38 C max 38 C (3 samples)
[benchmark] Throttle: none
Average Runtime: 27.7126 us
Average Throughput: 4959.43 TFLOPs
abs mean:      17.3713
abs max:           127
err mean:            0
err max:             0

Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
Quantized inputs
Computed reference GEMM on device
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 0 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 383.598 W min 383.598 W max 383.598 W (1 samples)
[warmup] Temp: avg 41 C min 41 C max 41 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (18 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (18 samples)
[benchmark] Power: avg 383.598 W min 383.598 W max 383.598 W (18 samples)
[benchmark] Temp: avg 41 C min 41 C max 41 C (18 samples)
[benchmark] Throttle: none
Average Runtime: 181.212 us
Average Throughput: 6067.56 TFLOPs
abs mean:       24.568
abs max:           192
err mean:            0
err max:             0

Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
Quantized inputs
Computed reference GEMM on device
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 0 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 393.139 W min 393.139 W max 393.139 W (1 samples)
[warmup] Temp: avg 41 C min 41 C max 41 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 101 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (141 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (141 samples)
[benchmark] Power: avg 415.139 W min 393.139 W max 431.436 W (141 samples)
[benchmark] Temp: avg 45.5957 C min 41 C max 49 C (141 samples)
[benchmark] Throttle: none
Average Runtime: 1513.5 us
Average Throughput: 5811.78 TFLOPs
abs mean:      34.7452
abs max:           251
err mean:            0
err max:             0



```


---

## 500 Warmup Iterations

Averaged over 5 runs (`make bench`), 500 warmup iterations, uniform distribution [-1, 1].

| Matrix Size | Run 1   | Run 2   | Run 3   | Run 4   | Run 5   | Avg      |
|-------------|---------|---------|---------|---------|---------|----------|
| 1024        | 303.619 | 338.968 | 420.561 | 318.444 | 495.232 | 375.365  |
| 2048        | 2459.21 | 2548.88 | 2499.40 | 2453.59 | 2442.21 | 2480.658 |
| 4096        | 5048.09 | 4992.87 | 5032.48 | 4961.72 | 5023.41 | 5011.714 |
| 8192        | 5717.08 | 5348.86 | 5241.27 | 5459.58 | 5021.70 | 5357.698 |
| 16384       | 5719.87 | 5406.65 | 5482.32 | 5445.87 | 5376.77 | 5486.296 |

### Run 1 — Sample Output
```
Shape: 1024 * 1024 * 1024
Allocated device memory
Initialized device memory
Quantized inputs
Computed reference GEMM on device
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 0 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (2 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (2 samples)
[warmup] Power: avg 191.59 W min 191.59 W max 191.59 W (2 samples)
[warmup] Temp: avg 39 C min 39 C max 39 C (2 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 191.59 W min 191.59 W max 191.59 W (1 samples)
[benchmark] Temp: avg 39 C min 39 C max 39 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 7.07296 us
Average Throughput: 303.619 TFLOPs
abs mean:      8.68347
abs max:         53.75
err mean:  2.38419e-07
err max:         0.125

Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Quantized inputs
Computed reference GEMM on device
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 0 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (3 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (3 samples)
[warmup] Power: avg 200.677 W min 200.677 W max 200.677 W (3 samples)
[warmup] Temp: avg 39 C min 39 C max 39 C (3 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 200.677 W min 200.677 W max 200.677 W (1 samples)
[benchmark] Temp: avg 39 C min 39 C max 39 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 6.98592 us
Average Throughput: 2459.21 TFLOPs
abs mean:      12.2792
abs max:          81.5
err mean:            0
err max:             0

Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
Quantized inputs
Computed reference GEMM on device
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 0 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (4 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (4 samples)
[warmup] Power: avg 218.972 W min 218.972 W max 218.972 W (4 samples)
[warmup] Temp: avg 41 C min 41 C max 41 C (4 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (3 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (3 samples)
[benchmark] Power: avg 218.972 W min 218.972 W max 218.972 W (3 samples)
[benchmark] Temp: avg 41 C min 41 C max 41 C (3 samples)
[benchmark] Throttle: none
Average Runtime: 27.2259 us
Average Throughput: 5048.09 TFLOPs
abs mean:      17.3713
abs max:           127
err mean:            0
err max:             0

Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
Quantized inputs
Computed reference GEMM on device
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 0 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (4 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (4 samples)
[warmup] Power: avg 366.291 W min 366.291 W max 366.291 W (4 samples)
[warmup] Temp: avg 44 C min 44 C max 44 C (4 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 84 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (73 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (73 samples)
[benchmark] Power: avg 379.183 W min 366.291 W max 379.546 W (73 samples)
[benchmark] Temp: avg 49.7534 C min 44 C max 50 C (73 samples)
[benchmark] Throttle: none
Average Runtime: 192.32 us
Average Throughput: 5717.08 TFLOPs
abs mean:       24.568
abs max:           192
err mean:            0
err max:             0

Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
Quantized inputs
Computed reference GEMM on device
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 0 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 375.49 W min 375.49 W max 375.49 W (1 samples)
[warmup] Temp: avg 45 C min 45 C max 45 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 909 J
[benchmark] SM Clock: avg 1458.59 MHz min 1297 MHz max 1965 MHz (830 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (830 samples)
[benchmark] Power: avg 651.431 W min 375.49 W max 928.681 W (830 samples)
[benchmark] Temp: avg 54.959 C min 45 C max 57 C (830 samples)
[benchmark] Throttle: SwPowerCap
Average Runtime: 1537.81 us
Average Throughput: 5719.87 TFLOPs
abs mean:      34.7452
abs max:           251
err mean:            0
err max:             0



```

### Run 2 — Sample Output
```
Shape: 1024 * 1024 * 1024
Allocated device memory
Initialized device memory
Quantized inputs
Computed reference GEMM on device
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 0 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 228.53 W min 228.53 W max 228.53 W (1 samples)
[warmup] Temp: avg 37 C min 37 C max 37 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 228.53 W min 228.53 W max 228.53 W (1 samples)
[benchmark] Temp: avg 37 C min 37 C max 37 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 6.33536 us
Average Throughput: 338.968 TFLOPs
abs mean:      8.68347
abs max:         53.75
err mean:  2.38419e-07
err max:         0.125

Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Quantized inputs
Computed reference GEMM on device
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 0 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 241.616 W min 241.616 W max 241.616 W (1 samples)
[warmup] Temp: avg 37 C min 37 C max 37 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 241.616 W min 241.616 W max 241.616 W (1 samples)
[benchmark] Temp: avg 37 C min 37 C max 37 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 6.74016 us
Average Throughput: 2548.88 TFLOPs
abs mean:      12.2792
abs max:          81.5
err mean:            0
err max:             0

Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
Quantized inputs
Computed reference GEMM on device
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 0 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 269.15 W min 269.15 W max 269.15 W (1 samples)
[warmup] Temp: avg 40 C min 40 C max 40 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (3 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (3 samples)
[benchmark] Power: avg 269.15 W min 269.15 W max 269.15 W (3 samples)
[benchmark] Temp: avg 40 C min 40 C max 40 C (3 samples)
[benchmark] Throttle: none
Average Runtime: 27.527 us
Average Throughput: 4992.87 TFLOPs
abs mean:      17.3713
abs max:           127
err mean:            0
err max:             0

Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
Quantized inputs
Computed reference GEMM on device
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 0 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 415.98 W min 415.98 W max 415.98 W (1 samples)
[warmup] Temp: avg 42 C min 42 C max 42 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 94 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (90 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (90 samples)
[benchmark] Power: avg 411.969 W min 411.782 W max 415.98 W (90 samples)
[benchmark] Temp: avg 40.1111 C min 40 C max 42 C (90 samples)
[benchmark] Throttle: none
Average Runtime: 205.56 us
Average Throughput: 5348.86 TFLOPs
abs mean:       24.568
abs max:           192
err mean:            0
err max:             0

Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
Quantized inputs
Computed reference GEMM on device
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 0 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 424.9 W min 424.9 W max 424.9 W (1 samples)
[warmup] Temp: avg 43 C min 43 C max 43 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 891 J
[benchmark] SM Clock: avg 1284.87 MHz min 1132 MHz max 1965 MHz (880 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (880 samples)
[benchmark] Power: avg 677.599 W min 424.9 W max 958.106 W (880 samples)
[benchmark] Temp: avg 51.267 C min 43 C max 54 C (880 samples)
[benchmark] Throttle: SwPowerCap
Average Runtime: 1626.9 us
Average Throughput: 5406.65 TFLOPs
abs mean:      34.7452
abs max:           251
err mean:            0
err max:             0



```

### Run 3 — Sample Output
```
Shape: 1024 * 1024 * 1024
Allocated device memory
Initialized device memory
Quantized inputs
Computed reference GEMM on device
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 0 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 244.409 W min 244.409 W max 244.409 W (1 samples)
[warmup] Temp: avg 28 C min 28 C max 28 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 245.449 W min 245.449 W max 245.449 W (1 samples)
[benchmark] Temp: avg 28 C min 28 C max 28 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 5.10624 us
Average Throughput: 420.561 TFLOPs
abs mean:      8.68347
abs max:         53.75
err mean:  2.38419e-07
err max:         0.125

Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Quantized inputs
Computed reference GEMM on device
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 0 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 245.774 W min 245.774 W max 245.774 W (1 samples)
[warmup] Temp: avg 28 C min 28 C max 28 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 245.774 W min 245.774 W max 245.774 W (1 samples)
[benchmark] Temp: avg 28 C min 28 C max 28 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 6.8736 us
Average Throughput: 2499.4 TFLOPs
abs mean:      12.2792
abs max:          81.5
err mean:            0
err max:             0

Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
Quantized inputs
Computed reference GEMM on device
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 0 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 268.279 W min 268.279 W max 268.279 W (1 samples)
[warmup] Temp: avg 30 C min 30 C max 30 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (3 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (3 samples)
[benchmark] Power: avg 278.364 W min 278.364 W max 278.364 W (3 samples)
[benchmark] Temp: avg 30 C min 30 C max 30 C (3 samples)
[benchmark] Throttle: none
Average Runtime: 27.3104 us
Average Throughput: 5032.48 TFLOPs
abs mean:      17.3713
abs max:           127
err mean:            0
err max:             0

Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
Quantized inputs
Computed reference GEMM on device
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 0 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 413.041 W min 413.041 W max 413.041 W (1 samples)
[warmup] Temp: avg 32 C min 32 C max 32 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 65 J
[benchmark] SM Clock: avg 1920.85 MHz min 1492 MHz max 1965 MHz (75 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (75 samples)
[benchmark] Power: avg 431.529 W min 426.526 W max 489.062 W (75 samples)
[benchmark] Temp: avg 33.3333 C min 33 C max 38 C (75 samples)
[benchmark] Throttle: SwPowerCap
Average Runtime: 209.78 us
Average Throughput: 5241.27 TFLOPs
abs mean:       24.568
abs max:           192
err mean:            0
err max:             0

Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
Quantized inputs
Computed reference GEMM on device
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 37 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 423.38 W min 423.38 W max 423.38 W (1 samples)
[warmup] Temp: avg 34 C min 34 C max 34 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 915 J
[benchmark] SM Clock: avg 1350.82 MHz min 1162 MHz max 1965 MHz (885 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (885 samples)
[benchmark] Power: avg 683.348 W min 423.38 W max 930.571 W (885 samples)
[benchmark] Temp: avg 41.5684 C min 32 C max 45 C (885 samples)
[benchmark] Throttle: SwPowerCap
Average Runtime: 1604.45 us
Average Throughput: 5482.32 TFLOPs
abs mean:      34.7452
abs max:           251
err mean:            0
err max:             0

```

### Run 4 — Sample Output
```
Shape: 1024 * 1024 * 1024
Allocated device memory
Initialized device memory
Quantized inputs
Computed reference GEMM on device
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 0 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 243.285 W min 243.285 W max 243.285 W (1 samples)
[warmup] Temp: avg 36 C min 36 C max 36 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 243.285 W min 243.285 W max 243.285 W (1 samples)
[benchmark] Temp: avg 36 C min 36 C max 36 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 6.74368 us
Average Throughput: 318.444 TFLOPs
abs mean:      8.68347
abs max:         53.75
err mean:  2.38419e-07
err max:         0.125

Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Quantized inputs
Computed reference GEMM on device
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 0 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 245.347 W min 245.347 W max 245.347 W (1 samples)
[warmup] Temp: avg 36 C min 36 C max 36 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 245.347 W min 245.347 W max 245.347 W (1 samples)
[benchmark] Temp: avg 36 C min 36 C max 36 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 7.00192 us
Average Throughput: 2453.59 TFLOPs
abs mean:      12.2792
abs max:          81.5
err mean:            0
err max:             0

Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
Quantized inputs
Computed reference GEMM on device
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 0 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 266.17 W min 266.17 W max 266.17 W (1 samples)
[warmup] Temp: avg 38 C min 38 C max 38 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (3 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (3 samples)
[benchmark] Power: avg 266.17 W min 266.17 W max 266.17 W (3 samples)
[benchmark] Temp: avg 38 C min 38 C max 38 C (3 samples)
[benchmark] Throttle: none
Average Runtime: 27.6998 us
Average Throughput: 4961.72 TFLOPs
abs mean:      17.3713
abs max:           127
err mean:            0
err max:             0

Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
Quantized inputs
Computed reference GEMM on device
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 0 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 414.431 W min 414.431 W max 414.431 W (1 samples)
[warmup] Temp: avg 40 C min 40 C max 40 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 84 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (77 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (77 samples)
[benchmark] Power: avg 426.371 W min 414.431 W max 426.689 W (77 samples)
[benchmark] Temp: avg 45.8442 C min 40 C max 46 C (77 samples)
[benchmark] Throttle: none
Average Runtime: 201.391 us
Average Throughput: 5459.58 TFLOPs
abs mean:       24.568
abs max:           192
err mean:            0
err max:             0

Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
Quantized inputs
Computed reference GEMM on device
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 0 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 424.65 W min 424.65 W max 424.65 W (1 samples)
[warmup] Temp: avg 42 C min 42 C max 42 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 976 J
[benchmark] SM Clock: avg 1357.01 MHz min 1237 MHz max 1965 MHz (875 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (875 samples)
[benchmark] Power: avg 683.412 W min 420.027 W max 960.033 W (875 samples)
[benchmark] Temp: avg 50.7429 C min 42 C max 53 C (875 samples)
[benchmark] Throttle: SwPowerCap
Average Runtime: 1615.19 us
Average Throughput: 5445.87 TFLOPs
abs mean:      34.7452
abs max:           251
err mean:            0
err max:             0



```

### Run 5 — Sample Output
```
Shape: 1024 * 1024 * 1024
Allocated device memory
Initialized device memory
Quantized inputs
Computed reference GEMM on device
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 25 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 232.631 W min 232.631 W max 232.631 W (1 samples)
[warmup] Temp: avg 28 C min 28 C max 28 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 238.398 W min 238.398 W max 238.398 W (1 samples)
[benchmark] Temp: avg 28 C min 28 C max 28 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 4.33632 us
Average Throughput: 495.232 TFLOPs
abs mean:      8.68347
abs max:         53.75
err mean:  2.38419e-07
err max:         0.125

Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Quantized inputs
Computed reference GEMM on device
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 27 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 246.958 W min 246.958 W max 246.958 W (1 samples)
[warmup] Temp: avg 28 C min 28 C max 28 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 246.958 W min 246.958 W max 246.958 W (1 samples)
[benchmark] Temp: avg 28 C min 28 C max 28 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 7.03456 us
Average Throughput: 2442.21 TFLOPs
abs mean:      12.2792
abs max:          81.5
err mean:            0
err max:             0

Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
Quantized inputs
Computed reference GEMM on device
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 0 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 272.565 W min 272.565 W max 272.565 W (1 samples)
[warmup] Temp: avg 30 C min 30 C max 30 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (4 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (4 samples)
[benchmark] Power: avg 272.565 W min 272.565 W max 272.565 W (4 samples)
[benchmark] Temp: avg 30 C min 30 C max 30 C (4 samples)
[benchmark] Throttle: none
Average Runtime: 27.3597 us
Average Throughput: 5023.41 TFLOPs
abs mean:      17.3713
abs max:           127
err mean:            0
err max:             0

Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
Quantized inputs
Computed reference GEMM on device
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 52 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 411.477 W min 411.477 W max 411.477 W (1 samples)
[warmup] Temp: avg 33 C min 33 C max 33 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1897 MHz min 1897 MHz max 1897 MHz (67 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (67 samples)
[benchmark] Power: avg 447.223 W min 411.477 W max 448.323 W (67 samples)
[benchmark] Temp: avg 38.8209 C min 33 C max 39 C (67 samples)
[benchmark] Throttle: none
Average Runtime: 218.952 us
Average Throughput: 5021.7 TFLOPs
abs mean:       24.568
abs max:           192
err mean:            0
err max:             0

Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
Quantized inputs
Computed reference GEMM on device
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 0 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 417.338 W min 417.338 W max 417.338 W (1 samples)
[warmup] Temp: avg 33 C min 33 C max 33 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 906 J
[benchmark] SM Clock: avg 1311.84 MHz min 1207 MHz max 1965 MHz (866 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (866 samples)
[benchmark] Power: avg 694.291 W min 417.338 W max 948.773 W (866 samples)
[benchmark] Temp: avg 43.3591 C min 33 C max 46 C (866 samples)
[benchmark] Throttle: SwPowerCap
Average Runtime: 1635.94 us
Average Throughput: 5376.77 TFLOPs
abs mean:      34.7452
abs max:           251
err mean:            0
err max:             0



```

