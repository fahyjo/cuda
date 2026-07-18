# cuBLASLt NVFP4 Baseline

## Overview

Per-run throughput (TFLOPS), all `make bench` invocations.

### 10 Warmup Iterations

| Matrix Size | Run 1   | Run 2   | Run 3   | Run 4   | Run 5   | Avg      |
|-------------|---------|---------|---------|---------|---------|----------|
| 1024        | 633.581 | 631.672 | 643.298 | 631.672 | 620.517 | 632.148  |
| 2048        | 2684.35 | 2605.41 | 2688.93 | 2597.09 | 2593.33 | 2633.822 |
| 4096        | 5019.07 | 5019.77 | 4967.23 | 5011.92 | 4989.45 | 5001.488 |
| 8192        | 5961.93 | 5980.51 | 5908.79 | 5950.71 | 5941.48 | 5948.684 |
| 16384       | 5773.93 | 5916.7  | 5720.59 | 6054.57 | 5536.1  | 5800.378 |

### 500 Warmup Iterations

| Matrix Size | Run 1   | Run 2   | Run 3   | Run 4   | Run 5   | Avg      |
|-------------|---------|---------|---------|---------|---------|----------|
| 1024        | 627.89  | 633.581 | 621.897 | 637.432 | 631.672 | 630.494  |
| 2048        | 2697.3  | 2701.92 | 2701.51 | 2710.65 | 2697.44 | 2701.764 |
| 4096        | 4995.08 | 4943.22 | 5097.52 | 4991.36 | 4972.87 | 5000.010 |
| 8192        | 5146.39 | 5926.66 | 5324.53 | 5111.34 | 5004.4  | 5302.664 |
| 16384       | 5366.76 | 5359.5  | 5630.79 | 5428.52 | 5339.88 | 5425.090 |

## 10 Warmup Iterations

Averaged over 5 runs (`make bench`), 10 warmup iterations, uniform distribution [-1, 1].

| Matrix Size | Run 1   | Run 2   | Run 3   | Run 4   | Run 5   | Avg      |
|-------------|---------|---------|---------|---------|---------|----------|
| 1024        | 633.581 | 631.672 | 643.298 | 631.672 | 620.517 | 632.148  |
| 2048        | 2684.35 | 2605.41 | 2688.93 | 2597.09 | 2593.33 | 2633.822 |
| 4096        | 5019.07 | 5019.77 | 4967.23 | 5011.92 | 4989.45 | 5001.488 |
| 8192        | 5961.93 | 5980.51 | 5908.79 | 5950.71 | 5941.48 | 5948.684 |
| 16384       | 5773.93 | 5916.7  | 5720.59 | 6054.57 | 5536.1  | 5800.378 |

### Run 1 — Sample Output
```
Shape: 1024 * 1024 * 1024
Allocated device memory
Initialized device memory
Quantized inputs
Computed reference GEMM on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 24 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 234.466 W min 234.466 W max 234.466 W (1 samples)
Temp: avg 30 C min 30 C max 30 C (1 samples)
Throttle: none
Average Runtime: 3.38944 us
Average Throughput: 633.581 TFLOP/s
abs mean:      8.68347
abs max:         53.75
err mean:  2.38419e-07
err max:         0.125

Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Quantized inputs
Computed reference GEMM on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 241.965 W min 241.965 W max 241.965 W (1 samples)
Temp: avg 31 C min 31 C max 31 C (1 samples)
Throttle: none
Average Runtime: 6.4 us
Average Throughput: 2684.35 TFLOP/s
abs mean:      12.2792
abs max:          81.5
err mean:            0
err max:             0

Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
Quantized inputs
Computed reference GEMM on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 265.746 W min 265.746 W max 265.746 W (1 samples)
Temp: avg 31 C min 31 C max 31 C (1 samples)
Throttle: none
Average Runtime: 27.3834 us
Average Throughput: 5019.07 TFLOP/s
abs mean:      17.3713
abs max:           127
err mean:            0
err max:             0

Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
Quantized inputs
Computed reference GEMM on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (7 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (7 samples)
Power: avg 387.9 W min 387.9 W max 387.9 W (7 samples)
Temp: avg 32 C min 32 C max 32 C (7 samples)
Throttle: none
Average Runtime: 184.422 us
Average Throughput: 5961.93 TFLOP/s
abs mean:       24.568
abs max:           192
err mean:            0
err max:             0

Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
Quantized inputs
Computed reference GEMM on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 160 J
SM Clock: avg 1755.12 MHz min 1170 MHz max 1965 MHz (125 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (125 samples)
Power: avg 437.745 W min 415.32 W max 499.359 W (125 samples)
Temp: avg 36.408 C min 34 C max 43 C (125 samples)
Throttle: SwPowerCap
Average Runtime: 1523.42 us
Average Throughput: 5773.93 TFLOP/s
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
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 226.732 W min 226.732 W max 226.732 W (1 samples)
Temp: avg 30 C min 30 C max 30 C (1 samples)
Throttle: none
Average Runtime: 3.39968 us
Average Throughput: 631.672 TFLOP/s
abs mean:      8.68347
abs max:         53.75
err mean:  2.38419e-07
err max:         0.125

Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Quantized inputs
Computed reference GEMM on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 254.803 W min 254.803 W max 254.803 W (1 samples)
Temp: avg 31 C min 31 C max 31 C (1 samples)
Throttle: none
Average Runtime: 6.59392 us
Average Throughput: 2605.41 TFLOP/s
abs mean:      12.2792
abs max:          81.5
err mean:            0
err max:             0

Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
Quantized inputs
Computed reference GEMM on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 275.136 W min 275.136 W max 275.136 W (1 samples)
Temp: avg 33 C min 33 C max 33 C (1 samples)
Throttle: none
Average Runtime: 27.3795 us
Average Throughput: 5019.77 TFLOP/s
abs mean:      17.3713
abs max:           127
err mean:            0
err max:             0

Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
Quantized inputs
Computed reference GEMM on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 37 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (11 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (11 samples)
Power: avg 424.8 W min 424.8 W max 424.8 W (11 samples)
Temp: avg 35 C min 35 C max 35 C (11 samples)
Throttle: none
Average Runtime: 183.849 us
Average Throughput: 5980.51 TFLOP/s
abs mean:       24.568
abs max:           192
err mean:            0
err max:             0

Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
Quantized inputs
Computed reference GEMM on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 176 J
SM Clock: avg 1798.25 MHz min 1447 MHz max 1965 MHz (146 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (146 samples)
Power: avg 455.274 W min 429.948 W max 511.569 W (146 samples)
Temp: avg 38.5411 C min 37 C max 42 C (146 samples)
Throttle: none
Average Runtime: 1486.65 us
Average Throughput: 5916.7 TFLOP/s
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
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 241.743 W min 241.743 W max 241.743 W (1 samples)
Temp: avg 36 C min 36 C max 36 C (1 samples)
Throttle: none
Average Runtime: 3.33824 us
Average Throughput: 643.298 TFLOP/s
abs mean:      8.68347
abs max:         53.75
err mean:  2.38419e-07
err max:         0.125

Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Quantized inputs
Computed reference GEMM on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 248.921 W min 248.921 W max 248.921 W (1 samples)
Temp: avg 36 C min 36 C max 36 C (1 samples)
Throttle: none
Average Runtime: 6.38912 us
Average Throughput: 2688.93 TFLOP/s
abs mean:      12.2792
abs max:          81.5
err mean:            0
err max:             0

Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
Quantized inputs
Computed reference GEMM on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 38 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 267.548 W min 267.548 W max 267.548 W (1 samples)
Temp: avg 37 C min 37 C max 37 C (1 samples)
Throttle: none
Average Runtime: 27.6691 us
Average Throughput: 4967.23 TFLOP/s
abs mean:      17.3713
abs max:           127
err mean:            0
err max:             0

Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
Quantized inputs
Computed reference GEMM on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (15 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (15 samples)
Power: avg 422.643 W min 422.643 W max 422.643 W (15 samples)
Temp: avg 39 C min 39 C max 39 C (15 samples)
Throttle: none
Average Runtime: 186.081 us
Average Throughput: 5908.79 TFLOP/s
abs mean:       24.568
abs max:           192
err mean:            0
err max:             0

Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
Quantized inputs
Computed reference GEMM on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 94 J
SM Clock: avg 1742.46 MHz min 1357 MHz max 1965 MHz (153 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (153 samples)
Power: avg 457.313 W min 432.985 W max 501.107 W (153 samples)
Temp: avg 44.268 C min 41 C max 50 C (153 samples)
Throttle: SwPowerCap
Average Runtime: 1537.62 us
Average Throughput: 5720.59 TFLOP/s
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
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 216.599 W min 216.599 W max 216.599 W (1 samples)
Temp: avg 27 C min 27 C max 27 C (1 samples)
Throttle: none
Average Runtime: 3.39968 us
Average Throughput: 631.672 TFLOP/s
abs mean:      8.68347
abs max:         53.75
err mean:  2.38419e-07
err max:         0.125

Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Quantized inputs
Computed reference GEMM on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 244.2 W min 244.2 W max 244.2 W (1 samples)
Temp: avg 27 C min 27 C max 27 C (1 samples)
Throttle: none
Average Runtime: 6.61504 us
Average Throughput: 2597.09 TFLOP/s
abs mean:      12.2792
abs max:          81.5
err mean:            0
err max:             0

Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
Quantized inputs
Computed reference GEMM on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (2 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (2 samples)
Power: avg 273.303 W min 273.303 W max 273.303 W (2 samples)
Temp: avg 30 C min 30 C max 30 C (2 samples)
Throttle: none
Average Runtime: 27.4224 us
Average Throughput: 5011.92 TFLOP/s
abs mean:      17.3713
abs max:           127
err mean:            0
err max:             0

Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
Quantized inputs
Computed reference GEMM on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 48 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (13 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (13 samples)
Power: avg 408.825 W min 407.562 W max 413.036 W (13 samples)
Temp: avg 32 C min 32 C max 32 C (13 samples)
Throttle: none
Average Runtime: 184.77 us
Average Throughput: 5950.71 TFLOP/s
abs mean:       24.568
abs max:           192
err mean:            0
err max:             0

Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
Quantized inputs
Computed reference GEMM on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 178 J
SM Clock: avg 1813.19 MHz min 1417 MHz max 1965 MHz (148 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (148 samples)
Power: avg 440.331 W min 417.878 W max 499.61 W (148 samples)
Temp: avg 35.0541 C min 34 C max 38 C (148 samples)
Throttle: none
Average Runtime: 1452.8 us
Average Throughput: 6054.57 TFLOP/s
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
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 247.268 W min 247.268 W max 247.268 W (1 samples)
Temp: avg 30 C min 30 C max 30 C (1 samples)
Throttle: none
Average Runtime: 3.4608 us
Average Throughput: 620.517 TFLOP/s
abs mean:      8.68347
abs max:         53.75
err mean:  2.38419e-07
err max:         0.125

Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Quantized inputs
Computed reference GEMM on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 248.41 W min 248.41 W max 248.41 W (1 samples)
Temp: avg 30 C min 30 C max 30 C (1 samples)
Throttle: none
Average Runtime: 6.62464 us
Average Throughput: 2593.33 TFLOP/s
abs mean:      12.2792
abs max:          81.5
err mean:            0
err max:             0

Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
Quantized inputs
Computed reference GEMM on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (2 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (2 samples)
Power: avg 279.206 W min 279.206 W max 279.206 W (2 samples)
Temp: avg 33 C min 33 C max 33 C (2 samples)
Throttle: none
Average Runtime: 27.5459 us
Average Throughput: 4989.45 TFLOP/s
abs mean:      17.3713
abs max:           127
err mean:            0
err max:             0

Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
Quantized inputs
Computed reference GEMM on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (15 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (15 samples)
Power: avg 426.441 W min 426.441 W max 426.441 W (15 samples)
Temp: avg 35 C min 35 C max 35 C (15 samples)
Throttle: none
Average Runtime: 185.057 us
Average Throughput: 5941.48 TFLOP/s
abs mean:       24.568
abs max:           192
err mean:            0
err max:             0

Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
Quantized inputs
Computed reference GEMM on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 192 J
SM Clock: avg 1730.31 MHz min 1275 MHz max 1965 MHz (147 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (147 samples)
Power: avg 444.336 W min 421.427 W max 490.835 W (147 samples)
Temp: avg 40.7755 C min 35 C max 43 C (147 samples)
Throttle: SwPowerCap
Average Runtime: 1588.86 us
Average Throughput: 5536.1 TFLOP/s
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
| 1024        | 627.89  | 633.581 | 621.897 | 637.432 | 631.672 | 630.494  |
| 2048        | 2697.3  | 2701.92 | 2701.51 | 2710.65 | 2697.44 | 2701.764 |
| 4096        | 4995.08 | 4943.22 | 5097.52 | 4991.36 | 4972.87 | 5000.010 |
| 8192        | 5146.39 | 5926.66 | 5324.53 | 5111.34 | 5004.4  | 5302.664 |
| 16384       | 5366.76 | 5359.5  | 5630.79 | 5428.52 | 5339.88 | 5425.090 |

### Run 1 — Sample Output
```
Shape: 1024 * 1024 * 1024
Allocated device memory
Initialized device memory
Quantized inputs
Computed reference GEMM on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 239.698 W min 239.698 W max 239.698 W (1 samples)
Temp: avg 30 C min 30 C max 30 C (1 samples)
Throttle: none
Average Runtime: 3.42016 us
Average Throughput: 627.89 TFLOP/s
abs mean:      8.68347
abs max:         53.75
err mean:  2.38419e-07
err max:         0.125

Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Quantized inputs
Computed reference GEMM on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 246.417 W min 246.417 W max 246.417 W (1 samples)
Temp: avg 30 C min 30 C max 30 C (1 samples)
Throttle: none
Average Runtime: 6.36928 us
Average Throughput: 2697.3 TFLOP/s
abs mean:      12.2792
abs max:          81.5
err mean:            0
err max:             0

Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
Quantized inputs
Computed reference GEMM on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 36 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (14 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (14 samples)
Power: avg 268.774 W min 268.774 W max 268.774 W (14 samples)
Temp: avg 33 C min 33 C max 33 C (14 samples)
Throttle: none
Average Runtime: 27.5149 us
Average Throughput: 4995.08 TFLOP/s
abs mean:      17.3713
abs max:           127
err mean:            0
err max:             0

Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
Quantized inputs
Computed reference GEMM on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 97 J
SM Clock: avg 1940.09 MHz min 1305 MHz max 1965 MHz (106 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (106 samples)
Power: avg 392.234 W min 389.296 W max 463.085 W (106 samples)
Temp: avg 32.1698 C min 32 C max 40 C (106 samples)
Throttle: SwPowerCap
Average Runtime: 213.647 us
Average Throughput: 5146.39 TFLOP/s
abs mean:       24.568
abs max:           192
err mean:            0
err max:             0

Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
Quantized inputs
Computed reference GEMM on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 905 J
SM Clock: avg 1319 MHz min 1035 MHz max 1965 MHz (913 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (913 samples)
Power: avg 687.644 W min 423.929 W max 974.752 W (913 samples)
Temp: avg 44.4228 C min 36 C max 47 C (913 samples)
Throttle: SwPowerCap
Average Runtime: 1638.99 us
Average Throughput: 5366.76 TFLOP/s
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
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 246.502 W min 246.502 W max 246.502 W (1 samples)
Temp: avg 40 C min 40 C max 40 C (1 samples)
Throttle: none
Average Runtime: 3.38944 us
Average Throughput: 633.581 TFLOP/s
abs mean:      8.68347
abs max:         53.75
err mean:  2.38419e-07
err max:         0.125

Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Quantized inputs
Computed reference GEMM on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (2 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (2 samples)
Power: avg 247.378 W min 247.378 W max 247.378 W (2 samples)
Temp: avg 40 C min 40 C max 40 C (2 samples)
Throttle: none
Average Runtime: 6.3584 us
Average Throughput: 2701.92 TFLOP/s
abs mean:      12.2792
abs max:          81.5
err mean:            0
err max:             0

Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
Quantized inputs
Computed reference GEMM on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (13 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (13 samples)
Power: avg 277.968 W min 277.968 W max 277.968 W (13 samples)
Temp: avg 43 C min 43 C max 43 C (13 samples)
Throttle: none
Average Runtime: 27.8035 us
Average Throughput: 4943.22 TFLOP/s
abs mean:      17.3713
abs max:           127
err mean:            0
err max:             0

Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
Quantized inputs
Computed reference GEMM on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 98 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (102 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (102 samples)
Power: avg 430.561 W min 418.913 W max 445.316 W (102 samples)
Temp: avg 47.5882 C min 45 C max 51 C (102 samples)
Throttle: none
Average Runtime: 185.52 us
Average Throughput: 5926.66 TFLOP/s
abs mean:       24.568
abs max:           192
err mean:            0
err max:             0

Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
Quantized inputs
Computed reference GEMM on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 977 J
SM Clock: avg 1313.33 MHz min 1072 MHz max 1965 MHz (900 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (900 samples)
Power: avg 676.27 W min 417.558 W max 965.806 W (900 samples)
Temp: avg 54.6456 C min 44 C max 57 C (900 samples)
Throttle: SwPowerCap
Average Runtime: 1641.22 us
Average Throughput: 5359.5 TFLOP/s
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
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 203.184 W min 203.184 W max 203.184 W (1 samples)
Temp: avg 38 C min 38 C max 38 C (1 samples)
Throttle: none
Average Runtime: 3.45312 us
Average Throughput: 621.897 TFLOP/s
abs mean:      8.68347
abs max:         53.75
err mean:  2.38419e-07
err max:         0.125

Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Quantized inputs
Computed reference GEMM on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 206.377 W min 206.377 W max 206.377 W (1 samples)
Temp: avg 39 C min 39 C max 39 C (1 samples)
Throttle: none
Average Runtime: 6.35936 us
Average Throughput: 2701.51 TFLOP/s
abs mean:      12.2792
abs max:          81.5
err mean:            0
err max:             0

Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
Quantized inputs
Computed reference GEMM on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 40 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (7 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (7 samples)
Power: avg 226.992 W min 226.992 W max 226.992 W (7 samples)
Temp: avg 41 C min 41 C max 41 C (7 samples)
Throttle: none
Average Runtime: 26.9619 us
Average Throughput: 5097.52 TFLOP/s
abs mean:      17.3713
abs max:           127
err mean:            0
err max:             0

Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
Quantized inputs
Computed reference GEMM on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 155 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (71 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (71 samples)
Power: avg 375.438 W min 374.49 W max 375.65 W (71 samples)
Temp: avg 41.3944 C min 41 C max 43 C (71 samples)
Throttle: none
Average Runtime: 206.499 us
Average Throughput: 5324.53 TFLOP/s
abs mean:       24.568
abs max:           192
err mean:            0
err max:             0

Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
Quantized inputs
Computed reference GEMM on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 895 J
SM Clock: avg 1379.99 MHz min 1275 MHz max 1965 MHz (531 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (531 samples)
Power: avg 633.96 W min 366.52 W max 934.894 W (531 samples)
Temp: avg 52.5951 C min 42 C max 56 C (531 samples)
Throttle: SwPowerCap
Average Runtime: 1562.14 us
Average Throughput: 5630.79 TFLOP/s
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
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 244.078 W min 244.078 W max 244.078 W (1 samples)
Temp: avg 45 C min 45 C max 45 C (1 samples)
Throttle: none
Average Runtime: 3.36896 us
Average Throughput: 637.432 TFLOP/s
abs mean:      8.68347
abs max:         53.75
err mean:  2.38419e-07
err max:         0.125

Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Quantized inputs
Computed reference GEMM on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 254.733 W min 254.733 W max 254.733 W (1 samples)
Temp: avg 45 C min 45 C max 45 C (1 samples)
Throttle: none
Average Runtime: 6.33792 us
Average Throughput: 2710.65 TFLOP/s
abs mean:      12.2792
abs max:          81.5
err mean:            0
err max:             0

Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
Quantized inputs
Computed reference GEMM on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (7 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (7 samples)
Power: avg 284.082 W min 284.082 W max 284.082 W (7 samples)
Temp: avg 48 C min 48 C max 48 C (7 samples)
Throttle: none
Average Runtime: 27.5354 us
Average Throughput: 4991.36 TFLOP/s
abs mean:      17.3713
abs max:           127
err mean:            0
err max:             0

Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
Quantized inputs
Computed reference GEMM on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 79 J
SM Clock: avg 1817.67 MHz min 1500 MHz max 1965 MHz (101 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (101 samples)
Power: avg 434.757 W min 421.414 W max 464.887 W (101 samples)
Temp: avg 51.4851 C min 50 C max 55 C (101 samples)
Throttle: none
Average Runtime: 215.112 us
Average Throughput: 5111.34 TFLOP/s
abs mean:       24.568
abs max:           192
err mean:            0
err max:             0

Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
Quantized inputs
Computed reference GEMM on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 974 J
SM Clock: avg 1339.08 MHz min 1125 MHz max 1965 MHz (884 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (884 samples)
Power: avg 692.726 W min 434.479 W max 984.273 W (884 samples)
Temp: avg 59.3111 C min 51 C max 62 C (884 samples)
Throttle: SwPowerCap
Average Runtime: 1620.35 us
Average Throughput: 5428.52 TFLOP/s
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
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 225.048 W min 225.048 W max 225.048 W (1 samples)
Temp: avg 33 C min 33 C max 33 C (1 samples)
Throttle: none
Average Runtime: 3.39968 us
Average Throughput: 631.672 TFLOP/s
abs mean:      8.68347
abs max:         53.75
err mean:  2.38419e-07
err max:         0.125

Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Quantized inputs
Computed reference GEMM on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
Power: avg 257.714 W min 257.714 W max 257.714 W (1 samples)
Temp: avg 33 C min 33 C max 33 C (1 samples)
Throttle: none
Average Runtime: 6.36896 us
Average Throughput: 2697.44 TFLOP/s
abs mean:      12.2792
abs max:          81.5
err mean:            0
err max:             0

Shape: 4096 * 4096 * 4096
Allocated device memory
Initialized device memory
Quantized inputs
Computed reference GEMM on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 0 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (7 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (7 samples)
Power: avg 282.702 W min 282.702 W max 282.702 W (7 samples)
Temp: avg 36 C min 36 C max 36 C (7 samples)
Throttle: none
Average Runtime: 27.6378 us
Average Throughput: 4972.87 TFLOP/s
abs mean:      17.3713
abs max:           127
err mean:            0
err max:             0

Shape: 8192 * 8192 * 8192
Allocated device memory
Initialized device memory
Quantized inputs
Computed reference GEMM on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 100 J
SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (106 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (106 samples)
Power: avg 447.201 W min 429.663 W max 457.41 W (106 samples)
Temp: avg 41.7925 C min 38 C max 44 C (106 samples)
Throttle: none
Average Runtime: 219.709 us
Average Throughput: 5004.4 TFLOP/s
abs mean:       24.568
abs max:           192
err mean:            0
err max:             0

Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
Quantized inputs
Computed reference GEMM on device
Pstate: P0
Power Limit: 1000 W
Energy Draw: 998 J
SM Clock: avg 1332.29 MHz min 1192 MHz max 1965 MHz (895 samples)
Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (895 samples)
Power: avg 699.02 W min 438.986 W max 961.261 W (895 samples)
Temp: avg 48.2615 C min 40 C max 50 C (895 samples)
Throttle: SwPowerCap
Average Runtime: 1647.24 us
Average Throughput: 5339.88 TFLOP/s
abs mean:      34.7452
abs max:           251
err mean:            0
err max:             0
```
