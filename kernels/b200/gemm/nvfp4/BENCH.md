# NVFP4 Kernel

config<128, 256, 256, 256, 64, 64, 5, 2>

The load cache policy applies `L2::evict_last` to the A/B tile TMAs and the scale
factor TMAs. The D stores use `L2::evict_first` in all configurations.

`% cuBLASLt` is the 5-run average throughput as a percentage of the cuBLASLt
baseline (`baselines/cublaslt/BENCH.md`) for the matching warmup config.

Sections are ordered newest first.

# new task->coord mapping (evict_last, no final cluster barrier)

## Overview

Per-run throughput (TFLOPS), all `make bench` invocations.

### 10 Warmup Iterations

| Matrix Size | Run 1   | Run 2   | Run 3   | Run 4   | Run 5   | Avg      | % cuBLASLt |
|-------------|---------|---------|---------|---------|---------|----------|------------|
| 1024        | 333.908 | 334.624 | 334.025 | 332.436 | 336.926 | 334.384  | 92.4       |
| 2048        | 2020.29 | 1988.41 | 2006.17 | 2014.52 | 1950.41 | 1995.960 | 83.2       |
| 4096        | 4417.51 | 4479.94 | 4481.21 | 4460.31 | 4430.68 | 4453.930 | 89.5       |
| 8192        | 5832.75 | 5790.24 | 5885.36 | 5697.91 | 5792.77 | 5799.806 | 95.3       |
| 16384       | 5643.44 | 5471.13 | 5904.03 | 5462.62 | 5598.17 | 5615.878 | 94.0       |

### 500 Warmup Iterations

| Matrix Size | Run 1   | Run 2   | Run 3   | Run 4   | Run 5   | Avg      | % cuBLASLt |
|-------------|---------|---------|---------|---------|---------|----------|------------|
| 1024        | 334.241 | 321.372 | 337.978 | 334.841 | 332.832 | 332.253  | 88.5       |
| 2048        | 2009.17 | 1997.44 | 2018.84 | 2030.68 | 2058.55 | 2022.936 | 81.5       |
| 4096        | 4445.4  | 4463.09 | 4452.77 | 4458.64 | 4622.37 | 4488.454 | 89.6       |
| 8192        | 5010.91 | 4615.03 | 5455.39 | 5021.93 | 5156.77 | 5052.006 | 94.3       |
| 16384       | 5160.08 | 5030.44 | 5144.71 | 5229.06 | 5319.73 | 5176.804 | 94.4       |

## 10 Warmup Iterations

Averaged over 5 runs (`make bench`), 10 warmup iterations, uniform distribution [-1, 1].

| Matrix Size | Run 1   | Run 2   | Run 3   | Run 4   | Run 5   | Avg      | % cuBLASLt |
|-------------|---------|---------|---------|---------|---------|----------|------------|
| 1024        | 333.908 | 334.624 | 334.025 | 332.436 | 336.926 | 334.384  | 92.4       |
| 2048        | 2020.29 | 1988.41 | 2006.17 | 2014.52 | 1950.41 | 1995.960 | 83.2       |
| 4096        | 4417.51 | 4479.94 | 4481.21 | 4460.31 | 4430.68 | 4453.930 | 89.5       |
| 8192        | 5832.75 | 5790.24 | 5885.36 | 5697.91 | 5792.77 | 5799.806 | 95.3       |
| 16384       | 5643.44 | 5471.13 | 5904.03 | 5462.62 | 5598.17 | 5615.878 | 94.0       |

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
[warmup] Power: avg 227.617 W min 227.617 W max 227.617 W (1 samples)
[warmup] Temp: avg 28 C min 28 C max 28 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 227.617 W min 227.617 W max 227.617 W (1 samples)
[benchmark] Temp: avg 28 C min 28 C max 28 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 6.43136 us
Average Throughput: 333.908 TFLOPs
abs mean:      8.68347
abs max:         53.75
err mean:            0
err max:             0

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
[warmup] Power: avg 249.826 W min 249.826 W max 249.826 W (1 samples)
[warmup] Temp: avg 28 C min 28 C max 28 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (2 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (2 samples)
[benchmark] Power: avg 249.826 W min 249.826 W max 249.826 W (2 samples)
[benchmark] Temp: avg 28 C min 28 C max 28 C (2 samples)
[benchmark] Throttle: none
Average Runtime: 8.50368 us
Average Throughput: 2020.29 TFLOPs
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
[warmup] Power: avg 279.062 W min 279.062 W max 279.062 W (1 samples)
[warmup] Temp: avg 30 C min 30 C max 30 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (3 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (3 samples)
[benchmark] Power: avg 279.062 W min 279.062 W max 279.062 W (3 samples)
[benchmark] Temp: avg 30 C min 30 C max 30 C (3 samples)
[benchmark] Throttle: none
Average Runtime: 31.1123 us
Average Throughput: 4417.51 TFLOPs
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
[warmup] Power: avg 421.302 W min 421.302 W max 421.302 W (1 samples)
[warmup] Temp: avg 32 C min 32 C max 32 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (18 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (18 samples)
[benchmark] Power: avg 421.302 W min 421.302 W max 421.302 W (18 samples)
[benchmark] Temp: avg 32 C min 32 C max 32 C (18 samples)
[benchmark] Throttle: none
Average Runtime: 188.507 us
Average Throughput: 5832.75 TFLOPs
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
[warmup] Power: avg 429.771 W min 429.771 W max 429.771 W (1 samples)
[warmup] Temp: avg 34 C min 34 C max 34 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 177 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (145 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (145 samples)
[benchmark] Power: avg 459.614 W min 429.771 W max 480.087 W (145 samples)
[benchmark] Temp: avg 36.3448 C min 34 C max 38 C (145 samples)
[benchmark] Throttle: none
Average Runtime: 1558.64 us
Average Throughput: 5643.44 TFLOPs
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
[warmup] Power: avg 213.179 W min 213.179 W max 213.179 W (1 samples)
[warmup] Temp: avg 31 C min 31 C max 31 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 213.179 W min 213.179 W max 213.179 W (1 samples)
[benchmark] Temp: avg 31 C min 31 C max 31 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 6.4176 us
Average Throughput: 334.624 TFLOPs
abs mean:      8.68347
abs max:         53.75
err mean:            0
err max:             0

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
[warmup] Power: avg 242.117 W min 242.117 W max 242.117 W (1 samples)
[warmup] Temp: avg 31 C min 31 C max 31 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 242.117 W min 242.117 W max 242.117 W (1 samples)
[benchmark] Temp: avg 31 C min 31 C max 31 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 8.64 us
Average Throughput: 1988.41 TFLOPs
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
[warmup] Power: avg 268.896 W min 268.896 W max 268.896 W (1 samples)
[warmup] Temp: avg 34 C min 34 C max 34 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (3 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (3 samples)
[benchmark] Power: avg 268.896 W min 268.896 W max 268.896 W (3 samples)
[benchmark] Temp: avg 34 C min 34 C max 34 C (3 samples)
[benchmark] Throttle: none
Average Runtime: 30.6787 us
Average Throughput: 4479.94 TFLOPs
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
[warmup] Power: avg 412.983 W min 412.983 W max 412.983 W (1 samples)
[warmup] Temp: avg 36 C min 36 C max 36 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (18 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (18 samples)
[benchmark] Power: avg 412.983 W min 412.983 W max 412.983 W (18 samples)
[benchmark] Temp: avg 36 C min 36 C max 36 C (18 samples)
[benchmark] Throttle: none
Average Runtime: 189.891 us
Average Throughput: 5790.24 TFLOPs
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
[warmup] Power: avg 423.158 W min 423.158 W max 423.158 W (1 samples)
[warmup] Temp: avg 37 C min 37 C max 37 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 185 J
[benchmark] SM Clock: avg 1882.49 MHz min 1237 MHz max 1965 MHz (150 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (150 samples)
[benchmark] Power: avg 455.937 W min 423.158 W max 526.127 W (150 samples)
[benchmark] Temp: avg 41.42 C min 37 C max 44 C (150 samples)
[benchmark] Throttle: none
Average Runtime: 1607.73 us
Average Throughput: 5471.13 TFLOPs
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
[warmup] Power: avg 191.097 W min 191.097 W max 191.097 W (1 samples)
[warmup] Temp: avg 29 C min 29 C max 29 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 191.097 W min 191.097 W max 191.097 W (1 samples)
[benchmark] Temp: avg 29 C min 29 C max 29 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 6.42912 us
Average Throughput: 334.025 TFLOPs
abs mean:      8.68347
abs max:         53.75
err mean:            0
err max:             0

Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Quantized inputs
Computed reference GEMM on device
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 0 J
[warmup] SM Clock: (no samples)
[warmup] Mem Clock: (no samples)
[warmup] Power: (no samples)
[warmup] Temp: (no samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 199.494 W min 199.494 W max 199.494 W (1 samples)
[benchmark] Temp: avg 30 C min 30 C max 30 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 8.56352 us
Average Throughput: 2006.17 TFLOPs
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
[warmup] SM Clock: (no samples)
[warmup] Mem Clock: (no samples)
[warmup] Power: (no samples)
[warmup] Temp: (no samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 231.369 W min 231.369 W max 231.369 W (1 samples)
[benchmark] Temp: avg 32 C min 32 C max 32 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 30.6701 us
Average Throughput: 4481.21 TFLOPs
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
[warmup] SM Clock: (no samples)
[warmup] Mem Clock: (no samples)
[warmup] Power: (no samples)
[warmup] Temp: (no samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (10 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (10 samples)
[benchmark] Power: avg 375.152 W min 375.152 W max 375.152 W (10 samples)
[benchmark] Temp: avg 34 C min 34 C max 34 C (10 samples)
[benchmark] Throttle: none
Average Runtime: 186.821 us
Average Throughput: 5885.36 TFLOPs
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
[warmup] SM Clock: (no samples)
[warmup] Mem Clock: (no samples)
[warmup] Power: (no samples)
[warmup] Temp: (no samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 114 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (85 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (85 samples)
[benchmark] Power: avg 414.628 W min 381.199 W max 450.503 W (85 samples)
[benchmark] Temp: avg 39 C min 39 C max 39 C (85 samples)
[benchmark] Throttle: none
Average Runtime: 1489.84 us
Average Throughput: 5904.03 TFLOPs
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
[warmup] Power: avg 230.597 W min 230.597 W max 230.597 W (1 samples)
[warmup] Temp: avg 27 C min 27 C max 27 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (2 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (2 samples)
[benchmark] Power: avg 230.597 W min 230.597 W max 230.597 W (2 samples)
[benchmark] Temp: avg 27 C min 27 C max 27 C (2 samples)
[benchmark] Throttle: none
Average Runtime: 6.45984 us
Average Throughput: 332.436 TFLOPs
abs mean:      8.68347
abs max:         53.75
err mean:            0
err max:             0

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
[warmup] Power: avg 239.785 W min 239.785 W max 239.785 W (1 samples)
[warmup] Temp: avg 28 C min 28 C max 28 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 243.493 W min 243.493 W max 243.493 W (1 samples)
[benchmark] Temp: avg 28 C min 28 C max 28 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 8.528 us
Average Throughput: 2014.52 TFLOPs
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
[warmup] Power: avg 270.393 W min 270.393 W max 270.393 W (1 samples)
[warmup] Temp: avg 30 C min 30 C max 30 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 27 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (4 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (4 samples)
[benchmark] Power: avg 270.393 W min 270.393 W max 270.393 W (4 samples)
[benchmark] Temp: avg 30 C min 30 C max 30 C (4 samples)
[benchmark] Throttle: none
Average Runtime: 30.8138 us
Average Throughput: 4460.31 TFLOPs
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
[warmup] Energy Draw: 33 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 413.197 W min 413.197 W max 413.197 W (1 samples)
[warmup] Temp: avg 30 C min 30 C max 30 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (18 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (18 samples)
[benchmark] Power: avg 404.181 W min 404.181 W max 404.181 W (18 samples)
[benchmark] Temp: avg 30 C min 30 C max 30 C (18 samples)
[benchmark] Throttle: none
Average Runtime: 192.968 us
Average Throughput: 5697.91 TFLOPs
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
[warmup] Energy Draw: 32 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 419.92 W min 419.92 W max 419.92 W (1 samples)
[warmup] Temp: avg 32 C min 32 C max 32 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 170 J
[benchmark] SM Clock: avg 1849.59 MHz min 1162 MHz max 1965 MHz (152 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (152 samples)
[benchmark] Power: avg 442.347 W min 419.92 W max 456.575 W (152 samples)
[benchmark] Temp: avg 36.2368 C min 32 C max 39 C (152 samples)
[benchmark] Throttle: none
Average Runtime: 1610.23 us
Average Throughput: 5462.62 TFLOPs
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
[warmup] Power: avg 229.554 W min 229.554 W max 229.554 W (1 samples)
[warmup] Temp: avg 30 C min 30 C max 30 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 229.554 W min 229.554 W max 229.554 W (1 samples)
[benchmark] Temp: avg 30 C min 30 C max 30 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 6.37376 us
Average Throughput: 336.926 TFLOPs
abs mean:      8.68347
abs max:         53.75
err mean:            0
err max:             0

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
[warmup] Power: avg 253.318 W min 253.318 W max 253.318 W (1 samples)
[warmup] Temp: avg 30 C min 30 C max 30 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 253.318 W min 253.318 W max 253.318 W (1 samples)
[benchmark] Temp: avg 30 C min 30 C max 30 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 8.80832 us
Average Throughput: 1950.41 TFLOPs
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
[warmup] Energy Draw: 31 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 280.713 W min 280.713 W max 280.713 W (1 samples)
[warmup] Temp: avg 33 C min 33 C max 33 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (4 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (4 samples)
[benchmark] Power: avg 280.713 W min 280.713 W max 280.713 W (4 samples)
[benchmark] Temp: avg 33 C min 33 C max 33 C (4 samples)
[benchmark] Throttle: none
Average Runtime: 31.0198 us
Average Throughput: 4430.68 TFLOPs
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
[warmup] Power: avg 422.074 W min 422.074 W max 422.074 W (1 samples)
[warmup] Temp: avg 35 C min 35 C max 35 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (19 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (19 samples)
[benchmark] Power: avg 414.78 W min 411.414 W max 422.074 W (19 samples)
[benchmark] Temp: avg 33.7368 C min 33 C max 35 C (19 samples)
[benchmark] Throttle: none
Average Runtime: 189.808 us
Average Throughput: 5792.77 TFLOPs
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
[warmup] Power: avg 426.677 W min 426.677 W max 426.677 W (1 samples)
[warmup] Temp: avg 36 C min 36 C max 36 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 184 J
[benchmark] SM Clock: avg 1783.42 MHz min 1237 MHz max 1965 MHz (148 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (148 samples)
[benchmark] Power: avg 452.863 W min 426.677 W max 503.64 W (148 samples)
[benchmark] Temp: avg 35.973 C min 34 C max 42 C (148 samples)
[benchmark] Throttle: SwPowerCap
Average Runtime: 1571.24 us
Average Throughput: 5598.17 TFLOPs
abs mean:      34.7452
abs max:           251
err mean:            0
err max:             0
```

---

## 500 Warmup Iterations

Averaged over 5 runs (`make bench`), 500 warmup iterations, uniform distribution [-1, 1].

| Matrix Size | Run 1   | Run 2   | Run 3   | Run 4   | Run 5   | Avg      | % cuBLASLt |
|-------------|---------|---------|---------|---------|---------|----------|------------|
| 1024        | 334.241 | 321.372 | 337.978 | 334.841 | 332.832 | 332.253  | 88.5       |
| 2048        | 2009.17 | 1997.44 | 2018.84 | 2030.68 | 2058.55 | 2022.936 | 81.5       |
| 4096        | 4445.4  | 4463.09 | 4452.77 | 4458.64 | 4622.37 | 4488.454 | 89.6       |
| 8192        | 5010.91 | 4615.03 | 5455.39 | 5021.93 | 5156.77 | 5052.006 | 94.3       |
| 16384       | 5160.08 | 5030.44 | 5144.71 | 5229.06 | 5319.73 | 5176.804 | 94.4       |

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
[warmup] Power: avg 252.334 W min 252.334 W max 252.334 W (1 samples)
[warmup] Temp: avg 45 C min 45 C max 45 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 252.334 W min 252.334 W max 252.334 W (1 samples)
[benchmark] Temp: avg 45 C min 45 C max 45 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 6.42496 us
Average Throughput: 334.241 TFLOPs
abs mean:      8.68347
abs max:         53.75
err mean:            0
err max:             0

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
[warmup] Power: avg 267.442 W min 267.442 W max 267.442 W (1 samples)
[warmup] Temp: avg 45 C min 45 C max 45 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 267.442 W min 267.442 W max 267.442 W (1 samples)
[benchmark] Temp: avg 45 C min 45 C max 45 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 8.55072 us
Average Throughput: 2009.17 TFLOPs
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
[warmup] Power: avg 299.3 W min 299.3 W max 299.3 W (1 samples)
[warmup] Temp: avg 48 C min 48 C max 48 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (3 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (3 samples)
[benchmark] Power: avg 299.3 W min 299.3 W max 299.3 W (3 samples)
[benchmark] Temp: avg 48 C min 48 C max 48 C (3 samples)
[benchmark] Throttle: none
Average Runtime: 30.9171 us
Average Throughput: 4445.4 TFLOPs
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
[warmup] Power: avg 444.738 W min 444.738 W max 444.738 W (1 samples)
[warmup] Temp: avg 50 C min 50 C max 50 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 68 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (94 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (94 samples)
[benchmark] Power: avg 453.93 W min 444.738 W max 454.67 W (94 samples)
[benchmark] Temp: avg 48.1489 C min 48 C max 50 C (94 samples)
[benchmark] Throttle: none
Average Runtime: 219.423 us
Average Throughput: 5010.91 TFLOPs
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
[warmup] Power: avg 455.096 W min 455.096 W max 455.096 W (1 samples)
[warmup] Temp: avg 51 C min 51 C max 51 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 979 J
[benchmark] SM Clock: avg 1356.62 MHz min 1170 MHz max 1965 MHz (926 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (926 samples)
[benchmark] Power: avg 723.066 W min 455.096 W max 972.447 W (926 samples)
[benchmark] Temp: avg 58.4071 C min 49 C max 61 C (926 samples)
[benchmark] Throttle: SwPowerCap
Average Runtime: 1704.64 us
Average Throughput: 5160.08 TFLOPs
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
[warmup] Power: avg 257.699 W min 257.699 W max 257.699 W (1 samples)
[warmup] Temp: avg 34 C min 34 C max 34 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 257.699 W min 257.699 W max 257.699 W (1 samples)
[benchmark] Temp: avg 34 C min 34 C max 34 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 6.68224 us
Average Throughput: 321.372 TFLOPs
abs mean:      8.68347
abs max:         53.75
err mean:            0
err max:             0

Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Quantized inputs
Computed reference GEMM on device
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 28 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 261.198 W min 261.198 W max 261.198 W (1 samples)
[warmup] Temp: avg 34 C min 34 C max 34 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 265.288 W min 265.288 W max 265.288 W (1 samples)
[benchmark] Temp: avg 34 C min 34 C max 34 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 8.60096 us
Average Throughput: 1997.44 TFLOPs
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
[warmup] Power: avg 293.354 W min 293.354 W max 293.354 W (1 samples)
[warmup] Temp: avg 37 C min 37 C max 37 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (4 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (4 samples)
[benchmark] Power: avg 293.354 W min 293.354 W max 293.354 W (4 samples)
[benchmark] Temp: avg 37 C min 37 C max 37 C (4 samples)
[benchmark] Throttle: none
Average Runtime: 30.7946 us
Average Throughput: 4463.09 TFLOPs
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
[warmup] Energy Draw: 35 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 434.319 W min 434.319 W max 434.319 W (1 samples)
[warmup] Temp: avg 38 C min 38 C max 38 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 117 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (74 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (74 samples)
[benchmark] Power: avg 447.266 W min 447.266 W max 447.266 W (74 samples)
[benchmark] Temp: avg 38 C min 38 C max 38 C (74 samples)
[benchmark] Throttle: none
Average Runtime: 238.246 us
Average Throughput: 4615.03 TFLOPs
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
[warmup] Power: avg 436.167 W min 436.167 W max 436.167 W (1 samples)
[warmup] Temp: avg 40 C min 40 C max 40 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 904 J
[benchmark] SM Clock: avg 1241.74 MHz min 1170 MHz max 1965 MHz (827 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (827 samples)
[benchmark] Power: avg 741.08 W min 436.167 W max 1017.62 W (827 samples)
[benchmark] Temp: avg 49.1681 C min 40 C max 51 C (827 samples)
[benchmark] Throttle: SwPowerCap
Average Runtime: 1748.57 us
Average Throughput: 5030.44 TFLOPs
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
[warmup] Energy Draw: 26 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 221.18 W min 221.18 W max 221.18 W (1 samples)
[warmup] Temp: avg 29 C min 29 C max 29 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 221.18 W min 221.18 W max 221.18 W (1 samples)
[benchmark] Temp: avg 29 C min 29 C max 29 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 6.35392 us
Average Throughput: 337.978 TFLOPs
abs mean:      8.68347
abs max:         53.75
err mean:            0
err max:             0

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
[warmup] Power: avg 259.268 W min 259.268 W max 259.268 W (1 samples)
[warmup] Temp: avg 30 C min 30 C max 30 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 259.268 W min 259.268 W max 259.268 W (1 samples)
[benchmark] Temp: avg 30 C min 30 C max 30 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 8.50976 us
Average Throughput: 2018.84 TFLOPs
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
[warmup] Power: avg 286.734 W min 286.734 W max 286.734 W (1 samples)
[warmup] Temp: avg 32 C min 32 C max 32 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (3 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (3 samples)
[benchmark] Power: avg 286.734 W min 286.734 W max 286.734 W (3 samples)
[benchmark] Temp: avg 32 C min 32 C max 32 C (3 samples)
[benchmark] Throttle: none
Average Runtime: 30.8659 us
Average Throughput: 4452.77 TFLOPs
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
[warmup] Energy Draw: 49 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 432.555 W min 432.555 W max 432.555 W (1 samples)
[warmup] Temp: avg 35 C min 35 C max 35 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (63 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (63 samples)
[benchmark] Power: avg 463.658 W min 432.555 W max 469.526 W (63 samples)
[benchmark] Temp: avg 37.4762 C min 35 C max 38 C (63 samples)
[benchmark] Throttle: none
Average Runtime: 201.546 us
Average Throughput: 5455.39 TFLOPs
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
[warmup] Energy Draw: 41 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 443.332 W min 443.332 W max 443.332 W (1 samples)
[warmup] Temp: avg 36 C min 36 C max 36 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 1025 J
[benchmark] SM Clock: avg 1335.61 MHz min 1125 MHz max 1965 MHz (913 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (913 samples)
[benchmark] Power: avg 728.848 W min 443.332 W max 996.867 W (913 samples)
[benchmark] Temp: avg 43.8291 C min 34 C max 47 C (913 samples)
[benchmark] Throttle: SwPowerCap
Average Runtime: 1709.73 us
Average Throughput: 5144.71 TFLOPs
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
[warmup] Power: avg 256.213 W min 256.213 W max 256.213 W (1 samples)
[warmup] Temp: avg 42 C min 42 C max 42 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 256.213 W min 256.213 W max 256.213 W (1 samples)
[benchmark] Temp: avg 42 C min 42 C max 42 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 6.41344 us
Average Throughput: 334.841 TFLOPs
abs mean:      8.68347
abs max:         53.75
err mean:            0
err max:             0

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
[warmup] Power: avg 260.258 W min 260.258 W max 260.258 W (1 samples)
[warmup] Temp: avg 43 C min 43 C max 43 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 260.258 W min 260.258 W max 260.258 W (1 samples)
[benchmark] Temp: avg 43 C min 43 C max 43 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 8.46016 us
Average Throughput: 2030.68 TFLOPs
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
[warmup] Power: avg 280.061 W min 280.061 W max 280.061 W (1 samples)
[warmup] Temp: avg 44 C min 44 C max 44 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (3 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (3 samples)
[benchmark] Power: avg 280.061 W min 280.061 W max 280.061 W (3 samples)
[benchmark] Temp: avg 44 C min 44 C max 44 C (3 samples)
[benchmark] Throttle: none
Average Runtime: 30.8253 us
Average Throughput: 4458.64 TFLOPs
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
[warmup] Energy Draw: 36 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 428.53 W min 428.53 W max 428.53 W (1 samples)
[warmup] Temp: avg 46 C min 46 C max 46 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 111 J
[benchmark] SM Clock: avg 1844.56 MHz min 1417 MHz max 1965 MHz (91 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (91 samples)
[benchmark] Power: avg 441.316 W min 428.53 W max 489.769 W (91 samples)
[benchmark] Temp: avg 47.3846 C min 46 C max 53 C (91 samples)
[benchmark] Throttle: SwPowerCap
Average Runtime: 218.942 us
Average Throughput: 5021.93 TFLOPs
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
[warmup] Power: avg 439.895 W min 439.895 W max 439.895 W (1 samples)
[warmup] Temp: avg 49 C min 49 C max 49 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 1007 J
[benchmark] SM Clock: avg 1359.71 MHz min 1230 MHz max 1965 MHz (893 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (893 samples)
[benchmark] Power: avg 709.063 W min 439.895 W max 1010.12 W (893 samples)
[benchmark] Temp: avg 56.9059 C min 49 C max 59 C (893 samples)
[benchmark] Throttle: SwPowerCap
Average Runtime: 1682.16 us
Average Throughput: 5229.06 TFLOPs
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
[warmup] Power: avg 230.192 W min 230.192 W max 230.192 W (1 samples)
[warmup] Temp: avg 40 C min 40 C max 40 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 230.192 W min 230.192 W max 230.192 W (1 samples)
[benchmark] Temp: avg 40 C min 40 C max 40 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 6.45216 us
Average Throughput: 332.832 TFLOPs
abs mean:      8.68347
abs max:         53.75
err mean:            0
err max:             0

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
[warmup] Power: avg 247.127 W min 247.127 W max 247.127 W (1 samples)
[warmup] Temp: avg 40 C min 40 C max 40 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 247.127 W min 247.127 W max 247.127 W (1 samples)
[benchmark] Temp: avg 40 C min 40 C max 40 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 8.3456 us
Average Throughput: 2058.55 TFLOPs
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
[warmup] Power: avg 284.751 W min 284.751 W max 284.751 W (1 samples)
[warmup] Temp: avg 43 C min 43 C max 43 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (3 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (3 samples)
[benchmark] Power: avg 284.751 W min 284.751 W max 284.751 W (3 samples)
[benchmark] Temp: avg 43 C min 43 C max 43 C (3 samples)
[benchmark] Throttle: none
Average Runtime: 29.7334 us
Average Throughput: 4622.37 TFLOPs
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
[warmup] Energy Draw: 24 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 405.639 W min 405.639 W max 405.639 W (1 samples)
[warmup] Temp: avg 44 C min 44 C max 44 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 112 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (87 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (87 samples)
[benchmark] Power: avg 424.527 W min 405.639 W max 429.805 W (87 samples)
[benchmark] Temp: avg 42.4598 C min 42 C max 44 C (87 samples)
[benchmark] Throttle: none
Average Runtime: 213.217 us
Average Throughput: 5156.77 TFLOPs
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
[warmup] Energy Draw: 35 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 427.615 W min 427.615 W max 427.615 W (1 samples)
[warmup] Temp: avg 45 C min 45 C max 45 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 925 J
[benchmark] SM Clock: avg 1400.97 MHz min 1282 MHz max 1965 MHz (861 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (861 samples)
[benchmark] Power: avg 701.483 W min 427.615 W max 981.366 W (861 samples)
[benchmark] Temp: avg 54.5668 C min 45 C max 56 C (861 samples)
[benchmark] Throttle: SwPowerCap
Average Runtime: 1653.48 us
Average Throughput: 5319.73 TFLOPs
abs mean:      34.7452
abs max:           251
err mean:            0
err max:             0
```

# evict_last + no final cluster barrier

## Overview

Per-run throughput (TFLOPS), all `make bench` invocations.

### 10 Warmup Iterations

| Matrix Size | Run 1   | Run 2   | Run 3   | Run 4   | Run 5   | Avg      | % cuBLASLt |
|-------------|---------|---------|---------|---------|---------|----------|------------|
| 1024        | 320.375 | 322.794 | 332.321 | 322.809 | 336.993 | 327.058  | 90.4       |
| 2048        | 1997.96 | 2005.34 | 1996.69 | 1955.96 | 2017.93 | 1994.776 | 83.1       |
| 4096        | 4452.91 | 4463.6  | 4442.5  | 4392.21 | 4450.14 | 4440.272 | 89.3       |
| 8192        | 5993.07 | 5848.25 | 5757.24 | 5603.59 | 5832.48 | 5806.926 | 95.5       |
| 16384       | 5692.96 | 5372.33 | 5393.48 | 5335.06 | 5684.24 | 5495.614 | 92.0       |

### 500 Warmup Iterations

| Matrix Size | Run 1   | Run 2   | Run 3   | Run 4   | Run 5   | Avg      | % cuBLASLt |
|-------------|---------|---------|---------|---------|---------|----------|------------|
| 1024        | 328.482 | 332.008 | 329.53  | 329.094 | 334.191 | 330.661  | 88.1       |
| 2048        | 2028.76 | 2013.62 | 1949.85 | 1974.3  | 2010    | 1995.306 | 80.4       |
| 4096        | 4563.77 | 4444.02 | 4588.54 | 4469.36 | 4496.08 | 4512.354 | 90.0       |
| 8192        | 4929.72 | 4732.84 | 4902.01 | 5452.65 | 5280.03 | 5059.450 | 94.4       |
| 16384       | 4941.54 | 4745.11 | 4976.61 | 4794.5  | 5165.17 | 4924.586 | 89.8       |

## 10 Warmup Iterations

Averaged over 5 runs (`make bench`), 10 warmup iterations, uniform distribution [-1, 1].

| Matrix Size | Run 1   | Run 2   | Run 3   | Run 4   | Run 5   | Avg      | % cuBLASLt |
|-------------|---------|---------|---------|---------|---------|----------|------------|
| 1024        | 320.375 | 322.794 | 332.321 | 322.809 | 336.993 | 327.058  | 90.4       |
| 2048        | 1997.96 | 2005.34 | 1996.69 | 1955.96 | 2017.93 | 1994.776 | 83.1       |
| 4096        | 4452.91 | 4463.6  | 4442.5  | 4392.21 | 4450.14 | 4440.272 | 89.3       |
| 8192        | 5993.07 | 5848.25 | 5757.24 | 5603.59 | 5832.48 | 5806.926 | 95.5       |
| 16384       | 5692.96 | 5372.33 | 5393.48 | 5335.06 | 5684.24 | 5495.614 | 92.0       |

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
[warmup] SM Clock: (no samples)
[warmup] Mem Clock: (no samples)
[warmup] Power: (no samples)
[warmup] Temp: (no samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 191.492 W min 191.492 W max 191.492 W (1 samples)
[benchmark] Temp: avg 29 C min 29 C max 29 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 6.70304 us
Average Throughput: 320.375 TFLOPs
abs mean:      8.68347
abs max:         53.75
err mean:            0
err max:             0

Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Quantized inputs
Computed reference GEMM on device
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 0 J
[warmup] SM Clock: (no samples)
[warmup] Mem Clock: (no samples)
[warmup] Power: (no samples)
[warmup] Temp: (no samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 24 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 206.564 W min 206.564 W max 206.564 W (1 samples)
[benchmark] Temp: avg 30 C min 30 C max 30 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 8.59872 us
Average Throughput: 1997.96 TFLOPs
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
[warmup] Power: avg 220.293 W min 220.293 W max 220.293 W (1 samples)
[warmup] Temp: avg 31 C min 31 C max 31 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: (no samples)
[benchmark] Mem Clock: (no samples)
[benchmark] Power: (no samples)
[benchmark] Temp: (no samples)
[benchmark] Throttle: none
Average Runtime: 30.865 us
Average Throughput: 4452.91 TFLOPs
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
[warmup] SM Clock: (no samples)
[warmup] Mem Clock: (no samples)
[warmup] Power: (no samples)
[warmup] Temp: (no samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 362.792 W min 362.792 W max 362.792 W (1 samples)
[benchmark] Temp: avg 32 C min 32 C max 32 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 183.464 us
Average Throughput: 5993.07 TFLOPs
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
[warmup] SM Clock: (no samples)
[warmup] Mem Clock: (no samples)
[warmup] Power: (no samples)
[warmup] Temp: (no samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 196 J
[benchmark] SM Clock: avg 1867.89 MHz min 1177 MHz max 1965 MHz (105 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (105 samples)
[benchmark] Power: avg 424.78 W min 389.394 W max 502.266 W (105 samples)
[benchmark] Temp: avg 37.4667 C min 37 C max 44 C (105 samples)
[benchmark] Throttle: SwPowerCap
Average Runtime: 1545.08 us
Average Throughput: 5692.96 TFLOPs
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
[warmup] Power: avg 189.369 W min 189.369 W max 189.369 W (1 samples)
[warmup] Temp: avg 39 C min 39 C max 39 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 189.369 W min 189.369 W max 189.369 W (1 samples)
[benchmark] Temp: avg 39 C min 39 C max 39 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 6.6528 us
Average Throughput: 322.794 TFLOPs
abs mean:      8.68347
abs max:         53.75
err mean:            0
err max:             0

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
[warmup] Power: avg 207.592 W min 207.592 W max 207.592 W (1 samples)
[warmup] Temp: avg 39 C min 39 C max 39 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 207.592 W min 207.592 W max 207.592 W (1 samples)
[benchmark] Temp: avg 39 C min 39 C max 39 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 8.56704 us
Average Throughput: 2005.34 TFLOPs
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
[warmup] Power: avg 234.614 W min 234.614 W max 234.614 W (1 samples)
[warmup] Temp: avg 41 C min 41 C max 41 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (3 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (3 samples)
[benchmark] Power: avg 234.614 W min 234.614 W max 234.614 W (3 samples)
[benchmark] Temp: avg 41 C min 41 C max 41 C (3 samples)
[benchmark] Throttle: none
Average Runtime: 30.791 us
Average Throughput: 4463.6 TFLOPs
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
[warmup] Energy Draw: 32 J
[warmup] SM Clock: (no samples)
[warmup] Mem Clock: (no samples)
[warmup] Power: (no samples)
[warmup] Temp: (no samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (7 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (7 samples)
[benchmark] Power: avg 383.13 W min 383.13 W max 383.13 W (7 samples)
[benchmark] Temp: avg 43 C min 43 C max 43 C (7 samples)
[benchmark] Throttle: none
Average Runtime: 188.007 us
Average Throughput: 5848.25 TFLOPs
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
[warmup] SM Clock: (no samples)
[warmup] Mem Clock: (no samples)
[warmup] Power: (no samples)
[warmup] Temp: (no samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 181 J
[benchmark] SM Clock: avg 1643.92 MHz min 1305 MHz max 1965 MHz (111 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (111 samples)
[benchmark] Power: avg 415.12 W min 378.135 W max 454.159 W (111 samples)
[benchmark] Temp: avg 46.8919 C min 43 C max 51 C (111 samples)
[benchmark] Throttle: SwPowerCap
Average Runtime: 1637.3 us
Average Throughput: 5372.33 TFLOPs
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
[warmup] Power: avg 218.431 W min 218.431 W max 218.431 W (1 samples)
[warmup] Temp: avg 26 C min 26 C max 26 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 25 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 218.431 W min 218.431 W max 218.431 W (1 samples)
[benchmark] Temp: avg 26 C min 26 C max 26 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 6.46208 us
Average Throughput: 332.321 TFLOPs
abs mean:      8.68347
abs max:         53.75
err mean:            0
err max:             0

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
[warmup] Power: avg 242.175 W min 242.175 W max 242.175 W (1 samples)
[warmup] Temp: avg 26 C min 26 C max 26 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 242.175 W min 242.175 W max 242.175 W (1 samples)
[benchmark] Temp: avg 26 C min 26 C max 26 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 8.60416 us
Average Throughput: 1996.69 TFLOPs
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
[warmup] Power: avg 272.034 W min 272.034 W max 272.034 W (1 samples)
[warmup] Temp: avg 29 C min 29 C max 29 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (3 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (3 samples)
[benchmark] Power: avg 272.034 W min 272.034 W max 272.034 W (3 samples)
[benchmark] Temp: avg 29 C min 29 C max 29 C (3 samples)
[benchmark] Throttle: none
Average Runtime: 30.9373 us
Average Throughput: 4442.5 TFLOPs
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
[warmup] Power: avg 416.395 W min 416.395 W max 416.395 W (1 samples)
[warmup] Temp: avg 31 C min 31 C max 31 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (16 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (16 samples)
[benchmark] Power: avg 416.395 W min 416.395 W max 416.395 W (16 samples)
[benchmark] Temp: avg 31 C min 31 C max 31 C (16 samples)
[benchmark] Throttle: none
Average Runtime: 190.979 us
Average Throughput: 5757.24 TFLOPs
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
[warmup] Power: avg 411.696 W min 411.696 W max 411.696 W (1 samples)
[warmup] Temp: avg 31 C min 31 C max 31 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 175 J
[benchmark] SM Clock: avg 1621.26 MHz min 1080 MHz max 1965 MHz (153 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (153 samples)
[benchmark] Power: avg 441.316 W min 411.696 W max 524.815 W (153 samples)
[benchmark] Temp: avg 34.281 C min 31 C max 39 C (153 samples)
[benchmark] Throttle: SwPowerCap
Average Runtime: 1630.88 us
Average Throughput: 5393.48 TFLOPs
abs mean:      34.7452
abs max:           251
err mean:            0
err max:             0


    8 bytes stack frame, 8 bytes spill stores, 8 bytes spill loads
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
[warmup] Energy Draw: 26 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 257.569 W min 257.569 W max 257.569 W (1 samples)
[warmup] Temp: avg 32 C min 32 C max 32 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 257.569 W min 257.569 W max 257.569 W (1 samples)
[benchmark] Temp: avg 32 C min 32 C max 32 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 6.65248 us
Average Throughput: 322.809 TFLOPs
abs mean:      8.68347
abs max:         53.75
err mean:            0
err max:             0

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
[warmup] Power: avg 261.862 W min 261.862 W max 261.862 W (1 samples)
[warmup] Temp: avg 33 C min 33 C max 33 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (2 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (2 samples)
[benchmark] Power: avg 261.862 W min 261.862 W max 261.862 W (2 samples)
[benchmark] Temp: avg 33 C min 33 C max 33 C (2 samples)
[benchmark] Throttle: none
Average Runtime: 8.78336 us
Average Throughput: 1955.96 TFLOPs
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
[warmup] Energy Draw: 31 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 288.375 W min 288.375 W max 288.375 W (1 samples)
[warmup] Temp: avg 35 C min 35 C max 35 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (3 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (3 samples)
[benchmark] Power: avg 288.375 W min 288.375 W max 288.375 W (3 samples)
[benchmark] Temp: avg 35 C min 35 C max 35 C (3 samples)
[benchmark] Throttle: none
Average Runtime: 31.2915 us
Average Throughput: 4392.21 TFLOPs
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
[warmup] Power: avg 434.191 W min 434.191 W max 434.191 W (1 samples)
[warmup] Temp: avg 35 C min 35 C max 35 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (18 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (18 samples)
[benchmark] Power: avg 427.616 W min 427.616 W max 427.616 W (18 samples)
[benchmark] Temp: avg 35 C min 35 C max 35 C (18 samples)
[benchmark] Throttle: none
Average Runtime: 196.216 us
Average Throughput: 5603.59 TFLOPs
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
[warmup] Energy Draw: 38 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 445.34 W min 445.34 W max 445.34 W (1 samples)
[warmup] Temp: avg 39 C min 39 C max 39 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 201 J
[benchmark] SM Clock: avg 1739.28 MHz min 1372 MHz max 1965 MHz (155 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (155 samples)
[benchmark] Power: avg 470.194 W min 445.34 W max 509.631 W (155 samples)
[benchmark] Temp: avg 41.8065 C min 39 C max 45 C (155 samples)
[benchmark] Throttle: SwPowerCap
Average Runtime: 1648.73 us
Average Throughput: 5335.06 TFLOPs
abs mean:      34.7452
abs max:           251
err mean:            0
err max:             0


    8 bytes stack frame, 8 bytes spill stores, 8 bytes spill loads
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
[warmup] Energy Draw: 20 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 186.868 W min 186.868 W max 186.868 W (1 samples)
[warmup] Temp: avg 41 C min 41 C max 41 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (2 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (2 samples)
[benchmark] Power: avg 186.868 W min 186.868 W max 186.868 W (2 samples)
[benchmark] Temp: avg 41 C min 41 C max 41 C (2 samples)
[benchmark] Throttle: none
Average Runtime: 6.37248 us
Average Throughput: 336.993 TFLOPs
abs mean:      8.68347
abs max:         53.75
err mean:            0
err max:             0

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
[warmup] Power: avg 195.417 W min 195.417 W max 195.417 W (1 samples)
[warmup] Temp: avg 41 C min 41 C max 41 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 195.417 W min 195.417 W max 195.417 W (1 samples)
[benchmark] Temp: avg 41 C min 41 C max 41 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 8.5136 us
Average Throughput: 2017.93 TFLOPs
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
[warmup] Power: avg 222.656 W min 222.656 W max 222.656 W (1 samples)
[warmup] Temp: avg 44 C min 44 C max 44 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (3 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (3 samples)
[benchmark] Power: avg 222.656 W min 222.656 W max 222.656 W (3 samples)
[benchmark] Temp: avg 44 C min 44 C max 44 C (3 samples)
[benchmark] Throttle: none
Average Runtime: 30.8842 us
Average Throughput: 4450.14 TFLOPs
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
[warmup] Power: avg 371.708 W min 371.708 W max 371.708 W (1 samples)
[warmup] Temp: avg 47 C min 47 C max 47 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (18 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (18 samples)
[benchmark] Power: avg 371.708 W min 371.708 W max 371.708 W (18 samples)
[benchmark] Temp: avg 47 C min 47 C max 47 C (18 samples)
[benchmark] Throttle: none
Average Runtime: 188.515 us
Average Throughput: 5832.48 TFLOPs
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
[warmup] Power: avg 381.768 W min 381.768 W max 381.768 W (1 samples)
[warmup] Temp: avg 49 C min 49 C max 49 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 185 J
[benchmark] SM Clock: avg 1830 MHz min 1155 MHz max 1965 MHz (144 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (144 samples)
[benchmark] Power: avg 406.212 W min 381.768 W max 479.23 W (144 samples)
[benchmark] Temp: avg 53.3333 C min 49 C max 56 C (144 samples)
[benchmark] Throttle: SwPowerCap
Average Runtime: 1547.45 us
Average Throughput: 5684.24 TFLOPs
abs mean:      34.7452
abs max:           251
err mean:            0
err max:             0
```

---

## 500 Warmup Iterations

Averaged over 5 runs (`make bench`), 500 warmup iterations, uniform distribution [-1, 1].

| Matrix Size | Run 1   | Run 2   | Run 3   | Run 4   | Run 5   | Avg      | % cuBLASLt |
|-------------|---------|---------|---------|---------|---------|----------|------------|
| 1024        | 328.482 | 332.008 | 329.53  | 329.094 | 334.191 | 330.661  | 88.1       |
| 2048        | 2028.76 | 2013.62 | 1949.85 | 1974.3  | 2010    | 1995.306 | 80.4       |
| 4096        | 4563.77 | 4444.02 | 4588.54 | 4469.36 | 4496.08 | 4512.354 | 90.0       |
| 8192        | 4929.72 | 4732.84 | 4902.01 | 5452.65 | 5280.03 | 5059.450 | 94.4       |
| 16384       | 4941.54 | 4745.11 | 4976.61 | 4794.5  | 5165.17 | 4924.586 | 89.8       |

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
[warmup] Power: avg 224.084 W min 224.084 W max 224.084 W (1 samples)
[warmup] Temp: avg 31 C min 31 C max 31 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 224.084 W min 224.084 W max 224.084 W (1 samples)
[benchmark] Temp: avg 31 C min 31 C max 31 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 6.5376 us
Average Throughput: 328.482 TFLOPs
abs mean:      8.68347
abs max:         53.75
err mean:            0
err max:             0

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
[warmup] Power: avg 247.716 W min 247.716 W max 247.716 W (1 samples)
[warmup] Temp: avg 31 C min 31 C max 31 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (2 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (2 samples)
[benchmark] Power: avg 252.556 W min 252.556 W max 252.556 W (2 samples)
[benchmark] Temp: avg 31 C min 31 C max 31 C (2 samples)
[benchmark] Throttle: none
Average Runtime: 8.46816 us
Average Throughput: 2028.76 TFLOPs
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
[warmup] Power: avg 275.375 W min 275.375 W max 275.375 W (1 samples)
[warmup] Temp: avg 34 C min 34 C max 34 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 70 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (6 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (6 samples)
[benchmark] Power: avg 275.375 W min 275.375 W max 275.375 W (6 samples)
[benchmark] Temp: avg 34 C min 34 C max 34 C (6 samples)
[benchmark] Throttle: none
Average Runtime: 30.1152 us
Average Throughput: 4563.77 TFLOPs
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
[warmup] Energy Draw: 39 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 420.327 W min 420.327 W max 420.327 W (1 samples)
[warmup] Temp: avg 36 C min 36 C max 36 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 126 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (65 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (65 samples)
[benchmark] Power: avg 447.185 W min 420.327 W max 448.038 W (65 samples)
[benchmark] Temp: avg 34.0923 C min 34 C max 36 C (65 samples)
[benchmark] Throttle: none
Average Runtime: 223.037 us
Average Throughput: 4929.72 TFLOPs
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
[warmup] Energy Draw: 91 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 391.15 W min 391.15 W max 391.15 W (1 samples)
[warmup] Temp: avg 34 C min 34 C max 34 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 909 J
[benchmark] SM Clock: avg 1163.77 MHz min 1057 MHz max 1320 MHz (825 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (825 samples)
[benchmark] Power: avg 723.877 W min 465.919 W max 1022.32 W (825 samples)
[benchmark] Temp: avg 45.3964 C min 34 C max 47 C (825 samples)
[benchmark] Throttle: SwPowerCap
Average Runtime: 1780.03 us
Average Throughput: 4941.54 TFLOPs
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
[warmup] Power: avg 222.98 W min 222.98 W max 222.98 W (1 samples)
[warmup] Temp: avg 27 C min 27 C max 27 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 227.712 W min 227.712 W max 227.712 W (1 samples)
[benchmark] Temp: avg 27 C min 27 C max 27 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 6.46816 us
Average Throughput: 332.008 TFLOPs
abs mean:      8.68347
abs max:         53.75
err mean:            0
err max:             0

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
[warmup] Power: avg 250.493 W min 250.493 W max 250.493 W (1 samples)
[warmup] Temp: avg 27 C min 27 C max 27 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 250.493 W min 250.493 W max 250.493 W (1 samples)
[benchmark] Temp: avg 27 C min 27 C max 27 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 8.53184 us
Average Throughput: 2013.62 TFLOPs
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
[warmup] Power: avg 267.736 W min 267.736 W max 267.736 W (1 samples)
[warmup] Temp: avg 30 C min 30 C max 30 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (3 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (3 samples)
[benchmark] Power: avg 282.396 W min 282.396 W max 282.396 W (3 samples)
[benchmark] Temp: avg 30 C min 30 C max 30 C (3 samples)
[benchmark] Throttle: none
Average Runtime: 30.9267 us
Average Throughput: 4444.02 TFLOPs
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
[warmup] Power: avg 424.419 W min 424.419 W max 424.419 W (1 samples)
[warmup] Temp: avg 32 C min 32 C max 32 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 67 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (82 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (82 samples)
[benchmark] Power: avg 431.183 W min 424.419 W max 431.352 W (82 samples)
[benchmark] Temp: avg 32 C min 32 C max 32 C (82 samples)
[benchmark] Throttle: none
Average Runtime: 232.316 us
Average Throughput: 4732.84 TFLOPs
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
[warmup] Power: avg 434.434 W min 434.434 W max 434.434 W (1 samples)
[warmup] Temp: avg 33 C min 33 C max 33 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 1079 J
[benchmark] SM Clock: avg 1208.36 MHz min 997 MHz max 1965 MHz (999 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (999 samples)
[benchmark] Power: avg 732.537 W min 434.434 W max 1021.1 W (999 samples)
[benchmark] Temp: avg 40.6196 C min 33 C max 43 C (999 samples)
[benchmark] Throttle: SwPowerCap
Average Runtime: 1853.72 us
Average Throughput: 4745.11 TFLOPs
abs mean:      34.7452
abs max:           251
err mean:            0
err max:             0


    8 bytes stack frame, 8 bytes spill stores, 8 bytes spill loads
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
[warmup] Power: avg 217.782 W min 217.782 W max 217.782 W (1 samples)
[warmup] Temp: avg 30 C min 30 C max 30 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (2 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (2 samples)
[benchmark] Power: avg 217.782 W min 217.782 W max 217.782 W (2 samples)
[benchmark] Temp: avg 30 C min 30 C max 30 C (2 samples)
[benchmark] Throttle: none
Average Runtime: 6.5168 us
Average Throughput: 329.53 TFLOPs
abs mean:      8.68347
abs max:         53.75
err mean:            0
err max:             0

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
[warmup] Power: avg 239.346 W min 239.346 W max 239.346 W (1 samples)
[warmup] Temp: avg 30 C min 30 C max 30 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 239.346 W min 239.346 W max 239.346 W (1 samples)
[benchmark] Temp: avg 30 C min 30 C max 30 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 8.81088 us
Average Throughput: 1949.85 TFLOPs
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
[warmup] Power: avg 265.926 W min 265.926 W max 265.926 W (1 samples)
[warmup] Temp: avg 32 C min 32 C max 32 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (9 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (9 samples)
[benchmark] Power: avg 265.926 W min 265.926 W max 265.926 W (9 samples)
[benchmark] Temp: avg 32 C min 32 C max 32 C (9 samples)
[benchmark] Throttle: none
Average Runtime: 29.9526 us
Average Throughput: 4588.54 TFLOPs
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
[warmup] Power: avg 403.541 W min 403.541 W max 403.541 W (1 samples)
[warmup] Temp: avg 35 C min 35 C max 35 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 72 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (90 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (90 samples)
[benchmark] Power: avg 414.557 W min 403.541 W max 474.359 W (90 samples)
[benchmark] Temp: avg 35.8667 C min 35 C max 41 C (90 samples)
[benchmark] Throttle: SwPowerCap
Average Runtime: 224.298 us
Average Throughput: 4902.01 TFLOPs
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
[warmup] Power: avg 416.725 W min 416.725 W max 416.725 W (1 samples)
[warmup] Temp: avg 36 C min 36 C max 36 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 994 J
[benchmark] SM Clock: avg 1247.22 MHz min 1102 MHz max 1965 MHz (947 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (947 samples)
[benchmark] Power: avg 710.804 W min 416.725 W max 1015.61 W (947 samples)
[benchmark] Temp: avg 43.6727 C min 35 C max 46 C (947 samples)
[benchmark] Throttle: SwPowerCap
Average Runtime: 1767.49 us
Average Throughput: 4976.61 TFLOPs
abs mean:      34.7452
abs max:           251
err mean:            0
err max:             0


    8 bytes stack frame, 8 bytes spill stores, 8 bytes spill loads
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
[warmup] Energy Draw: 26 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 228.487 W min 228.487 W max 228.487 W (1 samples)
[warmup] Temp: avg 27 C min 27 C max 27 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 228.487 W min 228.487 W max 228.487 W (1 samples)
[benchmark] Temp: avg 27 C min 27 C max 27 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 6.52544 us
Average Throughput: 329.094 TFLOPs
abs mean:      8.68347
abs max:         53.75
err mean:            0
err max:             0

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
[warmup] Power: avg 250.365 W min 250.365 W max 250.365 W (1 samples)
[warmup] Temp: avg 27 C min 27 C max 27 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 250.365 W min 250.365 W max 250.365 W (1 samples)
[benchmark] Temp: avg 27 C min 27 C max 27 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 8.70176 us
Average Throughput: 1974.3 TFLOPs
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
[warmup] Power: avg 277.807 W min 277.807 W max 277.807 W (1 samples)
[warmup] Temp: avg 29 C min 29 C max 29 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (6 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (6 samples)
[benchmark] Power: avg 277.807 W min 277.807 W max 277.807 W (6 samples)
[benchmark] Temp: avg 29 C min 29 C max 29 C (6 samples)
[benchmark] Throttle: none
Average Runtime: 30.7514 us
Average Throughput: 4469.36 TFLOPs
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
[warmup] Power: avg 423.661 W min 423.661 W max 423.661 W (1 samples)
[warmup] Temp: avg 32 C min 32 C max 32 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 87 J
[benchmark] SM Clock: avg 1894.18 MHz min 1485 MHz max 1965 MHz (61 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (61 samples)
[benchmark] Power: avg 431.548 W min 423.661 W max 483.798 W (61 samples)
[benchmark] Temp: avg 31.8852 C min 31 C max 32 C (61 samples)
[benchmark] Throttle: SwPowerCap
Average Runtime: 201.647 us
Average Throughput: 5452.65 TFLOPs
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
[warmup] Power: avg 434.217 W min 434.217 W max 434.217 W (1 samples)
[warmup] Temp: avg 34 C min 34 C max 34 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 1099 J
[benchmark] SM Clock: avg 1206.37 MHz min 1027 MHz max 1965 MHz (982 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (982 samples)
[benchmark] Power: avg 738.243 W min 434.217 W max 1013.96 W (982 samples)
[benchmark] Temp: avg 40.4328 C min 32 C max 43 C (982 samples)
[benchmark] Throttle: SwPowerCap
Average Runtime: 1834.62 us
Average Throughput: 4794.5 TFLOPs
abs mean:      34.7452
abs max:           251
err mean:            0
err max:             0


    8 bytes stack frame, 8 bytes spill stores, 8 bytes spill loads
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
[warmup] Power: avg 199.257 W min 199.257 W max 199.257 W (1 samples)
[warmup] Temp: avg 38 C min 38 C max 38 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: (no samples)
[benchmark] Mem Clock: (no samples)
[benchmark] Power: (no samples)
[benchmark] Temp: (no samples)
[benchmark] Throttle: none
Average Runtime: 6.42592 us
Average Throughput: 334.191 TFLOPs
abs mean:      8.68347
abs max:         53.75
err mean:            0
err max:             0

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
[warmup] Power: avg 200.576 W min 200.576 W max 200.576 W (1 samples)
[warmup] Temp: avg 38 C min 38 C max 38 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 200.576 W min 200.576 W max 200.576 W (1 samples)
[benchmark] Temp: avg 38 C min 38 C max 38 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 8.5472 us
Average Throughput: 2010 TFLOPs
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
[warmup] Power: avg 224.717 W min 224.717 W max 224.717 W (1 samples)
[warmup] Temp: avg 41 C min 41 C max 41 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (3 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (3 samples)
[benchmark] Power: avg 224.717 W min 224.717 W max 224.717 W (3 samples)
[benchmark] Temp: avg 41 C min 41 C max 41 C (3 samples)
[benchmark] Throttle: none
Average Runtime: 30.5686 us
Average Throughput: 4496.08 TFLOPs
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
[warmup] Energy Draw: 33 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 373.285 W min 373.285 W max 373.285 W (1 samples)
[warmup] Temp: avg 41 C min 41 C max 41 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 110 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (69 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (69 samples)
[benchmark] Power: avg 392.4 W min 373.285 W max 439.232 W (69 samples)
[benchmark] Temp: avg 43.4783 C min 41 C max 50 C (69 samples)
[benchmark] Throttle: none
Average Runtime: 208.24 us
Average Throughput: 5280.03 TFLOPs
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
[warmup] Power: avg 383.688 W min 383.688 W max 383.688 W (1 samples)
[warmup] Temp: avg 43 C min 43 C max 43 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 994 J
[benchmark] SM Clock: avg 1381.14 MHz min 1237 MHz max 1965 MHz (703 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (703 samples)
[benchmark] Power: avg 682.828 W min 383.688 W max 978.435 W (703 samples)
[benchmark] Temp: avg 53.4623 C min 43 C max 55 C (703 samples)
[benchmark] Throttle: SwPowerCap
Average Runtime: 1702.96 us
Average Throughput: 5165.17 TFLOPs
abs mean:      34.7452
abs max:           251
err mean:            0
err max:             0
```


# With Load Cache Policy (evict_last)

## Overview

Per-run throughput (TFLOPS), all `make bench` invocations.

### 10 Warmup Iterations

| Matrix Size | Run 1   | Run 2   | Run 3   | Run 4   | Run 5   | Avg      | % cuBLASLt |
|-------------|---------|---------|---------|---------|---------|----------|------------|
| 1024        | 316     | 311.482 | 312.979 | 309.343 | 314.239 | 312.809  | 86.4       |
| 2048        | 1922.41 | 1911.73 | 1892.32 | 1902.85 | 1929.25 | 1911.712 | 79.7       |
| 4096        | 4307.76 | 4324.5  | 4288.66 | 4317.68 | 4355.91 | 4318.902 | 86.8       |
| 8192        | 5799.85 | 5520.16 | 5991.7  | 5789.29 | 5782.4  | 5776.680 | 95.0       |
| 16384       | 5524.78 | 5210.3  | 5751.11 | 5390.13 | 5378.38 | 5450.940 | 91.2       |

### 500 Warmup Iterations

| Matrix Size | Run 1   | Run 2   | Run 3   | Run 4   | Run 5   | Avg      | % cuBLASLt |
|-------------|---------|---------|---------|---------|---------|----------|------------|
| 1024        | 312.309 | 308.249 | 316.193 | 317.03  | 319.871 | 314.730  | 83.8       |
| 2048        | 1916.3  | 1976.26 | 1925.17 | 1931.82 | 1895.4  | 1928.990 | 77.8       |
| 4096        | 4436.77 | 4457.26 | 4477.28 | 4330.96 | 4337.96 | 4408.046 | 88.0       |
| 8192        | 5058.82 | 5486.31 | 4856.98 | 5087.84 | 5029.94 | 5103.978 | 95.3       |
| 16384       | 4939.15 | 5083.97 | 5067.24 | 5187.94 | 4800.29 | 5015.718 | 91.4       |

## 10 Warmup Iterations

Averaged over 5 runs (`make bench`), 10 warmup iterations, uniform distribution [-1, 1].

| Matrix Size | Run 1   | Run 2   | Run 3   | Run 4   | Run 5   | Avg      | % cuBLASLt |
|-------------|---------|---------|---------|---------|---------|----------|------------|
| 1024        | 316     | 311.482 | 312.979 | 309.343 | 314.239 | 312.809  | 86.4       |
| 2048        | 1922.41 | 1911.73 | 1892.32 | 1902.85 | 1929.25 | 1911.712 | 79.7       |
| 4096        | 4307.76 | 4324.5  | 4288.66 | 4317.68 | 4355.91 | 4318.902 | 86.8       |
| 8192        | 5799.85 | 5520.16 | 5991.7  | 5789.29 | 5782.4  | 5776.680 | 95.0       |
| 16384       | 5524.78 | 5210.3  | 5751.11 | 5390.13 | 5378.38 | 5450.940 | 91.2       |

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
[warmup] Power: avg 180.406 W min 180.406 W max 180.406 W (1 samples)
[warmup] Temp: avg 38 C min 38 C max 38 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 180.406 W min 180.406 W max 180.406 W (1 samples)
[benchmark] Temp: avg 38 C min 38 C max 38 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 6.79584 us
Average Throughput: 316 TFLOPs
abs mean:      8.68347
abs max:         53.75
err mean:            0
err max:             0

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
[warmup] Power: avg 207.928 W min 207.928 W max 207.928 W (1 samples)
[warmup] Temp: avg 38 C min 38 C max 38 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (2 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (2 samples)
[benchmark] Power: avg 207.928 W min 207.928 W max 207.928 W (2 samples)
[benchmark] Temp: avg 38 C min 38 C max 38 C (2 samples)
[benchmark] Throttle: none
Average Runtime: 8.93664 us
Average Throughput: 1922.41 TFLOPs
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
[warmup] Power: avg 232.153 W min 232.153 W max 232.153 W (1 samples)
[warmup] Temp: avg 40 C min 40 C max 40 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (4 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (4 samples)
[benchmark] Power: avg 232.153 W min 232.153 W max 232.153 W (4 samples)
[benchmark] Temp: avg 40 C min 40 C max 40 C (4 samples)
[benchmark] Throttle: none
Average Runtime: 31.905 us
Average Throughput: 4307.76 TFLOPs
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
[warmup] Power: avg 381.107 W min 381.107 W max 381.107 W (1 samples)
[warmup] Temp: avg 43 C min 43 C max 43 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (19 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (19 samples)
[benchmark] Power: avg 381.107 W min 381.107 W max 381.107 W (19 samples)
[benchmark] Temp: avg 43 C min 43 C max 43 C (19 samples)
[benchmark] Throttle: none
Average Runtime: 189.576 us
Average Throughput: 5799.85 TFLOPs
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
[warmup] Power: avg 392.202 W min 392.202 W max 392.202 W (1 samples)
[warmup] Temp: avg 44 C min 44 C max 44 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 174 J
[benchmark] SM Clock: avg 1886.11 MHz min 1312 MHz max 1965 MHz (149 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (149 samples)
[benchmark] Power: avg 431.886 W min 392.202 W max 508.096 W (149 samples)
[benchmark] Temp: avg 44.2349 C min 43 C max 52 C (149 samples)
[benchmark] Throttle: SwPowerCap
Average Runtime: 1592.12 us
Average Throughput: 5524.78 TFLOPs
abs mean:      34.7452
abs max:           251
err mean:            0
err max:             0


    8 bytes stack frame, 8 bytes spill stores, 8 bytes spill loads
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
[warmup] Energy Draw: 26 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 258.286 W min 258.286 W max 258.286 W (1 samples)
[warmup] Temp: avg 48 C min 48 C max 48 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 258.286 W min 258.286 W max 258.286 W (1 samples)
[benchmark] Temp: avg 48 C min 48 C max 48 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 6.8944 us
Average Throughput: 311.482 TFLOPs
abs mean:      8.68347
abs max:         53.75
err mean:            0
err max:             0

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
[warmup] Power: avg 258.346 W min 258.346 W max 258.346 W (1 samples)
[warmup] Temp: avg 48 C min 48 C max 48 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 258.346 W min 258.346 W max 258.346 W (1 samples)
[benchmark] Temp: avg 48 C min 48 C max 48 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 8.98656 us
Average Throughput: 1911.73 TFLOPs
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
[warmup] Power: avg 277.086 W min 277.086 W max 277.086 W (1 samples)
[warmup] Temp: avg 51 C min 51 C max 51 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (3 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (3 samples)
[benchmark] Power: avg 287.929 W min 277.086 W max 293.35 W (3 samples)
[benchmark] Temp: avg 50.6667 C min 50 C max 51 C (3 samples)
[benchmark] Throttle: none
Average Runtime: 31.7814 us
Average Throughput: 4324.5 TFLOPs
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
[warmup] Power: avg 425.8 W min 425.8 W max 425.8 W (1 samples)
[warmup] Temp: avg 51 C min 51 C max 51 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 27 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (19 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (19 samples)
[benchmark] Power: avg 425.8 W min 425.8 W max 425.8 W (19 samples)
[benchmark] Temp: avg 51 C min 51 C max 51 C (19 samples)
[benchmark] Throttle: none
Average Runtime: 199.181 us
Average Throughput: 5520.16 TFLOPs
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
[warmup] Energy Draw: 42 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 456.292 W min 456.292 W max 456.292 W (1 samples)
[warmup] Temp: avg 55 C min 55 C max 55 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 199 J
[benchmark] SM Clock: avg 1796.97 MHz min 1252 MHz max 1965 MHz (157 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (157 samples)
[benchmark] Power: avg 489.57 W min 456.292 W max 543.992 W (157 samples)
[benchmark] Temp: avg 58.7325 C min 55 C max 61 C (157 samples)
[benchmark] Throttle: SwPowerCap
Average Runtime: 1688.21 us
Average Throughput: 5210.3 TFLOPs
abs mean:      34.7452
abs max:           251
err mean:            0
err max:             0


    8 bytes stack frame, 8 bytes spill stores, 8 bytes spill loads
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
[warmup] SM Clock: (no samples)
[warmup] Mem Clock: (no samples)
[warmup] Power: (no samples)
[warmup] Temp: (no samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 176.061 W min 176.061 W max 176.061 W (1 samples)
[benchmark] Temp: avg 33 C min 33 C max 33 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 6.86144 us
Average Throughput: 312.979 TFLOPs
abs mean:      8.68347
abs max:         53.75
err mean:            0
err max:             0

Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Quantized inputs
Computed reference GEMM on device
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 0 J
[warmup] SM Clock: (no samples)
[warmup] Mem Clock: (no samples)
[warmup] Power: (no samples)
[warmup] Temp: (no samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: (no samples)
[benchmark] Mem Clock: (no samples)
[benchmark] Power: (no samples)
[benchmark] Temp: (no samples)
[benchmark] Throttle: none
Average Runtime: 9.07872 us
Average Throughput: 1892.32 TFLOPs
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
[warmup] Power: avg 231.479 W min 231.479 W max 231.479 W (1 samples)
[warmup] Temp: avg 36 C min 36 C max 36 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (2 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (2 samples)
[benchmark] Power: avg 231.479 W min 231.479 W max 231.479 W (2 samples)
[benchmark] Temp: avg 36 C min 36 C max 36 C (2 samples)
[benchmark] Throttle: none
Average Runtime: 32.047 us
Average Throughput: 4288.66 TFLOPs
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
[warmup] SM Clock: (no samples)
[warmup] Mem Clock: (no samples)
[warmup] Power: (no samples)
[warmup] Temp: (no samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 26 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (9 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (9 samples)
[benchmark] Power: avg 372.771 W min 372.771 W max 372.771 W (9 samples)
[benchmark] Temp: avg 38 C min 38 C max 38 C (9 samples)
[benchmark] Throttle: none
Average Runtime: 183.506 us
Average Throughput: 5991.7 TFLOPs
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
[warmup] Power: avg 375.644 W min 375.644 W max 375.644 W (1 samples)
[warmup] Temp: avg 39 C min 39 C max 39 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 174 J
[benchmark] SM Clock: avg 1934.65 MHz min 1912 MHz max 1965 MHz (124 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (124 samples)
[benchmark] Power: avg 405.885 W min 375.644 W max 428.459 W (124 samples)
[benchmark] Temp: avg 42.9516 C min 39 C max 46 C (124 samples)
[benchmark] Throttle: none
Average Runtime: 1529.46 us
Average Throughput: 5751.11 TFLOPs
abs mean:      34.7452
abs max:           251
err mean:            0
err max:             0


    8 bytes stack frame, 8 bytes spill stores, 8 bytes spill loads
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
[warmup] SM Clock: (no samples)
[warmup] Mem Clock: (no samples)
[warmup] Power: (no samples)
[warmup] Temp: (no samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 186.165 W min 186.165 W max 186.165 W (1 samples)
[benchmark] Temp: avg 31 C min 31 C max 31 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 6.94208 us
Average Throughput: 309.343 TFLOPs
abs mean:      8.68347
abs max:         53.75
err mean:            0
err max:             0

Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Quantized inputs
Computed reference GEMM on device
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 0 J
[warmup] SM Clock: (no samples)
[warmup] Mem Clock: (no samples)
[warmup] Power: (no samples)
[warmup] Temp: (no samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 24 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 205.75 W min 205.75 W max 205.75 W (1 samples)
[benchmark] Temp: avg 31 C min 31 C max 31 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 9.02848 us
Average Throughput: 1902.85 TFLOPs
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
[warmup] SM Clock: (no samples)
[warmup] Mem Clock: (no samples)
[warmup] Power: (no samples)
[warmup] Temp: (no samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 233.952 W min 233.952 W max 233.952 W (1 samples)
[benchmark] Temp: avg 34 C min 34 C max 34 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 31.8317 us
Average Throughput: 4317.68 TFLOPs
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
[warmup] SM Clock: (no samples)
[warmup] Mem Clock: (no samples)
[warmup] Power: (no samples)
[warmup] Temp: (no samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 34 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (2 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (2 samples)
[benchmark] Power: avg 382.849 W min 382.849 W max 382.849 W (2 samples)
[benchmark] Temp: avg 34 C min 34 C max 34 C (2 samples)
[benchmark] Throttle: none
Average Runtime: 189.922 us
Average Throughput: 5789.29 TFLOPs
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
[warmup] SM Clock: (no samples)
[warmup] Mem Clock: (no samples)
[warmup] Power: (no samples)
[warmup] Temp: (no samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 182 J
[benchmark] SM Clock: avg 1621.24 MHz min 1185 MHz max 1965 MHz (136 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (136 samples)
[benchmark] Power: avg 428.469 W min 394.336 W max 503.038 W (136 samples)
[benchmark] Temp: avg 41.7353 C min 37 C max 45 C (136 samples)
[benchmark] Throttle: SwPowerCap
Average Runtime: 1631.89 us
Average Throughput: 5390.13 TFLOPs
abs mean:      34.7452
abs max:           251
err mean:            0
err max:             0


    8 bytes stack frame, 8 bytes spill stores, 8 bytes spill loads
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
[warmup] Power: avg 224.777 W min 224.777 W max 224.777 W (1 samples)
[warmup] Temp: avg 28 C min 28 C max 28 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 224.777 W min 224.777 W max 224.777 W (1 samples)
[benchmark] Temp: avg 28 C min 28 C max 28 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 6.83392 us
Average Throughput: 314.239 TFLOPs
abs mean:      8.68347
abs max:         53.75
err mean:            0
err max:             0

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
[warmup] Power: avg 240.461 W min 240.461 W max 240.461 W (1 samples)
[warmup] Temp: avg 28 C min 28 C max 28 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (2 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (2 samples)
[benchmark] Power: avg 240.461 W min 240.461 W max 240.461 W (2 samples)
[benchmark] Temp: avg 28 C min 28 C max 28 C (2 samples)
[benchmark] Throttle: none
Average Runtime: 8.90496 us
Average Throughput: 1929.25 TFLOPs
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
[warmup] Power: avg 269.893 W min 269.893 W max 269.893 W (1 samples)
[warmup] Temp: avg 30 C min 30 C max 30 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 35 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (3 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (3 samples)
[benchmark] Power: avg 269.893 W min 269.893 W max 269.893 W (3 samples)
[benchmark] Temp: avg 30 C min 30 C max 30 C (3 samples)
[benchmark] Throttle: none
Average Runtime: 31.5523 us
Average Throughput: 4355.91 TFLOPs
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
[warmup] Energy Draw: 31 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 403.068 W min 403.068 W max 403.068 W (1 samples)
[warmup] Temp: avg 33 C min 33 C max 33 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (19 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (19 samples)
[benchmark] Power: avg 403.068 W min 403.068 W max 403.068 W (19 samples)
[benchmark] Temp: avg 33 C min 33 C max 33 C (19 samples)
[benchmark] Throttle: none
Average Runtime: 190.148 us
Average Throughput: 5782.4 TFLOPs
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
[warmup] Power: avg 417.585 W min 417.585 W max 417.585 W (1 samples)
[warmup] Temp: avg 34 C min 34 C max 34 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 195 J
[benchmark] SM Clock: avg 1863.27 MHz min 1275 MHz max 1965 MHz (156 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (156 samples)
[benchmark] Power: avg 443.612 W min 417.585 W max 506.592 W (156 samples)
[benchmark] Temp: avg 39.1154 C min 34 C max 41 C (156 samples)
[benchmark] Throttle: SwPowerCap
Average Runtime: 1635.45 us
Average Throughput: 5378.38 TFLOPs
abs mean:      34.7452
abs max:           251
err mean:            0
err max:             0
```

---

## 500 Warmup Iterations

Averaged over 5 runs (`make bench`), 500 warmup iterations, uniform distribution [-1, 1].

| Matrix Size | Run 1   | Run 2   | Run 3   | Run 4   | Run 5   | Avg      | % cuBLASLt |
|-------------|---------|---------|---------|---------|---------|----------|------------|
| 1024        | 312.309 | 308.249 | 316.193 | 317.03  | 319.871 | 314.730  | 83.8       |
| 2048        | 1916.3  | 1976.26 | 1925.17 | 1931.82 | 1895.4  | 1928.990 | 77.8       |
| 4096        | 4436.77 | 4457.26 | 4477.28 | 4330.96 | 4337.96 | 4408.046 | 88.0       |
| 8192        | 5058.82 | 5486.31 | 4856.98 | 5087.84 | 5029.94 | 5103.978 | 95.3       |
| 16384       | 4939.15 | 5083.97 | 5067.24 | 5187.94 | 4800.29 | 5015.718 | 91.4       |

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
[warmup] Power: avg 216.422 W min 216.422 W max 216.422 W (1 samples)
[warmup] Temp: avg 37 C min 37 C max 37 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: (no samples)
[benchmark] Mem Clock: (no samples)
[benchmark] Power: (no samples)
[benchmark] Temp: (no samples)
[benchmark] Throttle: none
Average Runtime: 6.87616 us
Average Throughput: 312.309 TFLOPs
abs mean:      8.68347
abs max:         53.75
err mean:            0
err max:             0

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
[warmup] Power: avg 246.714 W min 246.714 W max 246.714 W (1 samples)
[warmup] Temp: avg 37 C min 37 C max 37 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 246.714 W min 246.714 W max 246.714 W (1 samples)
[benchmark] Temp: avg 37 C min 37 C max 37 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 8.96512 us
Average Throughput: 1916.3 TFLOPs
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
[warmup] Power: avg 266.429 W min 266.429 W max 266.429 W (1 samples)
[warmup] Temp: avg 40 C min 40 C max 40 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (5 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (5 samples)
[benchmark] Power: avg 266.429 W min 266.429 W max 266.429 W (5 samples)
[benchmark] Temp: avg 40 C min 40 C max 40 C (5 samples)
[benchmark] Throttle: none
Average Runtime: 30.9773 us
Average Throughput: 4436.77 TFLOPs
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
[warmup] Power: avg 404.515 W min 404.515 W max 404.515 W (1 samples)
[warmup] Temp: avg 40 C min 40 C max 40 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 100 J
[benchmark] SM Clock: avg 1762.2 MHz min 1627 MHz max 1965 MHz (40 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (40 samples)
[benchmark] Power: avg 439.995 W min 404.515 W max 469.025 W (40 samples)
[benchmark] Temp: avg 44.4 C min 40 C max 48 C (40 samples)
[benchmark] Throttle: none
Average Runtime: 217.346 us
Average Throughput: 5058.82 TFLOPs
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
[warmup] Energy Draw: 42 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 426.809 W min 426.809 W max 426.809 W (1 samples)
[warmup] Temp: avg 43 C min 43 C max 43 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 1018 J
[benchmark] SM Clock: avg 1225.67 MHz min 1072 MHz max 1965 MHz (953 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (953 samples)
[benchmark] Power: avg 726.842 W min 426.809 W max 1016.35 W (953 samples)
[benchmark] Temp: avg 51.0021 C min 43 C max 53 C (953 samples)
[benchmark] Throttle: SwPowerCap
Average Runtime: 1780.89 us
Average Throughput: 4939.15 TFLOPs
abs mean:      34.7452
abs max:           251
err mean:            0
err max:             0


    8 bytes stack frame, 8 bytes spill stores, 8 bytes spill loads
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
[warmup] Power: avg 211.032 W min 211.032 W max 211.032 W (1 samples)
[warmup] Temp: avg 30 C min 30 C max 30 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 211.032 W min 211.032 W max 211.032 W (1 samples)
[benchmark] Temp: avg 30 C min 30 C max 30 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 6.96672 us
Average Throughput: 308.249 TFLOPs
abs mean:      8.68347
abs max:         53.75
err mean:            0
err max:             0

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
[warmup] Power: avg 240.915 W min 240.915 W max 240.915 W (1 samples)
[warmup] Temp: avg 31 C min 31 C max 31 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 240.915 W min 240.915 W max 240.915 W (1 samples)
[benchmark] Temp: avg 31 C min 31 C max 31 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 8.69312 us
Average Throughput: 1976.26 TFLOPs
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
[warmup] Power: avg 272.762 W min 272.762 W max 272.762 W (1 samples)
[warmup] Temp: avg 33 C min 33 C max 33 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (4 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (4 samples)
[benchmark] Power: avg 272.762 W min 272.762 W max 272.762 W (4 samples)
[benchmark] Temp: avg 34 C min 34 C max 34 C (4 samples)
[benchmark] Throttle: none
Average Runtime: 30.8349 us
Average Throughput: 4457.26 TFLOPs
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
[warmup] Power: avg 413.24 W min 413.24 W max 413.24 W (1 samples)
[warmup] Temp: avg 36 C min 36 C max 36 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 121 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (80 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (80 samples)
[benchmark] Power: avg 428.94 W min 413.24 W max 429.343 W (80 samples)
[benchmark] Temp: avg 35.0375 C min 35 C max 36 C (80 samples)
[benchmark] Throttle: none
Average Runtime: 200.41 us
Average Throughput: 5486.31 TFLOPs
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
[warmup] Power: avg 421.866 W min 421.866 W max 421.866 W (1 samples)
[warmup] Temp: avg 37 C min 37 C max 37 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 1003 J
[benchmark] SM Clock: avg 1330.63 MHz min 1125 MHz max 1965 MHz (894 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (894 samples)
[benchmark] Power: avg 713.936 W min 439.401 W max 984.238 W (894 samples)
[benchmark] Temp: avg 45.1421 C min 36 C max 48 C (894 samples)
[benchmark] Throttle: SwPowerCap
Average Runtime: 1730.16 us
Average Throughput: 5083.97 TFLOPs
abs mean:      34.7452
abs max:           251
err mean:            0
err max:             0


    8 bytes stack frame, 8 bytes spill stores, 8 bytes spill loads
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
[warmup] Power: avg 221.029 W min 221.029 W max 221.029 W (1 samples)
[warmup] Temp: avg 42 C min 42 C max 42 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 221.029 W min 221.029 W max 221.029 W (1 samples)
[benchmark] Temp: avg 42 C min 42 C max 42 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 6.79168 us
Average Throughput: 316.193 TFLOPs
abs mean:      8.68347
abs max:         53.75
err mean:            0
err max:             0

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
[warmup] Power: avg 246.283 W min 246.283 W max 246.283 W (1 samples)
[warmup] Temp: avg 42 C min 42 C max 42 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 246.283 W min 246.283 W max 246.283 W (1 samples)
[benchmark] Temp: avg 42 C min 42 C max 42 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 8.92384 us
Average Throughput: 1925.17 TFLOPs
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
[warmup] Power: avg 273.661 W min 273.661 W max 273.661 W (1 samples)
[warmup] Temp: avg 45 C min 45 C max 45 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (3 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (3 samples)
[benchmark] Power: avg 273.661 W min 273.661 W max 273.661 W (3 samples)
[benchmark] Temp: avg 45 C min 45 C max 45 C (3 samples)
[benchmark] Throttle: none
Average Runtime: 30.697 us
Average Throughput: 4477.28 TFLOPs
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
[warmup] Power: avg 420.245 W min 420.245 W max 420.245 W (1 samples)
[warmup] Temp: avg 47 C min 47 C max 47 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 115 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (104 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (104 samples)
[benchmark] Power: avg 440.707 W min 420.245 W max 465.523 W (104 samples)
[benchmark] Temp: avg 50.0962 C min 47 C max 54 C (104 samples)
[benchmark] Throttle: none
Average Runtime: 226.378 us
Average Throughput: 4856.98 TFLOPs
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
[warmup] Power: avg 430.638 W min 430.638 W max 430.638 W (1 samples)
[warmup] Temp: avg 49 C min 49 C max 49 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 1009 J
[benchmark] SM Clock: avg 1289.93 MHz min 1117 MHz max 1965 MHz (943 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (943 samples)
[benchmark] Power: avg 714.007 W min 430.638 W max 993.402 W (943 samples)
[benchmark] Temp: avg 57.4263 C min 49 C max 59 C (943 samples)
[benchmark] Throttle: SwPowerCap
Average Runtime: 1735.88 us
Average Throughput: 5067.24 TFLOPs
abs mean:      34.7452
abs max:           251
err mean:            0
err max:             0


    8 bytes stack frame, 8 bytes spill stores, 8 bytes spill loads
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
[warmup] Energy Draw: 22 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 205.23 W min 205.23 W max 205.23 W (1 samples)
[warmup] Temp: avg 45 C min 45 C max 45 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 205.23 W min 205.23 W max 205.23 W (1 samples)
[benchmark] Temp: avg 45 C min 45 C max 45 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 6.77376 us
Average Throughput: 317.03 TFLOPs
abs mean:      8.68347
abs max:         53.75
err mean:            0
err max:             0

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
[warmup] Power: avg 218.648 W min 218.648 W max 218.648 W (1 samples)
[warmup] Temp: avg 45 C min 45 C max 45 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 218.648 W min 218.648 W max 218.648 W (1 samples)
[benchmark] Temp: avg 45 C min 45 C max 45 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 8.89312 us
Average Throughput: 1931.82 TFLOPs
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
[warmup] Power: avg 250.829 W min 250.829 W max 250.829 W (1 samples)
[warmup] Temp: avg 48 C min 48 C max 48 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (3 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (3 samples)
[benchmark] Power: avg 250.829 W min 250.829 W max 250.829 W (3 samples)
[benchmark] Temp: avg 48 C min 48 C max 48 C (3 samples)
[benchmark] Throttle: none
Average Runtime: 31.7341 us
Average Throughput: 4330.96 TFLOPs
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
[warmup] Energy Draw: 32 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 399.937 W min 399.937 W max 399.937 W (1 samples)
[warmup] Temp: avg 50 C min 50 C max 50 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 112 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (90 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (90 samples)
[benchmark] Power: avg 427.785 W min 399.937 W max 444.692 W (90 samples)
[benchmark] Temp: avg 53.7333 C min 50 C max 56 C (90 samples)
[benchmark] Throttle: none
Average Runtime: 216.106 us
Average Throughput: 5087.84 TFLOPs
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
[warmup] Power: avg 413.496 W min 413.496 W max 413.496 W (1 samples)
[warmup] Temp: avg 52 C min 52 C max 52 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 999 J
[benchmark] SM Clock: avg 1323.63 MHz min 1155 MHz max 1965 MHz (897 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (897 samples)
[benchmark] Power: avg 699.152 W min 413.496 W max 976.392 W (897 samples)
[benchmark] Temp: avg 61.0011 C min 52 C max 63 C (897 samples)
[benchmark] Throttle: SwPowerCap
Average Runtime: 1695.49 us
Average Throughput: 5187.94 TFLOPs
abs mean:      34.7452
abs max:           251
err mean:            0
err max:             0


    8 bytes stack frame, 8 bytes spill stores, 8 bytes spill loads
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
[warmup] Power: avg 223.98 W min 223.98 W max 223.98 W (1 samples)
[warmup] Temp: avg 33 C min 33 C max 33 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 223.98 W min 223.98 W max 223.98 W (1 samples)
[benchmark] Temp: avg 33 C min 33 C max 33 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 6.7136 us
Average Throughput: 319.871 TFLOPs
abs mean:      8.68347
abs max:         53.75
err mean:            0
err max:             0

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
[warmup] Power: avg 263.156 W min 263.156 W max 263.156 W (1 samples)
[warmup] Temp: avg 33 C min 33 C max 33 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (2 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (2 samples)
[benchmark] Power: avg 263.156 W min 263.156 W max 263.156 W (2 samples)
[benchmark] Temp: avg 33 C min 33 C max 33 C (2 samples)
[benchmark] Throttle: none
Average Runtime: 9.064 us
Average Throughput: 1895.4 TFLOPs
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
[warmup] Power: avg 276.672 W min 276.672 W max 276.672 W (1 samples)
[warmup] Temp: avg 35 C min 35 C max 35 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (4 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (4 samples)
[benchmark] Power: avg 291.966 W min 291.966 W max 291.966 W (4 samples)
[benchmark] Temp: avg 36 C min 36 C max 36 C (4 samples)
[benchmark] Throttle: none
Average Runtime: 31.6829 us
Average Throughput: 4337.96 TFLOPs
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
[warmup] Energy Draw: 42 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 438.265 W min 438.265 W max 438.265 W (1 samples)
[warmup] Temp: avg 38 C min 38 C max 38 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 121 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (82 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (82 samples)
[benchmark] Power: avg 464.841 W min 438.265 W max 468.958 W (82 samples)
[benchmark] Temp: avg 38 C min 38 C max 38 C (82 samples)
[benchmark] Throttle: none
Average Runtime: 218.593 us
Average Throughput: 5029.94 TFLOPs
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
[warmup] Power: avg 447.514 W min 447.514 W max 447.514 W (1 samples)
[warmup] Temp: avg 40 C min 40 C max 40 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 1019 J
[benchmark] SM Clock: avg 1226.36 MHz min 1057 MHz max 1965 MHz (971 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (971 samples)
[benchmark] Power: avg 732.114 W min 447.514 W max 1019.52 W (971 samples)
[benchmark] Temp: avg 46.447 C min 37 C max 49 C (971 samples)
[benchmark] Throttle: SwPowerCap
Average Runtime: 1832.41 us
Average Throughput: 4800.29 TFLOPs
abs mean:      34.7452
abs max:           251
err mean:            0
err max:             0


    8 bytes stack frame, 8 bytes spill stores, 8 bytes spill loads
```


# Without Load Cache Policy

## Overview

Per-run throughput (TFLOPS), all `make bench` invocations.

### 10 Warmup Iterations

| Matrix Size | Run 1   | Run 2   | Run 3   | Run 4   | Run 5   | Avg      | % cuBLASLt |
|-------------|---------|---------|---------|---------|---------|----------|------------|
| 1024        | 314.313 | 311.67  | 317.54  | 315.747 | 318.353 | 315.525  | 87.2       |
| 2048        | 1934.25 | 1917.4  | 1908.87 | 1922.27 | 1934.74 | 1923.506 | 80.1       |
| 4096        | 4279.73 | 4332.4  | 4279.69 | 4181.73 | 4312.48 | 4277.206 | 86.0       |
| 8192        | 5648.51 | 5777.46 | 5680.84 | 5649.17 | 5569.16 | 5665.028 | 93.1       |
| 16384       | 5541.41 | 5594.71 | 5582.19 | 5200.7  | 5222.36 | 5428.274 | 90.9       |

### 500 Warmup Iterations

| Matrix Size | Run 1   | Run 2   | Run 3   | Run 4   | Run 5   | Avg      | % cuBLASLt |
|-------------|---------|---------|---------|---------|---------|----------|------------|
| 1024        | 318.293 | 317.675 | 315.613 | 309.671 | 311.266 | 314.504  | 83.8       |
| 2048        | 1939.14 | 1902.52 | 1905.22 | 1899.96 | 1903.6  | 1910.088 | 77.0       |
| 4096        | 4388.53 | 4309.49 | 4337.82 | 4437.04 | 4481.35 | 4390.846 | 87.6       |
| 8192        | 4980.64 | 4827.96 | 5125.5  | 5383.23 | 5503.49 | 5164.164 | 96.4       |
| 16384       | 4941.57 | 4988.69 | 4970.45 | 4829.41 | 5220.25 | 4990.074 | 91.0       |

## 10 Warmup Iterations

Averaged over 5 runs (`make bench`), 10 warmup iterations, uniform distribution [-1, 1].

| Matrix Size | Run 1   | Run 2   | Run 3   | Run 4   | Run 5   | Avg      | % cuBLASLt |
|-------------|---------|---------|---------|---------|---------|----------|------------|
| 1024        | 314.313 | 311.67  | 317.54  | 315.747 | 318.353 | 315.525  | 87.2       |
| 2048        | 1934.25 | 1917.4  | 1908.87 | 1922.27 | 1934.74 | 1923.506 | 80.1       |
| 4096        | 4279.73 | 4332.4  | 4279.69 | 4181.73 | 4312.48 | 4277.206 | 86.0       |
| 8192        | 5648.51 | 5777.46 | 5680.84 | 5649.17 | 5569.16 | 5665.028 | 93.1       |
| 16384       | 5541.41 | 5594.71 | 5582.19 | 5200.7  | 5222.36 | 5428.274 | 90.9       |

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
[warmup] Power: avg 244.747 W min 244.747 W max 244.747 W (1 samples)
[warmup] Temp: avg 27 C min 27 C max 27 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 244.747 W min 244.747 W max 244.747 W (1 samples)
[benchmark] Temp: avg 27 C min 27 C max 27 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 6.83232 us
Average Throughput: 314.313 TFLOPs
abs mean:      8.68347
abs max:         53.75
err mean:            0
err max:             0

Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Quantized inputs
Computed reference GEMM on device
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 0 J
[warmup] SM Clock: (no samples)
[warmup] Mem Clock: (no samples)
[warmup] Power: (no samples)
[warmup] Temp: (no samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 245.888 W min 245.888 W max 245.888 W (1 samples)
[benchmark] Temp: avg 27 C min 27 C max 27 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 8.88192 us
Average Throughput: 1934.25 TFLOPs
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
[warmup] Power: avg 271.962 W min 271.962 W max 271.962 W (1 samples)
[warmup] Temp: avg 27 C min 27 C max 27 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 271.962 W min 271.962 W max 271.962 W (1 samples)
[benchmark] Temp: avg 27 C min 27 C max 27 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 32.1139 us
Average Throughput: 4279.73 TFLOPs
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
[warmup] SM Clock: (no samples)
[warmup] Mem Clock: (no samples)
[warmup] Power: (no samples)
[warmup] Temp: (no samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (11 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (11 samples)
[benchmark] Power: avg 420.637 W min 420.637 W max 420.637 W (11 samples)
[benchmark] Temp: avg 31 C min 31 C max 31 C (11 samples)
[benchmark] Throttle: none
Average Runtime: 194.655 us
Average Throughput: 5648.51 TFLOPs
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
[warmup] Energy Draw: 34 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 375.861 W min 375.861 W max 375.861 W (1 samples)
[warmup] Temp: avg 30 C min 30 C max 30 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 194 J
[benchmark] SM Clock: avg 1738.2 MHz min 1425 MHz max 1965 MHz (150 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (150 samples)
[benchmark] Power: avg 393.426 W min 366.252 W max 431.995 W (150 samples)
[benchmark] Temp: avg 33.66 C min 30 C max 39 C (150 samples)
[benchmark] Throttle: SwPowerCap
Average Runtime: 1587.34 us
Average Throughput: 5541.41 TFLOPs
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
[warmup] Power: avg 168.568 W min 168.568 W max 168.568 W (1 samples)
[warmup] Temp: avg 37 C min 37 C max 37 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 168.568 W min 168.568 W max 168.568 W (1 samples)
[benchmark] Temp: avg 37 C min 37 C max 37 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 6.89024 us
Average Throughput: 311.67 TFLOPs
abs mean:      8.68347
abs max:         53.75
err mean:            0
err max:             0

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
[warmup] Power: avg 193.312 W min 193.312 W max 193.312 W (1 samples)
[warmup] Temp: avg 38 C min 38 C max 38 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 193.312 W min 193.312 W max 193.312 W (1 samples)
[benchmark] Temp: avg 38 C min 38 C max 38 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 8.96 us
Average Throughput: 1917.4 TFLOPs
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
[warmup] Power: avg 214.507 W min 214.507 W max 214.507 W (1 samples)
[warmup] Temp: avg 40 C min 40 C max 40 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (4 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (4 samples)
[benchmark] Power: avg 216.738 W min 214.507 W max 223.432 W (4 samples)
[benchmark] Temp: avg 40.25 C min 40 C max 41 C (4 samples)
[benchmark] Throttle: none
Average Runtime: 31.7235 us
Average Throughput: 4332.4 TFLOPs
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
[warmup] Power: avg 364.328 W min 364.328 W max 364.328 W (1 samples)
[warmup] Temp: avg 43 C min 43 C max 43 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (18 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (18 samples)
[benchmark] Power: avg 355.333 W min 354.804 W max 364.328 W (18 samples)
[benchmark] Temp: avg 41.2222 C min 41 C max 43 C (18 samples)
[benchmark] Throttle: none
Average Runtime: 190.31 us
Average Throughput: 5777.46 TFLOPs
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
[warmup] Power: avg 362.551 W min 362.551 W max 362.551 W (1 samples)
[warmup] Temp: avg 44 C min 44 C max 44 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 185 J
[benchmark] SM Clock: avg 1685.77 MHz min 1237 MHz max 1965 MHz (146 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (146 samples)
[benchmark] Power: avg 383.549 W min 354.668 W max 432.607 W (146 samples)
[benchmark] Temp: avg 45.9726 C min 43 C max 51 C (146 samples)
[benchmark] Throttle: none
Average Runtime: 1572.22 us
Average Throughput: 5594.71 TFLOPs
abs mean:      34.7452
abs max:           251
err mean:            0
err max:             0


    8 bytes stack frame, 8 bytes spill stores, 8 bytes spill loads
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
[warmup] Power: avg 232.89 W min 232.89 W max 232.89 W (1 samples)
[warmup] Temp: avg 36 C min 36 C max 36 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 232.89 W min 232.89 W max 232.89 W (1 samples)
[benchmark] Temp: avg 36 C min 36 C max 36 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 6.76288 us
Average Throughput: 317.54 TFLOPs
abs mean:      8.68347
abs max:         53.75
err mean:            0
err max:             0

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
[warmup] Power: avg 244.655 W min 244.655 W max 244.655 W (1 samples)
[warmup] Temp: avg 36 C min 36 C max 36 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 244.655 W min 244.655 W max 244.655 W (1 samples)
[benchmark] Temp: avg 36 C min 36 C max 36 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 9 us
Average Throughput: 1908.87 TFLOPs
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
[warmup] Power: avg 263.673 W min 263.673 W max 263.673 W (1 samples)
[warmup] Temp: avg 39 C min 39 C max 39 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (3 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (3 samples)
[benchmark] Power: avg 263.673 W min 263.673 W max 263.673 W (3 samples)
[benchmark] Temp: avg 39 C min 39 C max 39 C (3 samples)
[benchmark] Throttle: none
Average Runtime: 32.1142 us
Average Throughput: 4279.69 TFLOPs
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
[warmup] Power: avg 408.119 W min 408.119 W max 408.119 W (1 samples)
[warmup] Temp: avg 39 C min 39 C max 39 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 34 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (17 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (17 samples)
[benchmark] Power: avg 408.119 W min 408.119 W max 408.119 W (17 samples)
[benchmark] Temp: avg 39 C min 39 C max 39 C (17 samples)
[benchmark] Throttle: none
Average Runtime: 193.548 us
Average Throughput: 5680.84 TFLOPs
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
[warmup] Power: avg 425.491 W min 425.491 W max 425.491 W (1 samples)
[warmup] Temp: avg 42 C min 42 C max 42 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 201 J
[benchmark] SM Clock: avg 1904.29 MHz min 1440 MHz max 1965 MHz (147 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (147 samples)
[benchmark] Power: avg 455.439 W min 425.491 W max 518.453 W (147 samples)
[benchmark] Temp: avg 46.6122 C min 42 C max 50 C (147 samples)
[benchmark] Throttle: SwPowerCap
Average Runtime: 1575.74 us
Average Throughput: 5582.19 TFLOPs
abs mean:      34.7452
abs max:           251
err mean:            0
err max:             0


    8 bytes stack frame, 8 bytes spill stores, 8 bytes spill loads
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
[warmup] Power: avg 234.361 W min 234.361 W max 234.361 W (1 samples)
[warmup] Temp: avg 29 C min 29 C max 29 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 240.416 W min 240.416 W max 240.416 W (1 samples)
[benchmark] Temp: avg 29 C min 29 C max 29 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 6.80128 us
Average Throughput: 315.747 TFLOPs
abs mean:      8.68347
abs max:         53.75
err mean:            0
err max:             0

Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Quantized inputs
Computed reference GEMM on device
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 28 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 244.667 W min 244.667 W max 244.667 W (1 samples)
[warmup] Temp: avg 29 C min 29 C max 29 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 244.667 W min 244.667 W max 244.667 W (1 samples)
[benchmark] Temp: avg 29 C min 29 C max 29 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 8.93728 us
Average Throughput: 1922.27 TFLOPs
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
[warmup] Power: avg 275.399 W min 275.399 W max 275.399 W (1 samples)
[warmup] Temp: avg 30 C min 30 C max 30 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (4 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (4 samples)
[benchmark] Power: avg 274.712 W min 274.712 W max 274.712 W (4 samples)
[benchmark] Temp: avg 29 C min 29 C max 29 C (4 samples)
[benchmark] Throttle: none
Average Runtime: 32.8666 us
Average Throughput: 4181.73 TFLOPs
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
[warmup] Power: avg 417.193 W min 417.193 W max 417.193 W (1 samples)
[warmup] Temp: avg 33 C min 33 C max 33 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (19 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (19 samples)
[benchmark] Power: avg 414.802 W min 402.052 W max 417.193 W (19 samples)
[benchmark] Temp: avg 32.8947 C min 32 C max 33 C (19 samples)
[benchmark] Throttle: none
Average Runtime: 194.632 us
Average Throughput: 5649.17 TFLOPs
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
[warmup] Power: avg 427.468 W min 427.468 W max 427.468 W (1 samples)
[warmup] Temp: avg 35 C min 35 C max 35 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 158 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (158 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (158 samples)
[benchmark] Power: avg 454.032 W min 428.035 W max 477.524 W (158 samples)
[benchmark] Temp: avg 35.9937 C min 35 C max 36 C (158 samples)
[benchmark] Throttle: none
Average Runtime: 1691.33 us
Average Throughput: 5200.7 TFLOPs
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
[warmup] Power: avg 222.54 W min 222.54 W max 222.54 W (1 samples)
[warmup] Temp: avg 30 C min 30 C max 30 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 222.54 W min 222.54 W max 222.54 W (1 samples)
[benchmark] Temp: avg 30 C min 30 C max 30 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 6.7456 us
Average Throughput: 318.353 TFLOPs
abs mean:      8.68347
abs max:         53.75
err mean:            0
err max:             0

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
[warmup] Power: avg 247.575 W min 247.575 W max 247.575 W (1 samples)
[warmup] Temp: avg 30 C min 30 C max 30 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 247.575 W min 247.575 W max 247.575 W (1 samples)
[benchmark] Temp: avg 30 C min 30 C max 30 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 8.87968 us
Average Throughput: 1934.74 TFLOPs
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
[warmup] Power: avg 274.882 W min 274.882 W max 274.882 W (1 samples)
[warmup] Temp: avg 33 C min 33 C max 33 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (4 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (4 samples)
[benchmark] Power: avg 274.882 W min 274.882 W max 274.882 W (4 samples)
[benchmark] Temp: avg 33 C min 33 C max 33 C (4 samples)
[benchmark] Throttle: none
Average Runtime: 31.8701 us
Average Throughput: 4312.48 TFLOPs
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
[warmup] Power: avg 421.786 W min 421.786 W max 421.786 W (1 samples)
[warmup] Temp: avg 35 C min 35 C max 35 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (19 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (19 samples)
[benchmark] Power: avg 419.172 W min 418.864 W max 421.786 W (19 samples)
[benchmark] Temp: avg 33.2105 C min 33 C max 35 C (19 samples)
[benchmark] Throttle: none
Average Runtime: 197.429 us
Average Throughput: 5569.16 TFLOPs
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
[warmup] Power: avg 431.658 W min 431.658 W max 431.658 W (1 samples)
[warmup] Temp: avg 36 C min 36 C max 36 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 109 J
[benchmark] SM Clock: avg 1749.14 MHz min 1170 MHz max 1965 MHz (151 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (151 samples)
[benchmark] Power: avg 459.205 W min 431.658 W max 505.333 W (151 samples)
[benchmark] Temp: avg 39.4371 C min 36 C max 42 C (151 samples)
[benchmark] Throttle: SwPowerCap
Average Runtime: 1684.31 us
Average Throughput: 5222.36 TFLOPs
abs mean:      34.7452
abs max:           251
err mean:            0
err max:             0
```

---

## 500 Warmup Iterations

Averaged over 5 runs (`make bench`), 500 warmup iterations, uniform distribution [-1, 1].

| Matrix Size | Run 1   | Run 2   | Run 3   | Run 4   | Run 5   | Avg      | % cuBLASLt |
|-------------|---------|---------|---------|---------|---------|----------|------------|
| 1024        | 318.293 | 317.675 | 315.613 | 309.671 | 311.266 | 314.504  | 83.8       |
| 2048        | 1939.14 | 1902.52 | 1905.22 | 1899.96 | 1903.6  | 1910.088 | 77.0       |
| 4096        | 4388.53 | 4309.49 | 4337.82 | 4437.04 | 4481.35 | 4390.846 | 87.6       |
| 8192        | 4980.64 | 4827.96 | 5125.5  | 5383.23 | 5503.49 | 5164.164 | 96.4       |
| 16384       | 4941.57 | 4988.69 | 4970.45 | 4829.41 | 5220.25 | 4990.074 | 91.0       |

### Run 1 — Sample Output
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
[warmup] Power: avg 215.072 W min 215.072 W max 215.072 W (1 samples)
[warmup] Temp: avg 32 C min 32 C max 32 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 215.072 W min 215.072 W max 215.072 W (1 samples)
[benchmark] Temp: avg 32 C min 32 C max 32 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 6.74688 us
Average Throughput: 318.293 TFLOPs
abs mean:      8.68347
abs max:         53.75
err mean:            0
err max:             0

Shape: 2048 * 2048 * 2048
Allocated device memory
Initialized device memory
Quantized inputs
Computed reference GEMM on device
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 29 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 251.323 W min 251.323 W max 251.323 W (1 samples)
[warmup] Temp: avg 32 C min 32 C max 32 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (2 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (2 samples)
[benchmark] Power: avg 251.323 W min 251.323 W max 251.323 W (2 samples)
[benchmark] Temp: avg 32 C min 32 C max 32 C (2 samples)
[benchmark] Throttle: none
Average Runtime: 8.85952 us
Average Throughput: 1939.14 TFLOPs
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
[warmup] Power: avg 276.937 W min 276.937 W max 276.937 W (1 samples)
[warmup] Temp: avg 35 C min 35 C max 35 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 50 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (4 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (4 samples)
[benchmark] Power: avg 276.937 W min 276.937 W max 276.937 W (4 samples)
[benchmark] Temp: avg 35 C min 35 C max 35 C (4 samples)
[benchmark] Throttle: none
Average Runtime: 31.3178 us
Average Throughput: 4388.53 TFLOPs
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
[warmup] Power: avg 424.179 W min 424.179 W max 424.179 W (1 samples)
[warmup] Temp: avg 37 C min 37 C max 37 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 170 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (100 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (100 samples)
[benchmark] Power: avg 447.965 W min 424.179 W max 459.158 W (100 samples)
[benchmark] Temp: avg 39.72 C min 37 C max 41 C (100 samples)
[benchmark] Throttle: none
Average Runtime: 220.757 us
Average Throughput: 4980.64 TFLOPs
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
[warmup] Power: avg 434.55 W min 434.55 W max 434.55 W (1 samples)
[warmup] Temp: avg 38 C min 38 C max 38 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 1080 J
[benchmark] SM Clock: avg 1344.12 MHz min 1200 MHz max 1965 MHz (954 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (954 samples)
[benchmark] Power: avg 726.605 W min 434.55 W max 997.139 W (954 samples)
[benchmark] Temp: avg 45.9392 C min 38 C max 48 C (954 samples)
[benchmark] Throttle: SwPowerCap
Average Runtime: 1780.02 us
Average Throughput: 4941.57 TFLOPs
abs mean:      34.7452
abs max:           251
err mean:            0
err max:             0


    8 bytes stack frame, 8 bytes spill stores, 8 bytes spill loads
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
[warmup] Power: avg 215.381 W min 215.381 W max 215.381 W (1 samples)
[warmup] Temp: avg 32 C min 32 C max 32 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (2 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (2 samples)
[benchmark] Power: avg 215.381 W min 215.381 W max 215.381 W (2 samples)
[benchmark] Temp: avg 32 C min 32 C max 32 C (2 samples)
[benchmark] Throttle: none
Average Runtime: 6.76 us
Average Throughput: 317.675 TFLOPs
abs mean:      8.68347
abs max:         53.75
err mean:            0
err max:             0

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
[warmup] Power: avg 252.693 W min 252.693 W max 252.693 W (1 samples)
[warmup] Temp: avg 32 C min 32 C max 32 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 252.693 W min 252.693 W max 252.693 W (1 samples)
[benchmark] Temp: avg 32 C min 32 C max 32 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 9.03008 us
Average Throughput: 1902.52 TFLOPs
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
[warmup] Power: avg 273.013 W min 273.013 W max 273.013 W (1 samples)
[warmup] Temp: avg 34 C min 34 C max 34 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (3 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (3 samples)
[benchmark] Power: avg 273.013 W min 273.013 W max 273.013 W (3 samples)
[benchmark] Temp: avg 34 C min 34 C max 34 C (3 samples)
[benchmark] Throttle: none
Average Runtime: 31.8922 us
Average Throughput: 4309.49 TFLOPs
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
[warmup] Energy Draw: 37 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 423.518 W min 423.518 W max 423.518 W (1 samples)
[warmup] Temp: avg 37 C min 37 C max 37 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 111 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (100 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (100 samples)
[benchmark] Power: avg 446.25 W min 423.518 W max 454.658 W (100 samples)
[benchmark] Temp: avg 35.54 C min 35 C max 37 C (100 samples)
[benchmark] Throttle: none
Average Runtime: 227.738 us
Average Throughput: 4827.96 TFLOPs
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
[warmup] Energy Draw: 38 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 432.84 W min 432.84 W max 432.84 W (1 samples)
[warmup] Temp: avg 38 C min 38 C max 38 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 1017 J
[benchmark] SM Clock: avg 1258.03 MHz min 1065 MHz max 1965 MHz (933 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (933 samples)
[benchmark] Power: avg 726.091 W min 432.84 W max 983.098 W (933 samples)
[benchmark] Temp: avg 45.3473 C min 36 C max 48 C (933 samples)
[benchmark] Throttle: SwPowerCap
Average Runtime: 1763.21 us
Average Throughput: 4988.69 TFLOPs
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
[warmup] Power: avg 232.237 W min 232.237 W max 232.237 W (1 samples)
[warmup] Temp: avg 41 C min 41 C max 41 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (2 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (2 samples)
[benchmark] Power: avg 232.237 W min 232.237 W max 232.237 W (2 samples)
[benchmark] Temp: avg 41 C min 41 C max 41 C (2 samples)
[benchmark] Throttle: none
Average Runtime: 6.80416 us
Average Throughput: 315.613 TFLOPs
abs mean:      8.68347
abs max:         53.75
err mean:            0
err max:             0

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
[warmup] Power: avg 259.445 W min 259.445 W max 259.445 W (1 samples)
[warmup] Temp: avg 41 C min 41 C max 41 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 259.445 W min 259.445 W max 259.445 W (1 samples)
[benchmark] Temp: avg 41 C min 41 C max 41 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 9.01728 us
Average Throughput: 1905.22 TFLOPs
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
[warmup] Power: avg 289.456 W min 289.456 W max 289.456 W (1 samples)
[warmup] Temp: avg 44 C min 44 C max 44 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (3 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (3 samples)
[benchmark] Power: avg 289.456 W min 289.456 W max 289.456 W (3 samples)
[benchmark] Temp: avg 44 C min 44 C max 44 C (3 samples)
[benchmark] Throttle: none
Average Runtime: 31.6838 us
Average Throughput: 4337.82 TFLOPs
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
[warmup] Power: avg 436.446 W min 436.446 W max 436.446 W (1 samples)
[warmup] Temp: avg 46 C min 46 C max 46 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 98 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (89 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (89 samples)
[benchmark] Power: avg 460.977 W min 436.446 W max 468.553 W (89 samples)
[benchmark] Temp: avg 46 C min 46 C max 46 C (89 samples)
[benchmark] Throttle: none
Average Runtime: 214.518 us
Average Throughput: 5125.5 TFLOPs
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
[warmup] Power: avg 448.705 W min 448.705 W max 448.705 W (1 samples)
[warmup] Temp: avg 48 C min 48 C max 48 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 1075 J
[benchmark] SM Clock: avg 1310.53 MHz min 1065 MHz max 1965 MHz (944 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (944 samples)
[benchmark] Power: avg 723.87 W min 442.925 W max 1010.67 W (944 samples)
[benchmark] Temp: avg 55.5794 C min 47 C max 58 C (944 samples)
[benchmark] Throttle: SwPowerCap
Average Runtime: 1769.68 us
Average Throughput: 4970.45 TFLOPs
abs mean:      34.7452
abs max:           251
err mean:            0
err max:             0


    8 bytes stack frame, 8 bytes spill stores, 8 bytes spill loads

✓ App completed. View run at 
https://modal.com/apps/johnfahy05/main/ap-whFbzkfqPIGTXSMgdQSJMG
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
[warmup] Power: avg 241.568 W min 241.568 W max 241.568 W (1 samples)
[warmup] Temp: avg 26 C min 26 C max 26 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 241.568 W min 241.568 W max 241.568 W (1 samples)
[benchmark] Temp: avg 26 C min 26 C max 26 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 6.93472 us
Average Throughput: 309.671 TFLOPs
abs mean:      8.68347
abs max:         53.75
err mean:            0
err max:             0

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
[warmup] Power: avg 247.099 W min 247.099 W max 247.099 W (1 samples)
[warmup] Temp: avg 27 C min 27 C max 27 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 28 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 247.099 W min 247.099 W max 247.099 W (1 samples)
[benchmark] Temp: avg 27 C min 27 C max 27 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 9.04224 us
Average Throughput: 1899.96 TFLOPs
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
[warmup] Power: avg 265.597 W min 265.597 W max 265.597 W (1 samples)
[warmup] Temp: avg 29 C min 29 C max 29 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (6 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (6 samples)
[benchmark] Power: avg 265.597 W min 265.597 W max 265.597 W (6 samples)
[benchmark] Temp: avg 29 C min 29 C max 29 C (6 samples)
[benchmark] Throttle: none
Average Runtime: 30.9754 us
Average Throughput: 4437.04 TFLOPs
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
[warmup] Power: avg 414.991 W min 414.991 W max 414.991 W (1 samples)
[warmup] Temp: avg 31 C min 31 C max 31 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 88 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (89 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (89 samples)
[benchmark] Power: avg 432.749 W min 414.991 W max 433.157 W (89 samples)
[benchmark] Temp: avg 31 C min 31 C max 31 C (89 samples)
[benchmark] Throttle: none
Average Runtime: 204.248 us
Average Throughput: 5383.23 TFLOPs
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
[warmup] Power: avg 423.734 W min 423.734 W max 423.734 W (1 samples)
[warmup] Temp: avg 33 C min 33 C max 33 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 1006 J
[benchmark] SM Clock: avg 1300.27 MHz min 1110 MHz max 1965 MHz (969 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (969 samples)
[benchmark] Power: avg 724.072 W min 423.734 W max 1019.68 W (969 samples)
[benchmark] Temp: avg 40.387 C min 33 C max 43 C (969 samples)
[benchmark] Throttle: SwPowerCap
Average Runtime: 1821.36 us
Average Throughput: 4829.41 TFLOPs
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
[warmup] Power: avg 184.285 W min 184.285 W max 184.285 W (1 samples)
[warmup] Temp: avg 42 C min 42 C max 42 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (2 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (2 samples)
[benchmark] Power: avg 184.285 W min 184.285 W max 184.285 W (2 samples)
[benchmark] Temp: avg 42 C min 42 C max 42 C (2 samples)
[benchmark] Throttle: none
Average Runtime: 6.8992 us
Average Throughput: 311.266 TFLOPs
abs mean:      8.68347
abs max:         53.75
err mean:            0
err max:             0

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
[warmup] Power: avg 203.191 W min 203.191 W max 203.191 W (1 samples)
[warmup] Temp: avg 42 C min 42 C max 42 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (2 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (2 samples)
[benchmark] Power: avg 203.191 W min 203.191 W max 203.191 W (2 samples)
[benchmark] Temp: avg 42 C min 42 C max 42 C (2 samples)
[benchmark] Throttle: none
Average Runtime: 9.02496 us
Average Throughput: 1903.6 TFLOPs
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
[warmup] Power: avg 220.267 W min 220.267 W max 220.267 W (1 samples)
[warmup] Temp: avg 44 C min 44 C max 44 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 220.267 W min 220.267 W max 220.267 W (1 samples)
[benchmark] Temp: avg 44 C min 44 C max 44 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 30.6691 us
Average Throughput: 4481.35 TFLOPs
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
[warmup] Power: avg 376.135 W min 376.135 W max 376.135 W (1 samples)
[warmup] Temp: avg 47 C min 47 C max 47 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 98 J
[benchmark] SM Clock: avg 1801.88 MHz min 1515 MHz max 1965 MHz (80 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (80 samples)
[benchmark] Power: avg 394.857 W min 376.135 W max 431.607 W (80 samples)
[benchmark] Temp: avg 49.025 C min 47 C max 53 C (80 samples)
[benchmark] Throttle: none
Average Runtime: 199.784 us
Average Throughput: 5503.49 TFLOPs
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
[warmup] Power: avg 385.646 W min 385.646 W max 385.646 W (1 samples)
[warmup] Temp: avg 49 C min 49 C max 49 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 919 J
[benchmark] SM Clock: avg 1312.97 MHz min 1155 MHz max 1965 MHz (884 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (884 samples)
[benchmark] Power: avg 678.409 W min 383.512 W max 943.949 W (884 samples)
[benchmark] Temp: avg 57.4853 C min 49 C max 60 C (884 samples)
[benchmark] Throttle: SwPowerCap
Average Runtime: 1684.99 us
Average Throughput: 5220.25 TFLOPs
abs mean:      34.7452
abs max:           251
err mean:            0
err max:             0


    8 bytes stack frame, 8 bytes spill stores, 8 bytes spill loads
```
