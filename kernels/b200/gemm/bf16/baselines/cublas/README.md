# cuBLAS BF16 GEMM

## Benchmark

### No Throttling, Uniform Distribution [-1, 1]

| Matrix Size | Throughput (TFLOPS) |
|-------------|---------------------|
| 1024        | 411.20              |
| 2048        | 1188.71             |
| 4096        | 1501.50             |
| 8192        | 1545.46             |
| 16384       | 1469.31             |

Even with 0 warmup iters, 1634 still throttled SM clock due to power draw and temp
Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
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
[benchmark] Energy Draw: 615 J
[benchmark] SM Clock: avg 1470.05 MHz min 1312 MHz max 1965 MHz (557 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (557 samples)
[benchmark] Power: avg 432.031 W min 215.41 W max 631.378 W (557 samples)
[benchmark] Temp: avg 41.4758 C min 31 C max 45 C (557 samples)
[benchmark] Throttle: SwPowerCap
Average Runtime: 6005.31 us
Average Throughput: 1464.72 TFLOP/s

Shape: 16384 * 16384 * 16384
Allocated device memory
Initialized device memory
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
[benchmark] Energy Draw: 608 J
[benchmark] SM Clock: avg 1462.14 MHz min 1252 MHz max 1965 MHz (556 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (556 samples)
[benchmark] Power: avg 578.23 W min 551.188 W max 654.462 W (556 samples)
[benchmark] Temp: avg 43.1888 C min 34 C max 46 C (556 samples)
[benchmark] Throttle: SwPowerCap
Average Runtime: 5967.95 us
Average Throughput: 1473.89 TFLOP/s

### Steady State, Uniform Distribution [-1, 1]