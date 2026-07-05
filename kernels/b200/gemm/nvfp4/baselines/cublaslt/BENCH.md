### 10 Warmup Iterations, Uniform Distribution [-1, 1]

| Matrix Size | Throughput (TFLOPS) |
|-------------|---------------------|
| 1024        | 477.449             |
| 2048        | 2451.04             |
| 4096        | 4928.715            |
| 8192        | 5948.3825           |
| 16384       | 5841.6075           |

### 500 Warmup Iterations, Uniform Distribution [-1, 1]

| Matrix Size | Throughput (TFLOPS) |
|-------------|---------------------|
| 1024        | 446.37825           |
| 2048        | 2433.015            |
| 4096        | 4981.9675           |
| 8192        | 5112.805            |
| 16384       | 5224.63             |

### 10 Warmup Iterations, Uniform Distribution [-1, 1]

| Matrix Size | Throughput (TFLOPS) |
|-------------|---------------------|
| 1024        | 477.449             |
| 2048        | 2451.04             |
| 4096        | 4928.715            |
| 8192        | 5948.3825           |
| 16384       | 5841.6075           |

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
[warmup] Power: avg 220.297 W min 220.297 W max 220.297 W (1 samples)
[warmup] Temp: avg 26 C min 26 C max 26 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 220.297 W min 220.297 W max 220.297 W (1 samples)
[benchmark] Temp: avg 26 C min 26 C max 26 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 4.52928 us
Average Throughput: 474.134 TFLOPs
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
[warmup] Power: avg 250.294 W min 250.294 W max 250.294 W (1 samples)
[warmup] Temp: avg 27 C min 27 C max 27 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 250.294 W min 250.294 W max 250.294 W (1 samples)
[benchmark] Temp: avg 27 C min 27 C max 27 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 6.944 us
Average Throughput: 2474.06 TFLOPs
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
[warmup] Power: avg 265.636 W min 265.636 W max 265.636 W (1 samples)
[warmup] Temp: avg 29 C min 29 C max 29 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (3 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (3 samples)
[benchmark] Power: avg 265.636 W min 265.636 W max 265.636 W (3 samples)
[benchmark] Temp: avg 29 C min 29 C max 29 C (3 samples)
[benchmark] Throttle: none
Average Runtime: 28.2752 us
Average Throughput: 4860.76 TFLOPs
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
[warmup] Power: avg 423.623 W min 423.623 W max 423.623 W (1 samples)
[warmup] Temp: avg 31 C min 31 C max 31 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 42 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (18 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (18 samples)
[benchmark] Power: avg 423.623 W min 423.623 W max 423.623 W (18 samples)
[benchmark] Temp: avg 31 C min 31 C max 31 C (18 samples)
[benchmark] Throttle: none
Average Runtime: 185.033 us
Average Throughput: 5942.26 TFLOPs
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
[warmup] Power: avg 434.276 W min 434.276 W max 434.276 W (1 samples)
[warmup] Temp: avg 33 C min 33 C max 33 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 112 J
[benchmark] SM Clock: avg 1888 MHz min 1162 MHz max 1965 MHz (146 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (146 samples)
[benchmark] Power: avg 467.322 W min 434.276 W max 535.626 W (146 samples)
[benchmark] Temp: avg 35.5068 C min 33 C max 40 C (146 samples)
[benchmark] Throttle: SwPowerCap
Average Runtime: 1553.68 us
Average Throughput: 5661.46 TFLOPs
abs mean:      34.7452
abs max:           251
err mean:            0
err max:             0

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
[warmup] Power: avg 210.404 W min 210.404 W max 210.404 W (1 samples)
[warmup] Temp: avg 26 C min 26 C max 26 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 210.404 W min 210.404 W max 210.404 W (1 samples)
[benchmark] Temp: avg 26 C min 26 C max 26 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 3.86048 us
Average Throughput: 556.274 TFLOPs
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
[warmup] Power: avg 235.691 W min 235.691 W max 235.691 W (1 samples)
[warmup] Temp: avg 27 C min 27 C max 27 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 242.936 W min 242.936 W max 242.936 W (1 samples)
[benchmark] Temp: avg 27 C min 27 C max 27 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 7.23808 us
Average Throughput: 2373.54 TFLOPs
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
[warmup] Power: avg 264.349 W min 264.349 W max 264.349 W (1 samples)
[warmup] Temp: avg 29 C min 29 C max 29 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (3 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (3 samples)
[benchmark] Power: avg 264.349 W min 264.349 W max 264.349 W (3 samples)
[benchmark] Temp: avg 29 C min 29 C max 29 C (3 samples)
[benchmark] Throttle: none
Average Runtime: 27.7488 us
Average Throughput: 4952.97 TFLOPs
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
[warmup] Energy Draw: 40 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 418.163 W min 418.163 W max 418.163 W (1 samples)
[warmup] Temp: avg 31 C min 31 C max 31 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (18 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (18 samples)
[benchmark] Power: avg 418.393 W min 418.393 W max 418.393 W (18 samples)
[benchmark] Temp: avg 31 C min 31 C max 31 C (18 samples)
[benchmark] Throttle: none
Average Runtime: 185.515 us
Average Throughput: 5926.82 TFLOPs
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
[warmup] Power: avg 426.016 W min 426.016 W max 426.016 W (1 samples)
[warmup] Temp: avg 33 C min 33 C max 33 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 102 J
[benchmark] SM Clock: avg 1672.5 MHz min 1380 MHz max 1965 MHz (146 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (146 samples)
[benchmark] Power: avg 459.593 W min 426.016 W max 495.061 W (146 samples)
[benchmark] Temp: avg 36.4041 C min 33 C max 40 C (146 samples)
[benchmark] Throttle: none
Average Runtime: 1531.08 us
Average Throughput: 5745.03 TFLOPs
abs mean:      34.7452
abs max:           251
err mean:            0
err max:             0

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
[warmup] Power: avg 212.387 W min 212.387 W max 212.387 W (1 samples)
[warmup] Temp: avg 35 C min 35 C max 35 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 212.387 W min 212.387 W max 212.387 W (1 samples)
[benchmark] Temp: avg 35 C min 35 C max 35 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 6.81184 us
Average Throughput: 315.258 TFLOPs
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
[warmup] Power: avg 241.43 W min 241.43 W max 241.43 W (1 samples)
[warmup] Temp: avg 36 C min 36 C max 36 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 241.43 W min 241.43 W max 241.43 W (1 samples)
[benchmark] Temp: avg 36 C min 36 C max 36 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 6.96416 us
Average Throughput: 2466.9 TFLOPs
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
[warmup] Power: avg 259.142 W min 259.142 W max 259.142 W (1 samples)
[warmup] Temp: avg 38 C min 38 C max 38 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (3 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (3 samples)
[benchmark] Power: avg 259.142 W min 259.142 W max 259.142 W (3 samples)
[benchmark] Temp: avg 38 C min 38 C max 38 C (3 samples)
[benchmark] Throttle: none
Average Runtime: 27.8928 us
Average Throughput: 4927.4 TFLOPs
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
[warmup] Power: avg 406.272 W min 406.272 W max 406.272 W (1 samples)
[warmup] Temp: avg 40 C min 40 C max 40 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (18 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (18 samples)
[benchmark] Power: avg 400.675 W min 399.975 W max 406.272 W (18 samples)
[benchmark] Temp: avg 40 C min 40 C max 40 C (18 samples)
[benchmark] Throttle: none
Average Runtime: 184.199 us
Average Throughput: 5969.16 TFLOPs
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
[warmup] Power: avg 399.133 W min 399.133 W max 399.133 W (1 samples)
[warmup] Temp: avg 38 C min 38 C max 38 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 170 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (132 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (132 samples)
[benchmark] Power: avg 429.273 W min 399.133 W max 448.864 W (132 samples)
[benchmark] Temp: avg 38 C min 38 C max 38 C (132 samples)
[benchmark] Throttle: none
Average Runtime: 1406.72 us
Average Throughput: 6252.92 TFLOPs
abs mean:      34.7452
abs max:           251
err mean:            0
err max:             0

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
[warmup] Power: avg 218.386 W min 218.386 W max 218.386 W (1 samples)
[warmup] Temp: avg 27 C min 27 C max 27 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 218.386 W min 218.386 W max 218.386 W (1 samples)
[benchmark] Temp: avg 27 C min 27 C max 27 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 3.80672 us
Average Throughput: 564.13 TFLOPs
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
[warmup] Power: avg 243.921 W min 243.921 W max 243.921 W (2 samples)
[warmup] Temp: avg 27 C min 27 C max 27 C (2 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (2 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (2 samples)
[benchmark] Power: avg 243.921 W min 243.921 W max 243.921 W (2 samples)
[benchmark] Temp: avg 27 C min 27 C max 27 C (2 samples)
[benchmark] Throttle: none
Average Runtime: 6.90048 us
Average Throughput: 2489.66 TFLOPs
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
[warmup] Power: avg 265.348 W min 265.348 W max 265.348 W (1 samples)
[warmup] Temp: avg 29 C min 29 C max 29 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (3 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (3 samples)
[benchmark] Power: avg 265.348 W min 265.348 W max 265.348 W (3 samples)
[benchmark] Temp: avg 29 C min 29 C max 29 C (3 samples)
[benchmark] Throttle: none
Average Runtime: 27.633 us
Average Throughput: 4973.73 TFLOPs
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
[warmup] Power: avg 415.903 W min 415.903 W max 415.903 W (1 samples)
[warmup] Temp: avg 31 C min 31 C max 31 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (18 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (18 samples)
[benchmark] Power: avg 415.069 W min 413.759 W max 415.903 W (18 samples)
[benchmark] Temp: avg 30.6111 C min 30 C max 31 C (18 samples)
[benchmark] Throttle: none
Average Runtime: 184.628 us
Average Throughput: 5955.29 TFLOPs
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
[warmup] Power: avg 424.775 W min 424.775 W max 424.775 W (1 samples)
[warmup] Temp: avg 33 C min 33 C max 33 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 93 J
[benchmark] SM Clock: avg 1841.15 MHz min 1260 MHz max 1965 MHz (148 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (148 samples)
[benchmark] Power: avg 452.171 W min 424.775 W max 510.412 W (148 samples)
[benchmark] Temp: avg 33.3446 C min 32 C max 39 C (148 samples)
[benchmark] Throttle: SwPowerCap
Average Runtime: 1541.28 us
Average Throughput: 5707.02 TFLOPs
abs mean:      34.7452
abs max:           251
err mean:            0
err max:             0

### 10 Warmup Iterations, Normal Distribution (0, 1)

| Matrix Size | Throughput (TFLOPS) |
|-------------|---------------------|
| 1024        |                  |
| 2048        |                 |
| 4096        |                 |
| 8192        |                 |
| 16384       |                 |

### 500 Warmup Iterations, Uniform Distribution [-1, 1]

| Matrix Size | Throughput (TFLOPS) |
|-------------|---------------------|
| 1024        | 446.37825           |
| 2048        | 2433.015            |
| 4096        | 4981.9675           |
| 8192        | 5112.805            |
| 16384       | 5224.63             |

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
[warmup] Power: avg 222.431 W min 222.431 W max 222.431 W (1 samples)
[warmup] Temp: avg 30 C min 30 C max 30 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 222.431 W min 222.431 W max 222.431 W (1 samples)
[benchmark] Temp: avg 30 C min 30 C max 30 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 4.21728 us
Average Throughput: 509.211 TFLOPs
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
[warmup] Power: avg 249.372 W min 249.372 W max 249.372 W (1 samples)
[warmup] Temp: avg 30 C min 30 C max 30 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 253.55 W min 253.55 W max 253.55 W (1 samples)
[benchmark] Temp: avg 31 C min 31 C max 31 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 6.73536 us
Average Throughput: 2550.7 TFLOPs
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
[warmup] Energy Draw: 38 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[warmup] Power: avg 268.377 W min 268.377 W max 268.377 W (1 samples)
[warmup] Temp: avg 32 C min 32 C max 32 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (3 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (3 samples)
[benchmark] Power: avg 276.347 W min 268.377 W max 292.287 W (3 samples)
[benchmark] Temp: avg 32 C min 32 C max 32 C (3 samples)
[benchmark] Throttle: none
Average Runtime: 27.5549 us
Average Throughput: 4987.83 TFLOPs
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
[warmup] Power: avg 422.13 W min 422.13 W max 422.13 W (1 samples)
[warmup] Temp: avg 34 C min 34 C max 34 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 112 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (78 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (78 samples)
[benchmark] Power: avg 447.943 W min 422.13 W max 450.094 W (78 samples)
[benchmark] Temp: avg 33.0769 C min 33 C max 34 C (78 samples)
[benchmark] Throttle: none
Average Runtime: 222.158 us
Average Throughput: 4949.24 TFLOPs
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
[warmup] Power: avg 433.776 W min 433.776 W max 433.776 W (1 samples)
[warmup] Temp: avg 36 C min 36 C max 36 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 1024 J
[benchmark] SM Clock: avg 1213.98 MHz min 1027 MHz max 1965 MHz (909 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (909 samples)
[benchmark] Power: avg 725.714 W min 433.776 W max 988.442 W (909 samples)
[benchmark] Temp: avg 44.0748 C min 35 C max 47 C (909 samples)
[benchmark] Throttle: SwPowerCap
Average Runtime: 1757.29 us
Average Throughput: 5005.5 TFLOPs
abs mean:      34.7452
abs max:           251
err mean:            0
err max:             0

Shape: 1024 * 1024 * 1024
Allocated device memory
Initialized device memory
Quantized inputs
Computed reference GEMM on device
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 0 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (3 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (3 samples)
[warmup] Power: avg 208.668 W min 208.668 W max 208.668 W (3 samples)
[warmup] Temp: avg 26 C min 26 C max 26 C (3 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 208.668 W min 208.668 W max 208.668 W (1 samples)
[benchmark] Temp: avg 26 C min 26 C max 26 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 4.23264 us
Average Throughput: 507.363 TFLOPs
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
[warmup] Power: avg 243.871 W min 243.871 W max 243.871 W (1 samples)
[warmup] Temp: avg 27 C min 27 C max 27 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 243.871 W min 243.871 W max 243.871 W (1 samples)
[benchmark] Temp: avg 27 C min 27 C max 27 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 6.816 us
Average Throughput: 2520.52 TFLOPs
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
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (16 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (16 samples)
[warmup] Power: avg 263.453 W min 263.453 W max 263.453 W (16 samples)
[warmup] Temp: avg 29 C min 29 C max 29 C (16 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (3 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (3 samples)
[benchmark] Power: avg 263.453 W min 263.453 W max 263.453 W (3 samples)
[benchmark] Temp: avg 29 C min 29 C max 29 C (3 samples)
[benchmark] Throttle: none
Average Runtime: 27.4493 us
Average Throughput: 5007.02 TFLOPs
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
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (3 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (3 samples)
[warmup] Power: avg 410.434 W min 410.434 W max 410.434 W (3 samples)
[warmup] Temp: avg 31 C min 31 C max 31 C (3 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 78 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (100 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (100 samples)
[benchmark] Power: avg 420.696 W min 410.434 W max 421.588 W (100 samples)
[benchmark] Temp: avg 31 C min 31 C max 31 C (100 samples)
[benchmark] Throttle: none
Average Runtime: 214.1 us
Average Throughput: 5135.52 TFLOPs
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
[warmup] Power: avg 417.634 W min 417.634 W max 417.634 W (1 samples)
[warmup] Temp: avg 33 C min 33 C max 33 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 909 J
[benchmark] SM Clock: avg 1331.81 MHz min 1170 MHz max 1965 MHz (894 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (894 samples)
[benchmark] Power: avg 680.07 W min 417.634 W max 925.627 W (894 samples)
[benchmark] Temp: avg 40.6309 C min 32 C max 44 C (894 samples)
[benchmark] Throttle: SwPowerCap
Average Runtime: 1660.16 us
Average Throughput: 5298.33 TFLOPs
abs mean:      34.7452
abs max:           251
err mean:            0
err max:             0

Shape: 1024 * 1024 * 1024
Allocated device memory
Initialized device memory
Quantized inputs
Computed reference GEMM on device
[warmup] Pstate: P0
[warmup] Power Limit: 1000 W
[warmup] Energy Draw: 0 J
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (3 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (3 samples)
[warmup] Power: avg 235.843 W min 235.843 W max 235.843 W (3 samples)
[warmup] Temp: avg 45 C min 45 C max 45 C (3 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 235.843 W min 235.843 W max 235.843 W (1 samples)
[benchmark] Temp: avg 45 C min 45 C max 45 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 7.84384 us
Average Throughput: 273.78 TFLOPs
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
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (5 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (5 samples)
[warmup] Power: avg 258.075 W min 258.075 W max 258.075 W (5 samples)
[warmup] Temp: avg 45 C min 45 C max 45 C (5 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 258.075 W min 258.075 W max 258.075 W (1 samples)
[benchmark] Temp: avg 45 C min 45 C max 45 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 7.688 us
Average Throughput: 2234.63 TFLOPs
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
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (5 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (5 samples)
[warmup] Power: avg 286.743 W min 286.743 W max 286.743 W (5 samples)
[warmup] Temp: avg 48 C min 48 C max 48 C (5 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (3 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (3 samples)
[benchmark] Power: avg 286.743 W min 286.743 W max 286.743 W (3 samples)
[benchmark] Temp: avg 48 C min 48 C max 48 C (3 samples)
[benchmark] Throttle: none
Average Runtime: 27.6083 us
Average Throughput: 4978.17 TFLOPs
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
[warmup] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (5 samples)
[warmup] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (5 samples)
[warmup] Power: avg 429.017 W min 429.017 W max 429.017 W (5 samples)
[warmup] Temp: avg 50 C min 50 C max 50 C (5 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 93 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (102 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (102 samples)
[benchmark] Power: avg 448.755 W min 429.017 W max 466.3 W (102 samples)
[benchmark] Temp: avg 52.598 C min 50 C max 55 C (102 samples)
[benchmark] Throttle: none
Average Runtime: 212.766 us
Average Throughput: 5167.7 TFLOPs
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
[warmup] Power: avg 438.806 W min 438.806 W max 438.806 W (1 samples)
[warmup] Temp: avg 51 C min 51 C max 51 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 1000 J
[benchmark] SM Clock: avg 1283.09 MHz min 1050 MHz max 1965 MHz (902 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (902 samples)
[benchmark] Power: avg 705.462 W min 438.806 W max 994.845 W (902 samples)
[benchmark] Temp: avg 60.0798 C min 51 C max 62 C (902 samples)
[benchmark] Throttle: SwPowerCap
Average Runtime: 1681.59 us
Average Throughput: 5230.81 TFLOPs
abs mean:      34.7452
abs max:           251
err mean:            0
err max:             0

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
[warmup] Power: avg 214.372 W min 214.372 W max 214.372 W (1 samples)
[warmup] Temp: avg 28 C min 28 C max 28 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 214.372 W min 214.372 W max 214.372 W (1 samples)
[benchmark] Temp: avg 28 C min 28 C max 28 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 4.33696 us
Average Throughput: 495.159 TFLOPs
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
[warmup] Power: avg 249.622 W min 249.622 W max 249.622 W (1 samples)
[warmup] Temp: avg 29 C min 29 C max 29 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (1 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (1 samples)
[benchmark] Power: avg 249.622 W min 249.622 W max 249.622 W (1 samples)
[benchmark] Temp: avg 29 C min 29 C max 29 C (1 samples)
[benchmark] Throttle: none
Average Runtime: 7.08096 us
Average Throughput: 2426.21 TFLOPs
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
[warmup] Power: avg 279.49 W min 279.49 W max 279.49 W (1 samples)
[warmup] Temp: avg 31 C min 31 C max 31 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 0 J
[benchmark] SM Clock: avg 1965 MHz min 1965 MHz max 1965 MHz (3 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (3 samples)
[benchmark] Power: avg 279.49 W min 279.49 W max 279.49 W (3 samples)
[benchmark] Temp: avg 31 C min 31 C max 31 C (3 samples)
[benchmark] Throttle: none
Average Runtime: 27.7382 us
Average Throughput: 4954.85 TFLOPs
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
[warmup] Power: avg 409.991 W min 409.991 W max 409.991 W (1 samples)
[warmup] Temp: avg 31 C min 31 C max 31 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 95 J
[benchmark] SM Clock: avg 1849.29 MHz min 1335 MHz max 1965 MHz (98 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (98 samples)
[benchmark] Power: avg 421.614 W min 409.991 W max 481.181 W (98 samples)
[benchmark] Temp: avg 32.3061 C min 31 C max 39 C (98 samples)
[benchmark] Throttle: SwPowerCap
Average Runtime: 211.495 us
Average Throughput: 5198.76 TFLOPs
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
[warmup] Power: avg 421.336 W min 421.336 W max 421.336 W (1 samples)
[warmup] Temp: avg 34 C min 34 C max 34 C (1 samples)
[warmup] Throttle: none
[benchmark] Pstate: P0
[benchmark] Power Limit: 1000 W
[benchmark] Energy Draw: 993 J
[benchmark] SM Clock: avg 1310.09 MHz min 1170 MHz max 1965 MHz (867 samples)
[benchmark] Mem Clock: avg 3996 MHz min 3996 MHz max 3996 MHz (867 samples)
[benchmark] Power: avg 696.184 W min 421.336 W max 949.82 W (867 samples)
[benchmark] Temp: avg 42.1776 C min 34 C max 44 C (867 samples)
[benchmark] Throttle: SwPowerCap
Average Runtime: 1639.88 us
Average Throughput: 5363.88 TFLOPs
abs mean:      34.7452
abs max:           251
err mean:            0
err max:             0