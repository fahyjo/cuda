With synchronization error
```
Allocated device memory
Initialized matrices on device
Computed reference GEMM on device
Average Runtime: 10.4346 us
Average Throughput: 205.805 TFLOPs
abs mean:      8.51275
abs max:         51.25
err mean:  6.98159e-06
err max:         0.125
Allocated device memory
Initialized matrices on device
Computed reference GEMM on device
Average Runtime: 15.6771 us
Average Throughput: 1095.86 TFLOPs
abs mean:      12.0369
abs max:          76.5
err mean:  2.20056e-05
err max:          0.25
Allocated device memory
Initialized matrices on device
Computed reference GEMM on device
Average Runtime: 96.3082 us
Average Throughput: 1427.07 TFLOPs
abs mean:       12.154
abs max:           111
err mean:      7.59893
err max:       120.344
Allocated device memory
Initialized matrices on device
Computed reference GEMM on device
Average Runtime: 925.757 us
Average Throughput: 1187.69 TFLOPs
abs mean:      14.8933
abs max:           177
err mean:      12.2503
err max:         183.5
```

Fixed the err:
- warp specialization
- pipelining
- 128 byte swizzling
- persistent kernel
- 2 SM MMA
```
Allocated device memory
Initialized matrices on device
Computed reference GEMM on device
Average Runtime: 10.3725 us
Average Throughput: 207.037 TFLOPs
abs mean:      8.51275
abs max:         51.25
err mean:  6.98159e-06
err max:         0.125
Allocated device memory
Initialized matrices on device
Computed reference GEMM on device
Average Runtime: 16.1293 us
Average Throughput: 1065.14 TFLOPs
abs mean:      12.0369
abs max:          76.5
err mean:  2.20056e-05
err max:          0.25
Allocated device memory
Initialized matrices on device
Computed reference GEMM on device
Average Runtime: 108.187 us
Average Throughput: 1270.38 TFLOPs
abs mean:      17.0146
abs max:           119
err mean:  6.52717e-05
err max:           0.5
Allocated device memory
Initialized matrices on device
Computed reference GEMM on device
Average Runtime: 919.613 us
Average Throughput: 1195.62 TFLOPs
abs mean:      24.0709
abs max:           177
err mean:  0.000198376
err max:             1
```

- increased pipeline length to 7
```
Allocated device memory
Initialized matrices on device
Computed reference GEMM on device
Average Runtime: 10.6611 us
Average Throughput: 201.431 TFLOPs
abs mean:      8.51275
abs max:         51.25
err mean:  6.98159e-06
err max:         0.125
Allocated device memory
Initialized matrices on device
Computed reference GEMM on device
Average Runtime: 15.8611 us
Average Throughput: 1083.14 TFLOPs
abs mean:      12.0369
abs max:          76.5
err mean:  2.20056e-05
err max:          0.25
Allocated device memory
Initialized matrices on device
Computed reference GEMM on device
Average Runtime: 95.9171 us
Average Throughput: 1432.89 TFLOPs
abs mean:      17.0146
abs max:           119
err mean:  6.52717e-05
err max:           0.5
Allocated device memory
Initialized matrices on device
Computed reference GEMM on device
Average Runtime: 859.268 us
Average Throughput: 1279.59 TFLOPs
abs mean:      24.0709
abs max:           177
err mean:  0.000198376
err max:             1
```

DOUBLE ACCUMULATE

Allocated device memory
Initialized matrices on device
Computed reference GEMM on device
Benchmark Start
Benchmark Complete
Average Runtime: 90.4211 us
Average Throughput: 1519.99 TFLOPs
abs mean:      17.0146
abs max:           119
err mean:  6.52717e-05
err max:           0.5
Allocated device memory
Initialized matrices on device
Computed reference GEMM on device
Benchmark Start
Benchmark Complete
Average Runtime: 736.658 us
Average Throughput: 1492.57 TFLOPs
abs mean:      24.0709
abs max:           177
err mean:  0.000198376
err max:             1
Allocated device memory
Initialized matrices on device
Computed reference GEMM on device
Benchmark Start
Benchmark Complete
Average Runtime: 6050.61 us
Average Throughput: 1453.75 TFLOPs
abs mean:      34.0431
abs max:           248
err mean:   0.00059308
err max:             1

FIX SPILLAGE

Allocated device memory
Initialized matrices on device
Computed reference GEMM on device
Benchmark Start
Benchmark Complete
Average Runtime: 87.7178 us
Average Throughput: 1566.83 TFLOPs
abs mean:      17.0146
abs max:           119
err mean:  6.52717e-05
err max:           0.5
Allocated device memory
Initialized matrices on device
Computed reference GEMM on device
Benchmark Start
Benchmark Complete
Average Runtime: 706.255 us
Average Throughput: 1556.82 TFLOPs
abs mean:      24.0709
abs max:           177
err mean:  0.000198376
err max:             1
Allocated device memory
Initialized matrices on device
Computed reference GEMM on device
Benchmark Start
Benchmark Complete
Average Runtime: 6123.49 us
Average Throughput: 1436.45 TFLOPs
abs mean:      34.0431
abs max:           248
err mean:   0.00059308
err max:             1

## Benchmarks

| Matrix Size | Kernel (TFLOPS) | cuBLAS (TFLOPS) | % of cuBLAS |
|-------------|-----------------|-----------------|-------------|
| 1024        | 139.138         |                 |             |
| 2048        | 691.488         |                 |             |
| 4096        | 1496.26         |                 |             |
| 8192        | 1521.95         |                 |             |
| 16384       | 1447.5          |                 |             |