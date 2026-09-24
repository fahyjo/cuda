# Out Down Residual Norm Benchmark (Double)
This kernel fuses a GEMM, a residual sum, a row-wise, tile-local reduction, and a pointwise scale. vs cuBLASLt column measures throughput vs a plain cuBLASLt GEMM with no epilogue work.

## Transformer Shapes

| Shape (MxNxK) | Run 1   | Run 2   | Run 3   | Run 4   | Run 5   | Run 6   | Run 7   | Run 8   | Run 9   | Run 10  | Avg Throughput (TFLOP/s) | vs cuBLASLt (%) | Avg Runtime ($\mu \text{s}$) |
|-------------|---------|---------|---------|---------|---------|---------|---------|---------|---------|---------|---------------|------------|----------|
| 8192x4096x4096        | 1042.48 | 1057.18 | 1024.72 | 1052.17 | 1049.63 | 1015.91 | 1032.55 | 1044.63 | 1057.76 | 1035.24 | 1041.23       | 76.09      | 264.04   |
| 8192x4096x16384        | 1245.49 | 1251.07 | 1261.62 | 1240.99 | 1273.94 | 1253.35 | 1253.92 | 1242.67 | 1245.04 | 1274.06 | 1254.21       | 93.41      | 876.73   |
