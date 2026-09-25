# Out Down Residual Norm Benchmark (Double)
This kernel fuses a GEMM, a residual sum, a row-wise, tile-local reduction, and a pointwise scale. This kernel materializes the fp32 residual sum and the bf16 output activation. vs cuBLASLt column measures throughput vs a plain cuBLASLt GEMM with no epilogue work.

## Transformer Shapes

| Shape (MxNxK) | Run 1   | Run 2   | Run 3   | Run 4   | Run 5   | Run 6   | Run 7   | Run 8   | Run 9   | Run 10  | Avg Throughput (TFLOP/s) | vs cuBLASLt (%) | Avg Runtime ($\mu \text{s}$) |
|-------------|---------|---------|---------|---------|---------|---------|---------|---------|---------|---------|---------------|------------|----------|
| 8192x4096x4096        | 1042.48 | 1057.18 | 1024.72 | 1052.17 | 1049.63 | 1015.91 | 1032.55 | 1044.63 | 1057.76 | 1035.24 | 1041.23       | 76.09      | 264.04   |
| 16384x4096x4096        | 1143    | 1119.35 | 1145.63 | 1151.7  | 1103.1  | 1144.16 | 1137.94 | 1114.67 | 1129.14 | 1135.93 | 1132.46       | 81.38      | 485.54   |
| 8192x4096x16384        | 1245.49 | 1251.07 | 1261.62 | 1240.99 | 1273.94 | 1253.35 | 1253.92 | 1242.67 | 1245.04 | 1274.06 | 1254.21       | 93.41      | 876.73   |
| 16384x4096x16384        | 1359.77 | 1310.44 | 1326.46 | 1360.07 | 1343.57 | 1342.13 | 1346.78 | 1374.71 | 1333.61 | 1353.8  | 1345.13       | 95.55      | 1635.08  |
