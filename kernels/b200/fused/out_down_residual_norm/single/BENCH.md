# Out Down Residual Norm Benchmark (Single)
This kernel fuses a GEMM, a residual sum, a row-wise, tile-local reduction, and a pointwise scale. This kernel materializes the fp32 residual sum and the bf16 output activation. vs cuBLASLt column measures throughput vs a plain cuBLASLt GEMM with no epilogue work.

## Transformer Shapes

| Shape (MxNxK) | Run 1   | Run 2   | Run 3   | Run 4   | Run 5   | Run 6   | Run 7   | Run 8   | Run 9   | Run 10  | Avg Throughput (TFLOP/s) | vs cuBLASLt (%) | Avg Runtime ($\mu \text{s}$) |
|-------------|---------|---------|---------|---------|---------|---------|---------|---------|---------|---------|---------------|------------|----------|
| 8192x4096x4096        | 1186.62 | 1219.6  | 1159.61 | 1114.05 | 1179.97 | 1134.91 | 1127.57 | 1157.69 | 1199.65 | 1140.1  | 1161.98       | 84.91      | 236.74   |
| 16384x4096x4096        | 1186.47 | 1203.89 | 1218.27 | 1123.91 | 1150.91 | 1234.89 | 1174.39 | 1177.97 | 1244.33 | 1200.15 | 1191.52       | 85.62      | 461.80   |
| 8192x4096x16384        | 1248.21 | 1291.2  | 1276.03 | 1333.27 | 1235.86 | 1318.42 | 1264.39 | 1269.46 | 1286.05 | 1278.5  | 1280.14       | 95.34      | 859.31   |
| 16384x4096x16384        | 1288.99 | 1314.2  | 1274.54 | 1263.8  | 1283.11 | 1263.11 | 1274.79 | 1247.59 | 1304.68 | 1253.97 | 1276.88       | 90.70      | 1722.62  |
