# Out Down Residual Norm Benchmark (Single)
This kernel fuses a GEMM, a residual sum, a row-wise, tile-local reduction, and a pointwise scale. vs cuBLASLt column measures throughput vs a plain cuBLASLt GEMM with no epilogue work.

## Transformer Shapes

| Shape (MxNxK) | Run 1   | Run 2   | Run 3   | Run 4   | Run 5   | Run 6   | Run 7   | Run 8   | Run 9   | Run 10  | Avg Throughput (TFLOP/s) | vs cuBLASLt (%) | Avg Runtime ($\mu \text{s}$) |
|-------------|---------|---------|---------|---------|---------|---------|---------|---------|---------|---------|---------------|------------|----------|
| 8192x4096x4096        | 1186.62 | 1219.6  | 1159.61 | 1114.05 | 1179.97 | 1134.91 | 1127.57 | 1157.69 | 1199.65 | 1140.1  | 1161.98       | 84.91      | 236.74   |
| 8192x4096x16384        | 1248.21 | 1291.2  | 1276.03 | 1333.27 | 1235.86 | 1318.42 | 1264.39 | 1269.46 | 1286.05 | 1278.5  | 1280.14       | 95.34      | 859.31   |
