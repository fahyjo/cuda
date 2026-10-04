# bf16 Transformer Forward Megakernel Benchmark

## Shape (B, T, d_model, d_kv, d_mlp): 2x8192x4096x1024x16384

| Task List | Run 1   | Run 2   | Run 3   | Run 4   | Run 5   | Run 6   | Run 7   | Run 8   | Run 9   | Run 10  | Avg Runtime ($\mu\text{s}$) | Avg SM Clock (MHz) | Avg Throughput (TFLOP/s) | vs Task Avg (throughput) |
|-----------|---------|---------|---------|---------|---------|---------|---------|---------|---------|---------|----------|----------|---------------|---------|
| mha | 1219.01 | 1188.31 | 1195.98 | 1219.85 | 1198.47 | 1203.6 | 1212.88 | 1211.57 | 1211.37 | 1210.05 | 910.92 | 1495.36 | 1207.11 | 0.999x |
