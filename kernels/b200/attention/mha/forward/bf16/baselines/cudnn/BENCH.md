# cuDNN bf16 MHA Forward Benchmark

## Megakernel Shape

| Shape (B x T x d_model x d_kv) | Run 1   | Run 2   | Run 3   | Run 4   | Run 5   | Run 6   | Run 7   | Run 8   | Run 9   | Run 10  | Avg Throughput (TFLOP/s) | Avg Runtime ($\mu\text{s}$) |
|-------------|---------|---------|---------|---------|---------|---------|---------|---------|---------|---------|---------------|----------|
| 2x8192x4096x1024 | 1224.28 | 1209.34 | 1183.77 | 1175.83 | 1197.53 | 1182.93 | 1194.64 | 1198.74 | 1230.04 | 1213.12 | 1201.02 | 915.66 |
