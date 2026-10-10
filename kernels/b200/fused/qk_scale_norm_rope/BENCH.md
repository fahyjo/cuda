# bf16 QK Scale Norm RoPE Benchmark
Using the following notation:  
$T = \text{sequence length}$  
$d_{model} = \text{model dimension}$  
$d_{kv} = \text{attention kv dimension}$  

$\text{Shape} \in \mathbb{R}^{T \times d_{model} \times d_{kv}}$

## Transformer Shapes

| Shape | Run 1   | Run 2   | Run 3   | Run 4   | Run 5   | Run 6   | Run 7   | Run 8   | Run 9   | Run 10  | Avg Runtime ($\mu\text{s}$) | Avg SM Clock (MHz) | Avg Throughput (TFLOP/s) |
|-------------|---------|---------|---------|---------|---------|---------|---------|---------|---------|---------|----------|----------|---------------|
| 16384x4096x1024 | 1315.5 | 1361.52 | 1336.25 | 1300.6 | 1319.32 | 1328.73 | 1312.83 | 1332.27 | 1330.92 | 1337.25 | 621.27 | 1439.54 | 1327.52 |
