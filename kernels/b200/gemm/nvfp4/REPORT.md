# NVFP4 GEMM Report
Given $A$ and $B$, this kernel computes $D = A @ B$.

- [kernel](kernel.cu)
- [test script](test.py)
- [raw bench](docs/BENCH.md)
- [raw sample](docs/SAMPLE.md)
- [cuBLASLt kernel](baselines/cublaslt/kernel.cu)
- [cuBLASLt raw bench](baselines/cublaslt/BENCH.md)
- [cuBLASLt raw sample](baselines/cublaslt/SAMPLE.md)

## Benchmark
![benchmark](docs/BENCH.png)

This kernel achieves $0.946\times$ cuBLAS throughput across square shapes. $0.845\times$ on $M = N = K = 2048$, $0.949\times$ on $M = N = K = 4096$, $0.994\times$ on $M = N = K = 8192$, $0.979\times$ on $M = N = K = 16384$, and $0.964\times$ on $M = N = K = 32768$.

Each per-shape benchmark is the average throughput of $10 \text{ independent runs}$.

In order to ensure the benchmarks are representative of steady-state performance, we build a cuda graph with $W$ warmup iterations and $B$ benchmark iterations. For shapes $M = N = K \in \lbrace 8192, 16384, 32768 \rbrace$, we scale $W$ and $B$ in a $2:1$ ratio to $4000 \text{ ms}$ total runtime to ensure the SM clock reliably reaches $\sim 1100\text{-}1300 \text{ MHz}$. Shapes $M = N = K \in \lbrace 2048, 4096 \rbrace$ have a very low average runtime, and we therefore cap $W$ at $12000 \text{ iterations}$ and $B$ at $6000 \text{ iterations}$.

Raw benchmark results (including per-run throughput, average runtime, average SM clock, average throughput, and vs cuBLASLt ratios) are available [here](docs/BENCH.md).

Raw sample results (including per-run SM clock, power draw, temperature, and throttle events) are available [here](docs/SAMPLE.md).

All benchmarks were run on modal B200s via `make bench`. We use cuda version 13.2.0.

## Test
### Random Inputs
We sample $A$ and $B$ from a normal distribution, and compare the output of this kernel to the output of a torch reference kernel with a per-element error bound of $0.0$.

### Determinism
To ensure run-to-run determinism, we compare the outputs of two kernel launches with a per-element error bound of $0.0$.