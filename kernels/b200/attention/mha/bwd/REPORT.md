# bf16 MHA Backward Report
Given $Q$, $K$, $V$, $O$, $dO$, and $\text{lse}$, this kernel computes $dQ$, $dK$, and $dV$.

- [kernel](kernel.cu)
- [test script](test.py)
- [raw benchmark](docs/BENCH.md)
- [raw sample](docs/SAMPLE.md)
- [cuDNN kernel](baselines/cudnn/kernel.cu)
- [cuDNN raw benchmark](baselines/cudnn//BENCH.md)
- [cuDNN raw sample](baselines/cudnn/SAMPLE.md)

## Benchmark
![benchmark](docs/BENCH.png)

This kernel outperforms the cuDNN baseline by 14-16% on standard MHA and GQA shapes.

We benchmark both kernels with $B = 2$, $T = \{8192, 16384, 32768, 65536\}$, and $d_{model} = 4096$. For GQA, we benchmark both kernels with $d_{kv} = 1024$.

Each per-shape benchmark is the average throughput of $10$ independent runs.

In order to ensure the benchmarks are representative of steady-state performance, we build a cuda graph with $W$ warmup iterations and $B$ benchmark iterations. We scale $W$ and $B$ in a $2:1$ ratio to $4000\text{ ms}$ total runtime to ensure the SM clock reliably reaches ~$1500-1530\text{ MHz}$.

Raw benchmark results (including per-run throughput, average runtime, average SM clock, average throughput, and vs cuDNN ratios) are available [here](docs/BENCH.md).

Raw sample results (including per-run SM clock, power draw, temperature, and throttle events) are available [here](docs/SAMPLE.md).

All benchmarks were run on modal B200 via `make bench`. We benchmark against cuDNN version 9.26.0.51. We use cuda version 13.2.0.

## Test
