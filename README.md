# CUDA 
This repo contains a collection of CUDA/PTX kernels, benchmarks, and write-ups.

## Kernels
## Attention
### MHA Forward
![benchmark](kernels/b200/attention/mha/forward/bf16/docs/BENCH.png)
[Report](kernels/b200/attention/mha/forward/bf16/REPORT.md)
### MHA Backward
![benchmark](kernels/b200/attention/mha/bwd/docs/BENCH.png)
[Report](kernels/b200/attention/mha/bwd/REPORT.md)

## GEMM
### BF16
![benchmark](kernels/b200/gemm/bf16/docs/BENCH.png)
[Report](kernels/b200/GEMM/bf16/REPORT.md)
### NVFP4
![benchmark](kernels/b200/gemm/nvfp4/docs/BENCH.png)
[Report](kernels/b200/gemm/nvfp4/REPORT.md)

## Fused

## Megakernels
### Transformer
![benchmark](megakernels/blackwell/transformer/forward/bf16/docs/BENCH.png)
[Report](megakernels/blackwell/transformer/forward/bf16/REPORT.md)