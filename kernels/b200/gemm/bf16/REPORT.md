# bf16 GEMM Report
In this report, I'll analyze hardware utilization for a standard GEMM kernel from the perspective of compute and data movement.

There are two variants of this kernel: double and single. Double concurrently accumulates two consecutive output tiles into each half of tensor memory. Single overlaps the compute of one output tile with the epilogue of the previous output tile in a ping-pong fashion. Double has better data reuse and outperforms single on all square shapes larger than $M = N = K = 2048$ and all transformer shapes besides $T \times d_{out} \times d_{in} \in \lbrace 8192 \times 4096 \times 4096, 8192 \times 4096 \times 16384 \rbrace$. The Compute and Data Movement sections of this report specifically discuss double.

- [double kernel](double/kernel.cu)
- [single kernel](single/kernel.cu)
- [test script](test.py)
- [double raw bench](double/BENCH.md)
- [double raw sample](double/SAMPLE.md)
- [single raw bench](single/BENCH.md)
- [single raw sample](single/SAMPLE.md)
- [cuBLASLt kernel](baselines/cublaslt/kernel.cu)
- [cuBLASLt raw bench](baselines/cublaslt/BENCH.md)
- [cuBLASLt raw sample](baselines/cublaslt/SAMPLE.md)

## Benchmark
![benchmark](docs/BENCH.png)

Per shape, we choose the stronger benchmark between double and single. Together, these kernels achieve $1.014\times$ cuBLAS throughput across square shapes and $1.042\times$ cuBLAS throughput on transformer shapes. 

Each per-shape benchmark is the average throughput of $10 \text{ independent runs}$.

In order to ensure the benchmarks are representative of steady-state performance, we build a cuda graph with $W$ warmup iterations and $B$ benchmark iterations. For sqaure shapes $M = N = K \in \lbrace 8192, 16384, 32768 \rbrace$ and all transformer shapes, we scale $W$ and $B$ in a $3:2$ ratio to $4000 \text{ ms}$ total runtime to ensure the SM clock reliably reaches $\sim 1100\text{-}1300 \text{ MHz}$. Square shapes $M = N = K \in \lbrace 2048, 4096 \rbrace$ have a very low average runtime, and we therefore cap $W$ at $12000 \text{ iterations}$ and $B$ at $8000 \text{ iterations}$.

Raw benchmark results (including per-run throughput, average runtime, average SM clock, average throughput, and vs cuBLASLt ratios) are available [here](double/BENCH.md) for double and [here](single/BENCH.md) for single.

Raw sample results (including per-run SM clock, power draw, temperature, and throttle events) are available [here](double/SAMPLE.md) for double and [here](single/SAMPLE.md) for single.

All benchmarks were run on modal B200s via `make bench`. We use cuda version 13.5.1.

## Test
### Random Inputs
We sample $A$ and $B$ from a normal distribution, and compare the output of this kernel to the output of a torch reference kernel with a per-element error bound of $0.0$.

### Determinism
To ensure run-to-run determinism, we compare the outputs of two kernel launches with a per-element error bound of $0.0$.

## Compute
### Hardware Utilization
Let's count $\text{FLOPS}$. For this exercise we will consider the square GEMM (double) where:
```math
\begin{gathered}
D = A @ B \\
A \in \mathbb{R}^{M \times K} \\
B \in \mathbb{R}^{K \times N} \\
D \in \mathbb{R}^{M \times N} \\
D_{i,j} \in \mathbb{R}^{BM \times BN} \\
M = N = K = 8192 \\
BM = 128, BN = 256, BK = 64
\end{gathered}
```
We can count $\text{FLOPS}$ in two ways: top-down and bottom-up.    

Top-down is more straightforward, so we will start with that. For any GEMM, the number of $\text{FLOPS} = 2 * M * N * K$. Therefore, for this kernel, $\text{FLOPS} = 2 * M * N * K = 2 * 8192 * 8192 * 8192 = 1.099511628 \times 10^{12} \text{ FLOPS}$. That was easy!    

Next, bottom-up. Let's start with the actual MMA instruction that this kernel issues. We use the largest MMA instruction available on Blackwell: $M = 256, N = 256, K = 16$. Therefore, each MMA instruction computes $2 * 256 * 256 * 16 = 2097152 \text{ FLOPS}$.    

Aside: In order to issue MMA instructions with $M = 256$, we must use 2-SM MMA, which allows a pair of CTAs in the same cluster to compute two vertically stacked $D$ output tiles. Each output tile $D_{i,j}$ has shape $BM = 128, BN = 256$. Therefore, the two vertically stacked output tiles ($D_{i,j}, D_{i+1,j}$) have shape $BM = 256, BN = 256$. Furthermore, a cluster runs two MMA pipelines in order to concurrently compute $D_{i,j}, D_{i+1,j}$ and $D_{i,j+1}, D_{i+1,j+1}$. We will refer to this $2 \times 2$ grid of $D$ output tiles as a cluster task.  

The canonical way to saturate the MMA pipeline is to issue $4 \text{ MMA instructions}$ back-to-back-to-back. We will call each sequence of $4 \text{ MMA instructions}$ an MMA group. Each MMA instruction in the group moves across the contraction axis, meaning the whole group has shape $M = 256, N = 256, K = 64$ and computes $2 * 256 * 256 * 64 = 4 * 2097152 = 8388608 \text{ FLOPS}$.    

Just as each instruction within a group moves across the contraction axis, each successive group also moves across the contraction axis. Per pair of $D$ output tiles, there are a total of $K \div BK = 8192 \div 64 = 128 \text{ MMA groups}$. Therefore, the whole contraction to compute a single output tile pair has shape $M = 256, N = 256, K = 8192$ and computes $2 * 256 * 256 * 8192 = 128 * 8388608 = 1073741824 \text{ FLOPS}$.    

As noted in the aside, each cluster task computes two horizontally stacked pairs of $D$ output tile pairs, and therefore computes $2 * 1073741824 = 2147483648 \text{ FLOPS}$.    

Given that $D \in \mathbb{R}^{M \times N}$ and $\text{task} \in \mathbb{R}^{2 * BM \times 2 * BN}$, there are a total of $M * N \div (2 * BM * 2 * BN) = 8192 * 8192 \div (2 * 128 * 2 * 256) = 512 \text{ tasks}$. Therefore, the entire kernel computes $512 * 2147483648 = 1.099511628 \times 10^{12} \text{ FLOPS}$. Great, all $\text{FLOPS}$ are accounted for!  
  
Next, let's convert $\text{FLOPS}$ into $\text{cycles}$ and $\text{cycles}$ into $\mu\text{s}$. Each SM on a B200 can compute $8192 \text{ 16-bit FLOPS/cycle}$. A B200 has $148 \text{ SMs}$ and therefore can compute $148 * 8192 = 1212416 \text{ FLOPS/cycle}$. At minimum, it will take $1.099511628 \times 10^{12} \text{ FLOPS} \div 1212416 \text{ FLOPS/cycle} = 906876 \text{ cycles}$ to execute this kernel. The steady state SM clock is $1.86 \text{ GHz}$ and therefore it takes, at minimum, $906876 \text{ cycles} \div 1.86 \times 10^{9} \text{ cycles/s} = 4.87 \times 10^{-4} \text{ s} = 487\ \mu\text{s}$ to execute this kernel.    

If only! When converting $\text{FLOPS}$ into $\text{cycles}$ and $\text{cycles}$ into $\mu\text{s}$, we made two assumptions that do not hold when actually running kernels. The more significant of the two assumptions was the steady state clock being $1.86 \text{ GHz}$.    

This is the steady state that NVIDIA quotes in the B200 whitepaper to derive its $2.25 \text{ PFLOP/s bf16}$ peak throughput number. However, for a variety of reasons, this clock does not hold at larger problem sizes. At a high level, moving and computing on data causes the hardware transistors to switch, and the more the transistors switch, the more energy and power the chip requires. The chip also has a strict power limit that it must not exceed. Therefore, when running large GEMM kernels for sustained periods of time, if the total power draw reaches the power limit, the Voltage Regulator Module reduces the voltage supplied to the chip, and the clock throttles.  
  
For $M = N = K = 8192$ problem size, the SM clock settles to about $1.347 \text{ GHz}$ under sustained execution. Therefore, given that it takes $906876 \text{ cycles}$ to execute this kernel, it takes, at minimum, $906876 \text{ cycles} \div 1.347 \times 10^{9} \text{ cycles/s} = 6.73 \times 10^{-4} \text{ s} = 673\ \mu\text{s}$ to execute this kernel.  
  
However, we made a second assumption. When computing the B200 throughput across all $148 \text{ SMs}$ we multiplied the number of $\text{FLOPS/cycle/SM}$ by the SM count. This assumes that we are utilizing all $148 \text{ SMs}$ for the duration of the kernel execution. However, this is not true. We have $512 \text{ cluster tasks}$ and $148 \div 2 = 74 \text{ clusters}$. Therefore, assuming each task takes the same amount of time to execute (this assumption is more or less true), there will be $6 \text{ full waves}$ of $74 \text{ tasks}$ each, and a final tail wave with $68 \text{ tasks}$.    

Therefore, in the tail wave, only $68 * 2 = 136 \text{ SMs}$ are utilized. Adjusting our computations slightly, if a given task computes $2147483648 \text{ FLOPS}$, and if we have $6 \text{ waves}$ of $74 \text{ tasks}$ each, with each wave utilizing all $148 \text{ SMs}$, then it will take $2147483648 \text{ FLOPS/task} * 444 \text{ tasks} \div 1212416 \text{ FLOPS/cycle} = 786432 \text{ cycles}$ to execute the first $6 \text{ waves}$ of tasks. Additionally, given that the tail wave has $68 \text{ tasks}$ and only utilizes $136 \text{ SMs}$, it will take $2147483648 \text{ FLOPS/task} * 68 \text{ tasks} \div 1114112 \text{ FLOPS/cycle} = 131072 \text{ cycles}$ to execute the tail wave.    

Altogether, it takes, at minimum, $786432 + 131072 = 917504 \text{ cycles}$ to execute this kernel. Given a steady state SM clock of $1.347 \text{ GHz}$, it takes, at minimum, $917504 \text{ cycles} \div 1.347 \times 10^{9} \text{ cycles/s} = 6.81 \times 10^{-4} \text{ s} = 681\ \mu\text{s}$ to execute this kernel.    

Only an $8\ \mu\text{s}$ difference! In this case, the tail wave is quite full ($136 / 148 \text{ SMs}$), and therefore the tail effect is quite minimal. For other problem sizes, the tail wave could be less full and could have a more significant impact.  
  
Let's compare our $\mu\text{s}$ lower-bound to the actual kernel runtime. Across $10 \text{ benchmarks}$, each using $3000 \text{ warmup iterations}$ and $2000 \text{ timed iterations}$, this kernel executes in $775\ \mu\text{s}$. Therefore, we have about $94\ \mu\text{s}$ of overhead / non-tensor core work.    

I do not have precise measurements to source this overhead, but it likely comes from the kernel prologue (mbarrier initialization / tensor memory allocation), initial $A$/$B$ load latency, as well as the final $D$ store latency. Additionally, because this kernel concurrently accumulates into both halves of tensor memory, there is a period of time between issuing the last MMA for task $i$ and the first MMA for task $i+1$, during which the compute warps stall and must wait for the store warpgroups to drain tensor memory. In order to minimize this delay, the store warpgroups fully drain the output tiles from tensor memory into registers before issuing any TMA stores.

## Data Movement
### Hardware Utilization
Let's count bytes ($\text{B}$). Specifically, let's count the number of $\text{B}$ that move across the global memory interface. The GPU memory system has several levels and interfaces, but the global memory interface has the lowest bandwidth and the highest latency, so it is the most probable bottleneck.    

Like $\text{FLOPS}$, there are two ways to count $\text{B}$. However, unlike $\text{FLOPS}$, they will not yield the same result. Top-down is a useful heuristic for determining if your kernel is memory-bound or compute-bound, but it idealizes the data movement patterns and undershoots the total $\text{B}$ count. Specifically, the top-down method assumes we only move each element of $A$ and $B$ across the global memory interface once. The top-down method tells us that the total number of $\text{B} = 2 * M * K\ (A) + 2 * K * N\ (B) + 2 * M * N\ (D) = 2 * 8192 * 8192 + 2 * 8192 * 8192 + 2 * 8192 * 8192 = 402653184 \text{ B}$.    

This is a useful gauge, but let's be more precise. We'll start with the actual TMA instruction. Each TMA instruction loads a $128 * 64 \text{ bf16}$ tensor from global memory to shared memory. Therefore, each TMA instruction moves $2 * 128 * 64 = 16384 \text{ B}$ across the global memory interface.    

From above, we know that each MMA group has shape $M = 256, N = 256, K = 64$. This corresponds to a $M = 256, K = 64$ $A$ tile and a $N = 256, K = 64$ $B$ tile. Each CTA in the cluster loads half of the $A$ tile ($M = 128, K = 64$) and half of the $B$ tile ($N = 128, K = 64$). Therefore, per MMA group, each CTA loads $2 * 2 * 128 * 64 = 2 * 16384 \text{ B} = 32768 \text{ B}$ from global memory.    

However, from above, we also know that each cluster executes two MMA pipelines concurrently in order to compute two horizontally stacked pairs of vertically stacked $D$ output tile pairs. Because they are horizontally stacked, they use the same $A$ tile (data reuse!). Therefore, per MMA group, each CTA actually loads $3 * 2 * 128 * 64 = 3 * 16384 \text{ B} = 49152 \text{ B}$ from global memory. From above, we know that, per cluster task, there are $128 \text{ MMA groups}$. Therefore, per cluster task, each CTA loads $128 * 49152 = 6291456 \text{ B}$ from global memory. Together, both CTAs in the cluster load $2 * 6291456 = 12582912 \text{ B}$ from global memory.    

Additionally, both CTAs in the cluster collectively store the final $256 \times 512$ $2 \times 2$ grid of $D$ output tiles. This corresponds to $2 * 256 * 512 = 262144 \text{ B}$. Altogether, per task, each cluster moves $12582912 + 262144 = 12845056 \text{ B}$ across the global memory interface.     

Across all $512 \text{ cluster tasks}$, this kernel moves $512 * 12845056 = 6576668672 \text{ B}$ across the global memory interface. The top-down model undershot the total $\text{B}$ count by an entire order of magnitude!    

We can check the above arithmetic by reconciling the two models. The top-down model assumes we load each element of $A$ and $B$ once, meaning that, for each, we load $2 * 8192 * 8192 = 134217728 \text{ B}$. However, we actually load each element of $A$ once for every cluster task in that element's row. Considering $D$ has width $8192$ and each cluster task has width $512$, there are $8192 \div 512 = 16 \text{ cluster tasks}$ per row. Therefore, we load each element from $A$ $16$ times, corresponding to $16 * 134217728 = 2147483648 \text{ B}$.    

Following the same line of reasoning, we load each element of $B$ once for every cluster task in that element's column. Considering $D$ has height $8192$ and each cluster task has height $256$, there are $8192 \div 256 = 32 \text{ cluster tasks}$ per column. Therefore, we load each element from $B$ $32$ times, corresponding to $32 * 134217728 = 4294967296 \text{ B}$.    

Both models account for storing $D$ once, corresponding to $134217728 \text{ B}$. Altogether, $2147483648 + 4294967296 + 134217728 = 6576668672 \text{ B}$. All $\text{B}$ accounted for!    

Almost done! Next, let's convert $\text{B}$ into $\mu\text{s}$ (we'll skip the intermediate $\text{B}$-to-$\text{cycles}$ conversion since HBM spec sheets typically just report bus width and bandwidth rather than bus frequency). Each HBM stack on a B200 has a $1024$-bit bus and each wire has an $8 \text{ Gbps}$ bandwidth. Across all $1024 \text{ wires}$, each HBM stack has $1024 * 8 \text{ Gbps} = 8.192 \text{ Tb/s} = 1.024 \text{ TB/s}$. Across both dies, a B200 has $8 \text{ HBM stacks}$. Therefore, the total HBM interface bandwidth $= 1.024 \text{ TB/s} * 8 = 8.192 \text{ TB/s}$.    

Therefore, it takes, at minimum, $6576668672 \text{ B} \div 8.192 \text{ TB/s} = 8.02816 \times 10^{-4} \text{ s} = 803\ \mu\text{s}$ to execute this kernel. But wait! $803\ \mu\text{s} > 681\ \mu\text{s}$! I thought GEMM kernels were compute-bound. This implies that they are memory-bound. Astute observation!    

Once again, we made another assumption that does not hold when we execute the kernel. We correctly calculated the number of $\text{B}$ that have to move across the global memory interface, but we assumed that the L2 cache hit rate was $0$% and that all data was moving to and from HBM. This is of course not true, and, in fact, we employ several tricks to increase the L2 cache hit rate. Based on an ncu profiling run, the L2 hit rate for this kernel is about $55$%.    

Adjusting our computations slightly, per task, each cluster loads $12582912 \text{ B}$ from global memory. With a $55$% L2 hit rate, each cluster only loads $12582912 * 0.45 = 5662310 \text{ B}$ from HBM. The store $\text{B}$ count is constant. Therefore, per task, each cluster moves $5662310 + 262144 = 5924454 \text{ B}$ across the HBM interface. Across all $512 \text{ cluster tasks}$, this kernel moves $512 * 5924454 = 3033320448 \text{ B}$ across the HBM interface. Therefore, at minimum, it takes $3033320448 \text{ B} \div 8.192 \text{ TB/s} = 3.70278375 \times 10^{-4} \text{ s} = 370\ \mu\text{s}$ to execute this kernel. That's better! I knew this GEMM kernel was compute-bound!    

With that being said, although large GEMM kernels are compute-bound, moving data is still expensive in terms of energy, and therefore you should endeavour to limit data movement and maximize data reuse as much as possible in order to prevent clock throttling.
