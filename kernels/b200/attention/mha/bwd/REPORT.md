# bf16 MHA Backward Report
Given $Q$, $K$, $V$, $O$, $dO$, and $\text{lse}$, this kernel computes $dQ$, $dK$, and $dV$.

- [kernel](kernel.cu)
- [test script](test.py)
- [raw benchmark](docs/BENCH.md)
- [raw sample](docs/SAMPLE.md)
- [cuDNN kernel](baselines/cudnn/kernel.cu)
- [cuDNN raw benchmark](baselines/cudnn/BENCH.md)
- [cuDNN raw sample](baselines/cudnn/SAMPLE.md)

## Benchmark
![benchmark](docs/BENCH.png)

This kernel outperforms the cuDNN baseline by 14-16% on standard MHA and GQA shapes.

We benchmark both kernels with $B = 2$, $T = \lbrace 8192, 16384, 32768, 65536 \rbrace$, and $d_{model} = 4096$. For GQA, we benchmark both kernels with $d_{kv} = 1024$.

Each per-shape benchmark is the average throughput of $10$ independent runs.

In order to ensure the benchmarks are representative of steady-state performance, we build a cuda graph with $W$ warmup iterations and $B$ benchmark iterations. We scale $W$ and $B$ in a $2:1$ ratio to $4000\text{ ms}$ total runtime to ensure the SM clock reliably reaches ~$1500-1530\text{ MHz}$.

Raw benchmark results (including per-run throughput, average runtime, average SM clock, average throughput, and vs cuDNN ratios) are available [here](docs/BENCH.md).

Raw sample results (including per-run SM clock, power draw, temperature, and throttle events) are available [here](docs/SAMPLE.md).

All benchmarks were run on modal B200 via `make bench`. We benchmark against cuDNN version 9.26.0.51. We use cuda version 13.2.0.

## Algorithm
In this section, we will walk through the series of optimizations that took this kernel from CHUD to SOTA. In a previous report for an MHA forward kernel, I spent much time syllogizing about the foundations of accelerated computing in order to motivate the kernel design. This report will be much more granular, and most optimizations will be centered around cross-proxy synchronization at cluster scope and gpu scope. We will be examining PTX, SASS, and cycles!

### Baseline
First, let's review the overall kernel design and see what throughput our first-effort kernel clocked.

#### Task Structure
Given $Q$, $K$, $V$, $O$, $dO$, and $\text{lse}$, we must compute $dQ$, $dK$, and $dV$. Let's review the task structure. Study the following diagram:

![TASK](docs/TASK.png)

In the MHA forward kernel, two vertically stacked $O$ output tiles constituted a cluster task. Accordingly, the outer loop iterated across $O$ output tiles and the inner loop iterated across the kv-axis in order to compute a given $O$ output tile.

In this kernel, two vertically stacked $dK$ / $dV$ output tiles constitute a cluster task. Accordingly, the outer loop iterates across $dK$ / $dV$ output tiles and the inner loop iterates across the q-axis in order to compute a given $dK$ / $dV$ output tile.

Per inner loop iteration j, each cluster also computes a partial $dQ$ tile. For a given inner loop iteration j, several clusters reach iteration j and compute partial $dQ$ tiles that need to be summed. This kernel is bitwise deterministic and we therefore need to choose an order for the $dQ$ reductions in global memory.

Due to the causal mask, all clusters' first inner loop iteration is directly on the diagonal. The only clusters that reach inner loop iteration j are the cluster that starts on inner loop iteration j (on the diagonal) and the clusters that start on some inner loop iteration j' < j (on the diagonal at a lower $T$). Relative to their starting points, the cluster that starts on iteration j reaches j sooner than the other clusters that eventually reach j. Therefore, we order $dQ$ reductions in descending cluster task $T$ index.

This kernel also supports GQA. Therefore, per $dK$ / $dV$ head, there are `GROUP_SIZE` cluster tasks at every $T$ index. We order them in ascending q-head index.

We never want a cluster to stall on either a $dQ$ or a $dK$ / $dV$ reduction. In order to avoid stalls on the $dK$ / $dV$ reduction, we make task traversal head-major. Per head, in order to avoid stalls on the $dQ$ reduction, we assign tasks in descending $T$ index. Therefore, task order matches reduction order.

#### Backward Pass Pipeline
Next, let's look within a task. This is an MHA backward kernel and there are many things to compute. The following diagram from the FA4 paper does not exactly match the order in which we compute each of the different pieces, but it nicely shows all of them as well as their dependencies:

![FA4-2](docs/FA4-2.png)

Overall, there are five matrix multiplication compute pipes ($S^{T}$, $dP^{T}$, $dV$, $dK$, $dQ$) and two elementwise compute pipes ($P^{T}$, $dS^{T}$). We have to wrangle all of these into a nice and orderly kernel.

Let's review the dependencies between the pipes and calculate how many cycles it takes to compute each tile.

First, $S^{T}=K @ Q^{T}$ and $dP^{T} = V @ dO^{T}$ are functions only of the input and have no other dependencies. Both of these compute $128 * 128$ output tiles from $128 * 128$ input operands. Therefore, they each take $2 * M * N * K = 2 * 128 * 128 * 128 = 4194304 \text{ FLOPS} \div 8192 \text{ FLOPS / cycle} = 512 \text{ cycles}$ to compute.

Next, $P^{T} = \text{exp}(S^{T} - \text{LSE})$ is a function only of the input and $S^{T}$. To compute $P^{T}$, we must exponentiate $128 * 128 = 16384 \text{ elements}$. Each SM's SFU has a throughput of $16 \text{ ops/cycle}$. Therefore, it takes, at minimum, $16384 \text{ ops} \div 16 \text{ ops/cycle} = 1024 \text{ cycles}$ to compute $P^{T}$.

$P^{T}$ unlocks both $dV = P^{T} @ dO$ and $dS^{T} = P^{T} \odot (dP^{T} - \delta)$. $dV$ is a matmul with the same shape as $S^{T}$ and $dP^{T}$, and therefore also takes $512 \text{ cycles}$ to compute. To compute $dS^{T}$, we must execute $2 * 128 * 128 = 32768$ elementwise operations. Each SM's fp32 vector lanes have a throughput of $128 \text{ ops/cycle}$. Therefore, it takes, at minimum, $32768 \text{ ops} \div 128 \text{ ops/cycle} = 256 \text{ cycles}$ to compute $dS^{T}$.

Finally, $dS^{T}$ unlocks both $dQ = dS @ K$ and $dK = dS^{T} @ Q$. $dK$ is a matmul with the same shape as $S^{T}$, $dP^{T}$, and $dV$, and therefore also takes $512 \text{ cycles}$ to compute.

$dQ$, however, does not have the same shape as the other matmuls. You may have noticed that $dK$ requires $dS^{T}$ but $dQ$ requires $dS$. After we compute $dS^{T} = P^{T} \odot (dP^{T} - \delta)$, between both CTAs, each cluster has a $256 * 128$ $dS^{T}$ tile. This corresponds to a $128 * 256$ $dS$ tile that is also the A operand in the $dQ = dS @ K$ matmul.

In 2-CTA MMA, the A operand is split between the CTAs along the M dimension. Therefore, per CTA, each $dS$ operand is $64 * 256$. We are only utilizing half of the maximum $M$ dimension supported by Blackwell tensor cores, and we therefore get only half the tensor core throughput. Accordingly, the $dQ$ matmul takes $2 * 64 * 128 * 256 = 4194304 \text{ FLOPS} \div 4096 \text{ FLOPS/cycle} = 1024 \text { cycles}$ to compute.

Next, let's order these compute pipes and fashion them into a backward pass pipeline. Study the following diagram:

![PIPELINE](docs/PIPELINE.png)

$dQ$ and $dK$ have the deepest dependency chain, and we will largely organize our pipeline around that. In order to compute both $dQ$ and $dK$, we need $dS/dS^{T}$. In order to compute $dS/dS^{T}$, we need $P^{T}$. In order to compute $P^{T}$ we need $S^{T}$.

Luckily, $S^{T}$ is a function only of the input and is the first thing we compute in the prologue. Once we compute $S^{T}$, we immediately start to compute the next link in the dependency chain: $P^{T}$. $P^{T}$ does not utilize the tensor cores and we cannot let the tensor cores go hungry. $dP^{T}$ is also a function only of the input, so we compute it directly after $S^{T}$.

Once we compute $P^{T}$, we immediately start to compute the next link in the dependency chain: $dS^{T}$. Like $P^{T}$, $dS^{T}$ does not utilize the tensor cores. However, as stated above, $P^{T}$ also unlocks the $dV$ matmul, which we schedule at the same time as $dS^{T}$.

This is where the prologue ends. The purpose of the prologue is to walk the dependency chain down to $dS^{T}_{0}$ in order to unlock $dQ_{0}$ and $dK_{0}$. We compute both of these in inner loop iteration $j = 1$. We maintain this invariant for the rest of the inner loop iterations. Each inner loop iteration $j$ walks the dependency chain from $S^{T}_{j}$ to $P^{T}_{j}$ to $dS^{T}_{j}$ to unlock $dQ_{j}$ and $dK_{j}$, computes $dQ_{j-1}$ and $dK_{j-1}$, and slots $dP^{T}_{j}$ and $dV_{j}$ into the empty spaces. The epilogue then computes the final $dQ_{j}$ and $dK_{j}$ tiles.

#### TMEM Allocation
The exact ordering of the compute pipes in each main loop iteration is guided by tmem allocation. We have many tiles to compute, and only $512$ columns of tmem per SM! Study the following diagram:

![TMEM](docs/TMEM.png)

$dK$ and $dV$ are the only tiles that live across inner loop iterations. Each iteration of the inner loop computes a partial $dK$ / $dV$ tile, and therefore they each need their own tmem buffer. $dV$ gets buffer B, and $dK$ gets buffer D.

The rest of the tiles are produced and consumed each inner loop iteration, so their placement is more flexible. $S^{T}$ is the first tile we compute each inner loop iteration. It goes in buffer A. The softmax pipe then converts $S^{T}$ into $P^{T}$. $P^{T}$ is the A operand in the $dV$ matmul, and the A operand can be sourced from tmem. We convert $S^{T}$ into $P^{T}$ in-place in buffer A. Crucially, $S^{T}$ is a $128 * 128$ fp32 matmul output, and it takes up all $128$ columns of buffer A. $P^{T}$ is the bf16 input to the $dV$ matmul, so it only takes up $64$ columns of tmem.

Next, let's look at $dP^{T}$. Like $S^{T}$, $dP^{T}$ is a $128 * 128$ fp32 matmul output, and it is converted via elementwise operations to $dS^{T}$, which, like $P^{T}$ is the A operand for another matmul ($dK$). We establish the same arrangement for $dP^{T}$ and $dS^{T}$ as we do for $S^{T}$ and $P^{T}$: $dP^{T}$ sits in buffer C, and is converted in-place to $dS^{T}$.

All that's left is $dQ$. At this point, buffers A, B, C, and D are all occupied. B and D are strictly off limits, leaving buffer A and buffer C. As mentioned earlier, even though $S^{T}$ and $dP^{T}$ take up the entirety of their respective buffers, once they are converted to $P^{T}$ and $dS^{T}$, columns $64 - 127$ are free.

$S^{T}$ is the first thing we compute each main loop iteration, and its elementwise conversion to $P^{T}$ occurs before $dP^{T}$'s elementwise conversion to $dS^{T}$ (which itself relies on $P^{T}$). Therefore, buffer A columns $64-127$ are free before buffer C columns $64-127$, so we compute $dQ$ into columns $64-127$ of buffer A.

An important detail I omitted is the $dQ$ tile layout. Because the $dQ$ tile is $64 * 128$, it is stored in tmem as two vertically stacked $64 * 64$ tiles, taking up exactly a $128 * 64$ region of tmem, which is exactly the region of buffer A that is free.

In regards to the order in which we compute each tile, the dependency chain takes precedence, and we fit in the rest of the tiles around it. $S^{T}$ first, then $P^{T}$, then $dS^{T}$. $dV_{j}$ consumes $P^{T}_{j}$, compute it last. $dK_{j}$ consumes $dS^{T}_{j-1}$, compute it second, immediately after $S^{T}$. $dQ_{j}$ consumes $dS_{j-1}$, but it can only be computed once $S^{T}_{j}$ has been drained, compute it second to last, immediately before $dV_{j}$. Last is $dP^{T}_{j}$. It is a function only of the inputs, but it shares tmem buffer C with $dS^{T}_{j-1}$, which was consumed by $dK_{j-1}$, compute it in the middle slot.

#### SMEM Allocation
Due to the sheer number of operands required by our pipeline, we just about have enough space for everything, and there are not many decisions to be made here. Study the following diagram:

![SMEM](docs/SMEM-BAD.png)

$S^{T}=K @ Q^{T}$, with $K \in 128 * 128$ and $Q^{T} \in 128 * 128$. We split the $K$ tile into two $128 * 64 * 2 = 16 \text{ KiB}$ blocks. They occupy the first two slots of the K load pipe. In 2-SM MMA, each CTA loads half of each B tile, split along the N dimension. We further split the $Q^{T}$ tile into two $64 * 64 * 2 = 8 \text{ KiB}$ blocks. They occupy the first two slots of the Q load pipe.

$dP^{T} = V @ dO^{T}$, with $V \in 128 * 128$ and $dO^{T} \in 128 * 128$. We split the $V$ tile into two $128 * 64 * 2 = 16 \text{ KiB}$ blocks. They occupy the only two slots of the V load pipe. Like $Q^{T}$, we split $dO^{T}$ into two $64 * 64 * 2 = 8 \text{ KiB}$ blocks. They occupy the first two slots of the dO load pipe.

$dV = P^{T} @ dO$, with $P^{T} \in 128 * 128$ and $dO \in 128 * 128$. $P^{T}$ is in tmem, that's handled. Split between the CTAs, each $dO$ tile is $128 * 64 * 2 = 16 \text{ KiB}$, and occupies the last slot of the dO load pipe.

$dK = dS^{T} @ Q$, with $dS^{T} \in 128 * 128$ and $Q \in 128 * 128$. $dS^{T}$ is in tmem, that's handled. Split between the CTAs, each $Q$ tile is $128 * 64 * 2 = 16 \text{ KiB}$, and occupies the last slot of the Q load pipe.

$dQ = dS @ K$, with $dS \in 64 * 256$ and $K \in 256 * 128$. We split $dS$ into two $128 * 64 * 2 = 16 \text{ KiB}$ blocks. They occupy the two slots of the dS pipe. Split between the CTAs, each $K$ tile is $128 * 64 * 2 = 16 \text{ KiB}$, and they occupy the last two slots of the K load pipe.

Altogether, the Load Pipe takes up $192 \text{ KiB}$. On each inner loop iteration, we have to store fp32 $dQ \in 64 * 128$ = $64 * 128 * 4 = 32 \text{ KiB}$. It is preferable to stage and store the entire $dQ$ tile at once rather than in stages. Therefore, we allocate a $32 \text{ KiB}$ Store Pipe.

This takes us to $192 \text{ KiB} + 32 \text{ KiB}$ = $224 \text{ KiB}$. $3 \text{ KiB}$ remaining.

Per inner loop iteration, we also need $128$ $\text{LSE}$ values to compute $P^{T}$ and $128$ $\delta$ values to compute $dS^{T}$. They each take up $1 \text{ KiB}$, leaving about $1 \text{ KiB}$ for mbarriers.

All $227 \text{ KiB}$ are claimed!

#### Kernel Structure
Now that we have defined our algorithm, let's design the kernel that actually computes it. We have four warpgroups.

Warpgroup 0 is the producer wg. Warp 0 is a load warp. It issues tmas for $S^{T}$, $dP^{T}$, and $dQ$. Warp 1 is also a load warp. It issues tmas for $dV$ and $dK$. CTA 0 warp 2 is the compute warp. It issues mmas for every matmul. Warp 3 is the reduction warp. Once the $dQ$ / $dK$ / $dV$ tiles are computed and staged in smem, the reduction warp issues the smem -> gmem tma reductions.

Warpgroups 1 and 2 are the softmax/elementwise warpgroups. They each compute a half of $P^{T} = \text{exp}(S^{T}-\text{LSE})$. They also each compute a half of $dS^{T} = P^{T} \odot (dP^{T} - \delta)$. 

Warpgroup 3 is the reduction warpgroup. Each inner loop iteration computes a $dQ$ partial accumulate tile that must be summed across cluster tasks. Warpgroup 3 is responsible for acquiring the $dQ$ lock, issuing the tma reduction, and releasing the $dQ$ lock. Each cluster task computes a $dK$ and $dV$ partial accumulate tile that must be summed across cluster tasks. Warpgroup 3 is responsible for acquiring the $dK$ / $dV$ lock, issuing the tma reduction, and releasing the $dK$ / $dV$ lock. 

Now that all the bookkeeping is done, let's write the kernel and get a baseline!

### Optimizations
Whew! All done! We have designed the algorithm and written the kernel. Is our first-effort kernel SOTA? No. Not even close, really.

After all our effort, our first kernel clocks a paltry $451 \text{ TFLOP/s}$, compared to cuDNN's $877 \text{ TFLOP/s}$.

The first clue that something is wrong, besides the fact that the throughput is bad, is the fact that the $SM$ clock is locked in at $1965 \text{ MHz}$, and is not being throttled at all. This indicates that we are not saturating the tensor cores, and that our inner loop pipeline is not as airtight as we believed it to be.

Time to profile! The main thing we care about is saturating the tensor cores, so a natural place to start is the compute warp. The compute warp issues the mmas for every matmul. Before it issues the mmas for a given matmul, it waits on mbarriers that indicate if the operands are ready and if the tmem buffer is free. By recording the number of cycles the compute warp spends on any given mbarrier, we can determine what is causing the hold up.

Profiling the kernel uncovered some deeply troubling findings. Each inner loop iteration, estimated to take a mere $3072$ cycles, takes over $13000 \text{ cycles}$!

Though our estimate is an absolute minimum (only takes into account the minimum number of cycles to execute the operations, does not take into account synchronization, smem bandwidth, or the latency of moving operands from smem to tmem or to the vector lanes), $13000 \text{ cycles}$ is still quite the overshoot.

### Optimization 1: Free the Softmax Warpgroups
So what is causing the delay? The profile shows that the compute warp spends ~$5000 \text{ cycles}$ waiting on the `s_drain` mbarrier and ~$3300 \text{ cycles}$ waiting on the `dQ_drain` mbarrier.

Because $S^{T}$ and $dQ$ both use tmem buffer A, the compute warp has to ensure that whichever tile most recently occupied tmem buffer A has been drained and that it is safe to overwrite buffer A. Before issuing the $S^{T}$ mma, it must wait on the `dQ_drain` mbarrier. Before issuing the $dQ$ mma, it must wait on the `s_drain` mbarrier.

The hunt begins! So, who is responsible for draining $S^{T}$? Well, after we compute $S^{T}$, the softmax warpgroups immediately use it to compute $P^{T}$. So what are the softmax warpgroups doing for thousands of cycles that is preventing them from draining $S^{T}$ in a timely manner?

Next, we profile the softmax warpgroups. They spend an expected number of cycles on the math regions (~$1100 \text{ cycles}$ computing $P^{T}$ and ~$300 \text{ cycles}$ computing $dS^{T}$), but spend several thousand cycles at the bottom of each inner loop iteration.

$dS^{T}$ has two consumers: $dK$ and $dQ$. $dK$ consumes $dS^{T}$ as the A mma operand directly from tmem. The softmax warpgroups spend an insignificant number of cycles storing $dS^{T}$ to tmem and communicating that the $dK$ operand is ready to the compute warp.

As mentioned earlier, $dQ$ consumes $dS$, not $dS^{T}$. Across both CTAs, the cluster has a $128 * 256$ $dS$ tile. CTA 0 has the left $128 * 128$ sub-tile. CTA 1 has the right $128 * 128$ sub-tile. However, $dS$ is the A operand for the $dQ$ matmul, and the A operand is split between the two CTAs along the M dimension. Therefore, each CTA has to send a $64 * 128$ $dS$ block to its peer CTA. CTA 0 has to send the lower $64 * 128$ block of its $128 * 128$ sub-tile to CTA 1. CTA 1 has to send the upper $64 * 128$ block of its $128 * 128$ sub-tile to CTA 0. There lies the trouble.

The introduction of clusters and distributed shared memory (dsmem) made it so that CTAs in the same cluster can directly access each other's smem. This new `.cluster` scope sitting between `.cta` scope and `.gpu` scope in the programming model exposed a hierarchy level that already existed in the hardware: the GPC. A GPC is a cluster of SMs, and all CTAs in the same cluster are guaranteed to be co-resident on SMs in the same GPC. Each GPC has a crossbar that connects all of the SMs in the GPC. This crossbar enables the CTAs in the same cluster to directly access each other's smem.

Because the `.cluster` scope sits between `.cta` scope and the `.gpu` scope in the programming model hierarchy, one would expect `.cluster` scope synchronization to be more expensive than `.cta` scope synchronization, but less expensive than `.gpu` scope synchronization. We found it to be prohibitively expensive.

Back to the issue at hand, CTA 0 and CTA 1 both have a $128 * 128$ $dS$ subtile. They each must store one $64 * 128$ block in their own smem, and the other $64 * 128$ block in the other's smem via dsmem.

For the local smem store, we use `st.shared::cta`. For the dsmem store, we use `st.shared::cluster`. Both of these instructions use the generic proxy.

However, both CTAs are storing $dS$ blocks to be consumed by the $dQ$ matmul, and the tensor cores access smem operands through the async proxy. Therefore, after issuing `st.shared::cta/cluster`, each thread must also issue `fence.proxy.async.shared::cta/cluster`, which makes the generic proxy `st.shared::cta/cluster` operations targeting the `shared::cta/cluster` state space visible to the async proxy.

In order to communicate to the CTA 0 compute warp that the $dQ$ mma A operand ($dS$) is ready to be consumed, each warp issues `mbarrier.arrive.release.cluster`.

Additionally, when computing $P^{T} = \text{exp}(S^{T}-\text{LSE})$ and $dS^{T} = P^{T} \odot (dP^{T} - \delta)$, both CTA 0 and CTA 1 require the same per q-index scalars $\text{LSE}$ and $\delta$. In order to avoid both CTA 0 and CTA 1 loading the same $BN = 128$ $\text{LSE}$ and $\delta$ scalars, CTA 0 issues the load and multicasts into CTA 1's smem.

This rather meager savings in gmem bandwidth comes with additional `.cluster` scope synchronization requirements. Before CTA 0 can issue the $\text{LSE}$ / $\delta$ load for the next inner loop iteration, CTA 1 must indicate to CTA 0 that it has consumed the $\text{LSE}$ / $\delta$ buffers for the current main loop iteration. Each warp issues `mbarrier.arrive.release.cluster`.

Rather than issuing three separate `mbarrier.arrive.release.cluster` instructions (one for the `st.shared::cta/cluster` release, one for the $\delta$ release, and one for the $\text{LSE}$ release), we issue one `fence.release.cluster` instruction, and three `mbarrier.arrive.relaxed.cluster` instructions.

Altogether, at the end of each inner loop iteration, the softmax warpgroups issue the following PTX instructions:
```
st.shared::cta / st.shared::cluster
fence.proxy.async.shared::cluster
fence.release.cluster
mbarrier.arrive.relaxed.cluster
mbarrier.arrive.relaxed.cluster
mbarrier.arrive.relaxed.cluster
```

As you can see, there are two `.cluster` scope synchronization instructions: the proxy fence and the release fence.

In PTX talk, `fence.proxy.async.shared::cluster` flushes all prior generic proxy and async proxy memory operations to the `.cluster` scope async proxy - generic proxy reconvergence point, and `fence.release.cluster` flushes all prior generic proxy memory operations to the `.cluster` scope chokepoint. The proxy fence guarantees that the prior generic proxy operations will be visible to the async proxy, and vice-versa. The release fence guarantees that the prior generic proxy memory operations will be visible to any thread that completes the acquire part of the release-acquire pattern. Let's see how those guarantees are implemented in SASS.

The proxy fence compiles to the following SASS instructions:
```
MEMBAR.ALL.CTA
MEMBAR.ALL.GPU
FENCE.VIEW.ASYNC.S
```

SASS is not officially documented, but we can reason about the behavior of the individual instructions from the stated behavior of the source PTX instruction.

`MEMBAR.ALL.CTA` blocks until all prior memory operations have reached the `.cta` scope reconvergence point (probably the L1 cache). `MEMBAR.ALL.GPU` blocks until all prior memory operations have reached the `.gpu` scope reconvergence point (probably the L2 cache).

Despite explicitly issuing a `.cluster` scope proxy fence, PTXAS emits a `.gpu` scope `MEMBAR`. It's possible that `MEMBAR.ALL.GPU` behaves differently when it comes from a `.gpu` scope proxy fence vs when it comes from a `.cluster` proxy fence. Perhaps the control-words encode whether the reconvergence point is truly the `.gpu` scope reconvergence point (the L2 cache), or is an intermediate `.cluster` scope reconvergence point (like the GPC crossbar). One would think that flushing all prior memory operations to the L2 cache would be more expensive than flushing all prior memory operations to the GPC crossbar (if flushing to the GPC crossbar even really means anything, that is).

Nevertheless, the profile shows that the softmax warpgroups stall on the `MEMBAR.ALL.GPU` instruction for about $1500 \text{ cycles}$. It doesn't really matter exactly where the hardware is flushing the prior memory operations to, that is far too many cycles for the softmax warpgroups to stall each inner loop iteration.

To make matters worse, let's see what the release fence and subsequent mbarrier arrives compile to:
```
MEMBAR.ALL.CTA
MEMBAR.ALL.GPU
ERRBAR
CGAERRBAR
SYNCS.ARRIVE
SYNCS.ARRIVE
SYNCS.ARRIVE
```

As above, `MEMBAR.ALL.CTA` and `MEMBAR.ALL.GPU` block until all prior memory operations have reached some chokepoint.

`ERRBAR` and `CGAERRBAR` are error barriers (plain error barrier and cluster barrier). They block until all prior memory operations have gone far enough to report any error.

Together, `MEMBAR.ALL.CTA`, `MEMBAR.ALL.GPU`, `ERRBAR`, and `CGAERRBAR` ensure that all prior memory operations have been safely flushed to some memory chokepoint.

The `SYNCS.ARRIVE` instructions (from the `mbarrier.arrive.relaxed`) then communicate the release operation to synchronizing threads by writing to mbarriers.

Again, the profile shows that the softmax warpgroups stall on the `MEMBAR.ALL.GPU` instruction for about $1500-2000 \text{ cycles}$. Altogether, the softmax warpgroups sit on these two `MEMBAR.ALL.GPU` instructions for $3000-3500 \text{ cycles}$ at the end of every inner loop iteration. The whole inner loop iteration is only supposed to take ~$3000 \text{ cycles}$!

As a result, when the next $S^{T}$ is computed, the softmax warpgroups are not available to drain it. When the compute warp tries to issue the $dQ$ mma, it waits on the `s_drain` mbarrier for ~$5000 \text{ cycles}$.

Something must be done! We'll never beat cuDNN if our softmax warpgroups spend ~$3500 \text{ cycles}$ per inner loop iteration doing nothing!

Clearly, we need to remove the `fence.proxy.async.shared::cluster` and `fence.release.cluster`. But how do we do this? Do we just skip the required synchronization and hope that it just doesn't matter? No, of course not!

Let's think about what each of these instructions do. Each CTA stores half of its $dS$ tile to smem via `st.shared::cta`, and half of its $dS$ tile to dsmem via `st.shared::cluster`. We only need the `fence.proxy.async.shared::cluster` because of the writes to dsmem. If we only wrote to smem, we could use a comparatively inexpensive `fence.proxy.async.shared::cta` instead.

If we can find another way to write to dsmem, then we can drop the `fence.proxy.async.shared::cluster`. Luckily, there is another way: `cp.async.bulk.shared::cluster.shared::cta`. Unlike `st.shared::cluster`, which writes from registers to dsmem, `cp.async.bulk.shared::cluster.shared::cta` writes from smem to dsmem.

Three things worth noting.

First, each CTA now writes both halves of its $dS$ block to smem via `st.shared::cta`. Therefore, we can use `fence.proxy.async.shared::cta` instead of `fence.proxy.async.shared::cluster`. We still need to make the stores visible to the async proxy, but, now, both stores target `shared::cta` rather than `shared::cluster`.

Second, `cp.async.bulk` uses an mbarrier based completion-mechanism. Therefore, we no longer need the `fence.release.cluster` to flush the `st.shared::cluster` operations. We do still need it for the $\text{LSE}$ and $\delta$ releases. More on that later.

Third, if you look back at the smem allocation diagram above, we don't actually have any space in smem to stage the $64 * 128 * 2 = 16 \text{ KiB}$ $dS$ tile. Unfortunately, we must halve the $32 \text{ KiB}$ $dQ$ staging buffer in order to carve out a $16 \text{ KiB}$ $dS$ staging buffer. Doing so of course comes with a price, but we will get to that later.

So, where does that leave us? We no longer need the `fence.proxy.async.shared::cluster`, but we still need the `fence.release.cluster` for the $\text{LSE}$ and $\delta$ releases. Additionally, `cp.async.bulk`'s mbarrier based completion-mechanism introduces a new wrinkle.

In order to indicate that the async copy is done, `cp.async.bulk` will arrive on an mbarrier in the destination CTA's smem. When CTA 1 issues the `cp.async.bulk` to copy its $dS$ block to CTA 0, `cp.async.bulk` will arrive on an mbarrier in CTA 0. The compute warp is on CTA 0, so we can just have it arrive on whatever mbarrier the compute warp waits on to determine that the $dS$ operand is ready for the $dQ$ matmul. Not a problem.

However, when CTA 0 issues the `cp.async.bulk` to copy its $dS$ block to CTA 1, `cp.async.bulk` will arrive on an mbarrier in CTA 1. The compute warp on CTA 0 cannot wait on an mbarrier in CTA 1, and therefore has no way of knowing when the async copy has been completed. Without knowing this, it has no way of determining whether the $dS$ operand is ready for the $dQ$ matmul.

So, we have two problems. First, we still need the `fence.release.cluster` for the $\text{LSE}$ and $\delta$ releases. Second, CTA 1 needs to wait on the completion of CTA 0's `cp.async.bulk`, and then communicate back to CTA 0 that it has completed via another `.cluster` scoped release.

We will have two solutions for two problems. First, to get rid of the `fence.release.cluster` for the $\text{LSE}$ and $\delta$ releases, we will simply stop multicasting $\text{LSE}$ and $\delta$. As noted earlier, multicasting $\text{LSE}$ and $\delta$ achieves meager savings but incurs a hefty `.cluster` scope synchronization penalty. Compared to the gmem traffic we move per inner loop iteration, $\text{LSE}$ and $\delta$ are rather insignificant. CTA 0 and CTA 1 now load their own $\text{LSE}$ and $\delta$, and the releases are now `.cta` scope. One problem down, one to go!

Now, all that's left to do is devise some scheme by which CTA 1 can communicate to CTA 0 that it has received the $dS$ block. But who do we have take on this role? We can't assign this to the softmax warpgroups, as doing so would crater our already shameful throughput. So, who then? Adding another warpgroup would mess with the already limited register allocation, and every other warp has a role. Except one. Because we are utilizing 2-SM MMA, only CTA 0 has a compute warp that issues mmas. CTA 1's warpgroup 0 warp 2 is dormant and does nothing.

So, the plan is clear: we will liberate the softmax warpgroups by having the previously dormant CTA 1 warpgroup 0 warp 2 eat the `.cluster` scope synchronization penalty!

CTA 1 warpgroup 0 warp 2 will be known as the relay warp from here on out. When CTA 0 issues the `cp.async.bulk`, it sends the mbarrier arrive signal to the relay mbarrier.

The relay warp waits on the relay mbarrier, and then communicates to CTA 0 that it has received the $dS$ block via an `mbarrier.arrive.release.cluster`.

Voila! No more `.cluster` scope synchronization in the softmax warpgroups! We replaced `st.shared::cluster` with `st.shared::cta` + `cp.async.bulk`, which allowed us to drop the `fence.proxy.async.shared::cluster`. We replaced the $\text{LSE}$ and $\delta$ `fence.release.cluster` + `mbarrier.arrive.relaxed` with `fence.release.cta` + `mbarrier.arrive.relaxed`. We added a relay warp to eat the remaining `.cluster` scope synchronization.

As a result, there are no more expensive `MEMBAR.ALL.GPU` instructions in the softmax warpgroups. Only comparatively inexpensive `MEMBAR.ALL.CTA` instructions.

Time to profile and benchmark!

Profiling the new build shows that the softmax warpgroups, which previously sat at the bottom of each inner loop iteration for ~$3000 - 3500 \text{ cycles}$, now sit at the bottom of each inner loop iteration for $300 - 400 \text{ cycles}$!

The compute warp, which previously waited on the `s_drain` mbarrier for $5000 \text{ cycles}$ per inner loop iteration, now waits on the `s_drain` mbarrier for ~$56 \text{ cycles}$.

Each main loop iteration, which previously took $13000 \text{ cycles}$, now takes $7000 \text{ cycles}$.

Last but not least, throughput has risen from $451 \text{ TFLOP/s}$ to $790 \text{ TFLOP/s}$. A nice improvement, but we are still short of cuDNN's $877 \text{ TFLOP/s}$.

Notably, although the `s_drain` mbarrier wait fell from $5000 \text{ cycles}$ to ~$56 \text{ cycles}$, the `dQ_drain` mbarrier wait is still at ~$2700 \text{ cycles}$.

This observation leads us to our next optimization!

### Optimization 2: Free the Reduction Warpgroup
Let's press on the `dQ_drain` wait and see what comes up. Each inner loop iteration computes a $dQ$ partial accumulate that must be reduced across cluster tasks. For this vital function, we have a dedicated warpgroup: the reduction warpgroup.

Once per iteration, the reduction warpgroup drains $dQ$, arrives on the `dQ_drain` mbarrier, and stages $dQ$ in the store pipe. The reduction warp then acquires the $dQ$ lock and issues the smem -> gmem tma reduction.

So what is causing the hold up? Why is the reduction warpgroup so late to draining $dQ$?

Initially, we had a $32 \text{ KiB}$ store pipe for a $32 \text{ KiB}$ $dQ$ tile. This allowed the reduction warpgroup to drain and stage all of $dQ$ without having to wait for the reduction warp to acquire the $dQ$ lock or issue any tmas. It was completely decoupled from the reduction warp.

However, optimization 1 required us to sacrifice half of the store pipe. Now, we have a $16 \text{ KiB}$ store pipe for a $32 \text{ KiB}$ $dQ$ tile. Accordingly, the reduction warpgroup drains half of the $dQ$ tile, stages it, and arrives on `stage_full` mbarrier. The reduction warp waits on `stage_full` mbarrier, acquires the $dQ$ lock, issues the first tma, and then arrives on `stage_empty` mbarrier. The reduction warpgroup drains the second half of $dQ$, waits on `stage_empty` mbarrier, stages it, and then moves on to the next inner loop iteration.

The reduction warp $dQ$ lock acquire and tmas are now on the reduction warpgroup's path. This is preventing the reduction warpgroup from being ready to drain $dQ$ from the next inner loop iteration. As a result, the compute warp waits on the `dQ_drain` mbarrier for ~$2700 \text{ cycles}$ each inner loop iteration.

Like the softmax warpgroups, we must free the reduction warpgroup. Per inner loop iteration, we want the reduction warpgroup to drain $dQ$, arrive on `dQ_drain`, stage $dQ$, and move on as soon as possible.

We make two small changes that are directionally correct but do not move the needle much.

First, rather than draining half of $dQ$, staging it, and then draining the other half of $dQ$ before arriving on `dQ_drain`, we'll have the reduction warpgroup drain all of $dQ$ upfront, and arrive on `dQ_drain` before doing anything else.

This takes each inner loop's `dQ_drain` arrival off of the reduction warp ticket acquire and tma issue path. However, this does not actually allow the reduction warpgroup to move on to the next inner loop iteration any faster. It still must stage the first half of $dQ$ and then wait for the reduction warp to acquire the $dQ$ lock and issue the first tma before it can stage the second half of $dQ$ and move on to the next inner loop iteration.

Currently, the reduction warp acquires the $dQ$ lock when the reduction warpgroup stages the first half of $dQ$. This places the acquire latency firmly within the reduction warpgroup's per inner loop iteration timeline. To address this, we will have the reduction warp acquire the $dQ$ lock as soon as the $dQ$ tile is computed, rather than waiting for the reduction warpgroup to drain and stage half of $dQ$ first.

Despite both of these changes being directionally correct, the improvement is minimal.

The compute warp still waits on `dQ_drain` for about $2400 \text{ cycles}$ rather than $2700 \text{ cycles}$ (attribute this to the earlier `dQ_drain` arrive). Each main loop iteration still takes about $7000 \text{ cycles}$, and the throughput is still around $790 \text{ TFLOP/s}$.

So why did neither of these changes produce large gains? Well, profiling shows that it takes a whopping $2500 \text{ cycles}$ for the reduction warp to acquire the $dQ$ lock. Despite having the reduction warp start polling for the $dQ$ lock as soon as $dQ$ is computed rather than when the reduction warpgroup drains and stages half of $dQ$, because it does not take long for the reduction warpgroup to drain and stage half of $dQ$, and because of the huge number of cycles it takes to acquire the $dQ$ lock, the lock acquire still sits mostly in the reduction warpgroup's timeline, and delays it from moving on to the next inner loop iteration.

So why does it take so long to acquire the $dQ$ lock? Well, two factors contribute to the overall cost: the fixed cost of polling global memory once, and the repeated cost of polling global memory every time we fail to acquire the lock. We will address both.

Assuming the lock is in the L2 cache, the fixed cost of reading the lock's value once (plus the accompanying `.gpu` scope synchronization) should be no greater than ~$800 \text{ cycles}$.

Therefore, if it takes $2500 \text{ cycles}$ to acquire the lock, we must be failing to acquire the lock several times before succeeding. This means that when we compute a $dQ$ partial accumulate, the other cluster tasks that compute the same $dQ$ partial accumulate but are ordered before our task have not yet computed $dQ$, issued the reduction, and released the lock.

Despite task order matching reduction order, certain tasks are completing before their predecessor tasks complete. In order to test this, we disabled the $dQ$ ticket spin and benchmarked. This build clocked ~$950 \text{ TFLOP/s}$ and the `dQ_drain` wait fell to ~$110 \text{ cycles}$.

Disabling the $dQ$ ticket spin of course eliminates the $dQ$ reduction ordering and makes the kernel non-deterministic. In order to fix this properly, we switched from static task assignment to dynamic task assignment. Despite task order matching reduction order, because this is a causal kernel, the tasks are all of variable length. Therefore, even though a given task always has a greater task index than its predecessors, if the cluster statically assigned to the given task is also assigned a sequence of shorter tasks before this one, then it can get to this task before the cluster statically assigned to the predecessor task gets to and completes the predecessor task.

In order to defeat variable task length, we turn away from static task assignment to dynamic task assignment. Now, when a cluster finishes one task, it will claim the next task from a global work queue. This ensures that the predecessors of a given task are always assigned and started before the given task.

Time to benchmark and profile. With dynamic work allocation, it takes $700 \text{ cycles}$ to acquire the $dQ$ lock (down from $2500$). The compute warp waits on `dQ_drain` for $300 \text{ cycles}$ (down from $2700$). Each inner loop iteration takes $4500 \text{ cycles}$ (down from $7000$). Throughput is up to $948 \text{ TFLOP/s}$!

We are officially beating cuDNN! However, there are many more threads to pull. As stated earlier, we need to address the fixed cost latency of the $dQ$ lock acquire. We will get to that later. In the meantime, we turn our attention from optimizing the inner loop to optimizing the transition between cluster tasks in the outer loop.

### Optimization 3: The Store Pipe Bottleneck
While each iteration of the inner loop produces a partial $dQ$ tile that must be reduced, the final iteration of the inner loop additionally produces a $dK$ and $dV$ tile that must be reduced.

The final $dQ$, $dK$, and $dV$ tiles must all pass through the $16 \text{ KiB}$ store pipe one after the other. $dQ$, $dK$, and $dV$ are $32 \text{ KiB}$ each.

This appears to be a long serial chain, and long serial chains are of course the enemy of throughput. This is likely to be a problem.

Let's see if the profile agrees. Before issuing the first $dK$ and $dV$ matmuls for a given task, the compute warp will wait on `dK_drain` and `dV_drain` to ensure that the reduction warpgroup has drained the final $dK$ and $dV$ tile from tmem. The profile shows that the compute warp spends $3111 \text{ cycles}$ waiting on `dV_drain`, and $340 \text{ cycles}$ waiting on `dK_drain`.

The compute warp waits on `dV_drain` first, so it bears the brunt of the delay from the long serial reduction chain.

If the bottleneck is the small store pipe, then we must find other smem to use to stage $dQ$, $dK$, and $dV$ for reduction.

Once the final $dQ$ tile has been computed, the $dQ$ section of the K load pipe has been consumed and is not needed until the first $dQ$ matmul of the next task. The first $dQ$ matmul of each task occurs during inner loop iteration 1 (not during the prologue). Our pipeline places that $2560 \text{ cycles}$ after task start.

$dQ$ is exactly $32 \text{ KiB}$, and the $dQ$ section of the K load pipe is also exactly $32 \text{ KiB}$. A perfect match! We will stage the final $dQ$ in the K load pipe, and stage the final $dV$ and $dK$ in the original store pipe.

Our smem allocation now looks like this:

![SMEM](docs/SMEM.png)


How much does this help? Not that much. Throughput and most other metrics stay about the same. The compute warp now waits on `dV_drain` for $2800 \text{ cycles}$ rather than $3111 \text{ cycles}$, so we've alleviated the pressure on the store pipe slightly, but not significantly. Clearly we have not addressed the main bottleneck.

For our next trick we apply a familiar tactic from optimization 2. We want the `dV_drain` and `dK_drain` waits to decrease, so we must deliver the arrive operation sooner.

Currently, the reduction warpgroup drains half of $dV$, stages it, then drains the second half of $dV$ and stages that. This unnecessarily delays the `dV_drain` arrive. Rather, we will have the reduction warpgroup drain all of $dV$ upfront, and arrive on `dV_drain` immediately. We apply this same fix to $dK$ as well.

$dV \in 128 * 128$ fp32. Therefore, after packing to bf16, each thread must be able to hold 64 packed bf16x2 values. We increase register allocation for the reduction warpgroup to $104$ via `setmaxnreg.inc.sync.aligned.u32 104`.

Has this solved all of our problems? Mostly no. The `dV_drain` wait is now down to $50 \text{ cycles}$. However, after the reduction warpgroup drains $dV$ and arrives on `dV_drain`, it is still stuck in the long serial reduction chain. Accordingly, most of that delay just shifts to `dK_drain`, which is now $1200 \text{ cycles}$.

We must dig deeper and determine what the primary cause of delay is. Before the reduction warpgroup can issue the $dV$ tmas and move on to drain $dK$, it needs the reduction warp to acquire the $dKV$ lock.

Aside: each cluster task produces and reduces $dK$ and $dV$ at the same time, so we have them share a lock.

If we examine the reduction warp's timeline on the last inner loop iteration, the problem reveals itself. Once the final $dQ$ is computed, the reduction warp acquires the $dQ$ lock, issues the $dQ$ tmas, and releases the $dQ$ lock before finally acquiring the $dKV$ lock.

As a result, after draining and staging $dV$, the reduction warpgroup spends hundreds of cycles waiting for the reduction warp to acquire the $dKV$ lock.

In order to remedy this, we have the reduction warp concurrently acquire the final $dQ$ lock and the $dKV$ lock. While spinning on the $dQ$ lock, it will also poll the $dKV$ lock. If it acquires the $dKV$ lock while spinning on the final $dQ$ lock, it will indicate that to the reduction warpgroup. If not, then it will spin on the $dKV$ lock after releasing the final $dQ$ lock, just as before.

Does this solve our problems? For the most part, yes. Throughput modestly rises to $955 \text{ TFLOP/s}$, but `dV_drain` and `dK_drain` fall to $60 \text{ cycles}$ and $80 \text{ cycles}$ respectively. We previously profiled the `dV_drain` at $50 \text{ cycles}$. This is not a regression, but rather within the run-to-run profile noise.

One more small optimization before we look inward and finally address the fixed cost of the $dQ$ lock acquire from before.

In order to hide the dKV lock acquire latency, the reduction warp attempts to acquire both the final $dQ$ lock and the $dKV$ lock at the same time. Let's see the PTX:
```
do {
    if !dKVmatch -> ld.acquire.gpu.global        // dKV acquire
    ld.acquire.gpu.global                        // dQ acquire
    if dKV match -> mbarrier.arrive.release.cta
}
while !dQ match
```

We spin until we have acquired the $dQ$ lock. Each iteration, if we have not already acquired the $dKV$ lock, we attempt to acquire it. Both locks were previously released via a `red.release.gpu.global`. Therefore, in order to complete the release-acquire pattern, we must acquire the lock via `ld.acquire.gpu.global`. If we successfully acquire the $dKV$ lock, then we arrive on some mbarrier to communicate that to the reduction warpgroup.

Let's take a look at the SASS this compiles to (I omitted the loop to make it easier to look at):
```
LDG.E.STRONG.GPU   wb=SB2
CCTL.IVALL         wait=SB2
LDG.E.STRONG.GPU   wb=SB3
CCTL.IVALL         wait=SB3
@!P0 SYNCS.ARRIVE
@!P1 BRA exit
```

Both `ld.acquire.gpu.global` compile to a `LDG.E.STRONG.GPU` and a `CCTL.IVALL`. The `LDG` is of course the global memory read of the lock value. The `CCTL.IVALL` implements the acquire semantics.

To understand what is happening here, let's back up and review the release-acquire pattern.

If thread A wants its memory operations to be visible to thread B, then it must synchronize with thread B. One possible synchronization option is the release-acquire pattern.

The release-acquire pattern guarantees that, if thread A executes the release pattern, and thread B executes the acquire pattern, then all memory operations issued by thread A prior to the release pattern will be visible to all memory operations issued by thread B subsequent to the acquire pattern.

Let's see how that guarantee is implemented microarchitecturally.

The release pattern consists of a release operation and a write operation. The release flushes all prior memory operations issued by the executing thread to some memory chokepoint (think L1 cache / L2 cache). The write operation communicates that those memory operations have been flushed to any thread that might be interested.

Crucially, the write operation blocks until the release operation (`MEMBAR.ALL.GPU`) completes. Therefore, it must be the case that, at some memory chokepoint, all memory operations issued by thread A prior to the release operation are ordered before the write operation.

The acquire pattern consists of a read operation and an acquire operation. The purpose of the read is to observe the write operation issued by the release thread. If the read operation does in fact observe the write operation, then it must be the case that, at some memory chokepoint, the write operation is ordered before the read operation. Transitively, at the same memory chokepoint, all memory operations issued by thread A prior to the release operation are ordered before the read operation.

In order to ensure that all memory operations issued by thread A prior to the release operation are visible to all memory operations issued by thread B subsequent to the acquire operation, the acquire operation does two things.

First, it blocks on the read operation. We have no idea if the read operation observes the write operation (and is therefore ordered after it) until the read operation completes. If we do not wait for the read operation to complete, then we can provide no guarantees to the subsequent memory operations.

Second, it is not enough to know that the read operation is ordered after the write operation. This implies that all of the released memory operations and the write operation will be executed before the read operation. This is necessary for the release operations to be visible to thread B's subsequent memory operations, but not sufficient. We must also invalidate any caches sitting between thread B and the memory chokepoint. Let's say that we are doing `.gpu` synchronization and the memory chokepoint is the L2 cache. If thread B's subsequent memory operations just read a stale L1 cache line, then it does not matter if the released operations are executed in the L2 cache before they are issued, as they will not observe them regardless.

Tying this back to our $dQ$ / $dKV$ lock fetch, the `ld.acquire.gpu.global` compiles to a `LDG.E.STRONG.GPU` and a `CCTL.IVALL`. The `LDG` is the read operation that observes the write operation from the release pattern. It arms SB2. The `CCTL.IVALL` blocks on SB2 and invalidates all caches between the executing thread and the global memory chokepoint.

Given that they are issued back to back, this synchronizes the $dQ$ lock acquire and the $dKV$ lock acquire. The goal was to hide the latency of the $dKV$ lock acquire by fetching it concurrently with the $dQ$ lock. No bueno.

In order to have both reads in-flight at the same time, we decouple the `ld` from the `.acquire`:
```
do {
    if !dKVmatch -> ld.relaxed.gpu.global        // dKV acquire
    ld.relaxed.gpu.global                        // dQ acquire
    if dKV match -> fence.acquire.gpu; mbarrier.arrive.release.cta
}
while !dQ match

fence.acquire.gpu
```

Each `ld.acquire.gpu.global` is replaced by a `ld.relaxed.gpu.global`. When we successfully acquire either the $dQ$ or $dKV$ lock, we must issue a `fence.acquire.gpu` to complete the acquire pattern.

Let's take a look at the SASS:
```
LDG.E.STRONG.GPU    wb=SB2
LDG.E.STRONG.GPU    wb=SB4
ISETP  P0           wait=SB2
@!P0 CCTL.IVALL     wait=111111
ISETP               wait=SB4
@!P0 SYNCS.ARRIVE
@!P1 BRA exit
exit: CCTL.IVALL    wait=111111
```

Now, both the $dQ$ and $dKV$ read operations are in-flight at the same time. Additionally, rather than invalidating the caches on every poll, the `CCTL.IVALL` instructions are only issued when we successfully acquire the $dQ$ or $dKV$ lock.

While this sounds strictly better, also note that because we decoupled the `ld` from the `.acquire` in the PTX, the `CCTL.IVALL` does not solely block on the corresponding `LDG`. Rather, it blocks on all scoreboards and all outstanding memory operations. In this case, the reduction warp doesn't have any other outstanding memory operations, so this does not cost us anything. Important to note, however.

Let's benchmark! After all that investigative work, throughput rose from $955 \text{ TFLOP/s}$ to $965 \text{ TFLOP/s}$. Somewhat underwhelming but at least we got to examine the acquire pattern in PTX and in SASS. A worthwhile endeavor!

All said and done, our main goal was to reduce the `dV_drain` and `dK_drain` wait, and they fell to $60 \text{ cycles}$ and $80 \text{ cycles}$ respectively. We next turn our attention back to the inner loop for one final optimization.

### Optimization 4: Taking the Reduction Warp off the Critical Path
Earlier in optimization 2, we said that we would address the fixed-cost latency of the $dQ$ lock acquire. We will do that now.

Per inner loop iteration, it took $2500 \text{ cycles}$ to acquire the $dQ$ lock. By switching from static task assignment to dynamic task assignment, we were able to reduce the time to acquire the $dQ$ lock to $700 \text{ cycles}$.

Though this is much better than $2500 \text{ cycles}$, it is still $700 \text{ cycles}$ sat directly in the reduction warpgroup's path, and is why the compute warp still waits on `dQ_drain` for $300 \text{ cycles}$.

Given that $700 \text{ cycles}$ is consistent with one round-trip to global memory, polling for the $dQ$ lock succeeds on the first attempt. If our switch to dynamic work allocation bought us enough slack in the $dQ$ reduction dependency order, then we should be able to prefetch the $dQ$ lock. This would allow us to completely hide the $dQ$ lock acquire latency from the reduction warpgroup.

On each inner loop iteration, the reduction warp spins on the $dQ$ lock acquire, issues the $dQ$ tmas, and then releases the $dQ$ lock. It does not attempt to acquire the next inner loop iteration's $dQ$ lock until after releasing the current inner loop iteration's $dQ$ lock.

The release operation is quite expensive, as it does not complete until all of the $dQ$ smem -> gmem tma operations are completed in their entirety. The $dQ$ ticket release takes $1200 \text{ cycles}$.

In order to avoid sticking the entire release latency ahead of the next $dQ$ lock acquire, we have the reduction warp periodically issue `ld.relaxed.gpu.global` for the next $dQ$ lock while stepping through the current inner loop iteration. As a result, by the time it gets to the next inner loop iteration, it has likely already successfully acquired the $dQ$ lock. All it has to do then is issue the `fence.acquire.gpu` to complete the acquire pattern.

Notably, as seen above, `ld.relaxed.gpu.global` compiles to a plain `LDG.E.STRONG.GPU`, and nothing blocks on it until the start of the next inner loop iteration. Therefore, all it costs the reduction warp on the current inner loop iteration is an issue slot.

As a result of this change, the $dQ$ lock acquire time fell from $700 \text{ cycles}$ to $200 \text{ cycles}$, `dQ_drain` wait fell from $300 \text{ cycles}$ to $140 \text{ cycles}$, and throughput rose from $965 \text{ TFLOP/s}$ to $1030 \text{ TFLOP/s}$.
