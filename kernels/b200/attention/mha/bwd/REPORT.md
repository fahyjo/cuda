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

Due to the causal mask, all clusters' first inner loop iteration is directly on the diagonal. The only clusters that reach inner loop iteration j are the cluster that start on inner loop iteration j (on the diagonal) and the clusters that start on some inner loop iteration j' < j (on the diagonal at a lower $T$). Relative to their starting points, the cluster that starts on iteration j reaches j sooner then the other clusters that eventually reach j. Therefore, we order $dQ$ reductions in descending cluster task $T$ index.

This kernel also supports GQA. Therefore, per $dK$ / $dV$ head, there are `GROUP_SIZE` cluster tasks at every $T$ index. We order them in ascending q-head index.

We never want a cluster to stall on either a $dQ$ or a $dK$ / $dV$ reduction. In order to avoid stalls on the $dK$ / $dV$ reduction, we make task traversal head-major. Per head, in order to avoid stalls on the $dQ$ reduction, we assign tasks in descending $T$ index. Therefore, task order matches reduction order.

#### Backward Pass Pipeline
Next, let's look within a task. This is an MHA backward kernel and there are many things to compute. The following diagram from the FA4 paper does not exactly match the order in which we compute each of the different pieces, but it nicely shows all of them as well as their dependencies:

![FA4-2](docs/FA4-2.png)

Overall, there are five matrix multiplication compute pipes ($S^{T}$, $dP^{T}$, $dV$, $dK$, $dV$) and two elementwise compute pipes ($P^{T}$, $dS^{T}$). We have to wrangle all of these into a into a nice and orderly kernel.

Let's review the dependencies between the pipes and calculate how many cycles it takes to compute each tile.

First, $S^{T}=K @ Q^{T}$ and $dP^{T} = V @ dO$ are functions only of the input and have no other dependencies. Both of these compute $128 * 128$ output tiles from $128 * 128$ input operands. Therefore, they each take $2 * M * N * K = 2 * 128 * 128 * 128 = 4194304 \text{ FLOPS} \div 8192 \text{ FLOPS / cycle} = 512 \text{ cycles}$ to compute.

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

The rest of the tiles are produced and consumed each inner loop iteration, so their placement is more flexible. $S^{T}$ is the first tile we compute each inner loop iteration. It goes in buffer A. The softmax pipe then converts $S^{T}$ into $P^{T}$. $P^{T}$ is the A operand in the $dV$ matmul, and the A operand can be sourced from tmem. We convert $S^{T}$ into $P^{T}$ in-place in buffer A. Crucically, $S^{T}$ is a $128 * 128$ fp32 matmul output, and it takes up all $128$ columns of buffer A. $P^{T}$ is the bf16 input to the $dV$ matmul, so it only takes up $64$ columns of tmem.

Next, let's look at $dP^{T}$. Like $S^{T}$, $dP^{T}$ is a $128 * 128$ fp32 matmul output, and it is converted via elementwise operations to $dS^{T}$, which, like $P^{T}$ is the A operand for another matmul ($dK$). We establish the same arrangment for $dP^{T}$ and $dS^{T}$ as we do for $S^{T}$ and $P^{T}$: $dP^{T}$ sits in buffer C, and is converted in-place to $dS^{T}$.

All thats left is $dQ$. At this point, buffers A, B, C, and D are all occupied. B and D are strictly off limits, leaving buffer A and buffer C. As mentioned earlier, even though $S^{T}$ and $dP^{T}$ take up the entirety of their respective buffers, once they are converted to $P^{T}$ and $dS^{T}$, columns $64 - 127$ are free.

$S^{T}$ is the first thing we compute each main loop iteration, and its' elementwise conversion to $P^{T}$ occurs before $dP^{T}$'s elementwise conversion to $dS^{T}$ (which itself relies on $P^{T}$). Therefore, buffer A columns $64-127$ are free before buffer C columns $64-127$, so we compute $dQ$ into columns $64-127$ of buffer A.

An important detail I omitted is the $dQ$ tile layout. Because the $dQ$ tile is $64 * 128$, it is stored in tmem as two vertically stacked $64 * 64$ tiles, taking up exactly a $128 * 64$ region of tmem, which is exactly the region of buffer A that is free.

In regards to the order in which we compute each tile, the dependency chain takes precedence, and we fit in the rest of the tiles around it. $S^{T}$ first, then $P^{T}$, then $dS^{T}$. $dV_{j}$ consumes $P^{T}_{j}$, compute it last. $dK_{j}$ consumes $dS^{T}_{j-1}$, compute it second, immediately after $S^{T}$. $dQ_{j}$ consumes $dS_{j-1}$, but it can only be computed once $S^{T}_{j}$ has been drained, compute it second to last, immediately before $dV_{j}$. Last is $dP^{T}_{j}$. It is a function only of the inputs, but it shares tmem buffer C with $dS^{T}_{j-1}$, which was consumed by $dK_{j-1}$, compute it in the middle slot.

#### SMEM Allocation
Due to the sheer number of operands required by our pipeline, we just about have enough space for everything, and there are not many decisions to be made here. Study the following diagram:

![SMEM](docs/SMEM-BAD.png)

$S^{T}=K @ Q^{T}$, with $K \in 128 * 128$ and $Q^{T} \in 128 * 128$. We split the $K$ tile into two $128 * 64 * 2 = 16 \text{ KiB}$ blocks. They occupy the first two slots of the K load pipe. In 2-SM MMA, each CTA loads half of each B tile, splt along the N dimension. We further split the $Q^{T}$ tile into two $64 * 64 * 2 = 8 \text{ KiB}$ blocks. They occupy the first two slots of the Q load pipe.

$dP^{T} = V @ dO^{T}$, with $V \in 128 * 128$ and $dO^{T} \in 128 * 128$. We split the $V$ tile into two $128 * 64 * 2 = 16 \text{ KiB}$ blocks. They occupy the only two slots of the V load pipe. Like $Q^{T}$, we split $dO^{T}$ into two $64 * 64 * 2 = 8 \text{ KiB}$ blocks. They occupy the first two slots of the dO load pipe.

$dV = P^{T} @ dO$, with $P^{T} \in 128 * 128$ and $dO \in 128 * 128$. $P^{T}$ is in tmem, that's handled. Split between the CTAs, each $dO$ tile is $128 * 64 * 2 = 16 \text{ KiB}$, and occupies the last slot of the dO load pipe.

$dK = dS^{T} @ Q$, with $dS^{T} \in 64 * 256$ and $Q \in 256 * 128$. We split $dS^{T}$ into two $128 * 64 * 2 = 16 \text{ KiB}$ blocks. They occupy the second two slots of the K load pipe. Split between the CTAs, each $Q$ tile is $128 * 64 * 2 = 16 \text{ KiB}$, and occupies the last slot of the Q load pipe.

Altogether, the Load Pipe takes up $192 \text{ KiB}$. One each inner loop iteration, we have to store fp32 $dQ \in 64 * 128$ = $64 * 128 * 4 = 32 \text{ KiB}$. It is preferable to stage and store the entire $dQ$ tile at once rather than in stages. Therefore, we allocate a $32 \text{ KiB}$ Store Pipe.

This takes us to $192 \text{ KiB} + 32 \text{ KiB}$ = $224 \text{ KiB}$. $3 \text{ KiB}$ remaning.

Per inner loop iteration, we also need $128$ $\text{LSE}$ values to compute $P^{T}$ and $128$ $\delta$ values to compute $dS^{T}$. They each take up $1 \text{ KiB}$, leaving about $1 \text{ KiB}$ for mbarriers.

All $227 \text{ KiB}$ are claimed!

#### Kernel Structure
Now that we have defined our algorithm, lets design the kernel that actually computes it. We have four warpgroups.

Warpgroup 0 is the producer wg. Warp 0 is a load warp. It issues tmas for $S^{T}$, $dP^{T}$, and $dQ$. Warp 1 is also a load warp. It issues tmas for $dV$ and $dK$. CTA 0 warp 2 is the compute warp. It issues mmas for every matmul. Warp 3 does nothing (at least for now).

Warpgroups 1 and 2 are the softmax/elementwise warpgroups. They each compute a half of $P^{T} = \text{exp}(S^{T}-\text{LSE})$. They also each compute a half of $dS^{T} = P^{T} \odot (dP^{T} - \delta)$. 

Warpgroup 3 is the reduction warpgroup. Each inner loop iteration computes a $dQ$ partial accumulate tile that must be summed across cluster tasks. Warpgroup 3 is responsible for acquiring the $dQ$ lock, issuing the tma reduction, and releasing the $dQ$ lock. Each cluster task computes a $dK$ and $dV$ partial accumulate tile that must be summed across cluster tasks. Warpgroup 3 is responsible for acquiring the $dK$ / $dV$ lock, issuing the tma reduction, and releasing the $dK$ / $dV$ lock. 

Now that all the bookeeping is done, let's write the kernel and get a baseline!

### Optimizations
Whew! All done! We have designed the algorithm and written the kernel. Is our first-effort kernel SOTA? No. Not even close, really.

After all our effort, our first kernel clocks a paltry $451 \text{ TFLOP/s}$, compared to cuDNN's $877 \text{ TFLOP/s}$.

The first clue that something is wrong, besides the fact that the throughput is bad, is the fact that the $SM$ clock is locked in at $1965 \text{ MHz}$, and is not being throttled at all. This indicates that we are not saturating the tensor cores, and that our inner loop pipeline is not as airtight as we believed it to be.

Time to profile! The main thing we care about is saturating the tensor cores, so a natural place to start is the compute warp. The compute warp issues the mmas for every matmul. Before it issues the mmas for a given matmul, it waits on mbarriers that indicate if the operands are ready and if the tmem buffer is free. By recording the number of cycles the compute warp spends on any given mbarrier, we can determine what is causing the hold up.

Profiling the kernel uncovered some deeply troubling findings. Each inner loop iteration, estimated to take a mere $3072$ cycles, takes over $13000 \text{ cycles}$!

Though our estimate is an absolute minimum (only takes into account the minimum number of cycles to execute the operations, does not take into account synchronization, smem bandwidth, or the latency of moving operands from smem to tmem or to the vector lanes), $13000 \text{ cycles}$ is still quite the overshoot.

### Optimization 1: Free the Softmax Warpgroups
So what is causing the delay? The profile shows that the compute warp spends ~$5000 \text{ cycles}$ waiting on the `s_drain` mbarrier and ~$3300 \text{ cycles}$ waiting on the `dQ_drain` mbarrier.

Because $S^{T}$ and $dQ$ both use tmem buffer A, the compute warp has to ensure that whichever tile most recently occupied tmem buffer A has been drained and that it is safe to overwrite buffer A. Before issuing the $S^{T}$ mma, it must wait on the `dQ_drain` mbarrier. Before isuing the $dQ$ mma, it must wait on the `s_drain` mbarrier.

The hunt begins! So, who is responsible for draining $S^{T}$? Well, after we compute $S^{T}$, the softmax warpgroups immediately use it to compute $P^{T}$. So what are the softmax warpgroups doing for thousands of cycles that is preventing them from draining $S^{T}$ in a timely manner?

Next, we profile the softmax warpgroups. They spend an expected number of cycles on the math regions (~$1100 \text{ cycles}$ computing $P^{T}$ and ~$300 \text{ cycles}$ computing $dS^{T}$), but spend several thousand cycles at the bottom of each inner loop iteration.

$dS^{T}$ has two consumers: $dK$ and $dV$. $dK$ consumes $dS^{T}$ as the A mma operand directly from tmem. The softmax warpgroups spend an insignifcant number of cycles storing $dS^{T}$ to tmem and communicating that the $dK$ operand is ready to the compute warp.

As mentioned earlier, $dQ$ consumes $dS$, not $dS^{T}$. Across both CTAs, the cluster has a $128 * 256$ $dS$ tile. CTA 0 has the left $128 * 128$ sub-tile. CTA 1 has the right $128 * 128$ sub-tile. However, $dS$ is the A operand for the $dQ$ matmul, and the A operand is split between the two CTAs along the M dimension. Therefore, each CTA has to send a $64 * 128$ $dS$ block to it's peer CTA. CTA 0 has to send the lower $64 * 128$ block of its $128 * 128$ sub-tile to CTA 1. CTA 1 has to send the upper $64 * 128$ block of its $128 * 128$ sub-tile to CTA 0. There lies the trouble.

The introduction of clusters and distributed shared memory (dsmem) made it so that CTAs in the same cluster can directly access each other's smem. This new `.cluster` scope sitting between `.cta` scope and `.gpu` scope in the programming model exposed a hierachy level that already existed in the hardware: the GPC. A GPC is a cluster of SMs, and all CTAs in the same cluster are guaranteed to be co-resident on SMs in the same GPC. Each GPC has a crossbar that connects all of the SMs in the GPC. This crossbar enables the CTAs in the same cluster to directly access each other's smem.

Because the `.cluster` scope sits between `.cta` scope and the `.gpu` scope in the programming model hierarchy, one would expect `.cluster` scope synchronization to be more expensive than `.cta` scope synchronization, but less expensive than `.gpu` scope synchronization. We found it to be prohibitively expensive.

Back to this issue at hand, CTA 0 and CTA 1 both have a $128 * 128$ $dS$ subtile. They each must store one $64 * 128$ block in their own smem, and the other $64 * 128$ block in the other's smem via dsmem.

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

In PTX talk, `fence.proxy.async.shared::cluster` flushes all prior generic proxy and async proxy memory operations to the `.cluster` scope async proxy - generic proxy reconvergence point, and `fence.release.cluster` flushes all prior generic proxy memory operations to the `.cluster` scope chokepoint. The proxy fence guarantees that the prior genric proxy operations will be visible to the async proxy, and vice-versa. The release fence guarantees that the prior generic proxy memory operations will be visible to any thread that completes acquire part of the release-acquire pattern. Let's how those guarantees are implemented in SASS.

The proxy fence compiles to the following SASS instructions:
```
MEMBAR.ALL.CTA
MEMBAR.ALL.GPU
FENCE.VIEW.ASYNC.S
```

SASS is not officially documneted, but we can reason about the behavior of the individual instructions from the state behavior of the source PTX instruction.

`MEMBAR.ALL.CTA` blocks until all prior memory operations have reached the `.cta` scope reconvergence point (probably the L1 cache). `MEMBAR.ALL.GPU` blocks until all prior memory operations have reached the `.gpu` scope reconvergence point (probably the L2 cache).

Despite explicitly issuing a `.cluster` scope proxy fence, PTXAS emits a `.gpu` scope `MEMBAR`. It's possible that `MEMBAR.ALL.GPU` behaves differently when it comes from a `.gpu` scope proxy fence vs when it comes from a `.cluster` proxy fence. Perhaps the control-words encode whether the reconvergence point is truly the `.gpu` scope reconvergence point (the L2 cache), or is an intermediate `.cluster` scope reconvergence point (like the GPC crossbar). One would think that flushing all prior memory operations to the L2 cache would be more expensive than flushing all prior memory operations to the GPC crossbar (if flushing to the GPC crossbar even really means anything, that is).

Nevertheless, the profile shows that the softmax warpgroups stall on the `MEMBAR.ALL.GPU` instruction for about $1500 \text{ cycles}$. It doesn't really matter exactly where the hardware is flushing the prior memory operations to, that is far too many cycles for the softmax warpgroups to stall each inner loop iteration.

To make matters worse, let's see what the release fence and subsequent mbarrier arrives compile:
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

As a result, when the next $S^{T}$ is computed, the softmax warpgroups are not available to drain it. When the compute warp tries to issue the $dQ$ mma, it waits on the `dS_drain` mbarrier for ~$5000 \text{ cycles}$.

Something must be done! We'll never beat cuDNN if our softmax warpgroups spend ~$3500 \text{ cycles}$ per inner loop iteration doing nothing!

Clearly, we need to remove the `fence.proxy.async.shared::cluster` and `fence.release.cluster`. But how do we do this? Do we just skip the required synchronization and hope that it just doesn't matter? No, of course not!

Let's think about what each of these instructions do. Each CTA stores half of its' $dS$ tile to smem via `st.shared::cta`, and half of its $dS$ tile to dsmem via `st.shared::cluster`. We only need the `fence.proxy.async.shared::cluster` because of the writes to dsmem. If we only wrote to smem, we could use a comparatively inexpensive `fence.proxy.async.shared::cta` instead.

If we can find another way to write to dsmem, then we can drop the `fence.proxy.async.shared::cluster`. Luckily, there is another way: `cp.async.bulk.shared::cluster.shared::cta`. Unlike `st.shared::cluster`, which writes from registers to dsmem, `cp.async.bulk.shared::cluster.shared::cta` writes from smem to dsmem.

Three things worth noting.

First, each CTA now writes both halves of its $dS$ block to smem via `st.shared::cta`. Therefore, we can use `fence.proxy.async.shared::cta` instead of `fence.proxy.async.shared::cluster`. We still need to make the stores visible to the async proxy, but, now, both stores target `shared::cta` rather than `shared::cluster`.

Second, `cp.async.bulk` uses an mbarrier based completion-mechanism. Therefore, we no longer need the `fence.release.cluster` to flush the `st.shared::cluster` operations. We do still need it for the $\text{LSE}$ and $\delta$ releases. More on that later.

Third, if you look back at the smem allocation diagram above, we don't actually have any space in smem to stage the $64 * 128 * 2 = 16 \text{ KiB}$ $dS$ tile. Unfortunately, we must halve the $32 \text{ KiB}$ $dQ$ staging buffer in order to carve out a $16 \text{ KiB}$ $dS$ staging buffer. Doing so of course coms with a price, but we will get to that later.

So, where does that leave us? We no longer need the `fence.proxy.async.shared::cluster`, but we stil need the `fence.release.cluster` for the $\text{LSE}$ and $\delta$ releases. Additionally, `cp.async.bulk`'s mbarrier based completion-mechanism introduces a new wrinkle.

In order to indicate that the async copy is done, `cp.async.bulk` will arrive on an mbarrier in the destination CTA's smem. When CTA 1 issues the `cp.async.bulk` to copy its' $dS$ block to CTA 0, `cp.async.bulk` will arrive on an mbarrier in CTA 0. The compute warp is on CTA 0, so we can just have it arrive on whatever mbarrier the compute warp waits on to determine that the $dS$ operand is ready for the $dQ$ matmul. Not a problem.

However, when CTA 0 issues the `cp.async.bulk` to copy its' $dS$ block to CTA 1, `cp.async.bulk` will arrive on an mbarrier in CTA 1. The compute warp on CTA 0 cannot wait on an mbarrier in CTA 1, and therefore has no way of knowing when the async copy has been completed. Without know this, it has no way of determining whether the $dS$ operand is ready for the $dQ$ matmul.

So, we have two problems. First, we still need the `fence.release.cluster` for the $\text{LSE}$ and $\delta$ releases. Second, CTA 1 needs to wait on the completion of CTA 0's `cp.async.bulk`, and then communicate back to CTA 0 that it has completed via another `.cluster` scoped release.

We can't have the softmax warpgroups issue these instructions, as that would crater our already shameful throughput. So, who then? Adding another warpgroup would mess with the already limited register allocation, and every other warp has a role. Except one. Becuase we are utilizing 2-SM MMA, only CTA 0 has a compute warp that issues mmas. CTA 1's warpgroup 0 warp 2 is dormant and does nothing.

So, the plan is clear: we will liberate the softmax warpgroups by having the previously dormant CTA 1 warpgroup 0 warp 2 eat the `.cluster` scope synchronization penalty!

CTA 1 warpgroup 0 warp 2 will be known as the relay warp from hereon out. Rather than issuing a `fence.release.cluster` and two `mbarrier.arrive.relaxed` for the $\text{LSE}$ and $\delta$ release sequences, the CTA 1 softmax warpgroups issue a `fence.release.cta` and one `mbarrier.arrive.relaxed` on the local relay mbarrier. Additionally, when CTA 0 issues the `cp.async.bulk`, it sends the mbarrier arrive signal to the relay mbarrier.

The relay warp waits on the relay mbarrier, and then propagates the $\text{LSE}$, $\delta$, and `cp.async.bulk` completion signal to CTA 0 via a `fence.release.cluster` and three `mbarrier.arrive.relaxed` instructions.

Voila! No more `.release` scope synchronization in the softmax warpgroups! We replaced `st.shared::cluster` with `st.shared::cta` + `cp.async.bulk`, which allowed us to drop the `fence.proxy.async.shared::cluster`. We replaced the  $\text{LSE}$ and $\delta$ `fence.release.cluster` + `mbarrier.arrive.relaxed` with a `fence.release.cta` + `mbarrier.arrive.relaxed` and an `mbarrier.try_wait.acquire` + `fence.release.cluster` + `mbarrier.arrive.relaxed` in the relay warp.

As a result, there are no more expensive `MEMBAR.ALL.GPU` instructions in the softmax warpgroup. Only comparatively inexpensive `MEMBAR.ALL.CTA` instructions.

Time to profile and benchmark!

Profiling the new build shows that the softmax warpgroups, which previously sat at the bottom of each inner loop iteration for ~$3000 - 3500 \text{ cycles}$, now sit at the bottom of each inner loop iteration for $400 - 500 \text{ cycles}$!

The compute warp, which previously watied on the `s_drain` mbarrier for $5000 \text{ cycles}$ per inner loop iteration, now waits on the `s_drain` mbarrier for ~$1700 \text{ cycles}$.

Each main loop iteration, which previously took $13000 \text{ cycles}$, now takes $9000 \text{ cycles}$.

Last but not least, throughput has risen from $450 \text{ TFLOP/s}$ to $670 \text{ TFLOP/s}$. A nice improvement, but we are still well short of cuDNN's $877 \text{ TFLOP/s}$.

Notably, although the `s_drain` mbarrier wait fell from $5000 \text{ cycles}$ to ~$1700 \text{ cycles}$, it did not drop all the way. Additionally, the `dQ_drain` wait remains at ~$3400 \text{ cycles}$.

These two are related, and lead us to our next optimization!

### Optimization 2: Free the Reduction Warpgroup

sdrain did not fall all the way
softmax wg not stuck at bottom (only 400 to issueeverying)
softmax wg stuck at waiting for s
compute warp not issuing s because waiting on dq drain
reduction wg supsoed ot arrive on dq drain
reduction wg waiting on store emptysicne we halved it
reduction warp not releasing store empty because waitin on ticket spin
