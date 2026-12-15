# bf16 MHA Forward Report
This report has a little bit of everything. First, we'll see how this kernel benches against cuDNN. Next, we'll design an attention kernel by reasoning from first principles. Then, we'll review how to properly benchmark and test kernels. Finally, we'll prove some numeric properties of the kernel and formalize the abstract algebra underlying FlashAttention. Let's dig in!

- [kernel](kernel.cu)
- [test script](test.py)
- [raw benchmark](docs/BENCH.md)
- [raw sample](docs/SAMPLE.md)
- [cuDNN kernel](baselines/cudnn/kernel.cu)
- [cuDNN raw benchmark](baselines/cudnn//BENCH.md)
- [cuDNN raw sample](baselines/cudnn/SAMPLE.md)

## Benchmark
![benchmark](docs/BENCH.png)

This kernel is about $1\text{-}2$% faster than cuDNN on standard MHA and GQA shapes.

We benchmark both kernels with $B = 2$, $T \in \lbrace 8192, 16384, 32768, 65536 \rbrace$, and $d_{model} = 4096$. For GQA, we benchmark both kernels with $d_{kv} = 1024$.

Each per-shape benchmark is the average throughput of $10 \text{ independent runs}$.

In order to ensure the benchmarks are representative of steady-state performance, we build a cuda graph with $W$ warmup iterations and $B$ benchmark iterations. We scale $W$ and $B$ in a $2:1$ ratio to $4000 \text{ ms}$ total runtime to ensure the SM clock reliably reaches $\sim 1350\text{-}1450 \text{ MHz}$.

Raw benchmark results (including per-run throughput, average runtime, average SM clock, average throughput, and vs cuDNN ratios) are available [here](docs/BENCH.md).

Raw sample results (including per-run SM clock, power draw, temperature, and throttle events) are available [here](docs/SAMPLE.md).

All benchmarks were run on modal B200 via `make bench`. We benchmark against cuDNN version 9.26.0.51. We use cuda version 13.2.0.

Ok enough of that - onto the good stuff!

## Algorithm
So how do we approach designing an attention kernel? Well, as with any kernel, we have to focus on two things: compute and data movement. Our first imperative is to constantly feed our tensor cores large matrices to multiply. Our second imperative is to move as little data as possible.

Why is it so important to keep the tensor cores fed? Well, our main goal is to maximize throughput and throughput is driven by three things. First, the amount of work to be done. Second, the amount of resources to be applied to that work (silicon, energy). Third, the efficiency with which we can apply those resources to doing useful work.

One and two are fixed constraints. What work are we doing? Attention. What resources do we have? One B200. Therefore, our goal is to optimize the efficiency with which we can apply our resources to doing useful work. 

So I've told you that we want to write an efficient algorithm. This is of course obvious but it is an important framing mechanism that will guide every decision we make. We have some number of matrix multiplies to execute, some number of exponentials to execute, and some number of row-wise reductions to execute. Any cycle not spent doing useful work is a waste and must be eliminated!

Ok, ok, we want to execute the operations as quickly as possible. What about data movement? Well, the golden rule of accelerated computing is that data movement is sin. But what exactly is so heretical about data movement? It is extremely expensive in terms of latency, bandwidth, and energy.

### The Three Deadly Sins

The first deadly sin: latency. Two things to consider. First, GPUs utilize a Unifed Memory Model, meaning that any SM can issue a memory instruction touching any address in the address space. Second, each generation of GPUs is getting physically larger, meaning that the distance that a piece of data might have to travel in order to get to a given SM is increasing. This distance is the primary determinant of request latency. You can only push the electrons through the wires so fast! As the distance grows, the time to travel grows.

Concretely, a B200 has two dies, and, for a given global memory access, an SM might request data that is cached in an L2 parition that is on the same die as the SM. This might cost a few hundred cycles of latency. However, the data could be cached in an L2 partition on the other die. This might add an additional $200 \text{ cycles}$ of latency. Even worse, the data could not be cached at all, and it might have to be fetched from an HBM module on the other side of the chip! Now we are talking about $600\text{-}700 \text{ cycles}$ of latency.

But that's just latency, what about bandwidth? Well, that's the second deadly sin. The compute throughput of accelerators is growing faster than the memory bandwidth. To increase memory bandwidth, you can either increase the bus width or increase the bus frequency. Compared to discrete GDDR6 DRAM chips found in consumer GPUs, HBM modules have extremely wide interfaces. Because HBM is integrated directly on the compute package, the wires connecting HBM to the SMs are much shorter. Therefore, it is less expensive to physically tape out the wires and to actually push data through them. Because of this, chip engineers are able to tape out more parallel wires and make the interface wider. This allows for much higher bandwidth. However, you can only make the bus so wide and make the interface switch so fast. At a certain point, increasing both is prohibitive in cost in terms of money and power. The tensor cores on accelerators are getting larger and faster, but the memory bandwidth is struggling to keep the pace.

Ok, so latency and bandwidth are problems for data movement - what about energy? Is that at least cheap? No, it is not. Here lies the third deadly sin. In fact, the cost in energy of moving data is part of what motivated the introduction of matrix multplication ALUs. Before GPUs had tensor cores, matrix multiplications were executed by the cuda core FMA vector lanes. However, the cost of moving a piece of data from global memory to the L1 scratchpad, to the register file, and then to the FMA ALU dwarfed the cost of actually executing a primitive FMA operation.

In order to amortize the cost of moving data to the compute units, tensor cores were introduced. Rather than move a piece of data to an FMA unit, run one FMA, and then move that piece of data back to the register file, how about instead we issue a single instruction, and have the hardware move a whole bunch of data to the tensor cores and run a whole bunch of FMAs? Much better! We amortize the cost of moving the data by doing a whole lot of compute, we reduce the number of times we need to move a piece of data to the compute units through data reuse, and we also amortize the control overhead by issuing one instruction that encodes thousands of FLOPs rather than one instruction per FMA.

### Attention

Ok, so what does this have to do with an attention kernel? Well, returning to our two imperatives, hopefully I've convinced you that it is in our best interests to saturate our tensor cores and to minimize data movement. How do we do this for an attention kernel? Well, pretty much the same way we would for any other kernel. To keep our tensor cores busy, we always need to have data ready for the next matrix multiplication. We must defeat latency. We do this by having deep load pipes. We also always need to have an open buffer in tensor memory to accumulate into. With $S$ tiles, $P$ tiles, and $O$ tiles, this gets a bit tricky! We must carefully allocate tensor memory. To minimize data movement, we maximize data reuse. We do this by executing large matrix multiplications and by utilizing 2-SM MMA. The less data we move, the less precious bandwidth we utilize, and the less energy we pay to move data! If we do all this, then we have done what we can to combat latency, bandwidth limitations, and energy costs, and our tensor cores will stay fed!

Let's get to the actual algorithm now. A top-down approach. First, we will review the task structure. The task is the core unit of work that the kernel is organized around, and it defines how we divvy up the work. Second, we will review how we allocate shared memory and tensor memory in order to construct load pipes and compute pipes. This defines how we actually compute output tiles. Third, we will review how we alleviate pressure on the SFU (needed for softmax exponentials). If we are unable to do this, then all our syllogizing about saturating the tensor cores and scrutinizing data movement will be for nought!

First, the task structure. Study the following diagram.

![task](docs/TASK.png)

We utilize 2-SM MMA in the forward pass, and therefore the core unit of work is the cluster task. Two CTAs in a cluster work together to compute two vertically stacked $O$ tiles. The maximum $M$ dimension supported by Blackwell tensor cores is $128$, and our attention head dimension is also $128$. Therefore, each $O$ tile $\in \mathbb{R}^{128 \times 128}$ and each cluster task $\in \mathbb{R}^{256 \times 128}$.

This is the main difference between our algorithm and the algorithm described in the Flash-Attention 4 paper. FA4 does not utilize 2-SM MMA in the forward pass, and instead of having a cluster of $2 \text{ CTAs}$ compute two vertically stacked $O$ tiles, FA4 has a single CTA compute two vertically stacked $O$ tiles. Both approaches allow the kernel to reuse each $K$ tile across two $S$ tiles and to reuse each $V$ tiles across two $O$ tiles (more on this later). However, having a single CTA compute two $O \in \mathbb{R}^{128 \times 128}$ tiles takes up half of the SM's tensor memory and makes the tensor memory allocation more convoluted. I prefer our simpler approach (more on this later).

### Compute Pipelines

Next, let's design our load pipes and compute pipes. We've already touched on tensor memory allocation so let's start there. Study the following diagram.

![tmem](docs/TMEM.png)

Attention boils down to roughly three stages. First, we must compute the relative similarity between the $Q$ vectors and the $K$ vectors: $S = Q @ K^{T}$. Second, we must normalize the similarity scores: $P = \text{Softmax}(\frac{S}{\sqrt{D}})$. Third, we must use the normalized similarity scores to compute the weighted average of the $V$ vectors: $O = P \mathbin{@} V$.

Working backwards, each CTA computes one $O \in \mathbb{R}^{128 \times 128}$ tile. Therefore, the $O$ compute pipe is one buffer deep and takes up the final $128 \text{ columns}$ of tensor memory. That leaves $384 \text{ columns}$ for the $S$ tiles and the $P$ tiles.

Given that each $S$ tile is the fp32 output of a $Q @ K^{T}$ matrix multiplication, and each $P$ tile is the bf16 output of $\text{Softmax}(\frac{S}{\sqrt{D}})$, each $P$ tile takes up exactly half of the tensor memory columns compared to each $S$ tile.

This leaves us with two options: one $S \in \mathbb{R}^{128 \times 256}$ tile ($256 \text{ tensor memory columns}$) and one $P \in \mathbb{R}^{128 \times 256}$ tile ($128 \text{ tensor memory columns}$), or, two $S \in \mathbb{R}^{128 \times 128}$ tiles ($128 \text{ tensor memory columns}$ each) and two $P \in \mathbb{R}^{128 \times 128}$ tiles ($64 \text{ tensor memory columns}$ each).

So how do we decide? This is an important decision, and if you make the wrong choice, your compute pipe will be plagued with bubbles and your tensor cores will go hungry.

Two rules of thumb come to mind. First, larger matrix multiplications are good because they increase data reuse. Second, deeper pipelines are good because they provide more independent work and prevent serialization between pipelines.

In this case, these two trusty rules of thumb are in direct conflict with each other! If $S \in \mathbb{R}^{128 \times 256}$, then we have a nice big matrix multiplication to feed to our tensor cores, but then our $S$ compute pipe is only one buffer deep, and our $P$ softmax pipe is only one buffer deep. If $S \in \mathbb{R}^{128 \times 128}$, then we are not utilizing the maximum $N$ dimension supported by Blackwell tensor cores, but we can bump the depth of our $S$ compute pipe and $P$ softmax pipe up to two. Which will prevail? Let's examine each.

Typically, we prefer larger matrix multiplications because they increase data reuse. Per $S$ tile, we have to load an entire tile row from $Q$ and and entire tile column from $K^{T}$. Tiling logic tells us that the wider each $S$ tile is, the fewer $S$ tiles there are to compute along a given tile row in $S$. If $S \in \mathbb{R}^{128 \times 256}$, then we have to load the full tile row from $Q$ $\frac{T}{256}$ times. If $S \in \mathbb{R}^{128 \times 128}$, then we have to load the full tile row from $Q$ $\frac{T}{128}$ times. Therefore, increasing the width of each $S$ tile decreases the number of times we have to load the full tile row from $Q$.

In most cases, this is true! However, in this case, $Q \in \mathbb{R}^{T \times d_{head}}$ and $d_{head} = 128$. Additionally, for a given $O$ tile, every $S$ tile we have to compute is along the same tile row of $S$ and requires the same tile row from $Q$. Therefore, we will only ever load each $Q$ tile row once per task! Because the number of times we have to load each $Q$ tile row is not a function of the width of each $S$ tile, increasing the width of each $S$ tile does not increase data reuse.

Ok, so our first rule of thumb does not hold up - what about rule our second rule of thumb? Let's dig into the pipeline. If $S \in \mathbb{R}^{128 \times 256}$, then it takes $2 * M * N * K = 2 * 128 * 256 * 128 = 8388608 \text{ FLOPS} \div 8192 \text{ FLOPS/cycle} = 1024 \text{ cycles}$ to compute each $S$ tile. That's $1024 \text{ cycles}$ at the beginning of the kernel when no other work is being done. The $P$ softmax pipe is dormant as there is no $S$ tile to softmax. The $O$ compute pipe is dormant as there is no $P$ tile to matrix multiply.

Not ideal. But wait! Our first imperative is to saturate the tensor cores! Even if the other pipes are not doing anything, we are still utilzing the tensor cores during those $1024 \text{ cycles}$! This is true. However, consider what happens after the first $S$ tile is computed. Study the following diagram.

![bad pipeline](docs/BAD_PIPELINE.png)

As shown in the diagram, each $S_{i} \in \mathbb{R}^{128 \times 256}$ takes $1024 \text{ cycles}$ to compute, each $P_{i}^{L/R} \in \mathbb{R}^{128 \times 128}$ takes $1024 \text{ cycles}$ to compute, and each $O_{1}^{L/R} \in \mathbb{R}^{128 \times 128}$ takes $512 \text{ cycles}$ to compute.

We start by computing $S_{1}$. This takes us to $t = 1024$. Next, we compute $P_{1} = \text{Softmax}(S_{1})$. Computing the whole $P_{1}$ tile at once would take $2048 \text{ cycles}$ and would unecessarily hold up the $O$ compute pipe. Instead, we will split $S_{1}$ in half ($S_{1}^{L} \in \mathbb{R}^{128 \times 128}$ and $S_{1}^{R} \in \mathbb{R}^{128 \times 128}$) and softmax each one sequentially. Just accounting for exponentiation throughput (we also have to compute the row max, apply the change of base scale, divide by $\sqrt{D}$, and compute the row sum), it takes, at minimum, $1024 \text{ cycles}$ to compute each $P_{1}^{L/R} = \text{Softmax}(S_{1}^{L/R})$ tile. From $t = 1024$ to $t = 2048$, the $P$ softmax pipe computes $P_{1}^{L}$. From $t = 2048$ to $t = 3072$, the $P$ softmax pipe computes $P_{1}^{R}$.

What about the $O$ compute pipe? Well, there is no work for the $O$ compute pipe to do until the $P$ softmax pipe has computed $P_{1}^{L}$ at $t = 2048$. Back to the $S$ compute pipe. After computing $S_{1}$, we assume that the softmax warpgroups can instantly drain the $128 \times 256$ $S$ compute pipe buffer (split between two softmax warpgroups, each thread must hold $128 \text{ values}$ - more or less doable). Given this, the $S$ compute pipe can immediately start to compute $S_{2}$. This occupes the tensor cores from $t = 1024$ to $t = 2048$.

Let's dig a little deeper! At $t = 2048$, the $P$ softmax pipe has finished computing $P_{1}^{L}$, so the $O$ compute pipe can compute $O_{1}^{L}$ from $t = 2048$ to $t = 2560$. At this point, the tensor cores are occupied for the first $2560 \text{ cycles}$, and the SFU unit is perpetually booked from $t = 1024$.

So what's the problem? Well, the issue is that, despite breaking each $S$ tile into two $P$ tiles so that the $O$ compute pipe does not have to wait for an entire $S$ tile to be softmaxxed before it can compute an $O$ partial accumulate, the $S$ compute pipe must wait for the entire $S$ compute pipe buffer to be drained before it can start its' next $S$ tile. The softmax warpgroups drain the first $S$ tile immediately, so the $S$ compute pipe can immediately start to compute $S_{2}$. However, the softmax warpgroups are then fully booked for the next $2048 \text{ cycles}$. Despite $S_{2}$ being computed at $t = 2048$, the softmax warpgroups are not free to drain the $S$ compute pipe buffer until $t = 3072$. Therefore, the $S$ compute pipe sits dormant from $t = 2048$ to $t = 3072$.

To make matters worse, the $O$ compute pipe cannot pick up the slack. The $O$ compute pipe computes $O_{1}^{L}$ from $t = 2048$ to $t = 2560$, but the $P$ softmax pipe does not compute $P_{1}^{R}$ until $t = 3072$. Therefore, there is no work for the tensor cores to do from $t = 2560$ to $t = 3072$! Not good!

While a $512 \text{ cycle}$ bubble is not the end of the world, the pipeline is itself a bit unbalanced. It takes $1024 \text{ cycles}$ to compute an $S$ tile, but it takes $2048 \text{ cycles}$ to softmax it. We were able to eliminate the serialization between the $P$ softmax pipe and the $O$ compute pipe by splitting the $S$ tile in half and pipelining the work. The $O$ compute pipe does not need to wait for the entire $S$ tile to be softmaxxed before it has any work to do, it only has to wait for half of an $S$ tile to be softmaxxed.

However, we were not able to eliminate the serialization between the $S$ compute pipe and the $P$ softmax pipe. The $S$ compute pipe cannot begin to compute the next $S$ tile until the $S$ compute pipe buffer has been drained, and the $P$ softmax pipe cannot drain the $S$ compute pipe buffer until it has finished softmaxxing the entire previous $S$ tile. No bueno!

Ok, so a wide $S \in \mathbb{R}^{128 \times 256}$ tile does not increase data reuse and it leads to blocky, serial pipelines. How about the narrow $S \in \mathbb{R}^{128 \times 128}$ tile? Study the following diagram.

![pipeline](docs/PIPELINE.png)

Now, each $S \in \mathbb{R}^{128 \times 128}$ tile takes $512 \text{ cycles}$ to compute, each $P \in \mathbb{R}^{128 \times 128}$ tile takes $1024 \text{ cycles}$ to compute, and each $O \in \mathbb{R}^{128 \times 128}$ takes $512 \text{ cycles}$ to compute. We no longer have to split each $S$ tile in half, and there is a one to one to one correspondence between each $S_{i}$, $P_{i}$, and $O_{i}$.

As usual, the $S$ compute pipe kicks things off by computing $S_{1}$ and $S_{2}$. $S_{1}$ accumulates into $S$ compute pipe buffer $0$ from $t = 0$ to $t = 512$, and $S_{2}$ accumulates into $S$ compute pipe buffer $1$ from $t = 512$ to $t = 1024$. $S_{1}$ finishes accumulating into $S$ compute pipe buffer $0$ at $t = 512$, and the first softmax warpgroup drains it shortly after. Therefore, by $t = 1024$, the $S$ compute pipe is free to start computing $S_{3}$.

At $t = 1536$, the $S$ compute pipe finishes computing $S_{3}$ and the $P$ softmax pipe finishes computing $P_{1}$. Therefore, the $O$ compute pipe can compute $O_{1}$ from $t = 1536$ to $t = 2048$. At this point, softmax wargproup $1$ has long since drained $S$ compute pipe buffer $1$, meaning that the $S$ compute pipe can start computing $S_{4}$.

From here, the pipeline falls into a nice rythm. The completion of each $P_{i}$ allows the $O$ compute pipe to compute $O_{i}$, and by the time it finishes, the $S$ compute pipe is always ready to compute $S_{i + 3}$. Much better!

It seems as if our second rule of thumb has emerged victorious: deeper pipelines are good because they provide more independent work and prevent serialization between pipelines. If we compute $S \in \mathbb{R}^{128 \times 128}$ tiles, then we can pipeline the $S$ compute pipe and break the serialization between the $S$ compute pipe and the $P$ softmax pipe. Now, the $S$ compute pipe never has to wait for the $P$ softmax pipe to softmax more than one $P \in \mathbb{R}^{128 \times 128}$ tile.

### Load Pipelines

Now that we have belabored the tensor memory allocation and the compute pipe desgin, let's take a look at shared memory and the load pipes. Thankfully, now that the core of our algorithm is in place, this will be much more straightforward. Study the following diagram.

![SMEM](docs/SMEM.png)

Each SM on a B200 has a $256 \text{ KiB}$ L1 cache. Up to $227 \text{ KiB}$ can be reserved as a scratchpad. We will use just about all of this.

Working right-to-left, we reserve $3 \text{ KiB}$ of shared memory for mbarriers and for inter-warpgroup communication pipes (passing row-maxes between softmax warpgroups and normalizers from softmax warpgroup to the correction/store warpgroups). $224 \text{ KiB}$ remaining.

Once we complete a cluster task and each CTA has computed a $O \in \mathbb{R}^{128 \times 128}$ tile, we must store $O$ in HBM. First, we drain $O$ from tensor memory to the register file. We then normalize $O$ to compute our final attention output and cast each fp32 element to bf16. We split the $O \in \mathbb{R}^{128 \times 128}$ tile into two $O^{L/R}$ $128 \times 64$ tiles. We then stage $O^{L}$ in store pipe buffer $0$, issue a $128 \text{ B}$ swizzle TMA store, stage $O^{R}$ in store pipe buffer $1$, and issue a second $128 \text{ B}$ swizzle TMA store. Each store pipe buffer is $16 \text{ KiB}$. $192 \text{ KiB}$ remaining.

Hearken back to our discussion of the deadly sins of accelerated computing. The first deadly sin is latency. In order to saturate our tensor cores, we need to have operands on-hand to feed them. Therefore, we need deep load pipes with enough buffers to hold data for the current stage, and for the next couple of stages as well.

Let's start with the $Q$ load pipe. As discussed earlier, per task, we only ever need one $128 \times 128$ tile row from $Q$. This tile row takes up $128 * 128 * 2 = 32 \text{ KiB}$ (we split it into two $128 \times 64$ buffers in order to use a $128 \text{ B}$ swizzle TMA load and because a single MMA stage (four MMA atoms) consumes $128 \text{ B}$/$64 \text{ elements}$ along the contraction axis). However, we are are writing a persistent kernel (each cluster grid strides across the problem space), so we do not want to eat this initial load latency at the beginning of each task. Therefore, we will allocate space to prefetch the $Q$ tile row for the next task (whose id is statically known). Altogether, the $Q$ load pipe takes up $64 \text{ KiB}$. $128 \text{ KiB}$ remaining

Onto the $K$ load pipe. Per $S$ tile, we need to load one $K^{T}$ tile column $\in \mathbb{R}^{128 \times 128}$. Per task, we have to compute a whole bunch of $S$ tiles and therefore need a whole bunch of $K$ tile columns (up to the causal-mask diagonal at least). Because we are utilizing 2-SM MMA, the two CTAs in the cluster split the B-operand load, and therefore, each $K^{T}$ tile column takes up $128 * 64 * 2 = 16 \text{ KiB}$. We went through much effort to design compute pipes that allow us to continuously compute the next $S$ tile, so we should have enough buffers for the current $S$ tile and for the next couple of $S$ tiles. Let's go with the current tile and the next three tiles. Once again, we split each $K^{T}$ tile column into two $64 \times 64$ buffers. Therefore, the $K$ load pipe has $8$ $64 \times 64$ buffers, and takes up $64 \text{ KiB}$. $64 \text{ KiB}$ remaining.

Our last load pipe is the $V$ load pipe. Per $S \in \mathbb{R}^{128 \times 128}$ we have one $P \in \mathbb{R}^{128 \times 128}$ tile, and per $P$ tile we need one $V \in \mathbb{R}^{128 \times 128}$ tile. Just as with each $K^{T}$ tile, the $V$ tile is the B-operand and therefore the two CTAs in the cluster split the load. Therefore, each $V \in \mathbb{R}^{128 \times 64}$ takes up $16 \text{ KiB}$. Our $K$ load pipe is deep enough to hold $K^{T}$ tiles for the next three $S$ tiles. Therefore, it would be nice if our $V$ load pipe was deep enough to hold $V$ tiles for the next three $P \mathbin{@} V$ matmuls. Four $V$ load pipe buffers comes out to $4 * 16 \text{ KiB} = 64 \text{ KiB}$. Perfect!

So, now we have allocated shared memory and tensor meomry, and have designed our compute pipes and load pipes. Our tensor cores are fed and our data movement is minimized! So, we're done? Not quite! We have one more thing to discuss.

### SFU Bottleneck

Earlier, I briefly noted that we would eventually have to address the SFU bottleneck, and that, if we did not do this, then all our careful planning and design would be a big waste of time. Additionally, I hope that by reading through the planning of the compute and load pipelines above, you can see why. No matter the size of our $S$ tile, it takes twice as many cycles to softmax it then to compute it. It takes $1024 \text{ cycles}$ to compute an $S \in \mathbb{R}^{128 \times 256}$, but it takes $2048 \text{ cycles}$ to softmax it. It takes $512 \text{ cycles}$ to compute an $S \in \mathbb{R}^{128 \times 128}$ tile, but it takes $1024 \text{ cycles}$ to softmax it.

Why is this the case? Well, earlier I noted that the compute throughput of accelerators is growing faster than the bandwidth of accelerators. Specifically, I was referring to the tensor core throughput outpacing the global memory bandwidth. Each SM does have its own tensor cores, but it also has its own Special Functions Unit (SFU). The SFU is responsible for computing things such as exponentials, sines, cosines, tangents, and other transcendental operations. The tensor core throughput is growing faster than global memory bandwidth, but it is also growing faster than the SFU throughput. Despite the tensor core throughput increasing from $1 \text{ PFLOPS}$ to $2.25 \text{ PFLOPS}$ from Hopper to Blackwell, the SFU throughput remained at $16 \text{ ops/cycle}$. Therefore, for a $128 \times 128$ $S$ tile, it takes $1024 \text{ cycles}$ to exponentiate, and for a $128 \times 256$ $S$ tile, it takes $2048 \text{ cycles}$ to exponentiate.

In both pipeline designs we considered above, the compute pipes ran ahead of the Softmax pipe because it takes twice as long to softmax a tile as it takes to compute it. In theory, this means that the $P$ softmax pipe is always busy, and we do not really have to worry too much about keeping it fed. After all, at all points in time there is something to softmax.

This is true, but we have to remember that, while certainly the core bottleneck, softmaxing an $S$ tile is more than just exponentiating each element. For a given $S$ tile, we have to compute the row max, apply a change of base scale, exponentiate each element, compute the row sum, and store the resulting $P$ tile into tensor memory for the $O$ compute pipe to consume.

Ultimately, this means that, for a given $S$ tile, the softmax warpgroup is issuing a lot of non-MUFU.EX2 instructions. If all we had to do was exponentiate an $S$ tile, and we were only issuing MUFU.EX2 instructions non-stop, the SFU would still be the central hardware bottleneck. However, due to the sheer number of instructions the softmax warpgroup has to issue (FNMNX3, FFMA2, FADD2), there are many, many cycles during which we are not even issuing MUFU.EX2 instructions. As a result, we are not even fully utilizing the SFU's already limited throughput. Very bad!

So, what is the solution? Well, for a given $S$ tile, we cannot exactly opt-out of issuing the other intructions. We must compute the row max, apply the change of base scale, compute the row sum, and store the resulting $P$ tile into tensor memory. However, we must take care to effectively overlap the MUFU.EX2 instructions and the non MUFU.EX2 instructions between $S$ tiles.

We have already pipelined the $S$ compute pipe, meaning that, while we are softmaxxing one $S$ tile, the second $S$ tile is being computed. Given that our pipeline diagram shows that the $P$ softmax pipe processes each $P_{i}$ sequentially, you would be forgiven for thinking that we could get away with having one softmax warpgroup. However, because of how it important it is overlap the non-MUFU.EX2 instructions between $S$ tiles, we need two softmax warpgroups. While the first softamx warpgroup is issuing the last MUFU.EX2 instructions for $S_{i}$, computing the row sum, and store $P_{i}$, the second softmax warpgroup is draining $S_{i+1}$ from the $S$ compute pipe and computing the row max.

Ideally, this means that, once the first softmax warpgroup is done issuing MUFU.EX2 instructions, the second softmax warpgroup is ready to start issuing MUFU.EX2 instructions. As a result, the MUFU.EX2 pipe stays hot, and we do not waste the already limited SFU throughput.

The FA4 paper mentions explicitly synchronzing the two softmax warpgroups to ensure that only one of them is utilizing the SFU at once. However, PTX does not expose any general-purpose instruction fences that PTXAS will not move instructions around. I tried to implement this both with mbarriers and with normal CTA-scoped barriers. However, I found that PTXAS did not respect either of these as instructions fences and freely hoisted and sunk MUFU.EX2 and other instructions above and below the barriers. Therefore, I did not implement this synchronization (and I believe this was removed from the FA4 implementation as well).

All done! After a long and arduous journey, we have designed a SOTA attention kernel. However, there is still more work to be done. Now that we have written the kernel, we must properly benchmark and test it. So many stones!

## Benchmarking
After having spent weeks toiling in the CUDA mines, perfecting your algorithm, methodically aligning your pipelines, agonizing over codegen, and wrestling with ptxas, you have finally finished your kernel! Not so fast! Now that the kernel is written, the real work begins: benchmarking and testing.

Though tedious and not as much fun as writing a kernel, proper benchmarking and testing is of course just as important and also requires care to get right. After all, what good is a kernel if you can't measure its performance or determine its accuracy?

We will discuss how to test kernels in the next section. For now, benchmarking. So what does it mean to properly benchmark a kernel? Ultimately, you should ask yourself two questions: is my kernel's performance in this benchmark reflective of its' performance in production, and is my kernel's performance in this benchmark reproducible between benchmark runs?

If a kernel's benchmark performance does not translate into production performance, then the benchmark results are not a very good signal. You did not write a kernel to perform well on a few benchmark runs - you wrote the kernel to serve user requests and make you money.

Similarly, if a kernel's benchmark performance is not reproducible between benchmark runs, then it makes it very difficult to reason about optimizations. Did the pipeline re-design actually improve performance? Did adding a modifier to some PTX instruction actually make a difference? Or are any changes in throughput caused by the run-to-run variance of an erratic, inconsistent benchmark?

So what drives the discrepancy between benchmark performance and production performance, or between two benchmark runs? While there are many factors, the most important is inconsistent SM clock.

Assuming your B200 starts at a resting state, when you launch a kernel the SM clock will be at $1965 \text{ MHz}$. As the kernel starts to move data and execute operations, energy consumption and power draw increase. As the power draw nears the power cap, the chip will throttle the SM clock in order to prevent the power draw from breaching the threshold. As a result, the transistors switch slower, and this directly translates to increased wall clock time and decreased throughput. The clock that the system settles on is called the steady-state clock.

So how do we combat this? One option is to lock the SM clock at a low frequency. At a low frequency, the power draw will not get close to the limit and the clock will not throttle. As a result, it will be constant throughout the duration of the kernel.

While this would certainly make run-to-run comparisons more meaningful, benchmark performance would only match production performance if we also locked the clocks in production. Of course, we don't want to do that - we want the production workloads to be running as fast as possible at the highest clock possible.

Rather than explicitly locking the clocks, we instead have to figure out how to reliably bring the chip to steady-state clock, and then run our benchmark exclusively in the steady-state window. That way, the benchmark conditions match production conditions, and are reproducible between benchmark runs.

We accomplish this with two phases: a warmup phase, and a benchmark phase. The warmup phase launches the kernel $W$ times to bring the clock to steady-state, and the benchmark phase times how long it takes to execute $B$ iterations of the kernel at the steady-state clock.

All that's left to do is choose $W$ and $B$. This can vary from kernel to kernel and from shape to shape for the same kernel. A kernel with heavier tensor core utilization will throttle sooner. Likewise, larger shapes that move more data and execute larger matmuls will also throttle sooner.

For this MHA kernel, we found that the average SM clock did not vary much across problem shapes. It consistently settled to $\sim 1350\text{-}1450 \text{ MHz}$ after $\sim 1000 \text{ ms}$. To ensure we consistently benchmark the kernel within the steady-state window, we scale $W$ and $B$ in a $2:1$ ratio to ensure total runtime is $\sim 4000 \text{ ms}$.

This ensures that the chip has long been in steady-state by the time the $B$ iterations start, and also ensures that we have enough timed $B$ iterations to compute a faithful average. We then average the per-run throughput across $10 \text{ independent runs}$. We of course use the same $W$ and $B$ for the cuDNN baseline.

This approach ensures that we benchmark our kernels under production-like conditions. In production, chips are under constant usage and will typically be running at steady-state clock. This also reduces the run-to-run variance to a reasonable level - the exact clock that the chip settles to is still dependent on the exact machine that your run lands on.

### Implementation
So, now that we know what makes a benchmark a good benchmark, let's see how to implement one. We will use `cudaStream_t`, `cudaGraph_t`, and `cudaEvent_t`.

`cudaStream_t` are GPU command queues onto which we can launch individual kernels, `cudaGraph_t`, and `cudaEvent_t`.

`cudaGraph_t` statically record kernel launches in order to avoid any kernel launch overhead. We will have one warmup `cudaGraph_t` and one benchmark `cudaGraph_t`.

`cudaEvent_t` are timestamp markers. We will place one `cudaEvent_t` before and after the benchmark `cudaGraph_t` in order to determine the total elapsed time from the beginning of our timed window to the end of our timed window.

The below code snippet shows to structure a benchmark and compute attention throughput.

```
// create cuda stream
cudaStream_t stream;
CHECK_CUDA(cudaStreamCreate(&stream));

// create cuda graphs
cudaGraph_t warmup_graph;
cudaGraph_t benchmark_graph;
cudaGraphExec_t warmup_exec;
cudaGraphExec_t benchmark_exec;

// create cuda events
cudaEvent_t start, stop;
CHECK_CUDA(cudaEventCreate(&start));
CHECK_CUDA(cudaEventCreate(&stop));

// capture warmup graph
CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
for (size_t i = 0; i < WARMUP_ITERS; i++) {
  size_t idx = i % buf_count;
  CHECK_CUDA(cudaLaunchKernelEx(launch_config, kernel<CONFIG>, g[idx]));
}
CHECK_CUDA(cudaStreamEndCapture(stream, &warmup_graph));
CHECK_CUDA(cudaGraphInstantiate(&warmup_exec, warmup_graph, 0));

// capture benchmark graph
CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
for (size_t i = 0; i < BENCHMARK_ITERS; i++) {
  size_t idx = i % buf_count;
  CHECK_CUDA(cudaLaunchKernelEx(launch_config, kernel<CONFIG>, g[idx]));
}
CHECK_CUDA(cudaStreamEndCapture(stream, &benchmark_graph));
CHECK_CUDA(cudaGraphInstantiate(&benchmark_exec, benchmark_graph, 0));

// upload graphs
CHECK_CUDA(cudaGraphUpload(warmup_exec, stream));
CHECK_CUDA(cudaGraphUpload(benchmark_exec, stream));

// warmup
CHECK_CUDA(cudaGraphLaunch(warmup_exec, stream));

// benchmark
CHECK_CUDA(cudaEventRecord(start, stream));
CHECK_CUDA(cudaGraphLaunch(benchmark_exec, stream));
CHECK_CUDA(cudaEventRecord(stop, stream));
CHECK_CUDA(cudaStreamSynchronize(stream));

// calculate runtime and throughput
float ms = 0;
CHECK_CUDA(cudaEventElapsedTime(&ms, start, stop));

const double runtime_ms = double(ms) / BENCHMARK_ITERS;
const double runtime_us = runtime_ms * 1000.0;
const double runtime_s = runtime_ms / 1000.0;
const uint64_t flops = uint64_t(B) * h * ((uint64_t(4) * T * T * CONFIG::D) / 2);
const double tflops = (double(flops) / 1e12) / runtime_s;
```

### Sampling
Last thing before we move onto testing - sampling. Earlier I stressed the importance of benchmarking a kernel in the steady-state window - but how do you actually know that the SM clock is settling to steady-state? How do you know that it is being throttled at all?

`nvml.h` is a `C` interface that allows you to sample device stats during kernel execution. The main stat that we care about is SM clock. By periodically sampling SM clock (every $50\text{-}100 \text{ ms}$), you can verify that it is consistently settling to steady-state across benchmark runs.

You can also sample other stats, such as energy consumption, power draw and temperature. Moving and computing on data costs energy, which drives up the power draw and the temperature. Both of these could cause the clock to be throttled, and you can verify this by sampling throttle events! I have only ever seen `SWPowerCap` cited as the throttle reason.

One last tip: if you are benchmarking your kernel and performance is not as good as you expected, a high SM clock could be a useful hint. If the SM clock is not being consistently throttled, then you are not saturating the tensor cores and likely need to design better kernel pipelines. Ironically, despite a lower SM clock leading to worse performance, if your SM clock is too high, you are not properly utilizing the hardware, and this will cost you more throughput then a throttled clock!

## Testing
Next let's review how to properly test a kernel for correctness.

We test our kernel in three different ways. First, we check that our kernel is about as accurate as a Torch reference solution. Second, we compute per-element error bounds and use them to compare our kernel output to an fp64 reference solution. Third, we test for determinism.

### vs Torch Test
We compute both an fp64 reference solution and a bf16 reference solution in Torch. We then compute the per-element difference between them, and test that our kernel's worst error is no greater than 2 times the bf16 reference solution's error.

### Random Inputs Test
In this section we derive the per-element error bounds. We model the kernel's arithmetic exactly. Attention has many operations and the derivations get quite unwieldy towards the end. Ultimately, the bf16 rounding terms from P and O dominate. Not sure that the rest of the derivations are necessary for testing a kernel's numeric correctness.

With $c = 4$, $I = 2^{-24}$, $U = 2^{-8}$, $E = 2^{-13}$, $R = 2^{-23}$, $M = 2^{-22}$
```math
\begin{gathered}
S = Q @ K^{T}\\
\tilde{S} = S + e_{1}\\
|e_{1}| \leq c * \sqrt{D} * I * (|Q| \mathbin{@} |K^{T}|)\\
(|Q| \mathbin{@} |K^{T}|)_{ij} = \sum_{k} |q_{ik}| * |k_{jk}|\\
\leq \Big(\sum_{k} |q_{ik}|\Big) * \max_{k} |k_{jk}|\\
\leq \Big(\sum_{k} |q_{ik}|\Big) * \max_{j,k} |k_{jk}|\\
|(e_{1})_{ij}| \leq c * \sqrt{D} * I * \Big(\sum_{k} |q_{ik}|\Big) * \max_{j,k} |k_{jk}|
\end{gathered}
```
```math
\begin{gathered}
H = \lambda * S - m\\
\tilde{H} = (\lambda * \tilde{S} - m) + e_{2}\\
= (\lambda * (S + e_{1}) - m) + e_{2}\\
= (\lambda * S + \lambda * e_{1} - m) + e_{2}\\
= H + \lambda * e_{1} + e_{2}\\
= H + e_{3}, \quad e_{3} = \lambda * e_{1} + e_{2}\\
|e_{2}| \leq I * |\lambda * \tilde{S} - m|\\
= I * |\lambda * (S + e_{1}) - m|\\
= I * |\lambda * S - m + \lambda * e_{1}|\\
= I * |H + \lambda * e_{1}|\\
\leq I * |H| + I * \lambda * |e_{1}|\\
\approx I * |H|\\
H = \lambda * S - m \geq \lambda * S_{\text{row min}} - \lambda * S_{\text{row max}}\\
= -\lambda * S_{\text{range}}\\
H = \lambda * S - m \leq \lambda * S_{\text{tile max}} - (\lambda * S_{\text{tile max}} - 8)\\
= 8\\
|H| \leq \max(\lambda * S_{\text{range}}, 8)\\
|e_{2}| \leq I * \max(\lambda * S_{\text{range}}, 8)\\
|e_{3}| \leq \lambda * |e_{1}| + |e_{2}|
\end{gathered}
```
```math
\begin{gathered}
P = 2^{H}\\
\tilde{P} = 2^{\tilde{H}} + e_{4}\\
= 2^{H + \lambda * e_{1} + e_{2}} + e_{4}\\
= 2^{H} * 2^{\lambda * e_{1} + e_{2}} + e_{4}\\
= P * 2^{\lambda * e_{1} + e_{2}} + e_{4}\\
|e_{4}| \leq E * |2^{\tilde{H}}|\\
= E * 2^{\tilde{H}}\\
= E * P * 2^{\lambda * e_{1} + e_{2}}\\
\approx E * P * (1 + \ln 2 * (\lambda * e_{1} + e_{2}))\\
\approx P * E\\
e_{4} = P * \delta_{1}, \quad |\delta_{1}| \leq E\\
\tilde{P} = P * 2^{\lambda * e_{1} + e_{2}} + e_{4}\\
= P * 2^{\lambda * e_{1} + e_{2}} + P * \delta_{1}\\
\approx P * (1 + \ln 2 * (\lambda * e_{1} + e_{2})) + P * \delta_{1}\\
= P + P * \ln 2 * (\lambda * e_{1} + e_{2}) + P * \delta_{1}\\
= P + (P * (\ln 2 * (\lambda * e_{1} + e_{2}) + \delta_{1}))\\
= P * (1 + \ln 2 * (\lambda * e_{1} + e_{2}) + \delta_{1})\\
= P * (1 + e_{5})\\
|e_{5}| \leq  \ln 2 * (\lambda * |e_{1}| + |e_{2}|) + E
\end{gathered}
```
```math
\begin{gathered}
P' = \text{bf16}(P)\\
\tilde{P}' = \text{bf16}(\tilde{P})\\
= \tilde{P} + e_{6}\\
|e_{6}| \leq U * \tilde{P}\\
= U * P * (1 + e_{5})\\
\approx U * P\\
e_{6} = P * \delta_{2}, \quad |\delta_{2}| \leq U\\
\tilde{P}' = \tilde{P} + e_{6}\\
= P * (1 + e_{5}) + P * \delta_{2}\\
= P * (1 + e_{5} + \delta_{2})
\end{gathered}
```
```math
\begin{gathered}
N = P \mathbin{@} V, \quad L = \sum_{j} P_{j}, \quad O = \frac{N}{L}\\
\end{gathered}
```
```math
\begin{gathered}
\tilde{N} = \tilde{P}' \mathbin{@} V + e_{7}\\
= (P \odot (1 + e_{5} + \delta_{2})) \mathbin{@} V + e_{7}\\
= N + (P \odot e_{5}) \mathbin{@} V + (P \odot \delta_{2}) \mathbin{@} V + e_{7}\\
|e_{7}| \leq c * \sqrt{n} * I * (|\tilde{P}'| \mathbin{@} |V|)\\
= c * \sqrt{n} * I * (\tilde{P}' \mathbin{@} |V|)\\
= c * \sqrt{n} * I * ((P * (1 + e_{5} + \delta_{2})) \mathbin{@} |V|)\\
\approx c * \sqrt{n} * I * (P \mathbin{@} |V|)
\end{gathered}
```
```math
\begin{gathered}
\tilde{L} = \sum_{j} \tilde{P}_{j} + e_{9}\\
= \sum_{j} P_{j} * (1 + e_{5})_{j} + e_{9}\\
= \sum_{j} P_{j} + \sum_{j} P_{j} * (e_{5})_{j} + e_{9}\\
= L + \sum_{j} P_{j} * (e_{5})_{j} + e_{9}\\
|e_{9}| \leq c * \sqrt{n} * I * \sum_{j} |\tilde{P}_{j}|\\
= c * \sqrt{n} * I * \sum_{j} P_{j} * (1 + e_{5})_{j}\\
\approx c * \sqrt{n} * I * \sum_{j} P_{j}\\
= c * \sqrt{n} * I * L
\end{gathered}
```
```math
\begin{gathered}
\tilde{L}' = \text{rcp}(\tilde{L})\\
= \frac{1}{\tilde{L}} + e_{10}\\
|e_{10}| \leq R * \frac{1}{\tilde{L}}\\
e_{10} = \frac{1}{\tilde{L}} * \delta_{3}, \quad |\delta_{3}| \leq R\\
\tilde{L}' = \frac{1}{\tilde{L}} * (1 + \delta_{3})\\
\tilde{L} = L * (1 + a), \quad a = \frac{\sum_{j} P_{j} * (e_{5})_{j} + e_{9}}{L}\\
\frac{1}{\tilde{L}} = \frac{1}{L} * \frac{1}{1 + a} \approx \frac{1}{L} * (1 - a)\\
\tilde{L}' \approx \frac{1}{L} * (1 - a) * (1 + \delta_{3})\\
\approx \frac{1}{L} * (1 - a + \delta_{3})\\
= \frac{1}{L} * \Big(1 - \sum_{j} w_{j} * (e_{5})_{j} - \frac{e_{9}}{L} +
\delta_{3}\Big), \quad w_{j} = \frac{P_{j}}{L}
\end{gathered}
```
```math
\begin{gathered}
\tilde{O} = \tilde{N} * \tilde{L}' + e_{11}\\
|e_{11}| \leq I * |\tilde{N} * \tilde{L}'| \approx I * |O|\\
e_{11} = \tilde{N} * \tilde{L}' * \delta_{4}, \quad |\delta_{4}| \leq I\\
\tilde{O} = \tilde{N} * \tilde{L}' * (1 + \delta_{4})\\
\frac{\tilde{N}}{L} = O + \sum_{j} w_{j} * (e_{5})_{j} * v_{j} + \sum_{j} w_{j} *
(\delta_{2})_{j} * v_{j} + \frac{e_{7}}{L}\\
\tilde{N} * \tilde{L}' \approx \frac{\tilde{N}}{L} * \Big(1 - \sum_{j} w_{j} *
(e_{5})_{j} - \frac{e_{9}}{L} + \delta_{3}\Big)\\
\approx O + \sum_{j} w_{j} * (e_{5})_{j} * v_{j} - O * \sum_{j} w_{j} * (e_{5})_{j} +
\sum_{j} w_{j} * (\delta_{2})_{j} * v_{j} + \frac{e_{7}}{L} - O * \frac{e_{9}}{L} + O *
\delta_{3}\\
= O + \sum_{j} w_{j} * (e_{5})_{j} * (v_{j} - O) + \sum_{j} w_{j} * (\delta_{2})_{j} *
v_{j} + \frac{e_{7}}{L} - O * \frac{e_{9}}{L} + O * \delta_{3}\\
\tilde{O} \approx O + \sum_{j} w_{j} * (e_{5})_{j} * (v_{j} - O) + \sum_{j} w_{j} *
(\delta_{2})_{j} * v_{j} + \frac{e_{7}}{L} - O * \frac{e_{9}}{L} + O * (\delta_{3} +
\delta_{4}) + e_{8}
\end{gathered}
```
```math
\begin{gathered}
X = \sum_{j} w_{j} * (\delta_{2})_{j} * v_{j}\\
\mathbb{E}[(\delta_{2})_{j}] \approx 0, \quad (\delta_{2})_{j} \text{ independent}, \quad \text{Var}((\delta_{2})_{j}) \leq U^{2}\\
\text{Var}(X) = \sum_{j} w_{j}^{2} * v_{j}^{2} * \text{Var}((\delta_{2})_{j}) \leq U^{2} * \sum_{j} w_{j}^{2} * v_{j}^{2}\\
|X| \lesssim c * U * \sqrt{\sum_{j} w_{j}^{2} * v_{j}^{2}}
\end{gathered}
```
```math
\begin{gathered}
k * 8 < \lambda * S_{\text{range}} \implies k \leq \frac{\lambda * S_{\text{range}}}{8}\\
|e_{8}^{N}| \leq k * (M + I) * \sum_{j} P_{j} * |v_{j}|\\
|e_{8}^{L}| \leq (k * M + 2 * I) * L\\
e_{8} = \frac{e_{8}^{N}}{L} - O * \frac{e_{8}^{L}}{L}\\
|e_{8}| \leq k * (M + I) * \sum_{j} w_{j} * |v_{j}| + (k * M + 2 * I) * |O|
\end{gathered}
```
```math
\begin{gathered}
\Big|\sum_{j} w_{j} * (e_{5})_{j} * (v_{j} - O)\Big| \leq \max_{j} |(e_{5})_{j}| * \Big(\sum_{j} w_{j} * |v_{j}| + |O|\Big)\\
\Big|\sum_{j} w_{j} * (\delta_{2})_{j} * v_{j}\Big| \lesssim c * U * \sqrt{\sum_{j} w_{j}^{2} * v_{j}^{2}}\\
\Big|\frac{e_{7}}{L}\Big| \leq c * \sqrt{n} * I * \frac{\sum_{j} P_{j} * |v_{j}|}{L} = c * \sqrt{n} * I * \sum_{j} w_{j} * |v_{j}|\\
\Big|O * \frac{e_{9}}{L}\Big| \leq c * \sqrt{n} * I * |O|\\
|O * (\delta_{3} + \delta_{4})| \leq (R + I) * |O|\\
|e_{8}| \leq k * (M + I) * \sum_{j} w_{j} * |v_{j}| + (k * M + 2 * I) * |O|\\
|\tilde{O} - O| \lesssim B, \quad B = \text{the sum of the six bounds above}
\end{gathered}
```
```math
\begin{gathered}
\hat{O} = \text{bf16}(\tilde{O}) = \tilde{O} + e_{12}\\
|e_{12}| \leq U * |\tilde{O}| \leq U * (|O| + B)\\
|\hat{O} - O| \leq |\tilde{O} - O| + |e_{12}| \lesssim B + U * (|O| + B)
\end{gathered}
```


### Determinism Test
In order to test that our kernel is deterministic, we launch two runs and compare the output of each with a per-element error bound of 0.0f.

## Formal Analysis
In this section, we will formalize some numerics property about this kernel. First, we will prove that our implementation of Attention neither overflows nor underflows. Then, we will prove the error upper bound. Finally, we will formally derive the stabilized Flash-Attention merge operator!

### Overflow Analysis
#### Plain-Softmax Attention
#### Stable-Softmax Attention
#### Conditional Rescale Stable-Softmax Attention

### Underflow Analysis

### Perturbation Analysis

### Merge Derivation
So what's so special about FlashAttention anyway? It is regularly lauded as one of the most significant milestones of deep learning systems and kernel developent. However, while it certainly is non a trivial kernel to write, the true ingenuity of FlashAttention lies in the underlying algebra, not in the code. Specifically, FlashAttention turns attention into a single, associative reduction, thereby obviating the need to materialize the prohibitively large $S \in \mathbb{R}^{T \times T}$ matrix.

Consider the matrix form of attention:
```math
\begin{gathered}
S = \frac{QK^{T}}{\sqrt{D}}\\
P = \text{Softmax}(S)\\
O = PV
\end{gathered}
```
Attention has three main steps. First we must compute the relative similarity between each query and each key: $S = \frac{QK^{T}}{\sqrt{D}}$. Second, we must softmax each row of $S$ to convert the relative similarity between a given query and each of the keys into a probablity distribution: $P = \text{Softmax}(S)$. Third, we must use the per-query probability distribution to compute a per-query weighted average of the values: $O = PV$.

Each row $O_{i}$ is an independent function of row $Q_{i}$, all rows of $K$, and all rows of $V$. With $q = Q_{i}, s = S_{i}, p = P_{i}, o = O_{i}$, consider the vector form of attention:
```math
\begin{gathered}
s_{j} = \frac{qk^{T}_{j}}{\sqrt{D}}\\
p_{j} = \text{Softmax}(s_{j})\\
o = \sum_{j} p_{j}v_{j}
\end{gathered}
```

Expanding $\text{Softmax}(s_{j})$:
```math
\begin{gathered}
s_{j} = \frac{qk^{T}_{j}}{\sqrt{D}}\\
m = \max_{j}s_{j}\\
p_{j} = \frac{e^{s_j - m}}{\sum_{l}{e^{s_{l} - m}}}\\
o = \sum_{j}p_{j}v_{j}
\end{gathered}
```

Earlier, I claimed that FlashAttention turns attention into a single, associative reduction. However, it looks like attention has three sequentially dependent reductions.

First, we must compute the rowmax $m$. This requires one pass over the entirety of $S$. Second, we must use $m$ to compute the rowsum $d = \sum_{j}{e^{s_{j}-m}}$. This requires a second pass over the entirety of $S$. Third, we must use $d$ to compute each $p_{j} = \frac{e^{s_j - m}}{\sum_{l}{e^{s_{l} - m}}}$, and then use each $p_{j}$ to compute the weighted average of the values $o = \sum p_{j}v_{j}$. This requires a third pass over the entirety of $S$.

We cannot compute $o$ without $p_{j}$, we cannot compute $p_{j}$ without $d$, and we cannot compute $d$ without $m$. As a result, we have two equally bad options: compute $S \in \mathbb{R}^{T \times T}$ once and rematerialize it three times, once to compute $m$, once to compute $d$, and once to compute $o$, or, compute $S \in \mathbb{R}^{T \times T}$ three times, once to compute $m$, once to compute $d$, and once to compute $o$.

Both of these options are absolute non-starters and would make attention and transformers as a whole prohibitively expensive at long context lengths. So how does FlashAttention break the sequential dependencies between these three reductions and merge them into a single reduction? Let's find out!

First, lets establish a terminology to use when thnking about reductions. The carrier state $u$ defines the partial result we accumulate during the reduction. The merge $\oplus$ defines how we merge two carrier states $u_{a}$ and $u_{b}$ during the reduction. Let's take a look at three sequentially dependent reductions.

For the rowmax $m$, $u = (m)$, where $m$ is the running max, and $(m_{a}) \oplus (m_{b}) = (\max(m_{a}, m_{b}))$.

For the rowsum $d$, $u = (d)$, where $d$ is the running sum, and $(d_{a}) \oplus (d_{b}) = (d_{a} + d_{b})$.

For the weighted average $o$, $u = (o)$, where $o$ is the running sum, and $(o_{a}) \oplus (o_{b}) = (o_{a} + o_{b})$.

Currently, these are quite trivial, but this representation will be useful as the state and merges get more complicated.

Back to merging reductions. The first merge is trivial as the sequential dependency between $d$ and $p_{j}$ is quite flimsy. Consider the following:
```math
\begin{gathered}
o = \sum_{j}p_{j}v_{j}\\
= \sum_{j}{\frac{e^{s_j - m}}{\sum_{l}{e^{s_{l} - m}}}v_{j}}\\
= \sum_{j}{\frac{e^{s_j - m}}{d}v_{j}}\\
= d\sum_{j}{e^{s_j - m}v_{j}}\\
= d\sum{p'_{j}v_{j}}
\end{gathered}
```

Rather than computing the weighted average of the value vectors, we can instead compute the weighted sum of the value vectors, and then normalize once at the end. Attention now looks like:
```math
\begin{gathered}
s_{j} = \frac{qk^{T}_{j}}{\sqrt{D}}\\
m = \max_{j}s_{j}\\
p'_{j} = e^{s_j - m}\\
o' = d\sum_{j}p'_{j}v_{j}\\
d = \sum_{l}{e^{s_{l} - m}}\\
o = \frac{o'}{d}
\end{gathered}
```

Now, we can compute attention with two reductions. We still need one pass to compute $m$. However, we have decoupled $o'$ from $d$. Therefore, in the second pass, we can compute $d$ and $o'$ as two independent reductions. Then, at the end, we can compute the attention output $o$ as a single pointwise division: $\frac{o'}{d}$.

This is a start, but two passes is still one pass too many. We either have to materialize or recompute the entire $S$ matrix. No good.

In order to merge the two remaining reductions into a single reduction, we have to break the dependency between $d$ and $o'$ on $m$.

Luckily, the online softmax merge shows us exactly how to break that dependency. With $u = (m, d, o)$, and $(m_{a}, d_{a}, o_{a}) \oplus (m_{a}, d_{a}, o_{a}) = (m = \max(m_{a}, m_{b}), d_{a}e^{m_{a}-m} + d_{b}e^{m_{b}-m}, o_{a}e^{m_{a}-m} + o_{b}e^{m_{b}-m})$.

Now, in a single pass, we can compute the rowmax $m$, the rowsum $d$, and the weighted sum of value vectors $o'$! The attention output $o$ now falls out of a single reduction followed by an observation map on the final carrier state: $\frac{o'}{d} = \frac{o'e^{-m}}{de^{-m}} = \frac{o'}{d} = o$. At no point in time do we have to materialize or recompute the full $S \in \mathbb{R}^{T \times T}$ matrix!

So we can compute $o$ with a single reduction. But wait! Earlier I said that we can compute $o$ with a single, associative reduction. How do we know that it's associative? Why do we care that it is associative? And where did this merge rule come from?

We can prove that this merge is associative directly and indirectly. The direct approach is a brute force proof. The indirect approach leverages the higher-level algebraic structure we have unknowningly been playing around with this whole time.

First, the direct proof. In order to prove that $\oplus$ is associative, we must prove that $a \oplus (b \oplus c) = (a \oplus b) \oplus c$.

Substiting in our carrier state $u = (m, d, o)$:
```math
(m_{a}, d_{a}, o_{a}) \oplus ((m_{b}, d_{b}, o_{b}) \oplus (m_{c}, d_{c}, o_{c})) = ((m_{a}, d_{a}, o_{a}) \oplus (m_{b}, d_{b}, o_{b})) \oplus (m_{c}, d_{c}, o_{c})
```

Working on the left-hand side first:
```math
\begin{gathered}
(m_{a}, d_{a}, o_{a}) \oplus ((m_{b}, d_{b}, o_{b}) \oplus (m_{c}, d_{c}, o_{c}))\\
m_{bc} = \max(m_{b}, m_{c})\\
m = \max(m_{a}, m_{bc})\\
d_{bc} = d_{b}e^{m_{b} - m_{bc}} + d_{c}e^{m_{c} - m_{bc}}\\
d = d_{a}e^{m_{a} - m} + d_{bc}e^{m_{bc} - m}\\
= d_{a}e^{m_{a} - m} + d_{b}e^{m_{b} - m_{bc}}e^{m_{bc} - m} + d_{c}e^{m_{c} - m_{bc}}e^{m_{bc} - m}\\
= d_{a}e^{m_{a} - m} + d_{b}e^{m_{b} - m} + d_{c}e^{m_{c} - m}\\
o_{bc} = o_{b}e^{m_{b} - m_{bc}} + o_{c}e^{m_{c} - m_{bc}}\\
o = o_{a}e^{m_{a} - m} + o_{bc}e^{m_{bc} - m}\\
= o_{a}e^{m_{a} - m} + o_{b}e^{m_{b} - m_{bc}}e^{m_{bc} - m} + o_{c}e^{m_{c} - m_{bc}}e^{m_{bc} - m}\\
= o_{a}e^{m_{a} - m} + o_{b}e^{m_{b} - m} + o_{c}e^{m_{c} - m}
\end{gathered}
```

Now the right-hand side:
```math
\begin{gathered}
((m_{a}, d_{a}, o_{a}) \oplus (m_{b}, d_{b}, o_{b})) \oplus (m_{c}, d_{c}, o_{c})\\
m_{ab} = \max(m_{a}, m_{b})\\
m = \max(m_{ab}, m_{c})\\
d_{ab} = d_{a}e^{m_{a} - m_{ab}} + d_{b}e^{m_{b} - m_{ab}}\\
d = d_{ab}e^{m_{ab} - m} + d_{c}e^{m_{c} - m}\\
= d_{a}e^{m_{a} - m_{ab}}e^{m_{ab} - m} + d_{b}e^{m_{b} - m_{ab}}e^{m_{ab} - m} + d_{c}e^{m_{c} - m}\\
= d_{a}e^{m_{a} - m} + d_{b}e^{m_{b} - m} + d_{c}e^{m_{c} - m}\\
o_{ab} = o_{a}e^{m_{a} - m_{ab}} + o_{b}e^{m_{b} - m_{ab}}\\
o = o_{ab}e^{m_{ab} - m} + o_{c}e^{m_{c} - m}\\
= o_{a}e^{m_{a} - m_{ab}}e^{m_{ab} - m} + o_{b}e^{m_{b} - m_{ab}}e^{m_{ab} - m} + o_{c}e^{m_{c} - m}\\
= o_{a}e^{m_{a} - m} + o_{b}e^{m_{b} - m} + o_{c}e^{m_{c} - m}
\end{gathered}
```

All three components are equivalent and therefore the FlashAttention $\oplus$ is associative! Though straightforward, writing all that out was still pretty tedious. Here is the equivalent formal proof in Lean:
```
@[ext]
structure Carrier where
  m : ℝ
  d : ℝ
  o : Fin D → ℝ

noncomputable def merge (a b : Carrier) : Carrier where
  m := max a.m b.m
  d := Real.exp (a.m - max a.m b.m) * a.d + Real.exp (b.m - max a.m b.m) * b.d
  o := Real.exp (a.m - max a.m b.m) • a.o + Real.exp (b.m - max a.m b.m) • b.o

lemma exp_rescale (x y z : ℝ) :
    Real.exp (y - z) * Real.exp (x - y) = Real.exp (x - z) := by
  rw [← Real.exp_add]
  congr 1
  ring

theorem merge_assoc (a b c : Carrier) :
    merge a (merge b c) = merge (merge a b) c := by
  ext
  · simp only [merge, max_assoc]
  · simp only [merge, max_assoc, mul_add, ← mul_assoc, exp_rescale]
    ring
  · simp only [merge, max_assoc, smul_add, smul_smul, exp_rescale]
    ring_nf
```

We define our carrier state, our merge, and a helper lemma, and leverages Lean's built in identitie for a quick, clean proof!

So that's the direct approach done. Let's move on to the indirect approach, which is both easier and shows exactly where the FlashAttention $\oplus$ came from.

But first, lets


- where does it come from - first understand underlin agberaic structuer - fomralize monoid
- prove monoid
- twisted monoid
- twisted because of m
- m not real
- think of regular softmax
- direct product monoid
- two monoids
- did not have to sonjure the twisted merge rule or prove that it si a monoid
- tranort of struecuter vies us both for free
- formalize trnasporto fo strucutre
- use direct produce monid and bijection to get twisted monoid with twisted merge
- starting with plain attention, were able to get numerically stable attention by introdcing
stabilizing bijection
- tos preserved the associativty and the commutativty
- signficannce
    - one reduction the most signifcant
    - associative allows us to paralelize across long context lengths
    - commutative allows split-k but kills bitwise determinism

- connection to other optimizations (fast weight, linear, gdn)