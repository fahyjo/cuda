# Transformer Megakernel Report
## Benchmark
![BENCH](docs/BENCH.png)

## Model
This kernel executes the full forward and backward pass for the following model:
![model](docs/MODEL.png)

Let's take a look at the actual tensor operations. I will use the following notation:  
$B = \text{batch size} = 2$  
$T = \text{sequence length} = 8192$  
$d_{model} = \text{model dimension} = 4096$  
$h_{q} = \text{attention q head count} = 32$  
$h_{kv} = \text{attention kv head count} = 8$  
$d_{head} = \text{attention head dimension} = 128$  
$d_{kv} = \text{attention kv dimension} = 1024$  
$d_{mlp} = \text{MLP dimension} = 16384$  
$v = \text{vocab size} = 128256$  
$L = \text{transformer layer count} = ?$

Given tokens $X \in \{0, \dots, v-1\}^{B \times T}$ and target labels $y \in \{0, \dots, v-1\}^{B \times T}$, $\text{model}(X, y)$ computes the following:
```math
\begin{gathered}
Z_{1} = W_{head}^{\top}[X] \\
Z_{i+1} = \text{transformer}^{i}(Z_{i}), \quad i = 1, \dots, L \\
Z_{L+1} = \text{rmsNorm}^{L+1,1}(Z_{L+1}) \\
\hat{y}_{logit} = Z_{L+1}@W_{head} \\
\mathcal{L} = \text{CrossEntropyLoss}(\hat{y}_{logit}, y)
\end{gathered}
```
with:
```math
\begin{gathered}
Z_{i} \in \mathbb{R}^{B \times T \times d_{model}} \\
W_{head} \in \mathbb{R}^{d_{model} \times v} \\
\hat{y}_{logit} \in \mathbb{R}^{B \times T \times v} \\
\mathcal{L} \in \mathbb{R}^{B \times T}
\end{gathered}
```

Given $X \in \mathbb{R}^{B \times T \times d_{model}}$, $\text{transformer}^{i}(X)$ computes the following:
```math
\begin{gathered}
\tilde{X} = \text{rmsNorm}^{i,1}(X) \\
\tilde{X} = \text{GQA}^{i}(\tilde{X}) \\
\tilde{X} = X + \tilde{X} \\
\tilde{X}' = \text{rmsNorm}^{i,2}(\tilde{X}) \\
\tilde{X}' = \text{SwiGLU}^{i}(\tilde{X}') \\
\hat{y} = \tilde{X} + \tilde{X}'
\end{gathered}
```
with:
```math
\tilde{X}, \tilde{X}', \hat{y} \in \mathbb{R}^{B \times T \times d_{model}}
```

Given $X \in \mathbb{R}^{B \times T \times d_{model}}$, $\text{GQA}^{i}(X)$ computes the following:
```math
\begin{gathered}
Q = (X@W_{Q}^{i}).\text{splitAxis}(-1, h_{q}, d_{head}).\text{swapAxes}(-2, -3) \\
K = (X@W_{K}^{i}).\text{splitAxis}(-1, h_{kv}, d_{head}).\text{swapAxes}(-2, -3) \\
V = (X@W_{V}^{i}).\text{splitAxis}(-1, h_{kv}, d_{head}).\text{swapAxes}(-2, -3) \\
Q = \text{rmsNorm}^{i,Q}(Q) \\
K = \text{rmsNorm}^{i,K}(K) \\
Q = \text{RoPE}(Q) \\
K = \text{RoPE}(K) \\
M_{ts} =
\begin{cases}
    0 & s \leq t \\
    -\infty & s > t \\
\end{cases} \\
S = \frac{Q@K.\text{swapAxes}(-1, -2)}{\sqrt{d_{head}}} + M \\
P = \text{Softmax}(S) \\
O = (P \mathbin{@} V).\text{swapAxes}(-2, -3).\text{mergeAxes}(-1, -2) \\
\hat{y} = O@W_{O}^{i}
\end{gathered}
```
with:
```math
\begin{gathered}
W_{Q}^{i} \in \mathbb{R}^{d_{model} \times d_{model}} \\
W_{K}^{i}, W_{V}^{i} \in \mathbb{R}^{d_{model} \times d_{kv}} \\
Q \in \mathbb{R}^{B \times h_{q} \times T \times d_{head}} \\
K, V \in \mathbb{R}^{B \times h_{kv} \times T \times d_{head}} \\
M \in (\mathbb{R}\cup \{-\infty\})^{T \times T} \\
S, P \in \mathbb{R}^{B \times h_{q} \times T \times T} \\
O \in \mathbb{R}^{B \times T \times d_{model}} \\
W_{O}^{i} \in \mathbb{R}^{d_{model} \times d_{model}} \\
\hat{y} \in \mathbb{R}^{B \times T \times d_{model}}
\end{gathered}
```
Note: $q$ head $n$ uses $kv$ head $\lfloor n / (h_{q} / h_{kv}) \rfloor = \lfloor n / 4 \rfloor$

Given $X \in \mathbb{R}^{B \times T \times d_{model}}$, $\text{SwiGLU}^{i}(X)$ computes the following:
```math
\begin{gathered}
X_{G} = X@W_{G}^{i} \\
X_{U} = X@W_{U}^{i} \\
\hat{y} = (X_{U} \odot \text{SiLU}(X_{G}))@W_{D}^{i}
\end{gathered}
```
with:
```math
\begin{gathered}
W_{G}^{i}, W_{U}^{i} \in \mathbb{R}^{d_{model} \times d_{mlp}} \\
X_{G}, X_{U} \in \mathbb{R}^{B \times T \times d_{mlp}} \\
W_{D}^{i} \in \mathbb{R}^{d_{mlp} \times d_{model}} \\
\hat{y} \in \mathbb{R}^{B \times T \times d_{model}}
\end{gathered}
```

Given $X \in \mathbb{R}^{\dots \times d}$, $\text{rmsNorm}^{i,j}(X)$ computes the following:
```math
\begin{gathered}
\text{rms} = \sqrt{(X \odot X).\text{mean}(-1, \text{keepdim}) + \epsilon} \\
\hat{y} = \frac{X}{rms} \odot \gamma^{i,j}
\end{gathered}
```
with:
```math
\begin{gathered}
d =
\begin{cases}
    d_{model} & j \in \{1, 2\} \\
    d_{head} & j \in \{Q, K\} \\
\end{cases} \\
\epsilon = 10^{-6} \\
\gamma^{i,j} \in \mathbb{R}^{d} \\
\hat{y} \in \mathbb{R}^{\dots \times d}
\end{gathered}
```

Given $X \in \mathbb{R}^{B \times h \times T \times d_{head}}$, $\text{RoPE}(X)$ computes the following:
```math
\begin{gathered}
\theta_{t,k} = t \cdot \beta^{-2k/d_{head}} \\
\hat{y}_{b,n,t,2k} = X_{b,n,t,2k}\cos\theta_{t,k} - X_{b,n,t,2k+1}\sin\theta_{t,k} \\
\hat{y}_{b,n,t,2k+1} = X_{b,n,t,2k}\sin\theta_{t,k} + X_{b,n,t,2k+1}\cos\theta_{t,k}
\end{gathered}
```
with:
```math
\begin{gathered}
\beta = 10000 \\
t \in \{0, \dots, T-1\} \\
k \in \{0, \dots, d_{head}/2-1\} \\
\hat{y} \in \mathbb{R}^{B \times h \times T \times d_{head}}
\end{gathered}
```

Given $X \in \mathbb{R}^{\dots}$, $\text{SiLU}(X)$ computes the following elementwise:
```math
\hat{y} = X \odot \sigma(X) = \frac{X}{1 + e^{-X}}
```
with:
```math
\hat{y} \in \mathbb{R}^{\dots}
```

### Backward

### Resource Accounting
#### Parameters
#### FLOPS
##### Forward
##### Backward

### Computational Graph

## Kernel
### Algebraic Reparameterization
- gateway to full deep learning framrwork over f32 and bf16 in lean
- rewrites in reals are fine starting point - not about equvlance inreals
- about changing error bounds in fp32 and bf16
- full deep learning framework would have reverse grad with formally proved vjp
- woul fundametnall revolve around the Layer so can do everying manually
- fwd + bwd with proof + fwd rewrite with proof (over reals or fp32) + bwd rewrite with proof
- reparam allows for materialization boundaries

### Materialization Boundaries
- vs kernel per op
- vs obvious epilogie
- reparam allows this
- materialization boundaries link to rounding boundaries -> numerics

### Numerics
- numerics without reparameterization and then with - proof of diff
#### Perturbation Analysis
#### Overflow Analysis
#### Underflow Analysis

### Megakernel Structure
- kernel structure - hoist ocntrol flow
- gemm + epilogue tasks
- allocate smem, tmem, regsiter file
### Task List
### Task Transitions
- static vs dynamic work allocation
- overlap vs grid sync

### Testing
#### Random Inputs Test
#### Determinism Test

