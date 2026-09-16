# Transformer Training Megakernel Report
In this report, I'll break down the structure of the model as well as the construction of the kernel.
## Model
### Overview
This kernel executes the forward pass for the following model:    

This is a standard transformer-based model, with a token embedding layer, L transformer layers, a final normalization layer, an output embedding layer, and finally a softmax layer.    

Let's take a look at the actual tensor operations. I will use the following notation:  
$\text{B = batch size}$  
$\text{T = sequence length}$  
$\text{d = model dimension}$  
$\text{h = attention head count}$  
$\text{hd = attention head dimension}$  
$\text{I = MLP intermediate dimension}$  
$\text{V = vocab size}$    

Given input $X \in \mathbb{R}^{B \times T \times d}$, $\text{model}(X)$ computes the following:
$$
Z_{1} = X \\
Z_{i+1} = \text{transformer}(Z_{i}) \\
Z_{L+1} = \text{transformer}^L(Z_{1}) \\
\tilde{Z_{L+1}} = \text{rmsNorm}(Z_{L+1}) \\
\tilde{Z_{L+1}} = \tilde{Z_{L+1}} @ W_{out} \\
y = \text{Softmax}(\tilde{Z_{L+1}})
$$
with:
$$
Z_{i} \in \mathbb{R}^{B \times T \times d} \\
y \in \mathbb{R}^{B \times T \times V}
$$
where, given $X \in \mathbb{R}^{B \times T \times d}$, $\text{transformer}(X)$ computes the following:
$$
\tilde{X} = \text{rmsNorm}(X) \\
\tilde{X} = \text{MHA}(\tilde{X}) \\
\tilde{X} = X + \tilde{X} \\
\tilde{X'} = \text{rmsNorm}(\tilde{X}) \\
\tilde{X'} = \text{SwiGLU}(\tilde{X'}) \\
y = \tilde{X} + \tilde{X'} \\
$$
with:
$$
\tilde{X}, \tilde{X'}, y \in \mathbb{R}^{B \times T \times d}
$$
and, given $X \in \mathbb{R}^{... \times m \times n}$, $\text{rmsNorm}(X)$ computes the following:
$$
ss = \sum \\
rms = \frac{1}{\sqrt{(ss \div n) + \epsilon}} \\
y = X * rms * \gamma
$$
with:
$$
ss, rms \in \mathbb{R}^{... \times m \times 1} \\
\gamma \in \mathbb{R}^{... \times 1 \times n} \\
y \in \mathbb{R}^{... \times m \times n} \\
$$
and, given $X \in \mathbb{R}^{B \times T \times d}$, $\text{MHA}(X)$ computes the following:
$$
\tilde{Q} = X @ W_{Q}.\text{split}(-1, \text{h, hd}).\text{transpose}(-3, -2) \\
\tilde{K} = X @ W_{K}.\text{split}(-1, \text{h, hd}).\text{transpose}(-3, -2) \\
V = X @ W_{V}.\text{split}(-1, \text{h, hd}).\text{transpose}(-3, -2) \\
\tilde{Q} = \text{rmsNorm}(\tilde{Q}) \\
\tilde{K} = \text{rmsNorm}(\tilde{K}) \\
Q = \text{RoPE}(\tilde{Q}) \\
K = \text{RoPe}(\tilde{K}) \\
S = Q@K.\text{transpose}(-2, -1) \\
P = \text{Softmax}(S) \\
O = P@V.\text{transpose}(-3, -2).\text{merge}(-2, -1) \\
$$
with:
$$
W_{Q}, W_{K}, W_{V} \in \mathbb{R}^{d \times d} \\
\tilde{Q}, \tilde{K}, Q, K, V, O \in \mathbb{R}^{B \times h \times T \times d} \\
S, P \in \mathbb{R}^{B \times h \times T \times T}
$$
and, given 
and, given $X \in \mathbb{R}^{B \times T \times d}$, $\text{SwiGLU}(X)$ computes the following:
$$
X_{G} = X @ W_{G} \\
X_{U} = X @ W_{U} \\
y = (\text{Swish}(X_{G}) \odot X_{U}) @ W_{D}
$$
with:
$$
W_{G}, W_{U} \in \mathbb{R}^{d \times I} \\
W_{D} \in \mathbb{R}^{I \times d} \\
X_{G}, X_{U} \in \mathbb{R}^{B \times T \times I} \\
y \in \mathbb{R}^{B \times T \times d} \\
$$
and, given $X \in \mathbb{R}^{... \times m \times n}$, $\text{Swish}(X)$ computes the following:
$$
y = X \odot \text{sigmoid}(X)
$$
with:
$$
y \in \mathbb{R}^{... \times m \times n}
$$

### Lean Denotation
### Computational Graph

## Kernel
### Task List
### Task Structure
### Task Transitions