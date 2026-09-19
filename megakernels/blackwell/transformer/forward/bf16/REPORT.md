# Transformer Training Megakernel Report
In this report, I'll break down the structure of the model as well as the construction of the kernel.
## Model
### Overview
This kernel executes the forward pass for the following model:    

This is a standard transformer-based model, with a token embedding layer, $L$ transformer layers, a final normalization layer, an output embedding layer, and finally a softmax layer.    

Let's take a look at the actual tensor operations. I will use the following notation:  
$B = \text{batch size} = 1$  
$T = \text{sequence length} = 8192$  
$d_{model} = \text{model dimension} = 4096$  
$h_{q} = \text{attention q head count} = 32$  
$h_{kv} = \text{attention kv head count} = 8$  
$d_{head} = \text{attention head dimension} = 128$  
$d_{kv} = \text{attention kv dimension} = 1024$  
$d_{mlp} = \text{MLP dimension} = 16384$  
$v = \text{vocab size} = 128256$  
$L = \text{transformer layer count}$

Given input $X \in \mathbb{R}^{B \times T \times d_{model}}$, $\text{model}(X)$ computes the following:
$$
Z_{1} = X \\
Z_{L+1} = \text{transformer}^L(Z_{1}) \\
\tilde{Z_{L+1}} = \text{rmsNorm}(Z_{L+1}) \\
\tilde{Z_{L+1}} = \tilde{Z_{L+1}} @ W_{out} \\
y = \text{Softmax}(\tilde{Z_{L+1}})
$$
with:
$$
Z_{i} \in \mathbb{R}^{B \times T \times d_{model}} \\
W_{out} \in \mathbb{R}^{d_{model} \times v} \\
y \in \mathbb{R}^{B \times T \times v} \\
$$
Given $X \in \mathbb{R}^{B \times T \times d_{model}}$, $\text{transformer}(X)$ computes the following:
$$
\tilde{X} = \text{rmsNorm}(X) \\
\tilde{X} = \text{GQA}(\tilde{X}) \\
\tilde{X} = X + \tilde{X} \\
\tilde{X'} = \text{rmsNorm}(\tilde{X}) \\
\tilde{X'} = \text{SwiGLU}(\tilde{X'}) \\
y = \tilde{X} + \tilde{X'} \\
$$
with:
$$
\tilde{X}, \tilde{X'}, y \in \mathbb{R}^{B \times T \times d_{model}}
$$
Given $X \in \mathbb{R}^{B \times T \times d_{model}}$, $\text{GQA}(X)$ computes the following:
$$
\tilde{Q} = X @ W_{Q}.\text{split}(-1, h_{q}, d_{head}).\text{transpose}(-3, -2) \\
\tilde{K} = X @ W_{K}.\text{split}(-1, h_{kv}, d_{head}).\text{transpose}(-3, -2) \\
V = X @ W_{V}.\text{split}(-1, h_{kv}, d_{head}).\text{transpose}(-3, -2) \\
\tilde{Q} = \text{rmsNorm}(\tilde{Q}) \\
\tilde{K} = \text{rmsNorm}(\tilde{K}) \\
Q = \text{RoPE}(\tilde{Q}) \\
K = \text{RoPE}(\tilde{K}) \\
S = \frac{Q@K.\text{transpose}(-2, -1)}{\sqrt{d_{head}}} \\
P = \text{Softmax}(S) \\
O = P@V.\text{transpose}(-3, -2).\text{merge}(-2, -1) \\
$$
with:
$$
W_{Q} \in \mathbb{R}^{d_{model} \times d_{model}} \\
W_{K}, W_{V} \in \mathbb{R}^{d_{model} \times d_{kv}} \\
\tilde{Q}, Q \in \mathbb{R}^{B \times h_{q} \times T \times d_{head}} \\
\tilde{K}, K, V \in \mathbb{R}^{B \times h_{kv} \times T \times d_{head}} \\
S, P \in \mathbb{R}^{B \times h_{q} \times T \times T} \\
O \in \mathbb{R}^{B \times T \times d_{model}}
$$

### Resource Accounting
#### FLOPS
#### Bytes
### Formal Analysis
### Computational Graph

## Kernel
### Task List
### Task Structure
### Task Transitions