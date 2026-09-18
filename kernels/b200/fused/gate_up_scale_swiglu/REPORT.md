# bf16 Gate/Up Projection + Scale + SwiGLU Report
This fused kernel computes two GEMMs, a row scale, and a SwiGLU. In a transformer block with a RMSNorm pre-norm and a SwiGLU MLP, we can commute the application of the rms row-scale with the Gate/Up projections and compute the whole sequence of operations as a fused GEMM + Epilogue kernel.  

Let's take a look at the actual tensor operations. I will use the following notation:  
$T = \text{sequence length}$  
$d_{model} = \text{model dimension}$  
$d_{mlp} = \text{MLP dimension}$ 

Given input activation $X \in \mathbb{R}^{T \times d_{model}}$, $\text{kernel}(X)$ computes the following:
$$
X_{G} = (X @ W_{G}) * \text{r} \\
X_{U} = (X @ W_{U}) * \text{r} \\
y = \text{Swish}(X_{G}) \odot X_{U} \\
$$
with:
$$
W_{G}, W_{U} \in \mathbb{R}^{d_{model} \times d_{mlp}} \\
\text{r} \in \mathbb{R}^{T} \\
X_{G}, X_{U} \in \mathbb{R}^{T \times d_{mlp}} \\
y \in \mathbb{R}^{T \times d_{mlp}} \\
$$

Commuting the application of the row-scale past the Gate/Up projections allows us to avoid moving activation $X$ across the global memory interface just to do a pointwise multiplication.    

Concurrently computing the Gate and Up projections allows us to load activation $X$ from global memory just once for both projections, allows us to avoid storing the Gate and Up projection outputs ($W_{G}, W_{U}$) to global memory, and allows us to avoid loading them again just to apply the gate to the value stream.  

The goal is to minimize HBM traffic by eliminating stand-alone, low arithmetic intensity operations. A fused GEMM + Epilogue kernel allows us to do just that. As long as the epilogue operations are pointwise, they compose cleanly with the standard GEMM Epilogue.  


