# bf16 Out/Down Projection + Residual + Partial RMSNorm Report
This fused kernel computes a GEMM, a residual addition, and a partial RMSNorm. In a transformer block with an Attention layer or an MLP layer, this kernel computes the Out/Down projection, the residual addition, and part of the subsequent RMSNorm pre-norm that precedes the next attention/MLP layer.    

Let's take a look at the actual tensor operations. I will use the following notation:  
$T = \text{sequence length}$  
$d_{model} = \text{model dimension}$  
$d_{mlp} = \text{MLP dimension}$    
$BN = \text{output column tile width}$    

Given attention output $X^{'} \in \mathbb{R}^{T \times d_{model}}$, $\text{kernel}(X^{'})$ computes the following:
$$
\tilde{X^{'}} = X^{'} @ W_{O} \\
\tilde{X^{'}} = \tilde{X^{'}} + X \\
ss_{t,c} = \sum_{d=1}^{BN} \tilde{X^{'}}_{t,\,(c-1)BN+d}^{2} \\
y = \tilde{X^{'}} * \gamma \\
$$
with:
$$
W_{O} \in \mathbb{R}^{d_{model} \times d_{model}} \\
\tilde{X^{'}}, X, y \in \mathbb{R}^{T \times d_{model}} \\
ss \in \mathbb{R}^{T \times d_{model} / BN} \\
\gamma \in \mathbb{R}^{d_{model}} \\
$$
Given MLP intermediate $X^{'} \in \mathbb{R}^{T \times d_{mlp}}$, $\text{kernel}(X^{'})$ computes the following:
$$
\tilde{X^{'}} = X^{'} @ W_{D} \\
\tilde{X^{'}} = \tilde{X^{'}} + X \\
ss_{t,c} = \sum_{d=1}^{BN} \tilde{X^{'}}_{t,\,(c-1)BN+d}^{2} \\
y = \tilde{X^{'}} * \gamma \\
$$
with:
$$
W_{D} \in \mathbb{R}^{d_{mlp} \times d_{model}} \\
\tilde{X^{'}}, X, y \in \mathbb{R}^{T \times d_{model}} \\
ss \in \mathbb{R}^{T \times d_{model} / BN} \\
\gamma \in \mathbb{R}^{d_{model}} \\
$$

The goal is to minimize HBM traffic by eliminating stand-alone, low arithmetic intensity operations. A fused GEMM + Epilogue kernel allows us to do just that. As long as the epilogue operations are pointwise, they compose cleanly with the standard GEMM Epilogue.  

Both the residual addition and the RMSNorm $\gamma$-scale are pointwise and thus we can apply them while the projection output tile is still on-chip. This obviates the need to materialize the projection output tiles and to re-materialize them just to apply a simple addition / column-scale. We can also compute a tile-local, row-wise rms statistic, but an additional, auxiliary reduction kernel is necessary to produce the true row-wise statistic from the tile-local partials.
