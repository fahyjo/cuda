# bf16 Out/Down Projection + Residual + Partial RMSNorm Report
This fused kernel computes a GEMM, a residual addition, and a partial RMSNorm. In a transformer block with an Attention layer or an MLP layer, this kernel computes the Out/Down projection, the residual addition, and part of the subsequent RMSNorm pre-norm that precedes the next attention/MLP layer.    

Let's take a look at the actual tensor operations. I will use the following notation:  
$T = \text{sequence length}$  
$d_{model} = \text{model dimension}$  
$d_{mlp} = \text{MLP dimension}$    
$BN = \text{output column tile width}$    

Given attention output $X^{'} \in \mathbb{R}^{T \times d_{model}}$, $\text{kernel}(X^{'})$ computes the following:
```math
\begin{gathered}
\tilde{X^{'}} = X^{'} @ W_{O} \\
\tilde{X^{'}} = \tilde{X^{'}} + X \\
ss_{t,c} = \sum_{d=1}^{BN} \tilde{X^{'}}_{t,\,(c-1)BN+d}^{2} \\
y = \tilde{X^{'}} * \gamma
\end{gathered}
```
with:
```math
\begin{gathered}
W_{O} \in \mathbb{R}^{d_{model} \times d_{model}} \\
\tilde{X^{'}}, X, y \in \mathbb{R}^{T \times d_{model}} \\
ss \in \mathbb{R}^{T \times d_{model} / BN} \\
\gamma \in \mathbb{R}^{d_{model}}
\end{gathered}
```
Given MLP intermediate $X^{'} \in \mathbb{R}^{T \times d_{mlp}}$, $\text{kernel}(X^{'})$ computes the following:
```math
\begin{gathered}
\tilde{X^{'}} = X^{'} @ W_{D} \\
\tilde{X^{'}} = \tilde{X^{'}} + X \\
ss_{t,c} = \sum_{d=1}^{BN} \tilde{X^{'}}_{t,\,(c-1)BN+d}^{2} \\
y = \tilde{X^{'}} * \gamma
\end{gathered}
```
with:
```math
\begin{gathered}
W_{D} \in \mathbb{R}^{d_{mlp} \times d_{model}} \\
\tilde{X^{'}}, X, y \in \mathbb{R}^{T \times d_{model}} \\
ss \in \mathbb{R}^{T \times d_{model} / BN} \\
\gamma \in \mathbb{R}^{d_{model}}
\end{gathered}
```

The goal is to minimize HBM traffic by eliminating stand-alone, low arithmetic intensity operations. A fused GEMM + Epilogue kernel allows us to do just that. As long as the epilogue operations are pointwise, they compose cleanly with the standard GEMM Epilogue.  

Both the residual addition and the RMSNorm $\gamma$-scale are pointwise and thus we can apply them while the projection output tile is still on-chip. This obviates the need to materialize the projection output tiles and to re-materialize them just to apply a simple addition / column-scale. We can also compute a tile-local, row-wise rms statistic, but an additional, auxiliary reduction kernel is necessary to produce the true row-wise statistic from the tile-local partials.

## Test
### Random Inputs Test
With $c = 4$, $I = 2^{-24}$, $U = 2^{-8}$, and $K$ the contraction dimension ($d_{model}$ for Out, $d_{mlp}$ for Down)
```math
\begin{gathered}
P = X \mathbin{@} W\\
\tilde{P} = P + e_{1}\\
|e_{1}| \leq c * \sqrt{K} * I * (|X| \mathbin{@} |W|)
\end{gathered}
```
```math
\begin{gathered}
RS = P + R\\
\widetilde{RS} = \tilde{P} + R + e_{2}\\
= P + e_{1} + R + e_{2}\\
= RS + e_{1} + e_{2}\\
|e_{2}| \leq I * |\tilde{P} + R|\\
= I * |P + e_{1} + R|\\
\approx I * |P + R|\\
= I * |RS|
\end{gathered}
```
```math
\begin{gathered}
Z = RS * \gamma\\
\tilde{Z} = \widetilde{RS} * \gamma + e_{3}\\
= (RS + e_{1} + e_{2}) * \gamma + e_{3}\\
= Z + \gamma * (e_{1} + e_{2}) + e_{3}\\
|e_{3}| \leq I * |\widetilde{RS} * \gamma|\\
= I * |(RS + e_{1} + e_{2}) * \gamma|\\
\approx I * |Z|
\end{gathered}
```
```math
\begin{gathered}
\hat{Z} = \text{bf16}(\tilde{Z}) = \tilde{Z} + e_{4}\\
= Z + \gamma * (e_{1} + e_{2}) + e_{3} + e_{4}\\
|e_{4}| \leq U * |\tilde{Z}|\\
\approx U * |Z|
\end{gathered}
```
```math
\begin{gathered}
D = RS * RS\\
\tilde{D} = \widetilde{RS} * \widetilde{RS} + e_{5}\\
= (RS + e_{1} + e_{2}) * (RS + e_{1} + e_{2}) + e_{5}\\
\approx D + 2 * RS*e_{1} + 2 * RS*e_{2} + e_{5}\\
|e_{5}| \leq I * |\widetilde{RS} * \widetilde{RS}|\\
= I * |(RS + e_{1} + e_{2}) * (RS + e_{1} + e_{2})|\\
\approx I * |D|
\end{gathered}
```
```math
\begin{gathered}
ss = \sum_{k} D_{k}\\
\tilde{ss} = \sum_{k} \tilde{D}_{k} + e_{6}\\
= \sum_{k} (D + 2 * RS*e_{1} + 2 * RS*e_{2} + e_{5})_{k} + e_{6}\\
= \sum_{k} D_{k} + \sum_{k} (2 * RS*e_{1} + 2 * RS*e_{2} + e_{5}) + e_{6}\\
= ss + \sum_{k} (2 * RS*e_{1} + 2 * RS*e_{2} + e_{5}) + e_{6}\\
|e_{6}| \leq 24 * I * |\sum_{k} \tilde{D}_{k}|\\
= 24 * I * |\sum_{k} (D + 2 * RS*e_{1} + 2 * RS*e_{2} + e_{5})_{k}|\\
\approx 24 * I * |\sum_{k} D_{k}|\\
= 24 * I * |ss|\\
= 24 * I * ss\\
\Big|\sum_{k} (e_{5})_{k}\Big| \leq I * \sum_{k} D_{k} = I * ss\\
\Big|\sum_{k} (2 * RS * (e_{1} + e_{2}))_{k}\Big| \lesssim \sqrt{\sum_{k} \big(2 * |RS_{k}| * (|e_{1}| + |e_{2}|)_{k}\big)^{2}}\\
|\tilde{ss} - ss| \lesssim \sqrt{\sum_{k} \big(2 * |RS_{k}| * (|e_{1}| + |e_{2}|)_{k}\big)^{2}} + 25 * I * ss
\end{gathered}
```
