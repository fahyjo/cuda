# bf16 Gate/Up Projection + Scale + SwiGLU Report
This fused kernel computes two GEMMs, a row scale, and a SwiGLU. In a transformer block with a RMSNorm pre-norm and a SwiGLU MLP, we can commute the application of the rms row-scale with the Gate/Up projections and compute the whole sequence of operations as a fused GEMM + Epilogue kernel.  

Let's take a look at the actual tensor operations. I will use the following notation:  
$T = \text{sequence length}$  
$d_{model} = \text{model dimension}$  
$d_{mlp} = \text{MLP dimension}$

Given input activation $X \in \mathbb{R}^{T \times d_{model}}$, $\text{kernel}(X)$ computes the following:
```math
\begin{gathered}
X_{G} = (X @ W_{G}) * \text{r} \\
X_{U} = (X @ W_{U}) * \text{r} \\
y = \text{Swish}(X_{G}) \odot X_{U}
\end{gathered}
```
with:
```math
\begin{gathered}
W_{G}, W_{U} \in \mathbb{R}^{d_{model} \times d_{mlp}} \\
\text{r} \in \mathbb{R}^{T} \\
X_{G}, X_{U} \in \mathbb{R}^{T \times d_{mlp}} \\
y \in \mathbb{R}^{T \times d_{mlp}}
\end{gathered}
```

Commuting the application of the row-scale past the Gate/Up projections allows us to avoid moving activation $X$ across the global memory interface just to do a pointwise multiplication.    

Concurrently computing the Gate and Up projections allows us to load activation $X$ from global memory just once for both projections, allows us to avoid storing the Gate and Up projection outputs ($X_{G}, X_{U}$) to global memory, and allows us to avoid loading them again just to apply the gate to the value stream.    

The goal is to minimize HBM traffic by eliminating stand-alone, low arithmetic intensity operations. A fused GEMM + Epilogue kernel allows us to do just that. As long as the epilogue operations are pointwise, they compose cleanly with the standard GEMM Epilogue.

## Test
### Random Inputs Test
With $c = 4$, $I = 2^{-24}$, $U = 2^{-8}$, $\tau = 2^{-10.987}$
```math
\begin{gathered}
P_{G} = X \mathbin{@} W_{G}, \quad P_{U} = X \mathbin{@} W_{U}\\
\tilde{P}_{G} = P_{G} + e_{1}, \quad \tilde{P}_{U} = P_{U} + e_{2}\\
|e_{1}| \leq c * \sqrt{d_{model}} * I * (|X| \mathbin{@} |W_{G}|)\\
|e_{2}| \leq c * \sqrt{d_{model}} * I * (|X| \mathbin{@} |W_{U}|)
\end{gathered}
```
```math
\begin{gathered}
X_{G} = P_{G} * \text{r}, \quad A = \text{Swish}(X_{G}) = \frac{X_{G}}{2} * \Big(1 + \tanh\Big(\frac{X_{G}}{2}\Big)\Big)\\
\tilde{X}_{G} = \tilde{P}_{G} * \text{r} = X_{G} + \text{r} * e_{1}\\
\tilde{t} = \tanh\Big(\frac{\tilde{X}_{G}}{2}\Big) + e_{3}, \quad |e_{3}| \leq \tau\\
\tilde{A} = \frac{\tilde{X}_{G}}{2} * (1 + \tilde{t})\\
= \text{Swish}(\tilde{X}_{G}) + \frac{\tilde{X}_{G}}{2} * e_{3}\\
\approx A + \text{Swish}'(X_{G}) * \text{r} * e_{1} + \frac{X_{G}}{2} * e_{3}\\
|\tilde{A} - A| \leq 1.1 * \text{r} * |e_{1}| + \frac{\tau}{2} * |X_{G}|
\end{gathered}
```
```math
\begin{gathered}
X_{U} = P_{U} * \text{r}\\
\tilde{X}_{U} = \tilde{P}_{U} * \text{r} = X_{U} + \text{r} * e_{2}
\end{gathered}
```
```math
\begin{gathered}
Z = A * X_{U}\\
\tilde{Z} = \tilde{A} * \tilde{X}_{U}\\
= (A + (\tilde{A} - A)) * (X_{U} + \text{r} * e_{2})\\
\approx Z + X_{U} * (\tilde{A} - A) + A * \text{r} * e_{2}\\
|\tilde{Z} - Z| \leq |X_{U}| * |\tilde{A} - A| + |A| * \text{r} * |e_{2}| = B
\end{gathered}
```
```math
\begin{gathered}
\hat{Z} = \text{bf16}(\tilde{Z}) = \tilde{Z} + e_{4}\\
|e_{4}| \leq U * |\tilde{Z}| \leq U * (|Z| + B)\\
|\hat{Z} - Z| \leq |\tilde{Z} - Z| + |e_{4}| \leq B + U * (|Z| + B)
\end{gathered}
```
