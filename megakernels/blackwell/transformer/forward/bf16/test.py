import math
import torch

from testing.utils import check_correctness

from _C import test_entrypoint #type: ignore


HEAD_DIM = 128
ROPE_BASE = 10000.0
QK_NORM_EPS = 1e-6
NORM_EPS = 1e-6
SS_BN = 256    # column tile width of the tile-local, row-wise squared sums
CHUNK = 1024

I = 2.0**-24   # fp32 unit roundoff
U = 2.0**-8    # bf16 unit roundoff
C = 4.0        # standard deviations for the probabilistic (long-chain) bounds


def check_rms_norm(X: torch.Tensor, GAMMA: torch.Tensor, SS: torch.Tensor, Z: torch.Tensor):
    # Z = X * gamma (the row scale is applied after the qkv matmul), SS = row-wise sum of X^2 over each 128 x 256 tile
    rows, d_model = X.shape
    tile_sum = lambda t: t.reshape(rows // 128, 128, d_model // SS_BN, SS_BN).sum(-1).permute(0, 2, 1).reshape(-1)

    X64 = X.double()
    Z_reference = X64 * GAMMA.double()
    SS_reference = tile_sum(X64**2)
    del X64

    Z_bound = (I + U) * Z_reference.abs()   # fp32 gamma multiply + bf16 output
    SS_bound = 25 * I * SS_reference        # all terms positive: 8 fma chain + 1 add2 + 16 stage adds

    # check correctness
    check_correctness("RMS_NORM_Z", Z_reference, Z, tol=Z_bound)
    check_correctness("RMS_NORM_SS", SS_reference, SS, tol=SS_bound)


def check_qkv(X: torch.Tensor, SS: torch.Tensor, WQKV: torch.Tensor, rope: torch.Tensor, QKV_GAMMA_Q: torch.Tensor, QKV_GAMMA_K: torch.Tensor,
              QKV_ROW_SCALE: torch.Tensor, QKV_Z: torch.Tensor, d_model: int, d_kv: int):
    # kernels/b200/fused/qkv_scale_norm_rope/REPORT.md
    rows = X.shape[0]
    H = (d_model + d_kv) // HEAD_DIM
    qk = slice(0, d_model + d_kv)
    v = slice(d_model + d_kv, None)
    even, odd = slice(0, None, 2), slice(1, None, 2)
    F = 20 * I            # lumped fp32 epilogue error: ss chain, rsqrt.approx, m fma, x * inv, * gamma, rope
    ROW_SCALE_E = 11 * I  # row scale relative error: 1/2 * (15 fp32 adds + 1 fma) + rsqrt.approx (2^-22.9)

    # row scale: rsqrt(sum of the d_model / SS_BN tile-local partials / d_model + eps)
    r = torch.rsqrt(SS.double().reshape(rows // 128, d_model // SS_BN, 128).sum(1).reshape(rows) / d_model + NORM_EPS)
    check_correctness("QKV_ROW_SCALE", r, QKV_ROW_SCALE, tol=ROW_SCALE_E * r)
    r = r[:, None]

    X64 = X.double()
    W64 = WQKV.double()
    P = X64 @ W64
    e1_bound = C * math.sqrt(d_model) * I * (X64.abs() @ W64.abs())
    del X64, W64

    # v
    V_reference = P[:, v] * r
    V_bound = r * e1_bound[:, v] + ROW_SCALE_E * V_reference.abs()
    V_bound = V_bound + U * (V_reference.abs() + V_bound)

    # q/k norm (row scale folded into the epsilon, as in the kernel)
    x = P[:, qk].reshape(rows, H, HEAD_DIM)
    e1_x = e1_bound[:, qk].reshape(rows, H, HEAD_DIM)
    g = torch.cat([QKV_GAMMA_Q.double().cuda().expand(d_model // HEAD_DIM, HEAD_DIM), QKV_GAMMA_K.double().cuda().expand(d_kv // HEAD_DIM, HEAD_DIM)])[None]
    del P, e1_bound
    ss_eps = (x**2).sum(-1, keepdim=True) + HEAD_DIM * QK_NORM_EPS / (r * r)[:, :, None]   # ss + d_head * eps / r^2 = d_head * m
    inv = torch.rsqrt(ss_eps / HEAD_DIM)
    Y = x * inv * g
    dY = g.abs() * inv * e1_x + Y.abs() * (x.abs() * e1_x).sum(-1, keepdim=True) / ss_eps
    del x, e1_x, g, ss_eps, inv

    # q/k rope (cos, sin are the table values the kernel reads)
    cos = rope[:, None, :, 0].double()
    sin = rope[:, None, :, 1].double()
    QK_reference = torch.empty_like(Y)
    QK_reference[..., even] = Y[..., even] * cos - Y[..., odd] * sin
    QK_reference[..., odd] = Y[..., even] * sin + Y[..., odd] * cos
    lumped = F * (Y[..., even].abs() + Y[..., odd].abs())
    QK_bound = torch.empty_like(Y)
    QK_bound[..., even] = cos.abs() * dY[..., even] + sin.abs() * dY[..., odd] + lumped
    QK_bound[..., odd] = sin.abs() * dY[..., even] + cos.abs() * dY[..., odd] + lumped
    QK_reference = QK_reference.reshape(rows, d_model + d_kv)
    QK_bound = QK_bound.reshape(rows, d_model + d_kv)
    QK_bound = QK_bound + U * (QK_reference.abs() + QK_bound)
    del Y, dY, lumped, cos, sin

    # check correctness
    check_correctness("QKV_Z[q, k]", QK_reference, QKV_Z[:, qk], tol=QK_bound)
    check_correctness("QKV_Z[v]", V_reference, QKV_Z[:, v], tol=V_bound)


def check_mha(QKV_Z: torch.Tensor, MHA_Z: torch.Tensor, B: int, T: int, d_model: int, d_kv: int):
    # kernels/b200/attention/mha/forward/bf16/REPORT.md (E, R, M there are E_EXP, RCP, MUFU here)
    h = d_model // HEAD_DIM
    h_kv = d_kv // HEAD_DIM
    gqa_ratio = h // h_kv
    Q = QKV_Z[:, :d_model].reshape(B, T, h, HEAD_DIM)
    K = QKV_Z[:, d_model:d_model + d_kv].reshape(B, T, h_kv, HEAD_DIM)
    V = QKV_Z[:, d_model + d_kv:].reshape(B, T, h_kv, HEAD_DIM)

    LAMBDA = (torch.tensor(1.4426950408889634, dtype=torch.float32) / torch.tensor(11.313708498984761, dtype=torch.float32)).item()
    RESCALE_THRESHOLD = 8.0
    E_EXP = 2.0**-13   # ex2 (polynomial path)
    RCP = 2.0**-23     # rcp.approx
    MUFU = 2.0**-22    # ex2.approx (rescale factors)

    O_reference = torch.empty(B, T, h, HEAD_DIM, dtype=torch.float64, device="cuda")
    O_bound = torch.empty(B, T, h, HEAD_DIM, dtype=torch.float64, device="cuda")
    for b in range(B):
        for q_head in range(h):
            kv_head = q_head // gqa_ratio
            Q64 = Q[b, :, q_head].double()
            K64 = K[b, :, kv_head].double()
            V64 = V[b, :, kv_head].double()
            q_l1 = Q64.abs().sum(1, keepdim=True)
            k_max = K64.abs().max()

            for r0 in range(0, T, CHUNK):
                r1 = min(r0 + CHUNK, T)
                rows = torch.arange(r0, r1, device="cuda")[:, None]
                mask = torch.arange(T, device="cuda")[None, :] > rows

                S = Q64[r0:r1] @ K64.T
                e1_bound = C * math.sqrt(HEAD_DIM) * I * q_l1[r0:r1] * k_max

                S_max = S.masked_fill(mask, float("-inf")).amax(1, keepdim=True)
                S_min = S.masked_fill(mask, float("inf")).amin(1, keepdim=True)
                S_range = S_max - S_min

                e2_bound = I * (LAMBDA * S_range).clamp(min=RESCALE_THRESHOLD)
                e3_bound = LAMBDA * e1_bound + e2_bound
                e5_bound = math.log(2) * e3_bound + E_EXP

                # reference softmax with the kernel's fp32 lambda: exp(s * lambda * ln2) = 2^(lambda * s)
                W = torch.softmax((S * (LAMBDA * math.log(2))).masked_fill(mask, float("-inf")), dim=-1)
                del S, mask

                O_ref = W @ V64
                W_abs_V = W @ V64.abs()
                W_sq_V_sq = ((W * W) @ (V64 * V64)).sqrt()
                del W

                O_abs = O_ref.abs()
                n = (rows + 1).double()
                k = LAMBDA * S_range / RESCALE_THRESHOLD

                e5_term = e5_bound * (W_abs_V + O_abs)
                delta2_term = C * U * W_sq_V_sq
                e7_term = C * n.sqrt() * I * W_abs_V
                e9_term = C * n.sqrt() * I * O_abs
                delta3_delta4_term = (RCP + I) * O_abs
                e8_term = k * (MUFU + I) * W_abs_V + (k * MUFU + 2 * I) * O_abs
                O_tilde_bound = e5_term + delta2_term + e7_term + e9_term + delta3_delta4_term + e8_term

                O_reference[b, r0:r1, q_head] = O_ref
                O_bound[b, r0:r1, q_head] = O_tilde_bound + U * (O_abs + O_tilde_bound)

    # check correctness
    check_correctness("MHA_Z", O_reference, MHA_Z, tol=O_bound)


def check_residual_norm(X: torch.Tensor, W: torch.Tensor, R: torch.Tensor, GAMMA: torch.Tensor,
                        RS: torch.Tensor, SS: torch.Tensor, Z: torch.Tensor, K: int, names: tuple):
    # kernels/b200/fused/out_down_residual_norm/double/REPORT.md (out: K = d_model, down: K = d_mlp)
    # RS = X @ W + R, Z = RS * gamma, SS = row-wise sum of RS^2 over each 128 x 256 tile
    rows, d_model = R.shape
    tile_sum = lambda t: t.reshape(rows // 128, 128, d_model // 256, 256).sum(-1).permute(0, 2, 1).reshape(-1)

    X64 = X.double()
    W64 = W.double()
    RS_reference = X64 @ W64 + R.double()
    Z_reference = RS_reference * GAMMA.double()
    SS_reference = tile_sum(RS_reference**2)

    e1_bound = C * math.sqrt(K) * I * (X64.abs() @ W64.abs())   # matmul accumulation
    e2_bound = I * RS_reference.abs()                           # residual add
    del X64, W64
    RS_bound = e1_bound + e2_bound
    Z_bound = GAMMA.double().abs() * RS_bound + (I + U) * Z_reference.abs()     # gamma multiply + bf16 output
    SS_bound = tile_sum((2 * RS_reference.abs() * RS_bound)**2).sqrt() + 25 * I * SS_reference
    del e1_bound, e2_bound

    # check correctness
    RS_name, Z_name, SS_name = names
    check_correctness(RS_name, RS_reference, RS, tol=RS_bound)
    check_correctness(Z_name, Z_reference, Z, tol=Z_bound)
    check_correctness(SS_name, SS_reference, SS, tol=SS_bound)


def check_gate(X: torch.Tensor, SS: torch.Tensor, WG: torch.Tensor, WU: torch.Tensor, GATE_ROW_SCALE: torch.Tensor, GATE_Z: torch.Tensor, d_model: int):
    # kernels/b200/fused/gate_up_scale_swiglu/REPORT.md
    rows = X.shape[0]
    TAU = 2.0**-10.987    # tanh.approx error (ptx isa)
    SWISH_SLOPE = 1.1     # |swish'| <= 1.1
    ROW_SCALE_E = 11 * I  # row scale relative error: 1/2 * (15 fp32 adds + 1 fma) + rsqrt.approx (2^-22.9)

    # row scale: rsqrt(sum of the d_model / SS_BN tile-local partials / d_model + eps)
    r = torch.rsqrt(SS.double().reshape(rows // 128, d_model // SS_BN, 128).sum(1).reshape(rows) / d_model + NORM_EPS)
    check_correctness("GATE_ROW_SCALE", r, GATE_ROW_SCALE, tol=ROW_SCALE_E * r)
    r = r[:, None]

    X64 = X.double()
    P_G = X64 @ WG.double()
    P_U = X64 @ WU.double()
    e1_bound = C * math.sqrt(d_model) * I * (X64.abs() @ WG.double().abs())
    e2_bound = C * math.sqrt(d_model) * I * (X64.abs() @ WU.double().abs())
    del X64

    X_G = P_G * r
    X_U = P_U * r
    del P_G, P_U
    A = torch.nn.functional.silu(X_G)
    Z_reference = A * X_U
    A_bound = SWISH_SLOPE * r * e1_bound + (TAU / 2) * X_G.abs() + SWISH_SLOPE * ROW_SCALE_E * X_G.abs()
    B = X_U.abs() * A_bound + A.abs() * r * e2_bound + ROW_SCALE_E * A.abs() * X_U.abs()
    Z_bound = B + U * (Z_reference.abs() + B)
    del e1_bound, e2_bound, X_G, X_U, A, A_bound, B

    # check correctness
    check_correctness("GATE_Z", Z_reference, GATE_Z, tol=Z_bound)


def check_lm_head(X: torch.Tensor, SS: torch.Tensor, W: torch.Tensor, LM_HEAD_ROW_SCALE: torch.Tensor, LM_HEAD_Z: torch.Tensor, d_model: int):
    # kernels/b200/fused/qkv_scale_norm_rope/REPORT.md (v path: matmul, row scale, bf16)
    rows = X.shape[0]
    d_vocab = W.shape[1]
    ROW_SCALE_E = 11 * I  # row scale relative error: 1/2 * (15 fp32 adds + 1 fma) + rsqrt.approx (2^-22.9)

    # row scale: rsqrt(sum of the d_model / SS_BN tile-local partials / d_model + eps)
    r = torch.rsqrt(SS.double().reshape(rows // 128, d_model // SS_BN, 128).sum(1).reshape(rows) / d_model + NORM_EPS)
    check_correctness("LM_HEAD_ROW_SCALE", r, LM_HEAD_ROW_SCALE, tol=ROW_SCALE_E * r)
    r = r[:, None]
    
    W64 = W.double()
    W64_abs = W64.abs()
    Z_reference = torch.empty(rows, d_vocab, dtype=torch.float32, device="cuda")
    Z_bound = torch.empty(rows, d_vocab, dtype=torch.float32, device="cuda")
    for r0 in range(0, rows, CHUNK):
        r1 = min(r0 + CHUNK, rows)
        X64 = X[r0:r1].double()
        Z_ref = (X64 @ W64) * r[r0:r1]
        e1_bound = C * math.sqrt(d_model) * I * (X64.abs() @ W64_abs)
        bound = r[r0:r1] * e1_bound + ROW_SCALE_E * Z_ref.abs()
        bound = bound + U * (Z_ref.abs() + bound)
        Z_reference[r0:r1] = Z_ref.float()
        Z_bound[r0:r1] = bound.float()
        del X64, Z_ref, e1_bound, bound
    del W64, W64_abs

    # check correctness
    check_correctness("LM_HEAD_Z", Z_reference, LM_HEAD_Z, tol=Z_bound)
    del Z_reference, Z_bound


def test(B: int, T: int, d_model: int, d_kv: int, d_mlp: int, d_vocab: int):
    rows = B * T
    q_heads = d_model // HEAD_DIM
    kv_heads = d_kv // HEAD_DIM
    seed = 2024

    print(f"Batch Size: {B}, Sequence Length: {T}, Model Dimension: {d_model}, Q Heads: {q_heads}, KV Heads: {kv_heads}, MLP Dimension: {d_mlp}, Vocab Size: {d_vocab}")

    N = d_model + 2 * d_kv

    # initialize outputs
    RMS_NORM_SS = torch.full((rows * d_model // SS_BN,), float("nan"), dtype=torch.float32, device="cuda")
    RMS_NORM_Z = torch.full((rows, d_model), float("nan"), dtype=torch.bfloat16, device="cuda")
    QKV_ROW_SCALE = torch.full((rows,), float("nan"), dtype=torch.float32, device="cuda")
    QKV_Z = torch.full((rows, N), float("nan"), dtype=torch.bfloat16, device="cuda")
    MHA_Z = torch.full((B, T, q_heads, HEAD_DIM), float("nan"), dtype=torch.bfloat16, device="cuda")
    OUT_RS = torch.full((rows, d_model), float("nan"), dtype=torch.float32, device="cuda")
    OUT_SS = torch.full((rows * d_model // 256,), float("nan"), dtype=torch.float32, device="cuda")
    OUT_Z = torch.full((rows, d_model), float("nan"), dtype=torch.bfloat16, device="cuda")
    GATE_ROW_SCALE = torch.full((rows,), float("nan"), dtype=torch.float32, device="cuda")
    GATE_Z = torch.full((rows, d_mlp), float("nan"), dtype=torch.bfloat16, device="cuda")
    DOWN_RS = torch.full((rows, d_model), float("nan"), dtype=torch.float32, device="cuda")
    DOWN_SS = torch.full((rows * d_model // 256,), float("nan"), dtype=torch.float32, device="cuda")
    DOWN_Z = torch.full((rows, d_model), float("nan"), dtype=torch.bfloat16, device="cuda")
    LM_HEAD_ROW_SCALE = torch.full((rows,), float("nan"), dtype=torch.float32, device="cuda")
    LM_HEAD_Z = torch.full((rows, d_vocab), float("nan"), dtype=torch.bfloat16, device="cuda")
    outputs = (RMS_NORM_SS, RMS_NORM_Z, QKV_ROW_SCALE, QKV_Z, MHA_Z, OUT_RS, OUT_SS, OUT_Z, GATE_ROW_SCALE, GATE_Z, DOWN_RS, DOWN_SS, DOWN_Z, LM_HEAD_ROW_SCALE, LM_HEAD_Z)
    output_names = ("RMS_NORM_SS", "RMS_NORM_Z", "QKV_ROW_SCALE", "QKV_Z", "MHA_Z", "OUT_RS", "OUT_SS", "OUT_Z", "GATE_ROW_SCALE", "GATE_Z", "DOWN_RS", "DOWN_SS", "DOWN_Z", "LM_HEAD_ROW_SCALE", "LM_HEAD_Z")

    # initialize inputs
    X = torch.randn(rows, d_model, generator=torch.Generator(device="cuda").manual_seed(seed + 2), dtype=torch.float32, device="cuda")
    RMS_NORM_GAMMA = ((torch.rand(d_model, generator=torch.Generator(device="cuda").manual_seed(seed + 6), dtype=torch.float32, device="cuda")) * 0.5 + 0.75).bfloat16()
    WQKV = torch.randn(d_model, N, generator=torch.Generator(device="cuda").manual_seed(seed + 40), dtype=torch.bfloat16, device="cuda")
    QKV_GAMMA_Q = (torch.rand(HEAD_DIM, generator=torch.Generator().manual_seed(seed + 42), dtype=torch.float32) * 0.5 + 0.75).bfloat16().float()
    QKV_GAMMA_K = (torch.rand(HEAD_DIM, generator=torch.Generator().manual_seed(seed + 43), dtype=torch.float32) * 0.5 + 0.75).bfloat16().float()
    WO = torch.randn(d_model, d_model, generator=torch.Generator(device="cuda").manual_seed(seed + 1), dtype=torch.bfloat16, device="cuda")
    OUT_GAMMA = ((torch.rand(d_model, generator=torch.Generator(device="cuda").manual_seed(seed + 3), dtype=torch.float32, device="cuda")) * 0.06 + 0.02).bfloat16()
    WG = torch.randn(d_model, d_mlp, generator=torch.Generator(device="cuda").manual_seed(seed + 4), dtype=torch.bfloat16, device="cuda")
    WU = torch.randn(d_model, d_mlp, generator=torch.Generator(device="cuda").manual_seed(seed + 5), dtype=torch.bfloat16, device="cuda")
    WD = torch.randn(d_mlp, d_model, generator=torch.Generator(device="cuda").manual_seed(seed + 20), dtype=torch.bfloat16, device="cuda")
    DOWN_GAMMA = ((torch.rand(d_model, generator=torch.Generator(device="cuda").manual_seed(seed + 21), dtype=torch.float32, device="cuda")) * 0.06 + 0.02).bfloat16()
    WLM = torch.randn(d_model, d_vocab, generator=torch.Generator(device="cuda").manual_seed(seed + 30), dtype=torch.bfloat16, device="cuda")

    # rope table: [B * T, 64, 2] (cos, sin) pairs of theta = fp32(pos) * fp32(freq), evaluated in fp64 and rounded to fp32
    freq = torch.tensor([math.exp(-math.log(ROPE_BASE) * (2.0 * k) / HEAD_DIM) for k in range(HEAD_DIM // 2)], dtype=torch.float64).float().cuda()
    pos = torch.arange(T, dtype=torch.float32, device="cuda").repeat(B)
    theta = (pos[:, None] * freq[None, :]).double()
    rope = torch.stack([theta.cos(), theta.sin()], dim=-1).float().contiguous()
    del freq, pos, theta

    weights = (WQKV.T.contiguous(), WO.T.contiguous(), WG.T.contiguous(), WU.T.contiguous(), WD.T.contiguous(), WLM.T.contiguous())

    def run(outputs):
        RMS_NORM_SS, RMS_NORM_Z, QKV_ROW_SCALE, QKV_Z, MHA_Z, OUT_RS, OUT_SS, OUT_Z, GATE_ROW_SCALE, GATE_Z, DOWN_RS, DOWN_SS, DOWN_Z, LM_HEAD_ROW_SCALE, LM_HEAD_Z = outputs
        WQKV_T, WO_T, WG_T, WU_T, WD_T, WLM_T = weights
        test_entrypoint(B, T, d_model, d_kv, d_mlp, d_vocab,
                        X,
                        RMS_NORM_GAMMA,
                        RMS_NORM_SS, RMS_NORM_Z,
                        WQKV_T, QKV_GAMMA_Q, QKV_GAMMA_K, rope,
                        QKV_ROW_SCALE, QKV_Z,
                        MHA_Z,
                        WO_T, OUT_GAMMA,
                        OUT_RS, OUT_SS, OUT_Z,
                        WG_T, WU_T,
                        GATE_ROW_SCALE, GATE_Z,
                        WD_T, DOWN_GAMMA,
                        DOWN_RS, DOWN_SS, DOWN_Z,
                        WLM_T,
                        LM_HEAD_ROW_SCALE, LM_HEAD_Z)
        torch.cuda.synchronize()

    print("\nTest Randn Inputs")

    # compute actual
    run(outputs)

    # check correctness
    check_rms_norm(X, RMS_NORM_GAMMA, RMS_NORM_SS, RMS_NORM_Z)
    check_qkv(RMS_NORM_Z, RMS_NORM_SS, WQKV, rope, QKV_GAMMA_Q, QKV_GAMMA_K, QKV_ROW_SCALE, QKV_Z, d_model, d_kv)
    check_mha(QKV_Z, MHA_Z, B, T, d_model, d_kv)
    check_residual_norm(MHA_Z.reshape(rows, d_model), WO, X, OUT_GAMMA, OUT_RS, OUT_SS, OUT_Z, d_model, ("OUT_RS", "OUT_Z", "OUT_SS"))
    check_gate(OUT_Z, OUT_SS, WG, WU, GATE_ROW_SCALE, GATE_Z, d_model)
    check_residual_norm(GATE_Z, WD, OUT_RS, DOWN_GAMMA, DOWN_RS, DOWN_SS, DOWN_Z, d_mlp, ("DOWN_RS", "DOWN_Z", "DOWN_SS"))
    check_lm_head(DOWN_Z, DOWN_SS, WLM, LM_HEAD_ROW_SCALE, LM_HEAD_Z, d_model)

    print("\nTest Determinism")

    # compute actual
    outputs2 = tuple(torch.full_like(output, float("nan")) for output in outputs)
    run(outputs2)

    # check correctness
    for name, output, output2 in zip(output_names, outputs, outputs2):
        check_correctness(name, output, output2, tol=0.0)


if __name__ == "__main__":
    test(2, 8192, 4096, 1024, 16384, 128256)
