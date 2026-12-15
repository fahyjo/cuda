import math
import torch

from testing.utils import check_correctness

from _C import test_entrypoint #type: ignore

D_HEAD = 128


def to_heads(X: torch.Tensor) -> torch.Tensor:
    B, T, H, D = X.shape
    return X.permute(0, 2, 1, 3).reshape(B * H * T, D)


def test(B: int, T: int, d_model: int, d_kv: int):
    h = d_model // D_HEAD
    h_kv = d_kv // D_HEAD
    gqa_ratio = h // h_kv
    seed = 2024

    print(f"Batch Size: {B}, Sequence Length: {T}, Model Dimension: {d_model}, Head Dimension: {D_HEAD}, Q Heads: {h}, KV Heads: {h_kv}")

    # initialize outputs
    O = torch.full((B, T, h, D_HEAD), float("nan"), dtype=torch.bfloat16, device="cuda")

    # the exact inputs test runs twice, with hot keys every 256 keys and then every 128 keys
    # a hot key raises a row's running max by lambda * 1024 = 130.6 (far past the rescale threshold), so the s tile holding it
    # rescales: o and l are multiplied by ex2(-130.6) and only the hot keys' v survive
    # in the two softmax warpgroup kernel each softmax warpgroup keeps its own normalizer, and a rescale in one warpgroup's
    # s tile must also reach the other warpgroup's normalizer (l_max), and softmax warpgroup 0's normalizer must take the
    # rescale of softmax warpgroup 1's final s tile when the two are combined (l = l0 * f + l1)
    #   hot stride 256: every hot key sits in an even 128-wide s tile, so only softmax warpgroup 0 raises the max; this covers
    #     softmax warpgroup 1's normalizer taking softmax warpgroup 0's rescales (fails without l_max)
    #   hot stride 128: hot keys also sit at the start of odd 128-wide s tiles, so softmax warpgroup 1 raises the max too,
    #     including in its final s tile; this covers the final combine (passes stride 256 but fails here without the f term)
    # 128 keeps the masked-max constraint below for every kernel that runs this test: a key at j % 128 == 0 is the start of a
    # 128-wide s tile, and in the 256-wide s tile kernel it is column 0 of the second p tile, which only cta 1 rows load on the
    # diagonal tile and which is at or below the diagonal for every cta 1 row
    #   random hot keys (each key hot with probability 1 / 16): hot keys also land just past a row's diagonal, inside the
    #     columns that row loads on its diagonal s tile; this covers the causal mask applying before the row max, as a masked
    #     hot score that sets the max underflows every valid p in the row (the constraint below, lifted)
    for hot_keys in ("every 256 keys", "every 128 keys", "random"):
        print(f"\nTest Exact Inputs (hot keys {hot_keys})")

        # initialize inputs so every p is exactly 1 or underflows to (effectively) 0
        # scores (raw q.k, the 1/sqrt(d) scale is folded into the kernel's lambda) are either 0 or 2^10
        #   q row i: ones in the 32 dims of group g(i), or all zeros (g(i) = none)
        #   k row j: 32.0 in the 32 dims of group h(j) (hot), or all zeros (cold)
        #   q.k = 32 * 32 = 1024 when g(i) == h(j), else 0
        # lambda * 1024 is exact (power-of-two multiple), so a score at the row max gives ex2(0) = 1 exactly on both the mufu and
        # polynomial paths, and a score 1024 below the max gives ex2(-130.6): 0 (mufu, ftz) or 2^-100 (polynomial floor)
        # hot keys only sit at s tile starts (j % 256 == 0): the diagonal tile's max includes masked (future) columns, and a masked
        # hot score would underflow every valid p in the row; a tile start is never in the masked part of any row's diagonal tile
        # v integer in [1, 4]: every row sum is >= 1, so 2^-100 terms are absorbed, and integer sums below 2^24 are exact
        # so o_i is the mean of v over the row's hot keys (or over its whole causal prefix if it has none), rounded only by the
        # kernel's approximate reciprocal and the bf16 pack: expect every element within 1 bf16 ulp
        # every (batch, q head) draws its own groups g, and every (batch, kv head) its own hot keys h and values v, so a wrong
        # batch row offset, q head, or gqa kv head mapping reads a different g / h / v and misses the reference
        NUM_GROUPS = 4
        GROUP_DIM = D_HEAD // NUM_GROUPS
        g = torch.randint(-1, NUM_GROUPS, (B, T, h), generator=torch.Generator(device="cuda").manual_seed(seed), device="cuda")
        i = torch.randint(-1, NUM_GROUPS, (B, T, h_kv), generator=torch.Generator(device="cuda").manual_seed(seed + 1), device="cuda")
        if hot_keys == "random":
            hot = torch.rand(T, generator=torch.Generator(device="cuda").manual_seed(seed + 3), device="cuda") < 1 / 16
        else:
            hot = torch.arange(T, device="cuda") % int(hot_keys.split()[1]) == 0
        i[:, ~hot, :] = -1

        dims = torch.arange(D_HEAD, device="cuda") // GROUP_DIM
        Q = ((dims == g[..., None]).float() * 1.0).bfloat16()
        K = ((dims == i[..., None]).float() * 32.0).bfloat16()
        V = torch.randint(1, 5, (B, T, h_kv, D_HEAD), generator=torch.Generator(device="cuda").manual_seed(seed + 2), device="cuda").double()

        # compute reference
        # prefix sums of v over all keys, and over each group's hot keys (exact: integers in fp64)
        O_reference = torch.empty(B, T, h, D_HEAD, dtype=torch.float64, device="cuda")
        V_count_all = torch.arange(1, T + 1, device="cuda", dtype=torch.float64)[:, None]
        rows = torch.arange(T, device="cuda")
        hot_rows = 0
        for b in range(B):
            for kv_head in range(h_kv):
                V_head = V[b, :, kv_head]
                h_head = i[b, :, kv_head]
                V_sum_all = V_head.cumsum(0)
                V_sum_hot = torch.stack([(V_head * (h_head == k)[:, None]).cumsum(0) for k in range(NUM_GROUPS)])
                V_count_hot = torch.stack([(h_head == k).double().cumsum(0) for k in range(NUM_GROUPS)])[:, :, None]
                for q_head in range(kv_head * gqa_ratio, (kv_head + 1) * gqa_ratio):
                    g_head = g[b, :, q_head]
                    g_idx = g_head.clamp(min=0)
                    hot_sum = V_sum_hot[g_idx, rows]
                    hot_count = V_count_hot[g_idx, rows]
                    use_hot = (g_head >= 0)[:, None] & (hot_count > 0)
                    O_reference[b, :, q_head] = torch.where(use_hot, hot_sum / hot_count.clamp(min=1), V_sum_all / V_count_all)
                    hot_rows += int(use_hot[:, 0].sum())
        print(f"rows attending to hot keys: {hot_rows} / {B * T * h}")

        # reset outputs
        O.fill_(float("nan"))

        # compute actual
        test_entrypoint(Q, K, V.bfloat16(), O, B, T, d_model, d_kv)
        torch.cuda.synchronize()

        # check correctness (within 1 bf16 ulp; one ulp of x is at most 2^-7 * |x|)
        check_correctness("O", to_heads(O_reference), to_heads(O), tol=2.0**-7 * to_heads(O_reference).abs())

    print("\nTest Randn Inputs")

    # initialize inputs
    Q = torch.randn(B, T, h, D_HEAD, generator=torch.Generator(device="cuda").manual_seed(seed), dtype=torch.bfloat16, device="cuda")
    K = torch.randn(B, T, h_kv, D_HEAD, generator=torch.Generator(device="cuda").manual_seed(seed + 1), dtype=torch.bfloat16, device="cuda")
    V = torch.randn(B, T, h_kv, D_HEAD, generator=torch.Generator(device="cuda").manual_seed(seed + 2), dtype=torch.bfloat16, device="cuda")
    scale = 1 / (D_HEAD ** 0.5)

    # reset outputs
    O.fill_(float("nan"))

    # compute actual
    test_entrypoint(Q, K, V, O, B, T, d_model, d_kv)
    torch.cuda.synchronize()

    # compute reference and per-element error bounds
    # w_ij = exact softmax weights (fp64), o_i = sum_j w_ij v_j, n_i = i + 1 keys in row i's causal prefix
    # the kernel computes o_i = bf16(fl(sum_j p~_ij v_j) * rcp(l_i)), p~_ij = bf16(p_ij), l_i = fl(sum_j p_ij)
    #   p_ij = ex2(fma(lambda, s_ij, -m_i)), s_ij = fp32 q_i.k_j, m_i the (lazily rescaled) running max
    # errors on each p_ij, relative:
    #   score:    |e_s| <= c * sqrt(D_HEAD) * u * sum_k |q_ik| |k_jk| (probabilistic 128-term dot), scaled by ln2 * lambda
    #   exponent: fma rounding u * |x|, plus the ex2 approximation (polynomial path 1.0e-4 < 2^-13 over its [-0.5, 0.5]
    #             fraction range; mufu path ~2^-22)
    #   p~ only:  bf16 rounding before the p.v mma, <= o; l sums the unrounded p, so this does not cancel in the ratio
    # these differ key to key (in sign and size), so their effect on o_i adds in quadrature:
    #   c * (o + eps_p) * sqrt(sum_j w_ij^2 v_j^2)
    # the long fp32 accumulations (p.v over n_i keys, l over n_i terms) get the probabilistic bound, the short chains
    # (one rescale multiply per s tile, rcp + mul) the deterministic one, all relative to sum_j w_ij |v_j|:
    #   (c * sqrt(n_i) * u + num_s_tiles * u + 3 * u) * sum_j w_ij |v_j|
    # and the final bf16 pack rounds the computed value: + o * (|o_i| + the above)
    u = 2.0**-24
    o = 2.0**-8
    c = 4.0
    LAMBDA = math.log2(math.e) * scale
    RESCALE_THRESHOLD = 8.0
    EPS_EXP = 2.0**-13
    S_TILE = 256
    CHUNK = 1024

    O_reference = torch.empty(B, T, h, D_HEAD, dtype=torch.float64, device="cuda")
    O_bound = torch.empty(B, T, h, D_HEAD, dtype=torch.float64, device="cuda")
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
                masked = torch.arange(T, device="cuda")[None, :] > rows

                S = Q64[r0:r1] @ K64.T
                S_range = S.masked_fill(masked, float("-inf")).amax(1, keepdim=True) - S.masked_fill(masked, float("inf")).amin(1, keepdim=True)
                W = torch.softmax((S * scale).masked_fill(masked, float("-inf")), dim=-1)
                del S, masked

                O_reference[b, r0:r1, q_head] = W @ V64
                W_abs_V = W @ V64.abs()
                W_sq_V_sq = ((W * W) @ (V64 * V64)).sqrt()
                del W

                eps_score = LAMBDA * c * math.sqrt(D_HEAD) * u * q_l1[r0:r1] * k_max
                eps_fma = u * (LAMBDA * S_range + RESCALE_THRESHOLD)
                eps_p = EPS_EXP + math.log(2) * (eps_score + eps_fma)
                n = (rows + 1).double()
                O_bound[b, r0:r1, q_head] = c * (o + eps_p) * W_sq_V_sq + (c * n.sqrt() * u + (T // S_TILE) * u + 3 * u) * W_abs_V

    O_bound = O_bound + o * (O_reference.abs() + O_bound)

    # check correctness
    check_correctness("O", to_heads(O_reference), to_heads(O), tol=to_heads(O_bound))

    print("\nTest Determinism")

    # initialize outputs
    O2 = torch.full_like(O, float("nan"))
    test_entrypoint(Q, K, V, O2, B, T, d_model, d_kv)
    torch.cuda.synchronize()

    # check correctness
    check_correctness("O", to_heads(O), to_heads(O2), tol=0.0)


if __name__ == "__main__":
    test(2, 8192, 4096, 1024)
    test(2, 16384, 4096, 1024)
    test(2, 32768, 4096, 1024)

    # test(2, 8192, 4096, 4096)
    # test(2, 16384, 4096, 4096)
    # test(2, 32768, 4096, 4096)
