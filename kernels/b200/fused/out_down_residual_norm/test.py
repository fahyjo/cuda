import math
import torch

from testing.utils import check_correctness

from _C import test_entrypoint #type: ignore


def test(T: int, d_model: int, K: int, mode: str):
    print(f"Mode: {mode}")
    if mode == "Out":
        print(f"Sequence Length: {T}, Model Dimension: {d_model}")
    else:
        print(f"Sequence Length: {T}, Model Dimension: {d_model}, MLP Dimension: {K}")

    seed = 2024

    # row-wise sum over each 128 x 256 output tile of a T x d_model tensor
    tile_sum = lambda t: t.reshape(T // 128, 128, d_model // 256, 256).sum(-1).permute(0, 2, 1).reshape(-1)

    # initialize outputs
    RS = torch.full((T, d_model), float("nan"), dtype=torch.float32, device="cuda")
    Z = torch.full((T, d_model), float("nan"), dtype=torch.bfloat16, device="cuda")
    SS = torch.full((T * d_model // 256,), float("nan"), dtype=torch.float32, device="cuda")

    print("\nTest Exact Inputs")

    # initialize inputs
    X = torch.randint(-1, 2, (T, K), generator=torch.Generator(device="cuda").manual_seed(seed), device="cuda").bfloat16()
    W = torch.randint(-1, 2, (K, d_model), generator=torch.Generator(device="cuda").manual_seed(seed + 1), device="cuda").bfloat16()
    R = torch.randint(-4, 5, (T, d_model), generator=torch.Generator(device="cuda").manual_seed(seed + 2), device="cuda").float()
    GAMMA = torch.pow(2.0, -torch.randint(4, 7, (d_model,), generator=torch.Generator(device="cuda").manual_seed(seed + 3), device="cuda").float()).bfloat16()

    # compute reference
    RS_reference = (X.double() @ W.double()) + R.double()
    SS_reference = tile_sum(RS_reference**2)
    assert RS_reference.abs().max().item() < 2**24, "RS exceeds 2^24, fp32 accumulation is no longer exact"
    assert SS_reference.max().item() < 2**24, "SS exceeds 2^24, fp32 accumulation is no longer exact"
    Z_reference = (RS_reference.float() * GAMMA.float()).bfloat16()

    # compute actual
    test_entrypoint(X, W.T.contiguous(), R, GAMMA, RS, Z, SS, T, d_model, K)
    torch.cuda.synchronize()

    # check correctness
    check_correctness("RS", RS_reference, RS, tol=0.0)
    check_correctness("Z", Z_reference, Z, tol=0.0)
    check_correctness("SS", SS_reference, SS, tol=0.0)

    print("\nTest Randn Inputs")

    # initialize inputs
    X = torch.randn(T, K, generator=torch.Generator(device="cuda").manual_seed(seed), dtype=torch.bfloat16, device="cuda")
    W = torch.randn(K, d_model, generator=torch.Generator(device="cuda").manual_seed(seed + 1), dtype=torch.bfloat16, device="cuda")
    R = torch.randn(T, d_model, generator=torch.Generator(device="cuda").manual_seed(seed + 2), dtype=torch.float32, device="cuda")
    GAMMA = ((torch.rand(d_model, generator=torch.Generator(device="cuda").manual_seed(seed + 3), dtype=torch.float32, device="cuda")) * 0.06 + 0.02).bfloat16()

    # reset outputs
    RS.fill_(float("nan"))
    Z.fill_(float("nan"))
    SS.fill_(float("nan"))

    # compute reference
    RS_reference = (X.double() @ W.double()) + R.double()
    Z_reference = RS_reference * GAMMA.double()
    SS_reference = tile_sum(RS_reference**2)

    # compute actual
    test_entrypoint(X, W.T.contiguous(), R, GAMMA, RS, Z, SS, T, d_model, K)
    torch.cuda.synchronize()

    # compute per-element error bounds
    u = 2.0**-24
    o = 2.0**-8
    c = 4.0
    D = 25
    gamma = lambda n: n * u / (1 - n * u)
    M = X.abs().double() @ W.abs().double()
    XW_bound = c * math.sqrt(K) * u * M
    RS_bound = (1 + u) * XW_bound + u * RS_reference.abs()
    Z_bound = (1 + u) * (1 + o) * (Z_reference.abs() + RS_bound * GAMMA.double()) - Z_reference.abs()
    SS_bound = (tile_sum((2 * RS_reference.abs() * RS_bound)**2).sqrt()
                + tile_sum(RS_bound**2)
                + gamma(D) * tile_sum((RS_reference.abs() + RS_bound)**2))

    # check correctness
    check_correctness("RS", RS_reference, RS, tol=RS_bound)
    check_correctness("Z", Z_reference, Z, tol=Z_bound)
    check_correctness("SS", SS_reference, SS, tol=SS_bound)

    print("\nTest Determinism")

    # initialize outputs
    RS2 = torch.full_like(RS, float("nan"))
    Z2 = torch.full_like(Z, float("nan"))
    SS2 = torch.full_like(SS, float("nan"))
    test_entrypoint(X, W.T.contiguous(), R, GAMMA, RS2, Z2, SS2, T, d_model, K)
    torch.cuda.synchronize()

    # check correctness
    check_correctness("RS", RS, RS2, tol=0.0)
    check_correctness("Z", Z, Z2, tol=0.0)
    check_correctness("SS", SS, SS2, tol=0.0)


if __name__ == "__main__":
    test(8192, 4096, 4096, "Out")
    test(8192, 4096, 16384, "Down")
    test(16384, 4096, 4096, "Out")
    test(16384, 4096, 16384, "Down")
