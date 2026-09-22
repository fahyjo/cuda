import torch

from testing.utils import check_magnitude, check_correctness

from _C import test_entrypoint #type: ignore


def test(T: int, d_model: int, K: int, mode: str):
    print(f"Mode: {mode}")
    if mode == "Out":
        print(f"Sequence Length: {T}, Model Dimension: {d_model}")
    else:
        print(f"Sequence Length: {T}, Model Dimension: {d_model}, MLP Dimension: {K}")

    # initialize inputs
    seed = 2024
    X = torch.randn(T, K, generator=torch.Generator(device="cuda").manual_seed(seed), dtype=torch.bfloat16, device="cuda")
    W = torch.randn(K, d_model, generator=torch.Generator(device="cuda").manual_seed(seed + 1), dtype=torch.bfloat16, device="cuda")
    R = torch.randn(T, d_model, generator=torch.Generator(device="cuda").manual_seed(seed + 2), dtype=torch.float32, device="cuda")
    GAMMA = ((torch.rand(d_model, generator=torch.Generator(device="cuda").manual_seed(seed + 3), dtype=torch.float32, device="cuda")) * 0.06 + 0.02).bfloat16()

    # initialize outputs
    RS = torch.full((T, d_model), float("nan"), dtype=torch.float32, device="cuda")
    Z = torch.full((T, d_model), float("nan"), dtype=torch.bfloat16, device="cuda")
    SS = torch.full((T * d_model // 256,), float("nan"), dtype=torch.float32, device="cuda")

    # compute reference
    RS_reference = (X.float() @ W.float()) + R.float()
    Z_reference = (RS_reference * GAMMA.float()).bfloat16()
    SS_reference = (RS_reference**2).reshape(T // 128, 128, d_model // 256, 256).sum(-1).permute(0, 2, 1).reshape(-1)

    # compute actual
    test_entrypoint(X, W.T.contiguous(), R, GAMMA, RS, Z, SS, T, d_model, K)
    torch.cuda.synchronize()

    # validate
    print("\nValidating RS")
    assert not torch.isnan(RS).any(), "kernel out contains NaN"
    check_magnitude(RS_reference, RS)
    check_correctness(RS_reference, RS, False)

    print("\nValidating Z")
    assert not torch.isnan(Z).any(), "kernel out contains NaN"
    check_magnitude(Z_reference, Z)
    check_correctness(Z_reference, Z, True)

    print(f"\nValidating SS")
    assert not torch.isnan(SS).any(), "kernel out contains NaN"
    check_magnitude(SS_reference, SS)
    check_correctness(SS_reference, SS, False)


if __name__ == "__main__":
    test(8192, 4096, 4096, "Out")
    test(8192, 4096, 16384, "Down")
