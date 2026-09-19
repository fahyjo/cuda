import torch

from testing.utils import check_magnitude, check_correctness

from _C import test_entrypoint #type: ignore


def test(T: int, d_model: int, K: int, mode: str):
    print(f"Mode: {mode}")
    if mode == "Out":
        print(f"Sequence Length: {T}, Model Dimension: {d_model}")
    else:
        print(f"Sequence Length: {T}, MLP Dimension: {K}, Model Dimension: {d_model}")

    # initialize inputs
    seed = 2024
    X = torch.randn(T, K, generator=torch.Generator(device="cuda").manual_seed(seed), dtype=torch.bfloat16, device="cuda")
    W = torch.randn(K, d_model, generator=torch.Generator(device="cuda").manual_seed(seed + 1), dtype=torch.bfloat16, device="cuda")
    R = torch.randn(T, d_model, generator=torch.Generator(device="cuda").manual_seed(seed + 2), dtype=torch.bfloat16, device="cuda")
    gamma = ((torch.rand(d_model, generator=torch.Generator(device="cuda").manual_seed(seed + 3), dtype=torch.float32, device="cuda")) * 0.06 + 0.02).bfloat16()

    # compute reference / actual
    XW = (X.float() @ W.float()) + R.float()
    Z_reference = (XW * gamma.float()).bfloat16()
    Z_actual = torch.full((T, d_model), float("nan"), dtype=torch.bfloat16, device="cuda")
    ss_reference = (XW**2).reshape(T // 128, 128, d_model // 256, 256).sum(-1).permute(0, 2, 1).reshape(-1)
    ss_actual = torch.full((T * d_model // 256,), float("nan"), dtype=torch.float32, device="cuda")
    test_entrypoint(X, W.T.contiguous(), R, Z_actual, gamma, ss_actual, T, d_model, K)
    torch.cuda.synchronize()

    # validate
    print("\nValidating Z")
    assert not torch.isnan(Z_actual).any(), "kernel out contains NaN"
    check_magnitude(Z_reference, Z_actual)
    check_correctness(Z_reference, Z_actual, True)

    print(f"\nValidating SS")
    assert not torch.isnan(ss_actual).any(), "kernel out contains NaN"
    check_magnitude(ss_reference, ss_actual)
    check_correctness(ss_reference, ss_actual, False)
    print()


if __name__ == "__main__":
    test(8192, 4096, 4096, "Out")
    test(8192, 4096, 16384, "Down")
