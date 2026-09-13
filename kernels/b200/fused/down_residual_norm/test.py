import torch

from testing.utils import check_magnitude, check_correctness

from _C import test_entrypoint #type: ignore


def test(T: int, D: int, I: int):
    print(f"Sequence Length: {T}, Model Dimension: {D}, MLP Intermediate Dimension: {I}")

    # initialize inputs
    seed = 2024
    X = torch.randn(T, I, generator=torch.Generator(device="cuda").manual_seed(seed), dtype=torch.bfloat16, device="cuda")
    WD = torch.randn(D, I, generator=torch.Generator(device="cuda").manual_seed(seed + 1), dtype=torch.bfloat16, device="cuda")
    R = torch.randn(T, D, generator=torch.Generator(device="cuda").manual_seed(seed + 2), dtype=torch.bfloat16, device="cuda")
    gamma = ((torch.rand(D, generator=torch.Generator(device="cuda").manual_seed(seed + 3), dtype=torch.float32, device="cuda")) * 0.06 + 0.02).float()
    

    # compute reference / actual
    XD = (X.float() @ WD.float().T) + R.float()
    Z_reference = (XD * gamma).bfloat16()
    Z_actual = torch.full((T, D), float("nan"), dtype=torch.bfloat16, device="cuda")
    ss_reference = (XD**2).reshape(T // 128, 128, D // 256, 256).sum(-1).permute(0, 2, 1).reshape(-1)
    ss_actual = torch.full((T * D // 256,), float("nan"), dtype=torch.float32, device="cuda")
    test_entrypoint(X, WD, R, Z_actual, gamma, ss_actual, T, D, I)
    torch.cuda.synchronize()

    # validate
    assert not torch.isnan(Z_actual).any(), "kernel out contains NaN"
    check_magnitude(Z_reference, Z_actual)
    check_correctness(Z_reference, Z_actual, True)
    
    assert not torch.isnan(ss_actual).any(), "kernel out contains NaN"
    check_magnitude(ss_reference, ss_actual)
    check_correctness(ss_reference, ss_actual, False)


if __name__ == "__main__":
    test(8192, 8192, 8192)
