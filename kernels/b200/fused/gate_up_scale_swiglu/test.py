import torch

from testing.utils import check_magnitude, check_correctness

from _C import test_entrypoint #type: ignore


def test(T: int, D: int, I: int):
    print(f"Sequence Length: {T}, Model Dimension: {D}, MLP Intermediate Dimension: {I}")

    # initialize inputs
    seed = 2024
    X = torch.randn(T, D, generator=torch.Generator(device="cuda").manual_seed(seed), dtype=torch.bfloat16, device="cuda")
    WG = torch.randn(I, D, generator=torch.Generator(device="cuda").manual_seed(seed + 1), dtype=torch.bfloat16, device="cuda")
    WU = torch.randn(I, D, generator=torch.Generator(device="cuda").manual_seed(seed + 2), dtype=torch.bfloat16, device="cuda")
    row_scale = ((torch.rand(T, generator=torch.Generator(device="cuda").manual_seed(seed + 3), dtype=torch.float32, device="cuda")) * 0.06 + 0.02).float()

    # compute reference / actual
    X_f = X.float()
    XG = (X_f @ WG.float().T) * row_scale[:, None]
    XU = (X_f @ WU.float().T) * row_scale[:, None]
    Z_reference = (torch.nn.functional.silu(XG) * XU).bfloat16()
    Z_actual = torch.full((T, I), float("nan"), dtype=torch.bfloat16, device="cuda")
    test_entrypoint(X, WG, WU, Z_actual, T, D, I, row_scale)
    torch.cuda.synchronize()

    # validate
    assert not torch.isnan(Z_actual).any(), "kernel out contains NaN"
    check_magnitude(Z_reference, Z_actual)
    check_correctness(Z_reference, Z_actual, True)


if __name__ == "__main__":
    # test(1024, 1024, 1024)
    # test(2048, 2048, 2048)
    # test(4096, 4096, 4096)
    test(8192, 8192, 8192)
    # test(16384, 16384, 16384)
