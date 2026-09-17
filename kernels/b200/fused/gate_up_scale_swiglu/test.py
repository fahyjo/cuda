import torch

from testing.utils import check_magnitude, check_correctness

from _C import test_entrypoint #type: ignore


def test(T: int, d_model: int, d_mlp: int):
    print(f"Sequence Length: {T}, Model Dimension: {d_model}, MLP Dimension: {d_mlp}")

    # initialize inputs
    seed = 2024
    X = torch.randn(T, d_model, generator=torch.Generator(device="cuda").manual_seed(seed), dtype=torch.bfloat16, device="cuda")
    WG = torch.randn(d_model, d_mlp, generator=torch.Generator(device="cuda").manual_seed(seed + 1), dtype=torch.bfloat16, device="cuda")
    WU = torch.randn(d_model, d_mlp, generator=torch.Generator(device="cuda").manual_seed(seed + 2), dtype=torch.bfloat16, device="cuda")
    row_scale = ((torch.rand(T, generator=torch.Generator(device="cuda").manual_seed(seed + 3), dtype=torch.float32, device="cuda")) * 0.06 + 0.02).float()

    # compute reference / actual
    X_f = X.float()
    XG = (X_f @ WG.float()) * row_scale[:, None]
    XU = (X_f @ WU.float()) * row_scale[:, None]
    Z_reference = (torch.nn.functional.silu(XG) * XU).bfloat16()
    Z_actual = torch.full((T, d_mlp), float("nan"), dtype=torch.bfloat16, device="cuda")
    test_entrypoint(X, WG.T.contiguous(), WU.T.contiguous(), Z_actual, T, d_model, d_mlp, row_scale)
    torch.cuda.synchronize()

    # validate
    assert not torch.isnan(Z_actual).any(), "kernel out contains NaN"
    check_magnitude(Z_reference, Z_actual)
    check_correctness(Z_reference, Z_actual, True)


if __name__ == "__main__":
    # square shapes
    # test(4096, 4096, 4096)
    # test(8192, 8192, 8192)
    # test(16384, 16384, 16384)

    # transformer shape
    test(8192, 4096, 16384)
