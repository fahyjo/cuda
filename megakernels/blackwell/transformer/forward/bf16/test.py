import torch

from testing.utils import check_magnitude, check_correctness

from _C import test_entrypoint #type: ignore


def test(T: int, d_model: int, d_mlp: int):
    print(f"Sequence Length: {T}, Model Dimension: {d_model}, MLP Dimension: {d_mlp}")

    # initialize inputs / outputs
    seed = 2024
    X = torch.randn(T, d_model, generator=torch.Generator(device="cuda").manual_seed(seed), dtype=torch.bfloat16, device="cuda")
    WG = torch.randn(d_model, d_mlp, generator=torch.Generator(device="cuda").manual_seed(seed + 1), dtype=torch.bfloat16, device="cuda")
    WU = torch.randn(d_model, d_mlp, generator=torch.Generator(device="cuda").manual_seed(seed + 2), dtype=torch.bfloat16, device="cuda")
    rms = ((torch.rand(T, generator=torch.Generator(device="cuda").manual_seed(seed + 3), dtype=torch.float32, device="cuda")) * 0.06 + 0.02).float()
    WD = torch.randn(d_mlp, d_model, generator=torch.Generator(device="cuda").manual_seed(seed + 4), dtype=torch.bfloat16, device="cuda")
    gamma = ((torch.rand(d_model, generator=torch.Generator(device="cuda").manual_seed(seed + 5), dtype=torch.float32, device="cuda")) * 0.06 + 0.02).bfloat16()
    Z1_actual = torch.full((T, d_mlp), float("nan"), dtype=torch.bfloat16, device="cuda")
    Z2_actual = torch.full((T, d_model), float("nan"), dtype=torch.bfloat16, device="cuda")
    ss_actual = torch.full((T * d_model // 256,), float("nan"), dtype=torch.float32, device="cuda")
    gate_out_ptr = torch.zeros(T // 128, dtype=torch.int32, device="cuda")

    # compute reference
    # Z1 = SwiGLU(rms * X) = silu(rms * (X @ WG)) * (rms * (X @ WU))
    X_f = X.float()
    XG = (X_f @ WG.float()) * rms[:, None]
    XU = (X_f @ WU.float()) * rms[:, None]
    Z1 = (torch.nn.functional.silu(XG) * XU).bfloat16()

    # Z2 = ((Z1 @ WD) + X) * gamma
    # ss = sum(((Z1 @ WD) + X)) ^ 2
    XD = (Z1.float() @ WD.float()) + X_f
    Z2 = (XD * gamma.float()).bfloat16()
    ss_reference = (XD**2).reshape(T // 128, 128, d_model // 256, 256).sum(-1).permute(0, 2, 1).reshape(-1)

    # compute actual
    test_entrypoint(X, WG.T.contiguous(), WU.T.contiguous(), Z1_actual, rms,
                    WD.T.contiguous(), X, Z2_actual, gamma, ss_actual,
                    T, d_model, d_mlp, gate_out_ptr)
    torch.cuda.synchronize()

    # validate
    print("\nValidating Z1")
    assert not torch.isnan(Z1_actual).any(), "kernel out contains NaN"
    check_magnitude(Z1, Z1_actual)
    check_correctness(Z1, Z1_actual, True)

    print("\nValidating Z2")
    assert not torch.isnan(Z2_actual).any(), "kernel out contains NaN"
    check_magnitude(Z2, Z2_actual)
    check_correctness(Z2, Z2_actual, True)

    print("\nValidating SS")
    assert not torch.isnan(ss_actual).any(), "kernel out contains NaN"
    check_magnitude(ss_reference, ss_actual)
    check_correctness(ss_reference, ss_actual, False)


if __name__ == "__main__":
    test(8192, 4096, 16384)
