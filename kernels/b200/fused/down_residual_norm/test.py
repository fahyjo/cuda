import torch

from _C import test_entrypoint #type: ignore


def bf16_ulp_diff(reference: torch.Tensor, actual: torch.Tensor) -> torch.Tensor:
    reference_int = reference.view(torch.int16).to(torch.int32)
    actual_int = actual.view(torch.int16).to(torch.int32)

    reference_int = torch.where(reference_int < 0, -32768 - reference_int, reference_int)
    actual_int = torch.where(actual_int < 0, -32768 - actual_int, actual_int)

    return (reference_int - actual_int).abs()


def check_correctness(reference: torch.Tensor, actual: torch.Tensor, check_ulp: bool) -> None:
    reference_float = reference.float()
    actual_float = actual.float()

    assert not torch.isnan(actual_float).any(), "kernel out contains NaN"

    diff = (reference_float - actual_float).abs()
    diff_sum = diff.sum()
    diff_count = torch.tensor(diff.numel(), dtype=torch.float64, device=diff.device)
    diff_max = diff.max()
    reference_sum = reference_float.abs().sum()

    error_mean = (diff_sum / diff_count).item()
    error_max = diff_max.item()
    rel_error = (diff_sum / reference_sum).item()

    print(f"Error Mean: {error_mean:.6e}")
    print(f"Error Max: {error_max:.6e}")
    print(f"Rel Error: {rel_error:.6e}")

    if check_ulp:
        ulp = bf16_ulp_diff(reference, actual)
        exact = (ulp == 0).float().mean().item()
        within_one = (ulp <= 1).float().mean().item()

        print(f"Exact: {exact:.6f}")
        print(f"Within 1 ULP: {within_one:.6f}")


def check_magnitude(reference: torch.Tensor, actual: torch.Tensor) -> None:
    reference_float = reference.float()
    actual_float = actual.float()

    actual_mean = actual_float.abs().mean().item()
    ref_mean = reference_float.abs().mean().item()
    actual_max = actual_float.abs().max().item()
    ref_max = reference_float.abs().max().item()

    print(f"Mean: {actual_mean:.6e}")
    print(f"Ref Mean: {ref_mean:.6e}")
    print(f"Max: {actual_max:.6e}")
    print(f"Ref Max: {ref_max:.6e}")


def test(T: int, D: int, I: int):
    print(f"Shape - Tokens: {T}, Model Dimension: {D}, MLP Intermediate Dimension: {I}")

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
    check_magnitude(Z_reference, Z_actual)
    check_correctness(Z_reference, Z_actual, True)
    check_magnitude(ss_reference, ss_actual)
    check_correctness(ss_reference, ss_actual, False)


if __name__ == "__main__":
    test(8192, 8192, 8192)
