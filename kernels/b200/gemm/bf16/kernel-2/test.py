import torch

from _C import test_entrypoint #type: ignore


def bf16_ulp_diff(reference: torch.Tensor, actual: torch.Tensor) -> torch.Tensor:
    reference_int = reference.view(torch.int16).to(torch.int32)
    actual_int = actual.view(torch.int16).to(torch.int32)

    reference_int = torch.where(reference_int < 0, -32768 - reference_int, reference_int)
    actual_int = torch.where(actual_int < 0, -32768 - actual_int, actual_int)

    return (reference_int - actual_int).abs()


def check_correctness(reference: torch.Tensor, actual: torch.Tensor) -> None:
    reference_float = reference.float()
    actual_float = actual.float()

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
    print(f"Rel Error: {rel_error:.6e}\n")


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


def test(M: int, N: int, K: int):
    print(f"Shape: {M} * {N} * {K}")

    # initialize inputs
    seed = 2024
    A = torch.randn(M, K, generator=torch.Generator(device="cuda").manual_seed(seed), dtype=torch.bfloat16, device="cuda")
    B = torch.randn(N, K, generator=torch.Generator(device="cuda").manual_seed(seed + 1), dtype=torch.bfloat16, device="cuda")

    # compute reference / actual
    D_reference = A @ B.T
    D_actual = torch.full((M, N), float("nan"), dtype=torch.bfloat16, device="cuda")
    test_entrypoint(A, B, D_actual, M, N, K)
    torch.cuda.synchronize()

    # validate
    assert not torch.isnan(D_actual).any(), "kernel out contains NaN"
    check_magnitude(D_reference, D_actual)
    check_correctness(D_reference, D_actual)


if __name__ == "__main__":
    # test(1024, 1024, 1024)
    # test(2048, 2048, 2048)
    # test(4096, 4096, 4096)
    test(8192, 8192, 8192)
    # test(16384, 16384, 16384)
