import torch

from testing.utils import check_magnitude, check_correctness

from _C import test_entrypoint #type: ignore


def test(M: int, N: int, K: int):
    print(f"Shape: {M} * {N} * {K}")

    # initialize inputs
    seed = 2024
    A = torch.randn(M, K, generator=torch.Generator(device="cuda").manual_seed(seed), dtype=torch.bfloat16, device="cuda")
    B = torch.randn(K, N, generator=torch.Generator(device="cuda").manual_seed(seed + 1), dtype=torch.bfloat16, device="cuda")

    # compute reference / actual
    D_reference = A @ B
    D_actual = torch.full((M, N), float("nan"), dtype=torch.bfloat16, device="cuda")
    test_entrypoint(A, B.T.contiguous(), D_actual, M, N, K)
    torch.cuda.synchronize()

    # validate
    assert not torch.isnan(D_actual).any(), "kernel out contains NaN"
    check_magnitude(D_reference, D_actual)
    check_correctness(D_reference, D_actual, True)


if __name__ == "__main__":
    # test(1024, 1024, 1024)
    # test(2048, 2048, 2048)
    # test(4096, 4096, 4096)
    # test(8192, 8192, 8192)
    # test(16384, 16384, 16384)
    test(8192, 4096, 4096)
    test(8192, 4096, 16384)
