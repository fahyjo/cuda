import torch

from testing.utils import check_correctness

from _C import test_entrypoint #type: ignore


def test(M: int, N: int, K: int):
    print(f"Shape: {M} * {N} * {K}")

    seed = 2024

    # initialize inputs
    A = torch.randn(M, K, generator=torch.Generator(device="cuda").manual_seed(seed), dtype=torch.bfloat16, device="cuda")
    B = torch.randn(K, N, generator=torch.Generator(device="cuda").manual_seed(seed + 1), dtype=torch.bfloat16, device="cuda")

    # initialize outputs
    D = torch.full((M, N), float("nan"), dtype=torch.bfloat16, device="cuda")

    print("\nTest cuBLAS")

    # compute reference
    D_reference = A @ B

    # compute actual
    test_entrypoint(A, B.T.contiguous(), D, M, N, K)
    torch.cuda.synchronize()

    # check correctness
    check_correctness("D", D_reference, D, tol=0.0)

    print("\nTest Determinism")

    # initialize outputs
    D2 = torch.full_like(D, float("nan"))
    test_entrypoint(A, B.T.contiguous(), D2, M, N, K)
    torch.cuda.synchronize()

    # check correctness
    check_correctness("D", D, D2, tol=0.0)


if __name__ == "__main__":
    test(1024, 1024, 1024)
    test(2048, 2048, 2048)
    test(4096, 4096, 4096)
    test(8192, 8192, 8192)
    test(16384, 16384, 16384)
    test(8192, 4096, 4096)
    test(8192, 4096, 16384)
    test(16384, 4096, 4096)
    test(16384, 4096, 16384)
    test(16384, 16384, 4096)
    test(16384, 32768, 4096)
    