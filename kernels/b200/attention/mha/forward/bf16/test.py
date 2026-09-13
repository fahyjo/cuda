import torch

from testing.utils import check_magnitude, check_correctness

from _C import test_entrypoint #type: ignore


def test(T: int, HEAD_DIM: int):
    print(f"Sequence Length: {T}, Head Dim: {HEAD_DIM}")

    # initialize inputs
    seed = 2024
    Q = torch.randn(T, HEAD_DIM, generator=torch.Generator(device="cuda").manual_seed(seed), dtype=torch.bfloat16, device="cuda")
    K = torch.randn(T, HEAD_DIM, generator=torch.Generator(device="cuda").manual_seed(seed + 1), dtype=torch.bfloat16, device="cuda")
    V = torch.randn(HEAD_DIM, T, generator=torch.Generator(device="cuda").manual_seed(seed + 2), dtype=torch.bfloat16, device="cuda")
    scale = 1 / (HEAD_DIM ** 0.5)

    # compute reference / actual
    S = (Q.float() @ K.float().T) * scale
    S.masked_fill_(torch.ones(T, T, dtype=torch.bool, device="cuda").triu(1), float("-inf"))
    P = torch.softmax(S, dim=-1)
    O_reference = (P @ V.float().T).bfloat16()
    O_actual = torch.full((T, HEAD_DIM), float("nan"), dtype=torch.bfloat16, device="cuda")
    test_entrypoint(Q, K, V, O_actual, T)
    torch.cuda.synchronize()

    # validate
    assert not torch.isnan(O_actual).any(), "kernel out contains NaN"
    check_magnitude(O_reference, O_actual)
    check_correctness(O_reference, O_actual, True)


if __name__ == "__main__":
    test(32768, 128)
