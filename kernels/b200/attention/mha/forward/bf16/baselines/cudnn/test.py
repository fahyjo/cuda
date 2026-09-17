import torch

from testing.utils import check_magnitude, check_correctness

from _C import test_entrypoint #type: ignore


def test(B: int, T: int, h: int, hd: int):
    print(f"Batch Size: {B}, Sequence Length: {T}, head count: {h}, head dimension: {hd}")

    # initialize inputs
    seed = 2024
    Q = torch.randn(B, T, h, hd, generator=torch.Generator(device="cuda").manual_seed(seed), dtype=torch.bfloat16, device="cuda").transpose(1, 2)
    K = torch.randn(B, T, h, hd, generator=torch.Generator(device="cuda").manual_seed(seed + 1), dtype=torch.bfloat16, device="cuda").transpose(1, 2)
    V = torch.randn(B, T, h, hd, generator=torch.Generator(device="cuda").manual_seed(seed + 2), dtype=torch.bfloat16, device="cuda").transpose(1, 2)
    scale = 1 / (hd ** 0.5)

    # compute reference / actual
    S = (Q.float() @ K.float().transpose(-2, -1)) * scale
    S.masked_fill_(torch.ones(T, T, dtype=torch.bool, device="cuda").triu(1), float("-inf"))
    P = torch.softmax(S, dim=-1)
    O_reference = (P @ V.float()).bfloat16()
    O_actual = torch.full((B, T, h, hd), float("nan"), dtype=torch.bfloat16, device="cuda").transpose(1, 2)
    test_entrypoint(Q, K, V, O_actual, B, T, h, hd)
    torch.cuda.synchronize()

    # validate
    assert not torch.isnan(O_actual).any(), "kernel out contains NaN"
    check_magnitude(O_reference, O_actual)
    check_correctness(O_reference, O_actual, True)


if __name__ == "__main__":
    test(1, 32768, 1, 128)
