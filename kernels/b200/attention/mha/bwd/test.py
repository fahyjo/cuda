import math
import torch

from testing.utils import check_correctness

from _C import test_entrypoint #type: ignore


HEAD_DIM = 128
CHUNK = 1024
SCALE = 1 / (HEAD_DIM ** 0.5)
GAMMA = math.log2(math.e)
LAMBDA = GAMMA * SCALE


def test(B: int, T: int, d_model: int, d_kv: int):
    h = d_model // HEAD_DIM
    h_kv = d_kv // HEAD_DIM
    gqa_ratio = h // h_kv
    seed = 2024

    print(f"Batch Size: {B}, Sequence Length: {T}, Model Dimension: {d_model}, Head Dimension: {HEAD_DIM}, Q Heads: {h}, KV Heads: {h_kv}")

    # initialize outputs
    dQ = torch.full((B, T, h, HEAD_DIM), float("nan"), dtype=torch.float32, device="cuda")
    dK = torch.full((B, T, h_kv, HEAD_DIM), float("nan"), dtype=torch.float32, device="cuda")
    dV = torch.full((B, T, h_kv, HEAD_DIM), float("nan"), dtype=torch.float32, device="cuda")

    # initialize inputs
    Q = torch.randn(B, T, h, HEAD_DIM, generator=torch.Generator(device="cuda").manual_seed(seed), dtype=torch.bfloat16, device="cuda")
    K = torch.randn(B, T, h_kv, HEAD_DIM, generator=torch.Generator(device="cuda").manual_seed(seed + 1), dtype=torch.bfloat16, device="cuda")
    V = torch.randn(B, T, h_kv, HEAD_DIM, generator=torch.Generator(device="cuda").manual_seed(seed + 2), dtype=torch.bfloat16, device="cuda")
    O = torch.full((B, T, h, HEAD_DIM), float("nan"), dtype=torch.bfloat16, device="cuda")
    dO = torch.randn(B, T, h, HEAD_DIM, generator=torch.Generator(device="cuda").manual_seed(seed + 3), dtype=torch.bfloat16, device="cuda")
    lse = torch.full((B, h, T, 1), float("nan"), dtype=torch.float32, device="cuda")
    delta = torch.full((B, h, T, 1), float("nan"), dtype=torch.float32, device="cuda")

    # compute O + lse + delta
    for b in range(B):
        for q_head in range(h):
            kv_head = q_head // gqa_ratio
            Q64 = Q[b, :, q_head].double()
            K64 = K[b, :, kv_head].double()
            V64 = V[b, :, kv_head].double()

            for r0 in range(0, T, CHUNK):
                r1 = min(r0 + CHUNK, T)
                rows = torch.arange(r0, r1, device="cuda")[:, None]
                mask = torch.arange(T, device="cuda")[None, :] > rows

                S = (Q64[r0:r1] @ K64.T * SCALE).masked_fill(mask, float("-inf"))
                lse[b, q_head, r0:r1, 0] = torch.logsumexp(S, dim=-1)
                P = torch.softmax(S, dim=-1)
                del S, mask

                O[b, r0:r1, q_head] = P @ V64
                del P

    delta[..., 0] = (dO.float() * O.float()).sum(dim=-1).transpose(1, 2)

    # compute reference
    dQ_reference = torch.zeros(B, T, h, HEAD_DIM, dtype=torch.float64, device="cuda")
    dK_reference = torch.zeros(B, T, h_kv, HEAD_DIM, dtype=torch.float64, device="cuda")
    dV_reference = torch.zeros(B, T, h_kv, HEAD_DIM, dtype=torch.float64, device="cuda")
    for b in range(B):
        for q_head in range(h):
            kv_head = q_head // gqa_ratio
            Q64 = Q[b, :, q_head].double()
            K64 = K[b, :, kv_head].double()
            V64 = V[b, :, kv_head].double()
            dO64 = dO[b, :, q_head].double()

            for r0 in range(0, T, CHUNK):
                r1 = min(r0 + CHUNK, T)
                rows = torch.arange(r0, r1, device="cuda")[:, None]
                mask = torch.arange(T, device="cuda")[None, :] < rows

                S = (((K64[r0:r1] @ Q64.T * LAMBDA)) - (lse[b, q_head].T * GAMMA)).masked_fill(mask, float("-inf"))
                P = torch.exp2(S)
                del S, mask

                dP = V64[r0:r1] @ dO64.T
                dS = P * (dP - delta[b, q_head].T)

                dK_reference[b, r0:r1, kv_head] += SCALE * dS @ Q64
                dV_reference[b, r0:r1, kv_head] += P @ dO64

                dQ_reference[b, :, q_head] += SCALE * dS.T @ K64[r0:r1]
                del P, dP, dS

    # compute actual
    test_entrypoint(Q, K, V, O, dO, lse, delta, dQ, dK, dV, B, T, d_model, d_kv)
    torch.cuda.synchronize()

    print("\nTest Determinism")

    # initialize outputs
    dQ2 = torch.full_like(dQ, float("nan"))
    dK2 = torch.full_like(dK, float("nan"))
    dV2 = torch.full_like(dV, float("nan"))
    test_entrypoint(Q, K, V, O, dO, lse, delta, dQ2, dK2, dV2, B, T, d_model, d_kv)
    torch.cuda.synchronize()

    # check correctness
    check_correctness("dQ", dQ, dQ2, tol=0.0)
    check_correctness("dK", dK, dK2, tol=0.0)
    check_correctness("dV", dV, dV2, tol=0.0)


if __name__ == "__main__":
    test(2, 8192, 4096, 1024)
