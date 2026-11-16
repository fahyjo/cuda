import math
import torch

from testing.utils import check_correctness

from _C import test_entrypoint #type: ignore


HEAD_DIM = 128
CHUNK = 1024
SCALE = 1 / (HEAD_DIM ** 0.5)
GAMMA = math.log2(math.e)
LAMBDA = GAMMA * SCALE
TASK_HEIGHT = 256
U = 2.0**-8
I = 2.0**-24
C = 4.0
GQA_RATIO = 4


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
    delta_bound = (C * math.sqrt(HEAD_DIM) * I * (dO.double().abs() * O.double().abs()).sum(dim=-1)).transpose(1, 2)[..., None]

    print("\nTest Randn Inputs")

    # compute reference + per-element error bound
    dQ_reference = torch.zeros(B, T, h, HEAD_DIM, dtype=torch.float64, device="cuda")
    dK_reference = torch.zeros(B, T, h_kv, HEAD_DIM, dtype=torch.float64, device="cuda")
    dV_reference = torch.zeros(B, T, h_kv, HEAD_DIM, dtype=torch.float64, device="cuda")
    dQ_bound_1 = torch.zeros(B, T, h, HEAD_DIM, dtype=torch.float64, device="cuda")
    dQ_bound_2 = torch.zeros(B, T, h, HEAD_DIM, dtype=torch.float64, device="cuda")
    dQ_bound_3 = torch.zeros(B, T, h, HEAD_DIM, dtype=torch.float64, device="cuda")
    dK_bound_1 = torch.zeros(B, T, h_kv, HEAD_DIM, dtype=torch.float64, device="cuda")
    dK_bound_2 = torch.zeros(B, T, h_kv, HEAD_DIM, dtype=torch.float64, device="cuda")
    dK_bound_3 = torch.zeros(B, T, h_kv, HEAD_DIM, dtype=torch.float64, device="cuda")
    dV_bound_1 = torch.zeros(B, T, h_kv, HEAD_DIM, dtype=torch.float64, device="cuda")
    dV_bound_2 = torch.zeros(B, T, h_kv, HEAD_DIM, dtype=torch.float64, device="cuda")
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

                S_T = (((K64[r0:r1] @ Q64.T * LAMBDA)) - (lse[b, q_head].T * GAMMA)).masked_fill(mask, float("-inf"))
                P_T = torch.exp2(S_T)
                del S_T, mask

                dP_T = V64[r0:r1] @ dO64.T
                dP_T_bound = C * math.sqrt(HEAD_DIM) * I * (V64[r0:r1].abs() @ dO64.T.abs())

                dS_T = P_T * (dP_T - delta[b, q_head].T)
                dS_T_bound = P_T * (dP_T_bound + delta_bound[b, q_head].T)
                del dP_T_bound

                dK_reference[b, r0:r1, kv_head] += SCALE * dS_T @ Q64
                dK_bound_1[b, r0:r1, kv_head] += (SCALE * dS_T).abs() @ Q64.abs()
                dK_bound_2[b, r0:r1, kv_head] += (dS_T_bound * dS_T_bound) @ (Q64 * Q64)
                dK_bound_3[b, r0:r1, kv_head] += (dS_T * dS_T) @ (Q64 * Q64)

                dV_reference[b, r0:r1, kv_head] += P_T @ dO64
                dV_bound_1[b, r0:r1, kv_head] += P_T @ dO64.abs()
                dV_bound_2[b, r0:r1, kv_head] += (P_T * P_T) @ (dO64 * dO64)

                dQ_reference[b, :, q_head] += (SCALE * dS_T).T @ K64[r0:r1]
                dQ_bound_1[b, :, q_head] += (SCALE * dS_T).abs().T @ K64[r0:r1].abs()
                dQ_bound_2[b, :, q_head] += (dS_T_bound * dS_T_bound).T @ (K64[r0:r1] * K64[r0:r1])
                dQ_bound_3[b, :, q_head] += (dS_T * dS_T).T @ (K64[r0:r1] * K64[r0:r1])

                del P_T, dP_T, dS_T, dS_T_bound

    n = (T - torch.arange(T, device="cuda")).double()[None, :, None, None]
    n1 = (torch.arange(T, device="cuda") + 1).double()[None, :, None, None]

    dQ_bound_4 = (T // TASK_HEIGHT) * I * dQ_bound_1
    dQ_bound_1 = C * n1.sqrt() * I * dQ_bound_1
    dQ_bound_2 = SCALE * dQ_bound_2.sqrt()
    dQ_bound_3 = C * U * SCALE * dQ_bound_3.sqrt()
    dQ_bound = dQ_bound_1 + dQ_bound_2 + dQ_bound_3 + dQ_bound_4

    dK_bound_4 = GQA_RATIO * I * dK_bound_1
    dK_bound_1 = C * n.sqrt() * I * dK_bound_1
    dK_bound_2 = SCALE * dK_bound_2.sqrt()
    dK_bound_3 = C * U * SCALE * dK_bound_3.sqrt()
    dK_bound = dK_bound_1 + dK_bound_2 + dK_bound_3 + dK_bound_4

    dV_bound_3 = GQA_RATIO * I * dV_bound_1
    dV_bound_1 = C * n.sqrt() * I * dV_bound_1
    dV_bound_2 = C * U * dV_bound_2.sqrt()
    dV_bound = dV_bound_1 + dV_bound_2 + dV_bound_3

    dQ_bound = dQ_bound + U * (dQ_reference.abs() + dQ_bound)
    dK_bound = dK_bound + U * (dK_reference.abs() + dK_bound)
    dV_bound = dV_bound + U * (dV_reference.abs() + dV_bound)

    # compute actual
    test_entrypoint(Q, K, V, O, dO, lse, delta, dQ, dK, dV, B, T, d_model, d_kv)
    torch.cuda.synchronize()

    # check correctness
    check_correctness("dQ", dQ_reference, dQ.bfloat16(), dQ_bound)
    check_correctness("dK", dK_reference, dK.bfloat16(), dK_bound)
    check_correctness("dV", dV_reference, dV.bfloat16(), dV_bound)

    print("\nTest Determinism")

    # initialize outputs
    dQ2 = torch.full_like(dQ, float("nan"))
    dK2 = torch.full_like(dK, float("nan"))
    dV2 = torch.full_like(dV, float("nan"))
    test_entrypoint(Q, K, V, O, dO, lse, delta, dQ2, dK2, dV2, B, T, d_model, d_kv)
    torch.cuda.synchronize()

    # check correctness
    check_correctness("dQ", dQ.bfloat16(), dQ2.bfloat16(), tol=0.0)
    check_correctness("dK", dK.bfloat16(), dK2.bfloat16(), tol=0.0)
    check_correctness("dV", dV.bfloat16(), dV2.bfloat16(), tol=0.0)


if __name__ == "__main__":
    test(2, 8192, 4096, 1024)
