import math
import torch

from testing.utils import check_correctness

from _C import test_entrypoint #type: ignore


HEAD_DIM = 128
CHUNK = 1024
LAMBDA = (torch.tensor(1.4426950408889634, dtype=torch.float32) / torch.tensor(11.313708498984761, dtype=torch.float32)).item()
RESCALE_THRESHOLD = 8.0
SCALE = 1 / math.sqrt(HEAD_DIM)
U = 2.0**-8
I = 2.0**-24
E = 2.0**-13
R = 2.0**-23
M = 2.0**-22
C = 4.0


def test(B: int, T: int, d_model: int, d_kv: int):
    h = d_model // HEAD_DIM
    h_kv = d_kv // HEAD_DIM
    gqa_ratio = h // h_kv
    seed = 2024

    print(f"Batch Size: {B}, Sequence Length: {T}, Model Dimension: {d_model}, Head Dimension: {HEAD_DIM}, Q Heads: {h}, KV Heads: {h_kv}")

    # initialize outputs
    O = torch.full((B, T, h, HEAD_DIM), float("nan"), dtype=torch.bfloat16, device="cuda")

    # initialize inputs
    Q = torch.randn(B, T, h, HEAD_DIM, generator=torch.Generator(device="cuda").manual_seed(seed), dtype=torch.bfloat16, device="cuda")
    K = torch.randn(B, T, h_kv, HEAD_DIM, generator=torch.Generator(device="cuda").manual_seed(seed + 1), dtype=torch.bfloat16, device="cuda")
    V = torch.randn(B, T, h_kv, HEAD_DIM, generator=torch.Generator(device="cuda").manual_seed(seed + 2), dtype=torch.bfloat16, device="cuda")

    print("\nTest Randn Inputs")

    # compute fp64 reference + per-element error bound
    O_reference = torch.empty(B, T, h, HEAD_DIM, dtype=torch.float64, device="cuda")
    O_bound = torch.empty(B, T, h, HEAD_DIM, dtype=torch.float64, device="cuda")
    for b in range(B):
        for q_head in range(h):
            kv_head = q_head // gqa_ratio
            Q64 = Q[b, :, q_head].double()
            K64 = K[b, :, kv_head].double()
            V64 = V[b, :, kv_head].double()
            q_l1 = Q64.abs().sum(1, keepdim=True)
            k_max = K64.abs().max()

            for r0 in range(0, T, CHUNK):
                r1 = min(r0 + CHUNK, T)
                rows = torch.arange(r0, r1, device="cuda")[:, None]
                mask = torch.arange(T, device="cuda")[None, :] > rows

                S = Q64[r0:r1] @ K64.T
                e1_bound = C * math.sqrt(HEAD_DIM) * I * q_l1[r0:r1] * k_max

                S_max = S.masked_fill(mask, float("-inf")).amax(1, keepdim=True)
                S_min = S.masked_fill(mask, float("inf")).amin(1, keepdim=True)
                S_range = S_max - S_min

                e2_bound = I * (LAMBDA * S_range).clamp(min=RESCALE_THRESHOLD)
                e3_bound = LAMBDA * e1_bound + e2_bound
                e5_bound = math.log(2) * e3_bound + E

                W = torch.softmax((S * (LAMBDA * math.log(2))).masked_fill(mask, float("-inf")), dim=-1)
                del S, mask

                O_ref = W @ V64
                W_abs_V = W @ V64.abs()
                W_sq_V_sq = ((W * W) @ (V64 * V64)).sqrt()
                del W

                O_abs = O_ref.abs()
                n = (rows + 1).double()
                k = LAMBDA * S_range / RESCALE_THRESHOLD

                e5_term = e5_bound * (W_abs_V + O_abs)
                delta2_term = C * U * W_sq_V_sq
                e7_term = C * n.sqrt() * I * W_abs_V
                e9_term = C * n.sqrt() * I * O_abs
                delta3_delta4_term = (R + I) * O_abs
                e8_term = k * (M + I) * W_abs_V + (k * M + 2 * I) * O_abs
                O_tilde_bound = e5_term + delta2_term + e7_term + e9_term + delta3_delta4_term + e8_term

                O_reference[b, r0:r1, q_head] = O_ref
                O_bound[b, r0:r1, q_head] = O_tilde_bound + U * (O_abs + O_tilde_bound)

    # compute actual
    test_entrypoint(Q, K, V, O, B, T, d_model, d_kv)
    torch.cuda.synchronize()

    # check correctness
    check_correctness("O", O_reference, O, tol=O_bound)

    print("\nTest vs Torch")

    # compute torch
    O_torch = torch.empty(B, T, h, HEAD_DIM, dtype=torch.bfloat16, device="cuda")
    for b in range(B):
        for q_head in range(h):
            kv_head = q_head // gqa_ratio
            Qh = Q[b, :, q_head]
            Kh = K[b, :, kv_head].float()
            Vh = V[b, :, kv_head]

            for r0 in range(0, T, CHUNK):
                r1 = min(r0 + CHUNK, T)
                rows = torch.arange(r0, r1, device="cuda")[:, None]
                mask = torch.arange(T, device="cuda")[None, :] > rows

                S = Qh[r0:r1].float() @ Kh.T
                P = torch.softmax((S * SCALE).masked_fill(mask, float("-inf")), dim=-1).bfloat16()
                O_torch[b, r0:r1, q_head] = P @ Vh

    # check correctness
    torch_err = (O_torch.double() - O_reference).abs().max().item()
    print(f"Torch bf16 max error: {torch_err:.6e}")
    check_correctness("O", O_reference, O, tol=2 * torch_err)

    print("\nTest Determinism")

    # initialize outputs
    O2 = torch.full_like(O, float("nan"))
    test_entrypoint(Q, K, V, O2, B, T, d_model, d_kv)
    torch.cuda.synchronize()

    # check correctness
    check_correctness("O", O, O2, tol=0.0)
    

if __name__ == "__main__":
    test(2, 8192, 4096, 1024)
    # test(2, 16384, 4096, 1024)
    # test(2, 32768, 4096, 1024)
