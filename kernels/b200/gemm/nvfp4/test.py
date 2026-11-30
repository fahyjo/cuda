import torch

from testing.utils import check_correctness

from _C import test_entrypoint #type: ignore


E2M1_MAX, E4M3_MAX = 6.0, 448.0
E2M1_VALS = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.])
E2M1_MIDS = torch.tensor([.25, .75, 1.25, 1.75, 2.5, 3.5, 5.0])


def quantize(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rows, K = x.shape
    x = x.float()
    gs = x.abs().amax() / (E2M1_MAX * E4M3_MAX)
    xb = x.view(rows, K // 16, 16)
    bamax = xb.abs().amax(-1, keepdim=True)
    sf = (bamax / (E2M1_MAX * gs)).clamp(max=E4M3_MAX).to(torch.float8_e4m3fn)
    s = sf.float() * gs
    xs = torch.where(s > 0, xb / s, torch.zeros_like(xb)).clamp(-E2M1_MAX, E2M1_MAX)
    mag = torch.bucketize(xs.abs(), E2M1_MIDS.to(x.device)).to(torch.uint8)
    codes = (mag | ((xs < 0).to(torch.uint8) << 3)).view(rows, K)
    packed = codes[:, 0::2] | (codes[:, 1::2] << 4)
    return packed, sf.squeeze(-1), gs


def dequantize(packed: torch.Tensor, sf: torch.Tensor) -> torch.Tensor:
    rows = packed.shape[0]
    codes = torch.stack([packed & 0xF, packed >> 4], -1).view(rows, -1)
    mag = E2M1_VALS.to(packed.device)[(codes & 7).long()]
    v = torch.where((codes & 8) != 0, -mag, mag)
    return (v.view(rows, -1, 16) * sf.float().unsqueeze(-1)).view(rows, -1)


def sf_swizzle(sf: torch.Tensor) -> torch.Tensor:
    rows, cols = sf.shape
    R, C = -(-rows // 128), -(-cols // 4)
    u = torch.zeros(R * 128, C * 4, dtype=torch.uint8, device=sf.device)
    u[:rows, :cols] = sf.view(torch.uint8)
    u = u.view(R, 128, C, 4).permute(0, 2, 1, 3)
    u = u.reshape(-1, 4, 32, 4).transpose(1, 2).reshape(-1)
    return u.view(torch.float8_e4m3fn)


def test(M: int, N: int, K: int):
    print(f"Shape: {M} * {N} * {K}")

    seed = 2024

    # initialize inputs
    A = torch.randn(M, K, generator=torch.Generator(device="cuda").manual_seed(seed), dtype=torch.bfloat16, device="cuda")
    B = torch.randn(N, K, generator=torch.Generator(device="cuda").manual_seed(seed + 1), dtype=torch.bfloat16, device="cuda")

    A, SFA, GSA = quantize(A)
    B, SFB, GSB = quantize(B)
    alpha = GSA * GSB

    # initialize outputs
    D = torch.full((M, N), float("nan"), dtype=torch.bfloat16, device="cuda")

    print("\nTest cuBLAS")

    # compute reference
    D_reference = (alpha * (dequantize(A, SFA) @ dequantize(B, SFB).T)).to(torch.bfloat16)

    # compute actual
    test_entrypoint(A, B, sf_swizzle(SFA), sf_swizzle(SFB), D, float(alpha), M, N, K)
    torch.cuda.synchronize()

    # check correctness
    check_correctness("D", D_reference, D, tol=0.0)

    print("\nTest Determinism")

    # initialize outputs
    D2 = torch.full_like(D, float("nan"))
    test_entrypoint(A, B, sf_swizzle(SFA), sf_swizzle(SFB), D2, float(alpha), M, N, K)
    torch.cuda.synchronize()

    # check correctness
    check_correctness("D", D, D2, tol=0.0)


if __name__ == "__main__":
    # test(1024, 1024, 1024)
    # test(2048, 2048, 2048)
    # test(4096, 4096, 4096)
    test(8192, 8192, 8192)
    # test(16384, 16384, 16384)
