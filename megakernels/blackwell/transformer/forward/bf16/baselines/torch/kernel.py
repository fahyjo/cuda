import math
import sys
import time

import torch
import torch.nn.functional as F

from benchmark.sampler import Sampler


HEAD_DIM = 128
ROPE_BASE = 10000.0
NORM_EPS = 1e-6
QK_NORM_EPS = 1e-6

# ~4 s of warmup + benchmark replays ~ 80 samples @ 50 ms, split 2:1
WINDOW_S = 4.0


def rope(t: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # t: [rows, heads, HEAD_DIM] fp32, rotated in (even, odd) pairs; cos / sin: [rows, HEAD_DIM / 2] fp32
    t = t.unflatten(-1, (HEAD_DIM // 2, 2))
    x0, x1 = t[..., 0], t[..., 1]
    c, s = cos[:, None, :], sin[:, None, :]
    return torch.stack((x0 * c - x1 * s, x0 * s + x1 * c), dim=-1).flatten(-2)


def forward(x, wqkv, wo, wg, wu, wd, wlm,
            gamma_attn, gamma_q, gamma_k, gamma_mlp, gamma_final,
            cos, sin,
            B: int, T: int, d_model: int, d_kv: int):
    # fp32 residual stream, fp32 norms and epilogue math, bf16 matmul inputs, fp32 accumulators, bf16 logits
    rows = B * T
    h_q = d_model // HEAD_DIM
    h_kv = d_kv // HEAD_DIM

    # attention block
    a = F.rms_norm(x, (d_model,), gamma_attn, NORM_EPS).bfloat16()
    qkv = torch.mm(a, wqkv.t(), out_dtype=torch.float32)

    q = F.rms_norm(qkv[:, :d_model].unflatten(-1, (h_q, HEAD_DIM)), (HEAD_DIM,), gamma_q, QK_NORM_EPS)
    k = F.rms_norm(qkv[:, d_model:d_model + d_kv].unflatten(-1, (h_kv, HEAD_DIM)), (HEAD_DIM,), gamma_k, QK_NORM_EPS)
    q = rope(q, cos, sin).bfloat16()
    k = rope(k, cos, sin).bfloat16()
    v = qkv[:, d_model + d_kv:].bfloat16()

    q = q.view(B, T, h_q, HEAD_DIM).transpose(1, 2)
    k = k.view(B, T, h_kv, HEAD_DIM).transpose(1, 2)
    v = v.view(B, T, h_kv, HEAD_DIM).transpose(1, 2)
    o = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
    o = o.transpose(1, 2).reshape(rows, d_model)

    h = x + torch.mm(o, wo.t(), out_dtype=torch.float32)

    # mlp block
    m = F.rms_norm(h, (d_model,), gamma_mlp, NORM_EPS).bfloat16()
    g = torch.mm(m, wg.t(), out_dtype=torch.float32)
    u = torch.mm(m, wu.t(), out_dtype=torch.float32)
    s = (F.silu(g) * u).bfloat16()

    h = h + torch.mm(s, wd.t(), out_dtype=torch.float32)

    # final norm and lm head
    f = F.rms_norm(h, (d_model,), gamma_final, NORM_EPS).bfloat16()
    return torch.mm(f, wlm.t())


def flops(B: int, T: int, d_model: int, d_kv: int, d_mlp: int, d_vocab: int) -> int:
    h = d_model // HEAD_DIM
    qkv = 2 * B * T * (d_model + 2 * d_kv) * d_model
    mha = B * h * ((4 * T * T * HEAD_DIM) // 2)
    out = 2 * B * T * d_model * d_model
    gate = 4 * B * T * d_mlp * d_model
    down = 2 * B * T * d_model * d_mlp
    lm_head = 2 * B * T * d_vocab * d_model
    return qkv + mha + out + gate + down + lm_head


def benchmark(mode: str, B: int, T: int, d_model: int, d_kv: int, d_mlp: int, d_vocab: int):
    print(f"Batch Size: {B}, Sequence Length: {T}, Model Dimension: {d_model}, MLP Dimension: {d_mlp}, Vocab Size: {d_vocab}")
    print(f"Torch Mode: {mode}")

    # attention must run on a fused sdpa kernel, never the unfused math fallback
    torch.backends.cuda.enable_math_sdp(False)

    # cooldown between benchmarks
    time.sleep(1.0)

    rows = B * T
    N = d_model + 2 * d_kv

    # l2 cache eviction - multiple buffer groups
    l2_cache_size = torch.cuda.get_device_properties(0).L2_cache_size
    cache_footprint = (rows * d_model * 4) + ((N + d_model + 2 * d_mlp) * d_model * 2) + (d_mlp * d_model * 2) + (d_vocab * d_model * 2) + (rows * d_vocab * 2)
    min_cache_footprint = l2_cache_size * 3
    buf_count = 2 if cache_footprint > min_cache_footprint else (min_cache_footprint // cache_footprint) + 1

    # initialize inputs
    seed = 2024
    gen = torch.Generator(device="cuda")

    def uniform(shape, dtype, lo, hi, s):
        gen.manual_seed(s)
        return (torch.rand(shape, generator=gen, dtype=torch.float32, device="cuda") * (hi - lo) + lo).to(dtype)

    # gammas are bf16 parameters, applied in fp32
    def gamma(n, s):
        return uniform((n,), torch.bfloat16, 0.02, 0.08, s).float()

    # rope table: (cos, sin) of theta = fp32(pos) * fp32(freq), evaluated in fp64 and rounded to fp32
    freq = torch.tensor([math.exp(-math.log(ROPE_BASE) * (2.0 * k) / HEAD_DIM) for k in range(HEAD_DIM // 2)], dtype=torch.float64).float().cuda()
    pos = torch.arange(T, dtype=torch.float32, device="cuda").repeat(B)
    theta = (pos[:, None] * freq[None, :]).double()
    cos, sin = theta.cos().float(), theta.sin().float()
    del freq, pos, theta

    bufs = []
    for i in range(buf_count):
        s = seed + i * 100
        bufs.append((
            uniform((rows, d_model), torch.float32, -1.0, 1.0, s),
            uniform((N, d_model), torch.bfloat16, -1.0, 1.0, s + 1),
            uniform((d_model, d_model), torch.bfloat16, -1.0, 1.0, s + 2),
            uniform((d_mlp, d_model), torch.bfloat16, -1.0, 1.0, s + 3),
            uniform((d_mlp, d_model), torch.bfloat16, -1.0, 1.0, s + 4),
            uniform((d_model, d_mlp), torch.bfloat16, -1.0, 1.0, s + 5),
            uniform((d_vocab, d_model), torch.bfloat16, -1.0, 1.0, s + 6),
            gamma(d_model, s + 7), gamma(HEAD_DIM, s + 8), gamma(HEAD_DIM, s + 9), gamma(d_model, s + 10), gamma(d_model, s + 11),
            cos, sin,
            B, T, d_model, d_kv,
        ))
    torch.cuda.synchronize()
    print("Allocated device memory")
    print("Initialized device memory")

    fn = forward if mode == "eager" else torch.compile(forward, mode="max-autotune-no-cudagraphs")

    # warm up (and compile) on a side stream before graph capture
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for buf in bufs:
            for _ in range(3):
                logits = fn(*buf)
            assert torch.isfinite(logits).all(), "non-finite logits"
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()

    # capture one forward per buffer group
    graphs = []
    for buf in bufs:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            logits = fn(*buf)
        graphs.append((graph, logits))
    torch.cuda.synchronize()

    # size warmup / benchmark replays to the sample window
    start = torch.cuda.Event(enable_timing=True)
    stop = torch.cuda.Event(enable_timing=True)
    start.record()
    for i in range(4):
        graphs[i % buf_count][0].replay()
    stop.record()
    torch.cuda.synchronize()
    replays = max(3, round(WINDOW_S / (start.elapsed_time(stop) * 1e-3 / 4)))
    warmup_iters = (2 * replays) // 3
    benchmark_iters = replays - warmup_iters

    # sample warmup and benchmark windows
    sampler = Sampler(0, 50)
    sampler.start()

    # warmup
    for i in range(warmup_iters):
        graphs[i % buf_count][0].replay()

    # benchmark
    start.record()
    for i in range(benchmark_iters):
        graphs[(warmup_iters + i) % buf_count][0].replay()
    stop.record()
    torch.cuda.synchronize()

    sampler.stop()
    sampler.report()

    # calculate runtime and throughput
    runtime_ms = start.elapsed_time(stop) / benchmark_iters
    runtime_us = runtime_ms * 1000.0
    tflops = (flops(B, T, d_model, d_kv, d_mlp, d_vocab) / 1e12) / (runtime_ms * 1e-3)

    print(f"Average Runtime: {runtime_us:.6g} us")
    print(f"Average Throughput: {tflops:.6g} TFLOP/s")
    print()


if __name__ == "__main__":
    benchmark(sys.argv[1], 2, 8192, 4096, 1024, 16384, 128256)
