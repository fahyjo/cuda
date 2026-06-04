#include <iostream>
#include <vector>
#include <thread>
#include <chrono>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include "macros.cuh"
#include "sampler.cuh"
#include "util.cuh"


static constexpr int WARMUP_ITERS = 10;
static constexpr int BENCHMARK_ITERS = 100;

__host__
void run(
  cublasHandle_t handle,
  __nv_bfloat16 const* A,
  __nv_bfloat16 const* B,
  __nv_bfloat16* D,
  int M, int N, int K) {
    const float alpha = 1.0f;
    const float beta = 0.0f;

    CHECK_CUBLAS(cublasGemmEx(
      handle,
      CUBLAS_OP_T,
      CUBLAS_OP_N,
      N, M, K,
      &alpha,
      B, CUDA_R_16BF, K,
      A, CUDA_R_16BF, K,
      &beta,
      D, CUDA_R_16BF, N,
      CUBLAS_COMPUTE_32F,
      CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

__host__
void benchmark(int M, int N, int K) {
  std::cout << "Shape: " << M << " * " << N << " * " << K << std::endl;

  // cooldown between benchmarks
  std::this_thread::sleep_for(std::chrono::milliseconds(500));

  // l2 cache eviction
  int l2_cache_size;
  CHECK_CUDA(cudaDeviceGetAttribute(&l2_cache_size, cudaDevAttrL2CacheSize, 0));
  const size_t cache_footprint = 2 * (size_t(M) * K + size_t(N) * K + size_t(M) * N);
  const size_t min_cache_footprint = size_t(l2_cache_size) * 3;
  const int buf_count = (cache_footprint > min_cache_footprint) ? 1 : int(min_cache_footprint / cache_footprint) + 1;

  // allocate device memory
  std::vector<__nv_bfloat16*> a_ptrs(buf_count);
  std::vector<__nv_bfloat16*> b_ptrs(buf_count);
  std::vector<__nv_bfloat16*> d_ptrs(buf_count);

  size_t size_a = size_t(M) * K;
  size_t size_b = size_t(N) * K;
  size_t size_d = size_t(M) * N;
  for (int i = 0; i < buf_count; i++) {
    CHECK_CUDA(cudaMalloc(&a_ptrs[i], size_a * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&b_ptrs[i], size_b * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_ptrs[i], size_d * sizeof(__nv_bfloat16)));
  }
  std::cout << "Allocated device memory" << std::endl;

  // initialize device memory with random values
  uint64_t seed = 2024;
  for (int i = 0; i < buf_count; i++) {
    fill<__nv_bfloat16, FillMode::UNIFORM>(a_ptrs[i], size_a, seed + i * 100, -1.0f, 1.0f);
    fill<__nv_bfloat16, FillMode::UNIFORM>(b_ptrs[i], size_b, seed + i * 100 + 1, -1.0f, 1.0f);
    fill<__nv_bfloat16, FillMode::CONSTANT>(d_ptrs[i], size_d, 0.0f);
  }
  CHECK_CUDA(cudaDeviceSynchronize());
  std::cout << "Initialized device memory" << std::endl;

  // create cublas handle
  cublasHandle_t handle;
  CHECK_CUBLAS(cublasCreate(&handle));
  cudaStream_t stream;
  CHECK_CUDA(cudaStreamCreate(&stream));
  CHECK_CUBLAS(cublasSetStream(handle, stream));

  // create cuda events
  cudaEvent_t start, stop;
  CHECK_CUDA(cudaEventCreate(&start));
  CHECK_CUDA(cudaEventCreate(&stop));

  // absorb one-time cuBLAS lazy module loading + algorithm selection outside
  // the sampled/timed windows
  run(handle, a_ptrs[0], b_ptrs[0], d_ptrs[0], M, N, K);
  CHECK_CUDA(cudaStreamSynchronize(stream));

  // sample warmup and benchmark windows
  Sampler sampler(0, std::chrono::microseconds(500));

  // warmup
  sampler.start();
  for (int i = 0; i < WARMUP_ITERS; i++) {
    int idx = i % buf_count;
    run(handle, a_ptrs[idx], b_ptrs[idx], d_ptrs[idx], M, N, K);
  }
  CHECK_CUDA(cudaStreamSynchronize(stream));
  sampler.stop();
  sampler.report("[warmup]");

  // benchmark
  sampler.start();
  CHECK_CUDA(cudaEventRecord(start, stream));
  for (int i = 0; i < BENCHMARK_ITERS; i++) {
    int idx = i % buf_count;
    run(handle, a_ptrs[idx], b_ptrs[idx], d_ptrs[idx], M, N, K);
  }
  CHECK_CUDA(cudaEventRecord(stop, stream));
  CHECK_CUDA(cudaStreamSynchronize(stream));
  sampler.stop();
  sampler.report("[benchmark]");

  // calculate runtime and throughput
  float ms = 0;
  CHECK_CUDA(cudaEventElapsedTime(&ms, start, stop));
  
  double runtime_ms = static_cast<double>(ms) / BENCHMARK_ITERS;
  double runtime_us = runtime_ms * 1000.0;
  double runtime_s = runtime_ms / 1000.0;
  int64_t flops = int64_t(2) * M * N * K;
  double tflops = (double(flops) / 1e12) / runtime_s;

  std::cout << "Average Runtime: " << runtime_us << " us" << std::endl;
  std::cout << "Average Throughput: " << tflops << " TFLOP/s" << std::endl << std::endl;

  // cleanup
  CHECK_CUDA(cudaEventDestroy(start));
  CHECK_CUDA(cudaEventDestroy(stop));
  CHECK_CUDA(cudaStreamDestroy(stream));
  CHECK_CUBLAS(cublasDestroy(handle));
  for (int i = 0; i < buf_count; i++) {
    CHECK_CUDA(cudaFree(a_ptrs[i]));
    CHECK_CUDA(cudaFree(b_ptrs[i]));
    CHECK_CUDA(cudaFree(d_ptrs[i]));
  }
}

__host__
int main() {
  std::cout << "cuBLAS B200 BF16 GEMM Benchmark" << std::endl << std::endl;

  benchmark(1024, 1024, 1024);
  benchmark(1024, 1024, 1024);

  benchmark(2048, 2048, 2048);
  benchmark(2048, 2048, 2048);

  benchmark(4096, 4096, 4096);
  benchmark(4096, 4096, 4096);

  benchmark(8192, 8192, 8192);
  benchmark(8192, 8192, 8192);

  benchmark(16384, 16384, 16384);
  benchmark(16384, 16384, 16384);

  return 0;
}
