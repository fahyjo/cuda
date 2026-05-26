#include <iostream>
#include <vector>
#include <thread>
#include <chrono>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cuda_bf16.h>

#define CHECK_CUDA(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            std::cerr << "CUDA error in " << __FILE__ << " line " << __LINE__ << ": " << cudaGetErrorString(err) << std::endl; \
            exit(EXIT_FAILURE); \
        } \
    } while(0)

#define CHECK_CUBLAS(call) \
    do { \
        cublasStatus_t status = call; \
        if (status != CUBLAS_STATUS_SUCCESS) { \
            std::cerr << "cuBLAS error in " << __FILE__ << " line " << __LINE__ << ": " << status << std::endl; \
            exit(EXIT_FAILURE); \
        } \
    } while(0)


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

enum class FillMode { CONSTANT, RANDOM };

template <typename T, FillMode mode>
__global__
void fill_kernel(T* data, size_t count, uint64_t seed, float min_val = 0., float max_val = 0.) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        float val;
        if constexpr (mode == FillMode::CONSTANT) {
            val = min_val;
        } else if constexpr (mode == FillMode::RANDOM) {
            // Splitmix64 hash for uniform random bits
            uint64_t x = seed + idx;
            x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
            x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
            x = x ^ (x >> 31);
            // Upper 24 bits to float in [0,1)
            float u = (float)(x >> 40) * (1.0f / 16777216.0f);
            // Scale to [min_val, max_val]
            val = u * (max_val - min_val) + min_val;
        }
        data[idx] = __float2bfloat16_rn(val);
    }
}

template <typename T, FillMode mode>
__host__
static inline void fill(T* data, size_t count, float value) {
    static_assert(mode == FillMode::CONSTANT, "Use fill<T, FillMode::CONSTANT> for constant fill");
    dim3 block(256);
    dim3 grid((count + 255) / 256);
    fill_kernel<T, mode><<<grid, block>>>(data, count, 0, value, 0.0f);
}

template <typename T, FillMode mode>
__host__
static inline void fill(T* data, size_t count, uint64_t seed, float min_val, float max_val) {
    static_assert(mode == FillMode::RANDOM, "Use fill<T, FillMode::RANDOM> for random fill");
    dim3 block(256);
    dim3 grid((count + 255) / 256);
    fill_kernel<T, mode><<<grid, block>>>(data, count, seed, min_val, max_val);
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
  std::vector<nv_bfloat16*> a_ptrs(buf_count);
  std::vector<nv_bfloat16*> b_ptrs(buf_count);
  std::vector<nv_bfloat16*> d_ptrs(buf_count);

  size_t size_a = size_t(M) * K;
  size_t size_b = size_t(N) * K;
  size_t size_d = size_t(M) * N;
  for (int i = 0; i < buf_count; i++) {
    CHECK_CUDA(cudaMalloc(&a_ptrs[i], size_a * sizeof(nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&b_ptrs[i], size_b * sizeof(nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_ptrs[i], size_d * sizeof(nv_bfloat16)));
  }
  std::cout << "Allocated device memory" << std::endl;

  // initialize device memory with random values
  uint64_t seed = 2024;
  for (int i = 0; i < buf_count; i++) {
    fill<nv_bfloat16, FillMode::RANDOM>(a_ptrs[i], size_a, seed + i * 100, -1.0f, 1.0f);
    fill<nv_bfloat16, FillMode::RANDOM>(b_ptrs[i], size_b, seed + i * 100 + 1, -1.0f, 1.0f);
    fill<nv_bfloat16, FillMode::CONSTANT>(d_ptrs[i], size_d, 0.0f);
  }
  CHECK_CUDA(cudaDeviceSynchronize());
  std::cout << "Initialized device memory" << std::endl;

  // create cublas handle
  cublasHandle_t handle;
  CHECK_CUBLAS(cublasCreate(&handle));
  cudaStream_t stream;
  CHECK_CUDA(cudaStreamCreate(&stream));
  CHECK_CUBLAS(cublasSetStream(handle, stream));

  // warmup
  for (int i = 0; i < WARMUP_ITERS; i++) {
    int idx = i % buf_count;
    run(handle, a_ptrs[idx], b_ptrs[idx], d_ptrs[idx], M, N, K);
  }
  CHECK_CUDA(cudaStreamSynchronize(stream));

  // benchmark
  cudaEvent_t start, stop;
  CHECK_CUDA(cudaEventCreate(&start));
  CHECK_CUDA(cudaEventCreate(&stop));

  CHECK_CUDA(cudaEventRecord(start, stream));
  for (int i = 0; i < BENCHMARK_ITERS; i++) {
    int idx = i % buf_count;
    run(handle, a_ptrs[idx], b_ptrs[idx], d_ptrs[idx], M, N, K);
  }
  CHECK_CUDA(cudaEventRecord(stop, stream));
  CHECK_CUDA(cudaStreamSynchronize(stream));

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
