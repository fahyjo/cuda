#include <cublasLt.h>
#include <cuda_bf16.h>
#include <iostream>
#include "macros.cuh"
#include "util.cuh"

namespace util = bench::util;

struct CublasLtGemm {
  cublasLtHandle_t handle;
  cublasLtMatmulDesc_t desc;
  cublasLtMatrixLayout_t layoutA, layoutB, layoutC, layoutD;
  cublasLtMatmulPreference_t preference;
  cublasLtMatmulHeuristicResult_t heuristic;
  void* workspace_ptr;
  size_t workspace_size;

  __host__
  void init(uint32_t M, uint32_t N, uint32_t K) {
    // create cublas handle
    CHECK_CUBLAS(cublasLtCreate(&handle));

    // fp32 accumulate
    CHECK_CUBLAS(cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));

    // cublas A in n * k
    cublasOperation_t opT = CUBLAS_OP_N;
    CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)));
    CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&layoutA, CUDA_R_16BF, N, K, N));

    // cublas B in k * m
    cublasOperation_t opN = CUBLAS_OP_N;
    CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)));
    CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&layoutB, CUDA_R_16BF, K, M, K));

    // cublas D in n * m (col-major) = m * n (row-major)
    CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&layoutC, CUDA_R_16BF, N, M, N));
    CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&layoutD, CUDA_R_16BF, N, M, N));

    // workspace
    workspace_size = 32 * 1024 * 1024;
    CHECK_CUDA(cudaMalloc(&workspace_ptr, workspace_size));

    // preference
    CHECK_CUBLAS(cublasLtMatmulPreferenceCreate(&preference));
    CHECK_CUBLAS(cublasLtMatmulPreferenceSetAttribute(preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_size, sizeof(workspace_size)));

    // run heurisitc
    int num_results = 0;
    CHECK_CUBLAS(cublasLtMatmulAlgoGetHeuristic(handle, desc, layoutA, layoutB, layoutC, layoutD, preference, 1, &heuristic, &num_results));
    assert(num_results != 0);
  }

  __host__
  void launch(__nv_bfloat16 const* A, __nv_bfloat16 const* B, __nv_bfloat16* D, cudaStream_t stream) {
    constexpr float alpha = 1.0f;
    constexpr float beta = 0.0f;

    CHECK_CUBLAS(cublasLtMatmul(handle, desc,
                                &alpha,
                                B, layoutA,
                                A, layoutB,
                                &beta,
                                D, layoutC,
                                D, layoutD,
                                &heuristic.algo, workspace_ptr, workspace_size, stream));
  }

  __host__
  void destroy() {
    CHECK_CUDA(cudaFree(workspace_ptr));
    CHECK_CUBLAS(cublasLtMatmulPreferenceDestroy(preference));
    CHECK_CUBLAS(cublasLtMatrixLayoutDestroy(layoutA));
    CHECK_CUBLAS(cublasLtMatrixLayoutDestroy(layoutB));
    CHECK_CUBLAS(cublasLtMatrixLayoutDestroy(layoutC));
    CHECK_CUBLAS(cublasLtMatrixLayoutDestroy(layoutD));
    CHECK_CUBLAS(cublasLtMatmulDescDestroy(desc));
    CHECK_CUBLAS(cublasLtDestroy(handle));
  }
};

#ifndef TEST_COMPILE

#include <chrono>
#include <thread>
#include "sampler.cuh"

template<size_t WARMUP_ITERS, size_t BENCHMARK_ITERS>
__host__ void benchmark(uint32_t M, uint32_t N, uint32_t K) {
  std::cout << "Shape: " << M << " * " << N << " * " << K << std::endl;

  // cooldown between benchmarks
  std::this_thread::sleep_for(std::chrono::milliseconds(1000));

  // l2 cache eviction - multiple buffer groups
  int l2_cache_size;
  CHECK_CUDA(cudaDeviceGetAttribute(&l2_cache_size, cudaDevAttrL2CacheSize, 0));
  const size_t cache_footprint = ((size_t(M) + N) * K * sizeof(__nv_bfloat16)) + (size_t(M) * N * sizeof(__nv_bfloat16));
  const size_t min_cache_footprint = size_t(l2_cache_size) * 3;
  const size_t buf_count = (cache_footprint > min_cache_footprint) ? 2 : (min_cache_footprint / cache_footprint) + 1;

  // allocate device memory
  std::vector<__nv_bfloat16*> a_ptrs(buf_count);
  std::vector<__nv_bfloat16*> b_ptrs(buf_count);
  std::vector<__nv_bfloat16*> d_ptrs(buf_count);

  const size_t size_a = size_t(M) * K;
  const size_t size_b = size_t(N) * K;
  const size_t size_d = size_t(M) * N;
  for (size_t i = 0; i < buf_count; i++) {
    CHECK_CUDA(cudaMalloc(&a_ptrs[i], size_a * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&b_ptrs[i], size_b * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_ptrs[i], size_d * sizeof(__nv_bfloat16)));
  }
  std::cout << "Allocated device memory" << std::endl;

  // initialize device memory with random values
  constexpr uint64_t seed = 2024;
  for (size_t i = 0; i < buf_count; i++) {
    util::fill<__nv_bfloat16, util::FillMode::UNIFORM>(a_ptrs[i], size_a, seed + i * 100, -1.0f, 1.0f);
    util::fill<__nv_bfloat16, util::FillMode::UNIFORM>(b_ptrs[i], size_b, seed + i * 100 + 1, -1.0f, 1.0f);
    util::fill<__nv_bfloat16, util::FillMode::CONSTANT>(d_ptrs[i], size_d, 0.0f);
  }
  CHECK_CUDA(cudaDeviceSynchronize());
  std::cout << "Initialized device memory" << std::endl;

  // create cuda stream
  cudaStream_t stream;
  CHECK_CUDA(cudaStreamCreate(&stream));

  // create cuda graphs
  cudaGraph_t warmup_graph;
  cudaGraph_t benchmark_graph;
  cudaGraphExec_t warmup_exec;
  cudaGraphExec_t benchmark_exec;

  // create cuda events
  cudaEvent_t start, stop;
  CHECK_CUDA(cudaEventCreate(&start));
  CHECK_CUDA(cudaEventCreate(&stop));

  // init CublasLtGemm
  CublasLtGemm gemm;
  gemm.init(M, N, K);

  // capture warmup graph
  CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
  for (size_t i = 0; i < WARMUP_ITERS; i++) {
    size_t idx = i % buf_count;
    gemm.launch(a_ptrs[idx], b_ptrs[idx], d_ptrs[idx], stream);
  }
  CHECK_CUDA(cudaStreamEndCapture(stream, &warmup_graph));
  CHECK_CUDA(cudaGraphInstantiate(&warmup_exec, warmup_graph, 0));

  // capture benchmark graph
  CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
  for (size_t i = 0; i < BENCHMARK_ITERS; i++) {
    size_t idx = i % buf_count;
    gemm.launch(a_ptrs[idx], b_ptrs[idx], d_ptrs[idx], stream);
  }
  CHECK_CUDA(cudaStreamEndCapture(stream, &benchmark_graph));
  CHECK_CUDA(cudaGraphInstantiate(&benchmark_exec, benchmark_graph, 0));

  // upload graphs
  CHECK_CUDA(cudaGraphUpload(warmup_exec, stream));
  CHECK_CUDA(cudaGraphUpload(benchmark_exec, stream));

  // sample warmup and benchmark windows
  Sampler sampler(0, std::chrono::milliseconds(50));
  sampler.start();

  // warmup
  CHECK_CUDA(cudaGraphLaunch(warmup_exec, stream));

  // benchmark
  CHECK_CUDA(cudaEventRecord(start, stream));
  CHECK_CUDA(cudaGraphLaunch(benchmark_exec, stream));
  CHECK_CUDA(cudaEventRecord(stop, stream));
  CHECK_CUDA(cudaStreamSynchronize(stream));

  sampler.stop();
  sampler.report();

  // calculate runtime and throughput
  float ms = 0;
  CHECK_CUDA(cudaEventElapsedTime(&ms, start, stop));

  const double runtime_ms = double(ms) / BENCHMARK_ITERS;
  const double runtime_us = runtime_ms * 1000.0;
  const double runtime_s = runtime_ms / 1000.0;
  const uint64_t flops = uint64_t(2) * M * N * K;
  const double tflops = (double(flops) / 1e12) / runtime_s;

  std::cout << "Average Runtime: " << runtime_us << " us" << std::endl;
  std::cout << "Average Throughput: " << tflops << " TFLOP/s" << std::endl << std::endl;

  // clean up
  CHECK_CUDA(cudaEventDestroy(start));
  CHECK_CUDA(cudaEventDestroy(stop));
  CHECK_CUDA(cudaGraphExecDestroy(warmup_exec));
  CHECK_CUDA(cudaGraphExecDestroy(benchmark_exec));
  CHECK_CUDA(cudaGraphDestroy(warmup_graph));
  CHECK_CUDA(cudaGraphDestroy(benchmark_graph));
  CHECK_CUDA(cudaStreamDestroy(stream));
  for (int i = 0; i < buf_count; i++) {
    CHECK_CUDA(cudaFree(a_ptrs[i]));
    CHECK_CUDA(cudaFree(b_ptrs[i]));
    CHECK_CUDA(cudaFree(d_ptrs[i]));
  }
  gemm.destroy();
}

__host__
int main() {
  benchmark<12000, 8000>(2048, 2048, 2048);
  benchmark<12000, 8000>(4096, 4096, 4096);
  benchmark<3000, 2000>(8192, 8192, 8192);
  benchmark<500, 333>(16384, 16384, 16384);
  benchmark<50, 33>(32768, 32768, 32768);

  benchmark<12000, 8000>(8192, 4096, 4096);
  benchmark<6000, 4000>(16384, 4096, 4096);

  benchmark<3000, 2000>(8192, 4096, 16384);
  benchmark<1500, 1000>(16384, 4096, 16384);

  benchmark<3000, 2000>(8192, 16384, 4096);
  benchmark<1500, 1000>(16384, 16384, 4096);
}

#else

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

__host__
void test(__nv_bfloat16* A, __nv_bfloat16* B, __nv_bfloat16* D, uint32_t M, uint32_t N, uint32_t K, cudaStream_t stream) {
  // init CublasLtGemm
  CublasLtGemm gemm;
  gemm.init(M, N, K);

  // launch kernel
  gemm.launch(A, B, D, stream);
  CHECK_CUDA(cudaGetLastError());
  CHECK_CUDA(cudaStreamSynchronize(stream));

  // clean up
  gemm.destroy();
}

__host__
void test_entrypoint(const at::Tensor& A, const at::Tensor& B, at::Tensor& D, uint32_t M, uint32_t N, uint32_t K) {
  const at::Tensor B_kn = B.t().contiguous();
  test(reinterpret_cast<__nv_bfloat16*>(A.data_ptr<at::BFloat16>()),
       reinterpret_cast<__nv_bfloat16*>(B_kn.data_ptr<at::BFloat16>()),
       reinterpret_cast<__nv_bfloat16*>(D.data_ptr<at::BFloat16>()),
       M, N, K, at::cuda::getCurrentCUDAStream());
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("test_entrypoint", &test_entrypoint,
        pybind11::arg("A"), pybind11::arg("B"), pybind11::arg("D"),
        pybind11::arg("M"), pybind11::arg("N"), pybind11::arg("K"));
}

#endif
