#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <iostream>
#include "macros.cuh"
#include "util.cuh"

namespace util = bench::util;

static constexpr uint32_t BM = 128;
static constexpr uint32_t BN = 256;
static constexpr uint32_t BK = 256;
static constexpr uint32_t SF_BLOCK_SIZE = 16;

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

    // n * k row major = k * n col major = must transpose
    cublasOperation_t opT = CUBLAS_OP_T;
    CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)));
    CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&layoutA, CUDA_R_4F_E2M1, K, N, K));

    // m * k row major = k * m col major = no transpose
    cublasOperation_t opN = CUBLAS_OP_N;
    CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)));
    CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&layoutB, CUDA_R_4F_E2M1, K, M, K));

    // cublas D in n * m (col-major) = m * n (row-major)
    CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&layoutC, CUDA_R_16BF, N, M, N));
    CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&layoutD, CUDA_R_16BF, N, M, N));

    // E4M3 scale factors
    cublasLtMatmulMatrixScale_t scale_mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
    CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &scale_mode, sizeof(scale_mode)));
    CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &scale_mode, sizeof(scale_mode)));

    // workspace
    workspace_size = 32 * 1024 * 1024;
    CHECK_CUDA(cudaMalloc(&workspace_ptr, workspace_size));
    
    // preference
    CHECK_CUBLAS(cublasLtMatmulPreferenceCreate(&preference));
    CHECK_CUBLAS(cublasLtMatmulPreferenceSetAttribute(preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_size, sizeof(workspace_size)));

    // dummy scale pointers for heuristic
    void* dummy = workspace_ptr;
    CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &dummy, sizeof(dummy)));
    CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &dummy, sizeof(dummy)));

    // run heurisitc
    int num_results = 0;
    CHECK_CUBLAS(cublasLtMatmulAlgoGetHeuristic(handle, desc, layoutA, layoutB, layoutC, layoutD, preference, 1, &heuristic, &num_results));
    assert(num_results != 0);
  }

  __host__
  void launch(__nv_fp4x2_e2m1 const* A, __nv_fp4x2_e2m1 const* B,
              __nv_fp8_e4m3 const* SFA, __nv_fp8_e4m3 const* SFB,
              __nv_bfloat16* D,
              float alpha, cudaStream_t stream) {
    constexpr float beta = 0.0f;

    // set scale pointers
    CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &SFB, sizeof(SFB)));
    CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &SFA, sizeof(SFA)));

    // launch matmul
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
  assert(M % (2 * BM) == 0);
  assert(N % BN == 0);
  assert(K % BK == 0);
  std::cout << "Shape: " << M << " * " << N << " * " << K << std::endl;

  // cooldown between benchmarks
  std::this_thread::sleep_for(std::chrono::milliseconds(1000));

  // l2 cache eviction - multiple buffer groups
  int l2_cache_size;
  CHECK_CUDA(cudaDeviceGetAttribute(&l2_cache_size, cudaDevAttrL2CacheSize, 0));
  const size_t size_a = size_t(M) * K;
  const size_t size_b = size_t(N) * K;
  const size_t size_sfa = size_t(M) * (K / SF_BLOCK_SIZE);
  const size_t size_sfb = size_t(N) * (K / SF_BLOCK_SIZE);
  const size_t size_d = size_t(M) * N;
  const size_t cache_footprint = (size_a >> 1) + (size_b >> 1)
                               + (size_sfa * sizeof(__nv_fp8_e4m3)) + (size_sfb * sizeof(__nv_fp8_e4m3))
                               + (size_d * sizeof(__nv_bfloat16));
  const size_t min_cache_footprint = size_t(l2_cache_size) * 3;
  const size_t buf_count = (cache_footprint > min_cache_footprint) ? 2 : (min_cache_footprint / cache_footprint) + 1;

  // allocate device memory
  std::vector<uint8_t*> a_ptrs(buf_count);
  std::vector<uint8_t*> b_ptrs(buf_count);

  std::vector<uint8_t*> sfa_ptrs(buf_count);
  std::vector<uint8_t*> sfb_ptrs(buf_count);

  std::vector<__nv_bfloat16*> d_ptrs(buf_count);

  for (size_t i = 0; i < buf_count; i++) {
    CHECK_CUDA(cudaMalloc(&a_ptrs[i], size_a >> 1));
    CHECK_CUDA(cudaMalloc(&b_ptrs[i], size_b >> 1));

    CHECK_CUDA(cudaMalloc(&sfa_ptrs[i], size_sfa * sizeof(__nv_fp8_e4m3)));
    CHECK_CUDA(cudaMalloc(&sfb_ptrs[i], size_sfb * sizeof(__nv_fp8_e4m3)));

    CHECK_CUDA(cudaMalloc(&d_ptrs[i], size_d * sizeof(__nv_bfloat16)));
  }
  std::cout << "Allocated device memory" << std::endl;

  // initialize device memory with random values
  constexpr uint64_t seed = 2024;
  for (size_t i = 0; i < buf_count; i++) {
    util::fill_bytes(a_ptrs[i], size_a >> 1, seed + i * 100, 0x00, 0xFF);
    util::fill_bytes(b_ptrs[i], size_b >> 1, seed + i * 100 + 1, 0x00, 0xFF);

    util::fill_bytes(sfa_ptrs[i], size_sfa, seed + i * 100 + 2, 0x58, 0x7E);
    util::fill_bytes(sfb_ptrs[i], size_sfb, seed + i * 100 + 3, 0x58, 0x7E);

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

  constexpr float alpha = (4.f / 2688.f) * (4.f / 2688.f);

  // capture warmup graph
  CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
  for (size_t i = 0; i < WARMUP_ITERS; i++) {
    size_t idx = i % buf_count;
    gemm.launch(reinterpret_cast<__nv_fp4x2_e2m1 const*>(a_ptrs[idx]), reinterpret_cast<__nv_fp4x2_e2m1 const*>(b_ptrs[idx]),
                reinterpret_cast<__nv_fp8_e4m3 const*>(sfa_ptrs[idx]), reinterpret_cast<__nv_fp8_e4m3 const*>(sfb_ptrs[idx]),
                d_ptrs[idx], alpha, stream);
  }
  CHECK_CUDA(cudaStreamEndCapture(stream, &warmup_graph));
  CHECK_CUDA(cudaGraphInstantiate(&warmup_exec, warmup_graph, 0));

  // capture benchmark graph
  CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
  for (size_t i = 0; i < BENCHMARK_ITERS; i++) {
    size_t idx = i % buf_count;
    gemm.launch(reinterpret_cast<__nv_fp4x2_e2m1 const*>(a_ptrs[idx]), reinterpret_cast<__nv_fp4x2_e2m1 const*>(b_ptrs[idx]),
                reinterpret_cast<__nv_fp8_e4m3 const*>(sfa_ptrs[idx]), reinterpret_cast<__nv_fp8_e4m3 const*>(sfb_ptrs[idx]),
                d_ptrs[idx], alpha, stream);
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
  for (size_t i = 0; i < buf_count; i++) {
    CHECK_CUDA(cudaFree(a_ptrs[i]));
    CHECK_CUDA(cudaFree(b_ptrs[i]));
    CHECK_CUDA(cudaFree(sfa_ptrs[i]));
    CHECK_CUDA(cudaFree(sfb_ptrs[i]));
    CHECK_CUDA(cudaFree(d_ptrs[i]));
  }
  gemm.destroy();
}

__host__
int main() {
  // benchmark<12000, 8000>(1024, 1024, 1024);
  // benchmark<12000, 8000>(2048, 2048, 2048);
  // benchmark<12000, 8000>(4096, 4096, 4096);
  benchmark<12000, 8000>(8192, 8192, 8192);
  // benchmark<12000, 8000>(16384, 16384, 16384);
}

#else

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

__host__
void test(uint8_t* a_ptr, uint8_t* b_ptr, uint8_t* sfa_ptr, uint8_t* sfb_ptr, __nv_bfloat16* d_ptr, float alpha, uint32_t M, uint32_t N, uint32_t K, cudaStream_t stream) {
  // init CublasLtGemm
  CublasLtGemm gemm;
  gemm.init(M, N, K);

  // launch kernel
  gemm.launch(reinterpret_cast<__nv_fp4x2_e2m1 const*>(a_ptr), reinterpret_cast<__nv_fp4x2_e2m1 const*>(b_ptr),
              reinterpret_cast<__nv_fp8_e4m3 const*>(sfa_ptr), reinterpret_cast<__nv_fp8_e4m3 const*>(sfb_ptr),
              d_ptr, alpha, stream);
  CHECK_CUDA(cudaGetLastError());
  CHECK_CUDA(cudaStreamSynchronize(stream));

  // clean up
  gemm.destroy();
}

__host__
void test_entrypoint(const at::Tensor& A, const at::Tensor& B, const at::Tensor& SFA, const at::Tensor& SFB, at::Tensor& D, float alpha, uint32_t M, uint32_t N, uint32_t K) {
  test(A.data_ptr<uint8_t>(),
       B.data_ptr<uint8_t>(),
       reinterpret_cast<uint8_t*>(SFA.data_ptr<at::Float8_e4m3fn>()),
       reinterpret_cast<uint8_t*>(SFB.data_ptr<at::Float8_e4m3fn>()),
       reinterpret_cast<__nv_bfloat16*>(D.data_ptr<at::BFloat16>()),
       alpha, M, N, K, at::cuda::getCurrentCUDAStream());
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("test_entrypoint", &test_entrypoint,
        pybind11::arg("A"), pybind11::arg("B"), pybind11::arg("SFA"), pybind11::arg("SFB"), pybind11::arg("D"),
        pybind11::arg("alpha"), pybind11::arg("M"), pybind11::arg("N"), pybind11::arg("K"));
}

#endif
