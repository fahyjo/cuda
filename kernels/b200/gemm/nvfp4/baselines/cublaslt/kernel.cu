#include <chrono>
#include <iostream>
#include <thread>
#include <cublasLt.h>
#include <cuda_fp4.h>
#include "linalg.cuh"
#include "macros.cuh"
#include "quantize.cuh"
#include "sampler.cuh"
#include "util.cuh"

namespace linalg = bench::linalg;
namespace quantize = bench::quantize;
namespace util = bench::util;

struct CublasLtGemm {
  cublasLtHandle_t handle;
  cublasLtMatmulDesc_t desc;
  cublasLtMatrixLayout_t layoutA, layoutB, layoutC, layoutD;
  cublasLtMatmulPreference_t preference;
  cublasLtMatmulHeuristicResult_t heuristic;
  void* workspace;
  size_t workspaceSize;

  __host__
  void init(uint32_t M, uint32_t N, uint32_t K) {
    // create cublas handle
    CHECK_CUBLAS(cublasLtCreate(&handle));

    // fp32 accumulate
    CHECK_CUBLAS(cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));

    // cublas A in k * n, A.T in n * k
    cublasOperation_t opT = CUBLAS_OP_T;
    CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)));
    CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&layoutA, CUDA_R_4F_E2M1, K, N, K));

    // cublas B in k * m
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
    workspaceSize = 128 * 1024 * 1024;
    CHECK_CUDA(cudaMalloc(&workspace, workspaceSize));
    
    // preference
    CHECK_CUBLAS(cublasLtMatmulPreferenceCreate(&preference));
    CHECK_CUBLAS(cublasLtMatmulPreferenceSetAttribute(preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspaceSize, sizeof(workspaceSize)));

    // dummy scale pointers for heuristic
    void* dummy = workspace;
    CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &dummy, sizeof(dummy)));
    CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &dummy, sizeof(dummy)));

    // run heurisitc
    int num_results = 0;
    CHECK_CUBLAS(cublasLtMatmulAlgoGetHeuristic(handle, desc, layoutA, layoutB, layoutC, layoutD, preference, 1, &heuristic, &num_results));
    assert(num_results != 0);
  }

  __host__
  void run(__nv_fp4x2_e2m1 const* A, __nv_fp4x2_e2m1 const* B,
           __nv_fp8_e4m3 const* SFA, __nv_fp8_e4m3 const* SFB,
           __nv_bfloat16* D,
           float alpha, cudaStream_t stream) {
    const float beta = 0.0f;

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
                                &heuristic.algo, workspace, workspaceSize, stream));
  }

  __host__
  void destroy() {
    CHECK_CUDA(cudaFree(workspace));
    CHECK_CUBLAS(cublasLtMatmulPreferenceDestroy(preference));
    CHECK_CUBLAS(cublasLtMatrixLayoutDestroy(layoutA));
    CHECK_CUBLAS(cublasLtMatrixLayoutDestroy(layoutB));
    CHECK_CUBLAS(cublasLtMatrixLayoutDestroy(layoutC));
    CHECK_CUBLAS(cublasLtMatrixLayoutDestroy(layoutD));
    CHECK_CUBLAS(cublasLtMatmulDescDestroy(desc));
    CHECK_CUBLAS(cublasLtDestroy(handle));
  }
};

__host__
void benchmark(uint32_t M, uint32_t N, uint32_t K) {
  std::cout << "Shape: " << M << " * " << N << " * " << K << std::endl;

  // cooldown between benchmarks
  std::this_thread::sleep_for(std::chrono::milliseconds(500));

  // l2 cache eviction - multiple buffer groups
  int l2_cache_size;
  CHECK_CUDA(cudaDeviceGetAttribute(&l2_cache_size, cudaDevAttrL2CacheSize, 0));
  const uint32_t cache_footprint = (((M + N) * K) >> 1)
                                 + ((M + N) * (K / quantize::nvfp4::BLOCK) * sizeof(__nv_fp8_e4m3))
                                 + (M * N * sizeof(__nv_bfloat16));
  const uint32_t min_cache_footprint = uint32_t(l2_cache_size) * 3;
  const uint32_t buf_count = (cache_footprint > min_cache_footprint) ? 1 : (min_cache_footprint / cache_footprint) + 1;

  // allocate device memory
  std::vector<float*> a_f32_ptrs(buf_count);
  std::vector<float*> b_f32_ptrs(buf_count);
  std::vector<__nv_fp4x2_e2m1*> a_nvfp4_ptrs(buf_count);
  std::vector<__nv_fp4x2_e2m1*> b_nvfp4_ptrs(buf_count);
  std::vector<__nv_fp8_e4m3*> sfa_ptrs(buf_count);
  std::vector<__nv_fp8_e4m3*> sfb_ptrs(buf_count);
  std::vector<__nv_bfloat16*> d_ptrs(buf_count);
  __nv_bfloat16* ref_ptr;

  const size_t size_a = size_t(M) * K;
  const size_t size_b = size_t(N) * K;
  const size_t size_d = size_t(M) * N;
  const size_t size_sfa = size_t(M) * (K / quantize::nvfp4::BLOCK);
  const size_t size_sfb = size_t(N) * (K / quantize::nvfp4::BLOCK);
  for (int i = 0; i < buf_count; i++) {
    CHECK_CUDA(cudaMalloc(&a_f32_ptrs[i], size_a * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&b_f32_ptrs[i], size_b * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&a_nvfp4_ptrs[i], size_a >> 1));
    CHECK_CUDA(cudaMalloc(&b_nvfp4_ptrs[i], size_b >> 1));
    CHECK_CUDA(cudaMalloc(&sfa_ptrs[i], size_sfa * sizeof(__nv_fp8_e4m3)));
    CHECK_CUDA(cudaMalloc(&sfb_ptrs[i], size_sfb * sizeof(__nv_fp8_e4m3)));
    CHECK_CUDA(cudaMalloc(&d_ptrs[i], size_d * sizeof(__nv_bfloat16)));
  }
  CHECK_CUDA(cudaMalloc(&ref_ptr, size_d * sizeof(__nv_bfloat16)));
  std::cout << "Allocated device memory" << std::endl;

  // initialize device memory with random values
  constexpr uint64_t seed = 2024;
  for (int i = 0; i < buf_count; i++) {
    util::fill<float, util::FillMode::UNIFORM>(a_f32_ptrs[i], size_a, seed + i * 100, -1.0f, 1.0f);
    util::fill<float, util::FillMode::UNIFORM>(b_f32_ptrs[i], size_b, seed + i * 100 + 1, -1.0f, 1.0f);
    util::fill<__nv_fp4x2_e2m1, util::FillMode::CONSTANT>(a_nvfp4_ptrs[i], size_a >> 1, 0.0f);
    util::fill<__nv_fp4x2_e2m1, util::FillMode::CONSTANT>(b_nvfp4_ptrs[i], size_b >> 1, 0.0f);
    util::fill<__nv_fp8_e4m3, util::FillMode::CONSTANT>(sfa_ptrs[i], size_sfa, 0.0f);
    util::fill<__nv_fp8_e4m3, util::FillMode::CONSTANT>(sfb_ptrs[i], size_sfb, 0.0f);
    util::fill<__nv_bfloat16, util::FillMode::CONSTANT>(d_ptrs[i], size_d, 0.0f);
  }
  util::fill<__nv_bfloat16, util::FillMode::CONSTANT>(ref_ptr, size_d, 0.0f);
  CHECK_CUDA(cudaDeviceSynchronize());
  std::cout << "Initialized device memory" << std::endl;

  // quantize inputs
  std::vector<float> gs_a(buf_count);
  std::vector<float> gs_b(buf_count);
  for (int i = 0; i < buf_count; i++) {
    gs_a[i] = quantize::nvfp4::quantize(a_f32_ptrs[i], M, K, a_nvfp4_ptrs[i], sfa_ptrs[i]);
    gs_b[i] = quantize::nvfp4::quantize(b_f32_ptrs[i], N, K, b_nvfp4_ptrs[i], sfb_ptrs[i]);
  }
  CHECK_CUDA(cudaDeviceSynchronize());
  std::cout << "Quantized inputs" << std::endl;

  // compute alphas
  std::vector<float> alphas(buf_count);
  for (int i = 0; i < buf_count; i++) {
    alphas[i] = gs_a[i] * gs_b[i];
  }

  // compute reference GEMM on device
  linalg::nvfp4::gemm(a_nvfp4_ptrs[0], b_nvfp4_ptrs[0], sfa_ptrs[0], sfb_ptrs[0], ref_ptr, M, N, K, gs_a[0], gs_b[0]);
  CHECK_CUDA(cudaDeviceSynchronize());
  std::cout << "Computed reference GEMM on device" << std::endl;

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

  // init gemm
  CublasLtGemm gemm;
  gemm.init(M, N, K);

  // iters
  constexpr uint32_t warmup_iters = 10;
  constexpr uint32_t benchmark_iters = 100;

  // capture warmup graph
  CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
  for (int i = 0; i < warmup_iters; i++) {
    int idx = i % buf_count;
    gemm.run(a_nvfp4_ptrs[idx], b_nvfp4_ptrs[idx], sfa_ptrs[idx], sfb_ptrs[idx], d_ptrs[idx], alphas[idx], stream);
  }
  CHECK_CUDA(cudaStreamEndCapture(stream, &warmup_graph));
  CHECK_CUDA(cudaGraphInstantiate(&warmup_exec, warmup_graph, 0));

  // capture benchmark graph
  CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
  for (int i = 0; i < benchmark_iters; i++) {
    int idx = i % buf_count;
    gemm.run(a_nvfp4_ptrs[idx], b_nvfp4_ptrs[idx], sfa_ptrs[idx], sfb_ptrs[idx], d_ptrs[idx], alphas[idx], stream);
  }
  CHECK_CUDA(cudaStreamEndCapture(stream, &benchmark_graph));
  CHECK_CUDA(cudaGraphInstantiate(&benchmark_exec, benchmark_graph, 0));

  // upload graphs
  CHECK_CUDA(cudaGraphUpload(warmup_exec, stream));
  CHECK_CUDA(cudaGraphUpload(benchmark_exec, stream));

  // sample warmup and benchmark windows
  Sampler sampler(0, std::chrono::microseconds(500));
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

  const double runtime_ms = double(ms) / benchmark_iters;
  const double runtime_us = runtime_ms * 1000.0;
  const double runtime_s = runtime_ms / 1000.0;
  const uint64_t flops = uint64_t(2) * M * N * K;
  const double tflops = (double(flops) / 1e12) / runtime_s;

  std::cout << "Average Runtime: " << runtime_us << " us" << std::endl;
  std::cout << "Average Throughput: " << tflops << " TFLOP/s" << std::endl;

  // verify results
  util::check_correctness(d_ptrs[0], ref_ptr, size_d);

  // clean up
  CHECK_CUDA(cudaEventDestroy(start));
  CHECK_CUDA(cudaEventDestroy(stop));
  CHECK_CUDA(cudaGraphExecDestroy(warmup_exec));
  CHECK_CUDA(cudaGraphExecDestroy(benchmark_exec));
  CHECK_CUDA(cudaGraphDestroy(warmup_graph));
  CHECK_CUDA(cudaGraphDestroy(benchmark_graph));
  CHECK_CUDA(cudaStreamDestroy(stream));
  CHECK_CUDA(cudaFree(ref_ptr));
  for (int i = 0; i < buf_count; i++) {
    CHECK_CUDA(cudaFree(a_f32_ptrs[i]));
    CHECK_CUDA(cudaFree(b_f32_ptrs[i]));
    CHECK_CUDA(cudaFree(a_nvfp4_ptrs[i]));
    CHECK_CUDA(cudaFree(b_nvfp4_ptrs[i]));
    CHECK_CUDA(cudaFree(sfa_ptrs[i]));
    CHECK_CUDA(cudaFree(sfb_ptrs[i]));
    CHECK_CUDA(cudaFree(d_ptrs[i]));
  }
  gemm.destroy();
}

__host__
int main() {
  benchmark(1024, 1024, 1024);
  benchmark(2048, 2048, 2048);
  benchmark(4096, 4096, 4096);
  benchmark(8192, 8192, 8192);
  benchmark(16384, 16384, 16384);
}
