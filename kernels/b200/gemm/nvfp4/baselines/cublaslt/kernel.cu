#include <cuda.h>
#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <array>
#include <cassert>
#include <cmath>
#include <iostream>
#include "macros.cuh"
#include "util.cuh"

namespace util = bench::util;

static constexpr uint32_t BM = 128;
static constexpr uint32_t BN = 256;
static constexpr uint32_t BK = 256;
static constexpr uint32_t SF_BLOCK_SIZE = 16;

static constexpr uint32_t CLUSTER_SIZE = 2;
static constexpr uint32_t TASK_M = 512;
static constexpr uint32_t TASK_N = 256;

static constexpr uint32_t SF_TILE_HEIGHT = 128;
static constexpr uint32_t SF_ATOM_SIZE = 512;

__host__ std::array<uint32_t, 2> task_row_split(uint32_t task_grid_m, uint32_t task_grid_n, const uint32_t clusters[2]) {
  const double share = double(task_grid_m) * clusters[0] / (clusters[0] + clusters[1]);

  uint32_t best_rows = 0;
  uint64_t best_waves = UINT64_MAX;
  double best_dist = 0.0;
  for (uint32_t rows = 0; rows <= task_grid_m; rows++) {
    const uint64_t waves_0 = (uint64_t(rows) * task_grid_n + clusters[0] - 1) / clusters[0];
    const uint64_t waves_1 = (uint64_t(task_grid_m - rows) * task_grid_n + clusters[1] - 1) / clusters[1];
    const uint64_t waves = std::max(waves_0, waves_1);
    const double dist = std::fabs(double(rows) - share);
    if (waves < best_waves || (waves == best_waves && dist < best_dist)) {
      best_rows = rows;
      best_waves = waves;
      best_dist = dist;
    }
  }
  return {best_rows, task_grid_m - best_rows};
}

__host__ size_t round_up(size_t bytes, size_t granularity) {
  return (bytes + granularity - 1) / granularity * granularity;
}

struct CublasLtGemm {
  cublasLtHandle_t handle;
  cublasLtMatmulDesc_t desc;
  cublasLtMatrixLayout_t layoutA, layoutB, layoutC, layoutD;
  cublasLtMatmulPreference_t preference;
  cublasLtMatmulHeuristicResult_t heuristic;
  void* workspace_ptr;
  size_t workspace_size;

  __host__
  void init(uint32_t M, uint32_t N, uint32_t K, int32_t sm_count) {
    // create cublas handle
    CHECK_CUBLAS(cublasLtCreate(&handle));

    // fp32 accumulate
    CHECK_CUBLAS(cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));

    // heuristic targets sm_count sms, 0 for the whole device
    CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_SM_COUNT_TARGET, &sm_count, sizeof(sm_count)));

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

    // chosen algo config
    int32_t algo_id = 0;
    uint32_t tile_id = 0, stages_id = 0, splitk_num = 0;
    uint16_t cluster_shape_id = 0;
    size_t written = 0;
    CHECK_CUBLAS(cublasLtMatmulAlgoConfigGetAttribute(&heuristic.algo, CUBLASLT_ALGO_CONFIG_ID, &algo_id, sizeof(algo_id), &written));
    CHECK_CUBLAS(cublasLtMatmulAlgoConfigGetAttribute(&heuristic.algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile_id, sizeof(tile_id), &written));
    CHECK_CUBLAS(cublasLtMatmulAlgoConfigGetAttribute(&heuristic.algo, CUBLASLT_ALGO_CONFIG_STAGES_ID, &stages_id, sizeof(stages_id), &written));
    CHECK_CUBLAS(cublasLtMatmulAlgoConfigGetAttribute(&heuristic.algo, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID, &cluster_shape_id, sizeof(cluster_shape_id), &written));
    CHECK_CUBLAS(cublasLtMatmulAlgoConfigGetAttribute(&heuristic.algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &splitk_num, sizeof(splitk_num), &written));
    std::cout << "cuBLASLt M " << M << " SMs " << sm_count << ": algo " << algo_id << ", tile " << tile_id << ", stages " << stages_id
              << ", cluster shape " << cluster_shape_id << ", split-k " << splitk_num << std::endl;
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
__host__ void benchmark_full(uint32_t M, uint32_t N, uint32_t K) {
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
  gemm.init(M, N, K, 0);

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

template<size_t WARMUP_ITERS, size_t BENCHMARK_ITERS>
__host__ void benchmark_split(uint32_t M, uint32_t N, uint32_t K) {
  assert(M % TASK_M == 0);
  assert(N % BN == 0);
  assert(K % BK == 0);
  std::cout << "Shape: " << M << " * " << N << " * " << K << std::endl;

  // cooldown between benchmarks
  std::this_thread::sleep_for(std::chrono::milliseconds(1000));

  // init runtime
  CHECK_CUDA(cudaFree(nullptr));

  // device and SM pool handles
  CUdevice dev;
  CHECK_CU(cuDeviceGet(&dev, 0));
  CUdevResource sms;
  CHECK_CU(cuDeviceGetDevResource(dev, &sms, CU_DEV_RESOURCE_TYPE_SM));

  // split SM pool into per-die groups
  CU_DEV_SM_RESOURCE_GROUP_PARAMS params[2] = {};
  params[0].coscheduledSmCount = CLUSTER_SIZE;
  params[0].flags = CU_DEV_SM_RESOURCE_GROUP_LOCALITY_DOMAIN_ID | CU_DEV_SM_RESOURCE_GROUP_LOCALITY_DOMAIN_SUPPLEMENTAL_SMS;
  params[0].localityDomainId = 0;
  params[1].coscheduledSmCount = CLUSTER_SIZE;
  params[1].flags = CU_DEV_SM_RESOURCE_GROUP_LOCALITY_DOMAIN_ID | CU_DEV_SM_RESOURCE_GROUP_LOCALITY_DOMAIN_SUPPLEMENTAL_SMS;
  params[1].localityDomainId = 1;
  CHECK_CU(cuDevSmResourceSplit(nullptr, 2, &sms, nullptr, 0, params));

  // regroup each die's sms in 16s for cublas's up to 16-cta (4x4) clusters, backfilling the rest of the die
  const uint32_t die_sm_counts[2] = {params[0].smCount, params[1].smCount};
  params[0] = {};
  params[0].smCount = die_sm_counts[0];
  params[0].coscheduledSmCount = 16;
  params[0].flags = CU_DEV_SM_RESOURCE_GROUP_LOCALITY_DOMAIN_ID | CU_DEV_SM_RESOURCE_GROUP_LOCALITY_DOMAIN_SUPPLEMENTAL_SMS | CU_DEV_SM_RESOURCE_GROUP_BACKFILL;
  params[0].localityDomainId = 0;
  params[1] = {};
  params[1].smCount = die_sm_counts[1];
  params[1].coscheduledSmCount = 16;
  params[1].flags = CU_DEV_SM_RESOURCE_GROUP_LOCALITY_DOMAIN_ID | CU_DEV_SM_RESOURCE_GROUP_LOCALITY_DOMAIN_SUPPLEMENTAL_SMS | CU_DEV_SM_RESOURCE_GROUP_BACKFILL;
  params[1].localityDomainId = 1;
  CUdevResource die_sms[2];
  CHECK_CU(cuDevSmResourceSplit(die_sms, 2, &sms, nullptr, 0, params));

  // create per-die streams
  CUdevResourceDesc desc[2] = {};
  CHECK_CU(cuDevResourceGenerateDesc(&desc[0], &die_sms[0], 1));
  CHECK_CU(cuDevResourceGenerateDesc(&desc[1], &die_sms[1], 1));

  CUgreenCtx ctx[2] = {};
  CHECK_CU(cuGreenCtxCreate(&ctx[0], desc[0], dev, CU_GREEN_CTX_DEFAULT_STREAM));
  CHECK_CU(cuGreenCtxCreate(&ctx[1], desc[1], dev, CU_GREEN_CTX_DEFAULT_STREAM));

  CUstream cu_streams[2] = {};
  CHECK_CU(cuGreenCtxStreamCreate(&cu_streams[0], ctx[0], CU_STREAM_NON_BLOCKING, 0));
  CHECK_CU(cuGreenCtxStreamCreate(&cu_streams[1], ctx[1], CU_STREAM_NON_BLOCKING, 0));

  cudaStream_t streams[2] = {};
  streams[0] = reinterpret_cast<cudaStream_t>(cu_streams[0]);
  streams[1] = reinterpret_cast<cudaStream_t>(cu_streams[1]);

  // calculate task row split
  const uint32_t clusters[2] = {die_sms[0].sm.smCount / CLUSTER_SIZE, die_sms[1].sm.smCount / CLUSTER_SIZE};
  const auto task_rows = task_row_split(M / TASK_M, N / TASK_N, clusters);
  std::cout << "Die SMs: " << die_sms[0].sm.smCount << " / " << die_sms[1].sm.smCount << ", task rows: " << task_rows[0] << " / " << task_rows[1] << std::endl;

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
  CUmemAllocationProp prop = {};
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN;
  prop.location.id = 0;

  size_t granularity;
  CHECK_CU(cuMemGetAllocationGranularity(&granularity, &prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED));

  std::vector<CUdeviceptr> a_dev_ptrs(buf_count);
  std::vector<CUdeviceptr> b_dev_ptrs(buf_count);
  std::vector<CUdeviceptr> sfa_dev_ptrs(buf_count);
  std::vector<CUdeviceptr> sfb_dev_ptrs(buf_count);
  std::vector<CUdeviceptr> d_dev_ptrs(buf_count);

  std::vector<std::array<CUmemGenericAllocationHandle, 2>> a_handles(buf_count);
  std::vector<std::array<CUmemGenericAllocationHandle, 2>> b_handles(buf_count);
  std::vector<std::array<CUmemGenericAllocationHandle, 2>> sfa_handles(buf_count);
  std::vector<std::array<CUmemGenericAllocationHandle, 2>> sfb_handles(buf_count);
  std::vector<std::array<CUmemGenericAllocationHandle, 2>> d_handles(buf_count);

  std::vector<uint8_t*> a_ptrs(buf_count);
  std::vector<uint8_t*> b_ptrs(buf_count);
  std::vector<uint8_t*> sfa_ptrs(buf_count);
  std::vector<uint8_t*> sfb_ptrs(buf_count);
  std::vector<__nv_bfloat16*> d_ptrs(buf_count);

  const size_t a_counts[2] = {(size_t)task_rows[0] * TASK_M * (K >> 1), (size_t)task_rows[1] * TASK_M * (K >> 1)};
  const size_t b_counts[2] = {size_b >> 1, size_b >> 1};
  const size_t sfa_counts[2] = {(size_t)task_rows[0] * (TASK_M / SF_TILE_HEIGHT) * (K / 64) * SF_ATOM_SIZE,
                                (size_t)task_rows[1] * (TASK_M / SF_TILE_HEIGHT) * (K / 64) * SF_ATOM_SIZE};
  const size_t sfb_counts[2] = {size_sfb, size_sfb};
  const size_t d_counts[2] = {(size_t)task_rows[0] * TASK_M * N, (size_t)task_rows[1] * TASK_M * N};

  const size_t a_size[2] = {round_up(a_counts[0], granularity), round_up(a_counts[1], granularity)};
  const size_t b_size[2] = {round_up(b_counts[0], granularity), round_up(b_counts[1], granularity)};
  const size_t sfa_size[2] = {round_up(sfa_counts[0] * sizeof(__nv_fp8_e4m3), granularity), round_up(sfa_counts[1] * sizeof(__nv_fp8_e4m3), granularity)};
  const size_t sfb_size[2] = {round_up(sfb_counts[0] * sizeof(__nv_fp8_e4m3), granularity), round_up(sfb_counts[1] * sizeof(__nv_fp8_e4m3), granularity)};
  const size_t d_size[2] = {round_up(d_counts[0] * sizeof(__nv_bfloat16), granularity), round_up(d_counts[1] * sizeof(__nv_bfloat16), granularity)};

  CUmemAccessDesc access = {};
  access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  access.location.id = 0;
  access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  for (size_t i = 0; i < buf_count; i++) {
    // reserve virtual address ranges
    CHECK_CU(cuMemAddressReserve(&a_dev_ptrs[i], a_size[0] + a_size[1], 0, 0, 0));
    CHECK_CU(cuMemAddressReserve(&b_dev_ptrs[i], b_size[0] + b_size[1], 0, 0, 0));
    CHECK_CU(cuMemAddressReserve(&sfa_dev_ptrs[i], sfa_size[0] + sfa_size[1], 0, 0, 0));
    CHECK_CU(cuMemAddressReserve(&sfb_dev_ptrs[i], sfb_size[0] + sfb_size[1], 0, 0, 0));
    CHECK_CU(cuMemAddressReserve(&d_dev_ptrs[i], d_size[0] + d_size[1], 0, 0, 0));

    // allocate physical memory
    prop.location.localized.localityDomainId = 0;
    CHECK_CU(cuMemCreate(&a_handles[i][0], a_size[0], &prop, 0));
    CHECK_CU(cuMemCreate(&b_handles[i][0], b_size[0], &prop, 0));
    CHECK_CU(cuMemCreate(&sfa_handles[i][0], sfa_size[0], &prop, 0));
    CHECK_CU(cuMemCreate(&sfb_handles[i][0], sfb_size[0], &prop, 0));
    CHECK_CU(cuMemCreate(&d_handles[i][0], d_size[0], &prop, 0));

    prop.location.localized.localityDomainId = 1;
    CHECK_CU(cuMemCreate(&a_handles[i][1], a_size[1], &prop, 0));
    CHECK_CU(cuMemCreate(&b_handles[i][1], b_size[1], &prop, 0));
    CHECK_CU(cuMemCreate(&sfa_handles[i][1], sfa_size[1], &prop, 0));
    CHECK_CU(cuMemCreate(&sfb_handles[i][1], sfb_size[1], &prop, 0));
    CHECK_CU(cuMemCreate(&d_handles[i][1], d_size[1], &prop, 0));

    // map physical memory
    CHECK_CU(cuMemMap(a_dev_ptrs[i], a_size[0], 0, a_handles[i][0], 0));
    CHECK_CU(cuMemMap(b_dev_ptrs[i], b_size[0], 0, b_handles[i][0], 0));
    CHECK_CU(cuMemMap(sfa_dev_ptrs[i], sfa_size[0], 0, sfa_handles[i][0], 0));
    CHECK_CU(cuMemMap(sfb_dev_ptrs[i], sfb_size[0], 0, sfb_handles[i][0], 0));
    CHECK_CU(cuMemMap(d_dev_ptrs[i], d_size[0], 0, d_handles[i][0], 0));

    CHECK_CU(cuMemMap(a_dev_ptrs[i] + a_size[0], a_size[1], 0, a_handles[i][1], 0));
    CHECK_CU(cuMemMap(b_dev_ptrs[i] + b_size[0], b_size[1], 0, b_handles[i][1], 0));
    CHECK_CU(cuMemMap(sfa_dev_ptrs[i] + sfa_size[0], sfa_size[1], 0, sfa_handles[i][1], 0));
    CHECK_CU(cuMemMap(sfb_dev_ptrs[i] + sfb_size[0], sfb_size[1], 0, sfb_handles[i][1], 0));
    CHECK_CU(cuMemMap(d_dev_ptrs[i] + d_size[0], d_size[1], 0, d_handles[i][1], 0));

    // set access
    CHECK_CU(cuMemSetAccess(a_dev_ptrs[i], a_size[0] + a_size[1], &access, 1));
    CHECK_CU(cuMemSetAccess(b_dev_ptrs[i], b_size[0] + b_size[1], &access, 1));
    CHECK_CU(cuMemSetAccess(sfa_dev_ptrs[i], sfa_size[0] + sfa_size[1], &access, 1));
    CHECK_CU(cuMemSetAccess(sfb_dev_ptrs[i], sfb_size[0] + sfb_size[1], &access, 1));
    CHECK_CU(cuMemSetAccess(d_dev_ptrs[i], d_size[0] + d_size[1], &access, 1));

    // cast to typed pointers
    a_ptrs[i] = reinterpret_cast<uint8_t*>(a_dev_ptrs[i]);
    b_ptrs[i] = reinterpret_cast<uint8_t*>(b_dev_ptrs[i]);
    sfa_ptrs[i] = reinterpret_cast<uint8_t*>(sfa_dev_ptrs[i]);
    sfb_ptrs[i] = reinterpret_cast<uint8_t*>(sfb_dev_ptrs[i]);
    d_ptrs[i] = reinterpret_cast<__nv_bfloat16*>(d_dev_ptrs[i]);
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

    CHECK_CUDA(cudaMemcpy(b_ptrs[i] + b_size[0], b_ptrs[i], b_counts[1], cudaMemcpyDeviceToDevice));
    CHECK_CUDA(cudaMemcpy(sfb_ptrs[i] + sfb_size[0], sfb_ptrs[i], sfb_counts[1] * sizeof(__nv_fp8_e4m3), cudaMemcpyDeviceToDevice));
  }
  CHECK_CUDA(cudaDeviceSynchronize());
  std::cout << "Initialized device memory" << std::endl;

  const size_t a_offsets[2] = {0, a_counts[0]};
  const size_t b_offsets[2] = {0, b_size[0]};
  const size_t sfa_offsets[2] = {0, sfa_counts[0]};
  const size_t sfb_offsets[2] = {0, sfb_size[0]};
  const size_t d_offsets[2] = {0, d_counts[0]};

  // create cuda stream
  cudaStream_t stream;
  CHECK_CUDA(cudaStreamCreate(&stream));

  // create cuda graphs
  cudaGraph_t warmup_graph;
  cudaGraph_t benchmark_graph;
  cudaGraphExec_t warmup_exec;
  cudaGraphExec_t benchmark_exec;

  // create cuda events
  cudaEvent_t start, stop, fork, join[2];
  CHECK_CUDA(cudaEventCreate(&start));
  CHECK_CUDA(cudaEventCreate(&stop));
  CHECK_CUDA(cudaEventCreateWithFlags(&fork, cudaEventDisableTiming));
  CHECK_CUDA(cudaEventCreateWithFlags(&join[0], cudaEventDisableTiming));
  CHECK_CUDA(cudaEventCreateWithFlags(&join[1], cudaEventDisableTiming));

  // init per-die CublasLtGemm
  CublasLtGemm gemm[2];
  gemm[0].init(task_rows[0] * TASK_M, N, K, die_sms[0].sm.smCount);
  gemm[1].init(task_rows[1] * TASK_M, N, K, die_sms[1].sm.smCount);

  constexpr float alpha = (4.f / 2688.f) * (4.f / 2688.f);

  // capture warmup graph
  CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
  for (size_t i = 0; i < WARMUP_ITERS; i++) {
    size_t idx = i % buf_count;

    // fork main stream
    CHECK_CUDA(cudaEventRecord(fork, stream));

    // wait for main stream fork on die streams
    CHECK_CUDA(cudaStreamWaitEvent(streams[0], fork, 0));
    CHECK_CUDA(cudaStreamWaitEvent(streams[1], fork, 0));

    // launch gemm on die streams
    gemm[0].launch(reinterpret_cast<__nv_fp4x2_e2m1 const*>(a_ptrs[idx] + a_offsets[0]), reinterpret_cast<__nv_fp4x2_e2m1 const*>(b_ptrs[idx] + b_offsets[0]),
                   reinterpret_cast<__nv_fp8_e4m3 const*>(sfa_ptrs[idx] + sfa_offsets[0]), reinterpret_cast<__nv_fp8_e4m3 const*>(sfb_ptrs[idx] + sfb_offsets[0]),
                   d_ptrs[idx] + d_offsets[0], alpha, streams[0]);
    gemm[1].launch(reinterpret_cast<__nv_fp4x2_e2m1 const*>(a_ptrs[idx] + a_offsets[1]), reinterpret_cast<__nv_fp4x2_e2m1 const*>(b_ptrs[idx] + b_offsets[1]),
                   reinterpret_cast<__nv_fp8_e4m3 const*>(sfa_ptrs[idx] + sfa_offsets[1]), reinterpret_cast<__nv_fp8_e4m3 const*>(sfb_ptrs[idx] + sfb_offsets[1]),
                   d_ptrs[idx] + d_offsets[1], alpha, streams[1]);

    // join die streams
    CHECK_CUDA(cudaEventRecord(join[0], streams[0]));
    CHECK_CUDA(cudaEventRecord(join[1], streams[1]));

    // wait for die streams join on main stream
    CHECK_CUDA(cudaStreamWaitEvent(stream, join[0], 0));
    CHECK_CUDA(cudaStreamWaitEvent(stream, join[1], 0));
  }
  CHECK_CUDA(cudaStreamEndCapture(stream, &warmup_graph));
  CHECK_CUDA(cudaGraphInstantiate(&warmup_exec, warmup_graph, 0));

  // capture benchmark graph
  CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
  for (size_t i = 0; i < BENCHMARK_ITERS; i++) {
    size_t idx = i % buf_count;

    // fork main stream
    CHECK_CUDA(cudaEventRecord(fork, stream));

    // wait for main stream fork on die streams
    CHECK_CUDA(cudaStreamWaitEvent(streams[0], fork, 0));
    CHECK_CUDA(cudaStreamWaitEvent(streams[1], fork, 0));

    // launch gemm on die streams
    gemm[0].launch(reinterpret_cast<__nv_fp4x2_e2m1 const*>(a_ptrs[idx] + a_offsets[0]), reinterpret_cast<__nv_fp4x2_e2m1 const*>(b_ptrs[idx] + b_offsets[0]),
                   reinterpret_cast<__nv_fp8_e4m3 const*>(sfa_ptrs[idx] + sfa_offsets[0]), reinterpret_cast<__nv_fp8_e4m3 const*>(sfb_ptrs[idx] + sfb_offsets[0]),
                   d_ptrs[idx] + d_offsets[0], alpha, streams[0]);
    gemm[1].launch(reinterpret_cast<__nv_fp4x2_e2m1 const*>(a_ptrs[idx] + a_offsets[1]), reinterpret_cast<__nv_fp4x2_e2m1 const*>(b_ptrs[idx] + b_offsets[1]),
                   reinterpret_cast<__nv_fp8_e4m3 const*>(sfa_ptrs[idx] + sfa_offsets[1]), reinterpret_cast<__nv_fp8_e4m3 const*>(sfb_ptrs[idx] + sfb_offsets[1]),
                   d_ptrs[idx] + d_offsets[1], alpha, streams[1]);

    // join die streams
    CHECK_CUDA(cudaEventRecord(join[0], streams[0]));
    CHECK_CUDA(cudaEventRecord(join[1], streams[1]));

    // wait for die streams join on main stream
    CHECK_CUDA(cudaStreamWaitEvent(stream, join[0], 0));
    CHECK_CUDA(cudaStreamWaitEvent(stream, join[1], 0));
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
  CHECK_CUDA(cudaEventDestroy(fork));
  CHECK_CUDA(cudaEventDestroy(join[0]));
  CHECK_CUDA(cudaEventDestroy(join[1]));
  CHECK_CUDA(cudaGraphExecDestroy(warmup_exec));
  CHECK_CUDA(cudaGraphExecDestroy(benchmark_exec));
  CHECK_CUDA(cudaGraphDestroy(warmup_graph));
  CHECK_CUDA(cudaGraphDestroy(benchmark_graph));
  CHECK_CUDA(cudaStreamDestroy(stream));
  gemm[0].destroy();
  gemm[1].destroy();
  CHECK_CU(cuStreamDestroy(cu_streams[0]));
  CHECK_CU(cuStreamDestroy(cu_streams[1]));
  CHECK_CU(cuGreenCtxDestroy(ctx[0]));
  CHECK_CU(cuGreenCtxDestroy(ctx[1]));
  for (size_t i = 0; i < buf_count; i++) {
    // unmap physical memory
    CHECK_CU(cuMemUnmap(a_dev_ptrs[i], a_size[0] + a_size[1]));
    CHECK_CU(cuMemUnmap(b_dev_ptrs[i], b_size[0] + b_size[1]));
    CHECK_CU(cuMemUnmap(sfa_dev_ptrs[i], sfa_size[0] + sfa_size[1]));
    CHECK_CU(cuMemUnmap(sfb_dev_ptrs[i], sfb_size[0] + sfb_size[1]));
    CHECK_CU(cuMemUnmap(d_dev_ptrs[i], d_size[0] + d_size[1]));

    // release physical memory allocations
    CHECK_CU(cuMemRelease(a_handles[i][0]));
    CHECK_CU(cuMemRelease(b_handles[i][0]));
    CHECK_CU(cuMemRelease(sfa_handles[i][0]));
    CHECK_CU(cuMemRelease(sfb_handles[i][0]));
    CHECK_CU(cuMemRelease(d_handles[i][0]));

    CHECK_CU(cuMemRelease(a_handles[i][1]));
    CHECK_CU(cuMemRelease(b_handles[i][1]));
    CHECK_CU(cuMemRelease(sfa_handles[i][1]));
    CHECK_CU(cuMemRelease(sfb_handles[i][1]));
    CHECK_CU(cuMemRelease(d_handles[i][1]));

    // free virtual address ranges
    CHECK_CU(cuMemAddressFree(a_dev_ptrs[i], a_size[0] + a_size[1]));
    CHECK_CU(cuMemAddressFree(b_dev_ptrs[i], b_size[0] + b_size[1]));
    CHECK_CU(cuMemAddressFree(sfa_dev_ptrs[i], sfa_size[0] + sfa_size[1]));
    CHECK_CU(cuMemAddressFree(sfb_dev_ptrs[i], sfb_size[0] + sfb_size[1]));
    CHECK_CU(cuMemAddressFree(d_dev_ptrs[i], d_size[0] + d_size[1]));
  }
}

__host__
int main() {
  CHECK_CUBLAS(cublasLtHeuristicsCacheSetCapacity(0));

  benchmark_full<12000, 6000>(2048, 2048, 2048);
  benchmark_full<12000, 6000>(4096, 4096, 4096);
  benchmark_full<12000, 6000>(8192, 8192, 8192);
  benchmark_full<1600, 800>(16384, 16384, 16384);
  benchmark_full<200, 100>(32768, 32768, 32768);
}

#else

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

__host__
void test_full(uint8_t* a_ptr, uint8_t* b_ptr, uint8_t* sfa_ptr, uint8_t* sfb_ptr, __nv_bfloat16* d_ptr, float alpha, uint32_t M, uint32_t N, uint32_t K, cudaStream_t stream) {
  CHECK_CUBLAS(cublasLtHeuristicsCacheSetCapacity(0));

  // init CublasLtGemm
  CublasLtGemm gemm;
  gemm.init(M, N, K, 0);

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
void test_split(uint8_t* a_ptr, uint8_t* b_ptr, uint8_t* sfa_ptr, uint8_t* sfb_ptr, __nv_bfloat16* d_ptr, float alpha, uint32_t M, uint32_t N, uint32_t K, cudaStream_t stream) {
  CHECK_CUBLAS(cublasLtHeuristicsCacheSetCapacity(0));

  // device and SM pool handles
  CUdevice dev;
  CHECK_CU(cuDeviceGet(&dev, 0));
  CUdevResource sms;
  CHECK_CU(cuDeviceGetDevResource(dev, &sms, CU_DEV_RESOURCE_TYPE_SM));

  // split SM pool into per-die groups
  CU_DEV_SM_RESOURCE_GROUP_PARAMS params[2] = {};
  params[0].coscheduledSmCount = CLUSTER_SIZE;
  params[0].flags = CU_DEV_SM_RESOURCE_GROUP_LOCALITY_DOMAIN_ID | CU_DEV_SM_RESOURCE_GROUP_LOCALITY_DOMAIN_SUPPLEMENTAL_SMS;
  params[0].localityDomainId = 0;
  params[1].coscheduledSmCount = CLUSTER_SIZE;
  params[1].flags = CU_DEV_SM_RESOURCE_GROUP_LOCALITY_DOMAIN_ID | CU_DEV_SM_RESOURCE_GROUP_LOCALITY_DOMAIN_SUPPLEMENTAL_SMS;
  params[1].localityDomainId = 1;
  CHECK_CU(cuDevSmResourceSplit(nullptr, 2, &sms, nullptr, 0, params));

  // regroup each die's sms in 16s for cublas's up to 16-cta (4x4) clusters, backfilling the rest of the die
  const uint32_t die_sm_counts[2] = {params[0].smCount, params[1].smCount};
  params[0] = {};
  params[0].smCount = die_sm_counts[0];
  params[0].coscheduledSmCount = 16;
  params[0].flags = CU_DEV_SM_RESOURCE_GROUP_LOCALITY_DOMAIN_ID | CU_DEV_SM_RESOURCE_GROUP_LOCALITY_DOMAIN_SUPPLEMENTAL_SMS | CU_DEV_SM_RESOURCE_GROUP_BACKFILL;
  params[0].localityDomainId = 0;
  params[1] = {};
  params[1].smCount = die_sm_counts[1];
  params[1].coscheduledSmCount = 16;
  params[1].flags = CU_DEV_SM_RESOURCE_GROUP_LOCALITY_DOMAIN_ID | CU_DEV_SM_RESOURCE_GROUP_LOCALITY_DOMAIN_SUPPLEMENTAL_SMS | CU_DEV_SM_RESOURCE_GROUP_BACKFILL;
  params[1].localityDomainId = 1;
  CUdevResource die_sms[2];
  CHECK_CU(cuDevSmResourceSplit(die_sms, 2, &sms, nullptr, 0, params));

  // create per-die streams
  CUdevResourceDesc desc[2] = {};
  CHECK_CU(cuDevResourceGenerateDesc(&desc[0], &die_sms[0], 1));
  CHECK_CU(cuDevResourceGenerateDesc(&desc[1], &die_sms[1], 1));

  CUgreenCtx ctx[2] = {};
  CHECK_CU(cuGreenCtxCreate(&ctx[0], desc[0], dev, CU_GREEN_CTX_DEFAULT_STREAM));
  CHECK_CU(cuGreenCtxCreate(&ctx[1], desc[1], dev, CU_GREEN_CTX_DEFAULT_STREAM));

  CUstream cu_streams[2] = {};
  CHECK_CU(cuGreenCtxStreamCreate(&cu_streams[0], ctx[0], CU_STREAM_NON_BLOCKING, 0));
  CHECK_CU(cuGreenCtxStreamCreate(&cu_streams[1], ctx[1], CU_STREAM_NON_BLOCKING, 0));

  cudaStream_t streams[2] = {};
  streams[0] = reinterpret_cast<cudaStream_t>(cu_streams[0]);
  streams[1] = reinterpret_cast<cudaStream_t>(cu_streams[1]);

  // calculate task row split
  const uint32_t clusters[2] = {die_sms[0].sm.smCount / CLUSTER_SIZE, die_sms[1].sm.smCount / CLUSTER_SIZE};
  const auto task_rows = task_row_split(M / TASK_M, N / TASK_N, clusters);
  
  const size_t a_offsets[2] = {0, (size_t)task_rows[0] * TASK_M * (K >> 1)};
  const size_t sfa_offsets[2] = {0, (size_t)task_rows[0] * (TASK_M / SF_TILE_HEIGHT) * (K / 64) * SF_ATOM_SIZE};
  const size_t d_offsets[2] = {0, (size_t)task_rows[0] * TASK_M * N};

  // init per-die CublasLtGemm
  CublasLtGemm gemm[2];
  gemm[0].init(task_rows[0] * TASK_M, N, K, die_sms[0].sm.smCount);
  gemm[1].init(task_rows[1] * TASK_M, N, K, die_sms[1].sm.smCount);

  // create cuda events
  cudaEvent_t fork, join[2];
  CHECK_CUDA(cudaEventCreateWithFlags(&fork, cudaEventDisableTiming));
  CHECK_CUDA(cudaEventCreateWithFlags(&join[0], cudaEventDisableTiming));
  CHECK_CUDA(cudaEventCreateWithFlags(&join[1], cudaEventDisableTiming));

  // fork main stream
  CHECK_CUDA(cudaEventRecord(fork, stream));

  // wait for main stream fork on die streams
  CHECK_CUDA(cudaStreamWaitEvent(streams[0], fork, 0));
  CHECK_CUDA(cudaStreamWaitEvent(streams[1], fork, 0));

  // launch gemm on die streams
  gemm[0].launch(reinterpret_cast<__nv_fp4x2_e2m1 const*>(a_ptr + a_offsets[0]), reinterpret_cast<__nv_fp4x2_e2m1 const*>(b_ptr),
                 reinterpret_cast<__nv_fp8_e4m3 const*>(sfa_ptr + sfa_offsets[0]), reinterpret_cast<__nv_fp8_e4m3 const*>(sfb_ptr),
                 d_ptr + d_offsets[0], alpha, streams[0]);
  gemm[1].launch(reinterpret_cast<__nv_fp4x2_e2m1 const*>(a_ptr + a_offsets[1]), reinterpret_cast<__nv_fp4x2_e2m1 const*>(b_ptr),
                 reinterpret_cast<__nv_fp8_e4m3 const*>(sfa_ptr + sfa_offsets[1]), reinterpret_cast<__nv_fp8_e4m3 const*>(sfb_ptr),
                 d_ptr + d_offsets[1], alpha, streams[1]);

  // join die streams
  CHECK_CUDA(cudaEventRecord(join[0], streams[0]));
  CHECK_CUDA(cudaEventRecord(join[1], streams[1]));

  // wait for die streams join on main stream
  CHECK_CUDA(cudaStreamWaitEvent(stream, join[0], 0));
  CHECK_CUDA(cudaStreamWaitEvent(stream, join[1], 0));

  CHECK_CUDA(cudaGetLastError());
  CHECK_CUDA(cudaStreamSynchronize(stream));

  // clean up
  CHECK_CUDA(cudaEventDestroy(fork));
  CHECK_CUDA(cudaEventDestroy(join[0]));
  CHECK_CUDA(cudaEventDestroy(join[1]));
  gemm[0].destroy();
  gemm[1].destroy();
  CHECK_CU(cuStreamDestroy(cu_streams[0]));
  CHECK_CU(cuStreamDestroy(cu_streams[1]));
  CHECK_CU(cuGreenCtxDestroy(ctx[0]));
  CHECK_CU(cuGreenCtxDestroy(ctx[1]));
}

__host__
void test_entrypoint(const at::Tensor& A, const at::Tensor& B, const at::Tensor& SFA, const at::Tensor& SFB, at::Tensor& D, float alpha, uint32_t M, uint32_t N, uint32_t K) {
  test_full(A.data_ptr<uint8_t>(),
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
