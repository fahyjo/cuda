#include <cuda.h>
#include <cuda_bf16.h>
#include <iostream>
#include "common.cuh"
#include "macros.cuh"
#include "tasks/mha.cuh"
#include "util.cuh"

namespace mha = tasks::mha;
namespace util = bench::util;

template<float _MHA_RESCALE_THRESHOLD, uint32_t _MHA_APPROX_PERCENT, uint32_t _MHA_HEADS_PER_GROUP>
struct config {
  // load pipe
  static constexpr uint32_t LOAD_PIPE_DEPTH = 4;
  static constexpr uint32_t LOAD_PIPE_OFFSET = 0;
  static constexpr uint32_t LOAD_PIPE_SIZE = 196608;

  static constexpr uint32_t LOAD_PIPE_MBARS = LOAD_PIPE_DEPTH * 2;
  static constexpr uint32_t LOAD_PIPE_MBAR_OFFSET = 0;

  // store pipe
  static constexpr uint32_t STORE_PIPE_DEPTH = 2;
  static constexpr uint32_t STORE_PIPE_OFFSET = LOAD_PIPE_OFFSET + LOAD_PIPE_SIZE;
  static constexpr uint32_t STORE_PIPE_SIZE = 32768;

  // compute pipe
  static constexpr uint32_t COMPUTE_PIPE_DEPTH = 2;

  static constexpr uint32_t COMPUTE_PIPE_MBARS = COMPUTE_PIPE_DEPTH * 2;
  static constexpr uint32_t COMPUTE_PIPE_MBAR_OFFSET = LOAD_PIPE_MBAR_OFFSET + (LOAD_PIPE_MBARS * 8);

  // tmem config
  static constexpr uint32_t TMEM_DEALLOC_MBARS = 1;
  static constexpr uint32_t TMEM_DEALLOC_MBAR_OFFSET = COMPUTE_PIPE_MBAR_OFFSET + (COMPUTE_PIPE_MBARS * 8);
  static constexpr uint32_t TMEM_COLS = 512;

  // mbarrier section offsets
  static constexpr uint32_t MHA_MBAR_OFFSET = TMEM_DEALLOC_MBAR_OFFSET + (TMEM_DEALLOC_MBARS * 8);

  // global barriers
  static constexpr uint32_t STORE_PIPE_HANDOFF_BARRIER = 14;
  static constexpr uint32_t TMEM_DEALLOC_BARRIER = 15;

  // task configs
  using MHA = mha::config<MHA_MBAR_OFFSET, _MHA_RESCALE_THRESHOLD, _MHA_APPROX_PERCENT, _MHA_HEADS_PER_GROUP>;

  // totals
  static constexpr uint32_t MBARS = LOAD_PIPE_MBARS + COMPUTE_PIPE_MBARS + TMEM_DEALLOC_MBARS + MHA::MBARS;
  static constexpr uint32_t SMEM_SIZE = LOAD_PIPE_SIZE + STORE_PIPE_SIZE + MHA::SMEM_SIZE;

  // check mha load pipe alignment
  static_assert(MHA::S::Q_PIPE_OFFSET == LOAD_PIPE_OFFSET);
  static_assert((MHA::S::Q_PIPE_DEPTH * MHA::S::Q_PIPE_BUFFER_SIZE) + (MHA::S::K_PIPE_DEPTH * MHA::S::K_PIPE_BUFFER_SIZE) + (MHA::O::V_PIPE_DEPTH * MHA::O::V_PIPE_BUFFER_SIZE) == LOAD_PIPE_SIZE);

  // check mha store pipe alignment
  static_assert(MHA::O::STORE_PIPE_OFFSET == STORE_PIPE_OFFSET);
  static_assert(MHA::O::STORE_PIPE_DEPTH * MHA::O::STORE_PIPE_BUFFER_SIZE == STORE_PIPE_SIZE);

  // check mha mbarrier section alignment
  static_assert(MHA::S::Q_PIPE_MBAR_OFFSET == MHA_MBAR_OFFSET);
  static_assert(MHA_MBAR_OFFSET + MHA::MBARS * 8 == MBARS * 8);

  // check task interal smem pipes start after global store pipe
  static_assert(MHA::SOFTMAX::SOFTMAX_PAYLOAD_PIPE_OFFSET == STORE_PIPE_OFFSET + STORE_PIPE_SIZE);

  // check total smem size
  static_assert(SMEM_SIZE + MBARS * 8 + 4 <= 232448);

  // static_assert(GATE::LOAD_PIPE_BUFFER_SIZE == DOWN::LOAD_PIPE_BUFFER_SIZE);
  // static_assert(LOAD_PIPE_DEPTH * GATE::LOAD_PIPE_BUFFER_SIZE == LOAD_PIPE_SIZE);
  // static_assert(LOAD_PIPE_DEPTH * DOWN::LOAD_PIPE_BUFFER_SIZE == LOAD_PIPE_SIZE);
  // static_assert(STORE_PIPE_DEPTH * GATE::STORE_WARPGROUPS * GATE::STORE_PIPE_BUFFER_SIZE == STORE_PIPE_SIZE);
  // static_assert(STORE_PIPE_DEPTH * DOWN::STORE_WARPGROUPS * DOWN::STORE_PIPE_BUFFER_SIZE == STORE_PIPE_SIZE);
  // static_assert(GATE::MBARS == 2);
};

struct globals {
  const mha::globals mha_globals;
};

template<typename CONFIG>
__cluster_dims__(2, 1, 1)
__block_size__((CTA_SIZE, 1, 1))
__launch_bounds__(CTA_SIZE, 1)
__global__ void kernel(const __grid_constant__ globals g) {
  const uint32_t warpgroup_id = threadIdx.x / WARPGROUP_SIZE;
  const uint32_t warp_id = threadIdx.x / WARP_SIZE;

  // set up smem
  extern __shared__ __align__(1024) char __smem[];
  const uint32_t __smem_base_addr = static_cast<uint32_t>(__cvta_generic_to_shared(__smem));

  // set up mbarriers
  __shared__ __align__(8) uint64_t __mbar[CONFIG::MBARS];
  const uint32_t __mbar_base_addr = static_cast<uint32_t>(__cvta_generic_to_shared(__mbar));

  // set up tmem
  __shared__ uint32_t __tmem_base_addr;

  if (warp_id == 0 && elect_thread()) {
    const uint32_t load_pipe_mbar_addr = __mbar_base_addr + CONFIG::LOAD_PIPE_MBAR_OFFSET;
    const uint32_t compute_pipe_mbar_addr = __mbar_base_addr + CONFIG::COMPUTE_PIPE_MBAR_OFFSET;
    const uint32_t tmem_dealloc_mbar_addr = __mbar_base_addr + CONFIG::TMEM_DEALLOC_MBAR_OFFSET;

    // initialize load pipe mbarriers
    #pragma unroll
    for (int i = 0; i < CONFIG::LOAD_PIPE_DEPTH; i++) {
      // cta 0 and cta 1 load warps send tma completion signal to cta 0
      const uint32_t tma_mbar_addr = load_pipe_mbar_addr + (i * 16);
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(tma_mbar_addr), "n"(2));

      // cta 0 compute warps send mma completion signal to both cta 0 and cta 1
      const uint32_t mma_mbar_addr = tma_mbar_addr + 8;
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(mma_mbar_addr), "n"(2));
    }

    // initialize compute pipe mbarriers
    #pragma unroll
    for (int i = 0; i < CONFIG::COMPUTE_PIPE_DEPTH; i++) {
      // cta 0 compute warps send compute completion signal to both cta 0 and cta 1
      const uint32_t compute_mbar_addr = compute_pipe_mbar_addr + (i * 16);
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(compute_mbar_addr), "n"(1));

      // cta 0 and cta 1 store warpgroup warps send store completion signal to cta 0
      const uint32_t store_mbar_addr = compute_mbar_addr + 8;
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(store_mbar_addr), "n"(8));
    }

    // initialize tmem dealloc mbarrier
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(tmem_dealloc_mbar_addr), "n"(1));

    // initialize mha mbarriers
    mha::mbarrier_init<typename CONFIG::MHA>(__mbar_base_addr);

    // guarantee mbarrier init visible to rest of threads in cluster via generic proxy
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");

    // guarantee mbarrier init visible to async proxy in cluster
    asm volatile("fence.proxy.async.shared::cluster;\n" ::: "memory");
  } else if (warp_id == 12) {
    // allocate tmem
    const uint32_t tmem_base_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&__tmem_base_addr));
    asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], %1;\n" :: "r"(tmem_base_addr), "r"(CONFIG::TMEM_COLS));
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;\n");
  }

  // cluster sync
  asm volatile("barrier.cluster.arrive.relaxed.aligned;\n");
  asm volatile("barrier.cluster.wait.acquire.aligned;\n");

  if (warpgroup_id == 0) {
    // relinquish registers
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(40));

    uint32_t cluster_id;
    asm volatile("mov.u32 %0, %%clusterid.x;\n" : "=r"(cluster_id));
    
    uint32_t cta_rank;
    asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(cta_rank));

    const uint32_t mha_num_tasks = g.mha_globals.B * (g.mha_globals.d_model / CONFIG::MHA::D) * (g.mha_globals.T / CONFIG::MHA::O::TASK_HEIGHT);

    uint32_t bitfield = 0xFFFF0000;
    //uint32_t buf_idx = 0;

    if (warp_id == 0 && elect_thread()) {
      mha::qk_load_warp<typename CONFIG::MHA>(g.mha_globals, __smem_base_addr, __mbar_base_addr, cluster_id, cta_rank, mha_num_tasks, bitfield);
    } else if (warp_id == 1 && elect_thread()) {
      mha::v_load_warp<typename CONFIG::MHA>(g.mha_globals, __smem_base_addr, __mbar_base_addr, cluster_id, cta_rank, mha_num_tasks, bitfield);
    } else if (cta_rank == 0 && warp_id == 2 && elect_thread()) {
      mha::s_compute_warp<typename CONFIG::MHA>(g.mha_globals, __smem_base_addr, __mbar_base_addr, __tmem_base_addr, cluster_id, mha_num_tasks, bitfield);
    } else if (cta_rank == 0 && warp_id == 3 && elect_thread()) {
      mha::o_compute_warp<typename CONFIG::MHA>(g.mha_globals, __smem_base_addr, __mbar_base_addr, __tmem_base_addr, cluster_id, mha_num_tasks, bitfield);
    }
  } else if (warpgroup_id == 1 || warpgroup_id == 2) {
    // request registers
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(192));

    uint32_t cluster_id;
    asm volatile("mov.u32 %0, %%clusterid.x;\n" : "=r"(cluster_id));

    uint32_t cta_rank;
    asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(cta_rank));

    uint32_t lane_id;
    asm volatile("mov.u32 %0, %%laneid;\n" : "=r"(lane_id));

    mha::softmax_warpgroup<typename CONFIG::MHA>(g.mha_globals, warpgroup_id, warp_id, __smem_base_addr, __mbar_base_addr, __tmem_base_addr, cluster_id, cta_rank, lane_id);
  } else {
    // relinquish registers
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(88));

    uint32_t cluster_id;
    asm volatile("mov.u32 %0, %%clusterid.x;\n" : "=r"(cluster_id));

    uint32_t cta_rank;
    asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(cta_rank));

    uint32_t lane_id;
    asm volatile("mov.u32 %0, %%laneid;\n" : "=r"(lane_id));

    mha::correction_warpgroup<typename CONFIG::MHA>(g.mha_globals, warp_id, __smem_base_addr, __mbar_base_addr, __tmem_base_addr, cluster_id, cta_rank, lane_id);

    if (warp_id == 12) {
      // cta 0 and cta 1 execute mbarrier arrive operation on peer tmem dealloc mbarrier
      const uint32_t tmem_dealloc_mbar_addr = __mbar_base_addr + CONFIG::TMEM_DEALLOC_MBAR_OFFSET;
      if (elect_thread()) {
        asm volatile("mbarrier.arrive.relaxed.cta.shared::cluster.b64 _, [%0];\n" :: "r"(tmem_dealloc_mbar_addr ^ (1 << 24)) : "memory");
      }

      // deallocate tmem
      mbarrier_try_wait(tmem_dealloc_mbar_addr, 0);
      asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, %1;\n" :: "r"(__tmem_base_addr), "n"(CONFIG::TMEM_COLS));
    }

    // wait for all open, committed tma groups to complete
    asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
  }
}

#ifndef TEST_COMPILE

#include <chrono>
#include <thread>
#include "sampler.cuh"

template<typename CONFIG, uint32_t WARMUP_ITERS, uint32_t BENCHMARK_ITERS>
__host__ void benchmark(uint32_t B, uint32_t T, uint32_t d_model, uint32_t d_kv, uint32_t d_mlp) {
  std::cout << "Batch Size: " << B << ", Sequence Length: " << T << ", Model Dimension: " << d_model << ", MLP Dimension: " << d_mlp << std::endl;

  mha::benchmark<typename CONFIG::MHA> mha_bench;

  // cooldown between benchmarks
  std::this_thread::sleep_for(std::chrono::milliseconds(1000));

  // l2 cache eviction - multiple buffer groups
  int l2_cache_size;
  CHECK_CUDA(cudaDeviceGetAttribute(&l2_cache_size, cudaDevAttrL2CacheSize, 0));
  const size_t cache_footprint = mha_bench.cache_footprint(B, T, d_model, d_kv);
  const size_t min_cache_footprint = size_t(l2_cache_size) * 3;
  const size_t buf_count = (cache_footprint > min_cache_footprint) ? 2 : (min_cache_footprint / cache_footprint) + 1;

  // allocate device memory
  std::vector<__nv_bfloat16*> z_ptrs(buf_count);
  const size_t size_z = size_t(B) * T * d_model;
  for (size_t i = 0; i < buf_count; i++) {
    CHECK_CUDA(cudaMalloc(&z_ptrs[i], size_z * sizeof(__nv_bfloat16)));
  }

  mha_bench.allocate_device_memory(buf_count, z_ptrs);
  std::cout << "Allocated device memory" << std::endl;

  // initialize device memory with random values
  constexpr uint64_t seed = 2024;
  for (size_t i = 0; i < buf_count; i++) {
    util::fill<__nv_bfloat16, util::FillMode::CONSTANT>(z_ptrs[i], size_z, 0.0f);
  }

  mha_bench.initialize_device_memory(buf_count, seed, 1);
  CHECK_CUDA(cudaDeviceSynchronize());
  std::cout << "Initialized device memory" << std::endl;

  // prepare kernel inputs
  std::vector<mha::globals> mha_globals = mha_bench.prepare_kernel_inputs(buf_count, B, T, d_model, d_kv);

  std::vector<globals> g;
  for (size_t i = 0; i < buf_count; i++) {
    g.push_back(globals{mha_globals[i]});
  }

  // set kernel attributes
  constexpr int smem_size = CONFIG::SMEM_SIZE;
  CHECK_CUDA(cudaFuncSetAttribute(kernel<CONFIG>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size));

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

  // prepare kernel launch config
  dim3 grid(NUM_CLUSTERS);
  dim3 block(CTA_SIZE);
  util::LaunchConfig launch_config(grid, block, smem_size, stream, CLUSTER_SIZE, CLUSTER_SIZE);

  // capture warmup graph
  CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
  for (size_t i = 0; i < WARMUP_ITERS; i++) {
    size_t idx = i % buf_count;
    CHECK_CUDA(cudaLaunchKernelEx(launch_config, kernel<CONFIG>, g[idx]));
  }
  CHECK_CUDA(cudaStreamEndCapture(stream, &warmup_graph));
  CHECK_CUDA(cudaGraphInstantiate(&warmup_exec, warmup_graph, 0));

  // capture benchmark graph
  CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
  for (size_t i = 0; i < BENCHMARK_ITERS; i++) {
    size_t idx = i % buf_count;
    CHECK_CUDA(cudaLaunchKernelEx(launch_config, kernel<CONFIG>, g[idx]));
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
  const uint64_t flops = mha_bench.flops(B, T, d_model);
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
    CHECK_CUDA(cudaFree(z_ptrs[i]));
  }
  mha_bench.clean_up(buf_count);
}

__host__
int main() {
  benchmark<config<8.0f, 10, 32>, 3000, 1500>(2, 8192, 4096, 1024, 16384);
}

#else

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

template<typename CONFIG>
__host__ void test(gate::test_params &gate_test_params, down::test_params &down_test_params, uint32_t* gate_out_ptr, cudaStream_t stream) {
  gate::test<typename CONFIG::GATE> gate_test;
  down::test<typename CONFIG::DOWN> down_test;

  // prepare kernel inputs
  gate::globals gate_globals = gate_test.prepare_kernel_inputs(gate_test_params);
  down::globals down_globals = down_test.prepare_kernel_inputs(down_test_params);
  globals g{gate_globals, down_globals, gate_out_ptr};

  // set kernel attributes
  constexpr int smem_size = CONFIG::SMEM_SIZE;
  CHECK_CUDA(cudaFuncSetAttribute(kernel<CONFIG>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size));

  // prepare kernel launch config
  dim3 grid(NUM_CLUSTERS);
  dim3 block(CTA_SIZE);
  util::LaunchConfig launch_config(grid, block, smem_size, stream, CLUSTER_SIZE, CLUSTER_SIZE);

  // launch kernel 
  CHECK_CUDA(cudaLaunchKernelEx(launch_config, kernel<CONFIG>, g));
  CHECK_CUDA(cudaGetLastError());
  CHECK_CUDA(cudaStreamSynchronize(stream));
}

template<typename CONFIG>
__host__ void test(__nv_bfloat16* q_ptr, __nv_bfloat16* k_ptr, __nv_bfloat16* v_ptr, __nv_bfloat16* o_ptr,
                   uint32_t B, uint32_t T, uint32_t d_model, uint32_t d_kv, cudaStream_t stream) {
  const uint32_t h = d_model / CONFIG::D;
  const uint32_t h_kv = d_kv / CONFIG::D;

  // prepare kernel inputs
  CUtensorMap q_tmap;
  init_mha_tensor_map<CONFIG::S::BM, CONFIG::LOAD_TMA_K, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B>(&q_tmap, q_ptr, size_t(B) * T, h, CONFIG::D);

  CUtensorMap k_tmap;
  constexpr uint32_t K_BOX_HEIGHT = CONFIG::S::BN >> 1;
  init_mha_tensor_map<K_BOX_HEIGHT, CONFIG::LOAD_TMA_K, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B>(&k_tmap, k_ptr, size_t(B) * T, h_kv, CONFIG::D);

  CUtensorMap v_tmap;
  constexpr uint32_t V_BOX_HEIGHT = CONFIG::O::BK;
  init_mha_tensor_map<V_BOX_HEIGHT, CONFIG::LOAD_TMA_K, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B>(&v_tmap, v_ptr, size_t(B) * T, h_kv, CONFIG::D);

  CUtensorMap o_tmap;
  init_mha_tensor_map<CONFIG::O::BM, CONFIG::STORE_TMA_K, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B>(&o_tmap, o_ptr, size_t(B) * T, h, CONFIG::D);

  mha::globals mha_globals{};

  globals g{q_tmap, k_tmap, v_tmap, o_tmap, B, T, d_model};

  // set kernel attributes
  constexpr int smem_size = CONFIG::SMEM_SIZE;
  CHECK_CUDA(cudaFuncSetAttribute(kernel<CONFIG>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size));

  // prepare kernel launch config
  const size_t num_tasks = size_t(B) * h * (T / CONFIG::O::TASK_HEIGHT);
  const uint32_t num_clusters = std::min(uint32_t(num_tasks), NUM_CLUSTERS);
  dim3 grid(num_clusters);
  dim3 block(CTA_SIZE);
  util::LaunchConfig launch_config(grid, block, smem_size, stream, CLUSTER_SIZE, CLUSTER_SIZE);

  // launch kernel
  CHECK_CUDA(cudaLaunchKernelEx(launch_config, kernel<CONFIG>, g));
  CHECK_CUDA(cudaGetLastError());
  CHECK_CUDA(cudaStreamSynchronize(stream));
}

__host__
void test_entrypoint(const at::Tensor& Q, const at::Tensor& K, const at::Tensor& V, at::Tensor& O,
                     uint32_t B, uint32_t T, uint32_t d_model, uint32_t d_kv) {
  test<config<8.0f, 10, 32>>(reinterpret_cast<__nv_bfloat16*>(Q.data_ptr<at::BFloat16>()),
                             reinterpret_cast<__nv_bfloat16*>(K.data_ptr<at::BFloat16>()),
                             reinterpret_cast<__nv_bfloat16*>(V.data_ptr<at::BFloat16>()),
                             reinterpret_cast<__nv_bfloat16*>(O.data_ptr<at::BFloat16>()),
                             B, T, d_model, d_kv,
                             at::cuda::getCurrentCUDAStream());
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("test_entrypoint", &test_entrypoint,
        pybind11::arg("Q"), pybind11::arg("K"), pybind11::arg("V"), pybind11::arg("O"),
        pybind11::arg("B"), pybind11::arg("T"), pybind11::arg("d_model"), pybind11::arg("d_kv"));
}

#endif
