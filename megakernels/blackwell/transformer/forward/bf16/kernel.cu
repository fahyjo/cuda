#include <cuda.h>
#include <cuda_bf16.h>
#include <iostream>
#include "common.cuh"
#include "macros.cuh"
#include "tasks/down_residual_norm.cuh"
#include "tasks/gate_up_scale_swiglu.cuh"
#include "util.cuh"

namespace down = tasks::down_residual_norm;
namespace gate = tasks::gate_up_scale_swiglu;
namespace util = bench::util;

template<uint32_t _LOAD_PIPE_DEPTH, uint32_t _STORE_PIPE_DEPTH, uint32_t _GATE_TASK_MODE, uint32_t _GATE_GROUP_SIZE, uint32_t _DOWN_TASK_MODE, uint32_t _DOWN_GROUP_SIZE>
struct config {
  // load pipe
  static constexpr uint32_t LOAD_PIPE_DEPTH = _LOAD_PIPE_DEPTH;
  static constexpr uint32_t LOAD_PIPE_OFFSET = 0;
  static constexpr uint32_t LOAD_PIPE_SIZE = 196608;

  static constexpr uint32_t LOAD_PIPE_MBARS = LOAD_PIPE_DEPTH * 2;
  static constexpr uint32_t LOAD_PIPE_MBAR_OFFSET = 0;

  // store pipe
  static constexpr uint32_t STORE_PIPE_DEPTH = _STORE_PIPE_DEPTH;
  static constexpr uint32_t STORE_PIPE_OFFSET = LOAD_PIPE_OFFSET + LOAD_PIPE_SIZE;
  static constexpr uint32_t STORE_PIPE_SIZE = 32768;

  // compute pipe
  static constexpr uint32_t COMPUTE_PIPE_DEPTH = 2;

  static constexpr uint32_t COMPUTE_PIPE_MBARS = COMPUTE_PIPE_DEPTH * 2;
  static constexpr uint32_t COMPUTE_PIPE_MBAR_OFFSET = LOAD_PIPE_MBAR_OFFSET + (LOAD_PIPE_MBARS * 8);

  // tmem dealloc
  static constexpr uint32_t TMEM_DEALLOC_MBARS = 1;
  static constexpr uint32_t TMEM_DEALLOC_MBAR_OFFSET = COMPUTE_PIPE_MBAR_OFFSET + (COMPUTE_PIPE_MBARS * 8);

  // smem section offsets
  static constexpr uint32_t DOWN_SMEM_OFFSET = STORE_PIPE_OFFSET + STORE_PIPE_SIZE;

  // mbarrier section offsets
  static constexpr uint32_t GATE_MBAR_OFFSET = TMEM_DEALLOC_MBAR_OFFSET + (TMEM_DEALLOC_MBARS * 8);
  static constexpr uint32_t DOWN_MBAR_OFFSET = GATE_MBAR_OFFSET + (2 * 8);

  // global barriers
  static constexpr uint32_t STORE_PIPE_HANDOFF_BARRIER = 14;
  static constexpr uint32_t TMEM_DEALLOC_BARRIER = 15;

  // tmem config
  static constexpr uint32_t TMEM_COLS = 512;

  // task configs
  using GATE = gate::config<LOAD_PIPE_DEPTH, LOAD_PIPE_OFFSET, LOAD_PIPE_MBARS, LOAD_PIPE_MBAR_OFFSET, STORE_PIPE_DEPTH, STORE_PIPE_OFFSET, GATE_MBAR_OFFSET, _GATE_TASK_MODE, _GATE_GROUP_SIZE>;
  using DOWN = down::config<LOAD_PIPE_DEPTH, LOAD_PIPE_OFFSET, LOAD_PIPE_MBARS, LOAD_PIPE_MBAR_OFFSET, STORE_PIPE_DEPTH, STORE_PIPE_OFFSET, COMPUTE_PIPE_DEPTH, COMPUTE_PIPE_MBARS, COMPUTE_PIPE_MBAR_OFFSET, DOWN_MBAR_OFFSET, DOWN_SMEM_OFFSET, _DOWN_TASK_MODE, _DOWN_GROUP_SIZE>;

  // global totals
  static constexpr uint32_t MBARS = LOAD_PIPE_MBARS + COMPUTE_PIPE_MBARS + TMEM_DEALLOC_MBARS + GATE::MBARS + DOWN::MBARS;
  static constexpr uint32_t SMEM_SIZE = LOAD_PIPE_SIZE + STORE_PIPE_SIZE + GATE::SMEM_SIZE + DOWN::SMEM_SIZE;

  static_assert(GATE::LOAD_PIPE_BUFFER_SIZE == DOWN::LOAD_PIPE_BUFFER_SIZE);
  static_assert(LOAD_PIPE_DEPTH * GATE::LOAD_PIPE_BUFFER_SIZE == LOAD_PIPE_SIZE);
  static_assert(LOAD_PIPE_DEPTH * DOWN::LOAD_PIPE_BUFFER_SIZE == LOAD_PIPE_SIZE);
  static_assert(STORE_PIPE_DEPTH * GATE::STORE_WARPGROUPS * GATE::STORE_PIPE_BUFFER_SIZE == STORE_PIPE_SIZE);
  static_assert(STORE_PIPE_DEPTH * DOWN::STORE_WARPGROUPS * DOWN::STORE_PIPE_BUFFER_SIZE == STORE_PIPE_SIZE);
  static_assert(GATE::MBARS == 2);
};

struct globals {
  const gate::globals gate_globals;
  const down::globals down_globals;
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
    const uint32_t gate_compute_pipe_mbar_addr = __mbar_base_addr + CONFIG::GATE::COMPUTE_PIPE_MBAR_OFFSET;
    const uint32_t down_residual_pipe_mbar_addr = __mbar_base_addr + CONFIG::DOWN::RESIDUAL_PIPE_MBAR_OFFSET;
    const uint32_t down_gamma_pipe_mbar_addr = __mbar_base_addr + CONFIG::DOWN::GAMMA_PIPE_MBAR_OFFSET;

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

    // initialize gate compute pipe mbarriers
    #pragma unroll
    for (int i = 0; i < CONFIG::GATE::COMPUTE_PIPE_DEPTH; i++) {
      // cta 0 compute warps send compute completion signal to both cta 0 and cta 1
      const uint32_t compute_mbar_addr = gate_compute_pipe_mbar_addr + (i * 16);
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(compute_mbar_addr), "n"(2));

      // cta 0 and cta 1 store warpgroup warps send store completion signal to cta 0
      const uint32_t store_mbar_addr = compute_mbar_addr + 8;
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(store_mbar_addr), "n"(16));
    }

    // initialize down residual pipe mbarriers
    #pragma unroll
    for (int i = 0; i < CONFIG::DOWN::RESIDUAL_PIPE_DEPTH; i++) {
      // cta 0 / cta 1 load warps send tma completion signal to cta 0 / cta 1
      const uint32_t tma_mbar_addr = down_residual_pipe_mbar_addr + (i * 8);
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(tma_mbar_addr), "n"(1));
    }

    // initialize down gamma pipe mbarriers
    #pragma unroll
    for (int i = 0; i < CONFIG::DOWN::GAMMA_PIPE_DEPTH; i++) {
      // cta 0 / cta 1 store warpgroups send cp.async completion signal to cta 0 / cta 1
      const uint32_t load_mbar_addr = down_gamma_pipe_mbar_addr + (i * 8);
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(load_mbar_addr), "n"(1));
    }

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

    uint32_t bitfield = 0xFFFF0000;
    uint32_t buf_idx = 0;

    if (warp_id == 0 && elect_thread()) {
      gate::load_warp<typename CONFIG::GATE>(g.gate_globals, __smem_base_addr, __mbar_base_addr, cluster_id, cta_rank, bitfield, buf_idx);
      down::load_warp<typename CONFIG::DOWN, CONFIG::GATE::BN>(g.down_globals, __smem_base_addr, __mbar_base_addr, cluster_id, cta_rank, bitfield, buf_idx);
    } else if ((warp_id == 1 || warp_id == 2) && cta_rank == 0 && elect_thread()) {
      gate::compute_warp<typename CONFIG::GATE>(g.gate_globals, warp_id, __smem_base_addr, __mbar_base_addr, __tmem_base_addr, cluster_id, cta_rank, bitfield, buf_idx);
      down::compute_warp<typename CONFIG::DOWN, CONFIG::GATE::COMPUTE_PIPE_MBAR_OFFSET>(g.down_globals, warp_id, __smem_base_addr, __mbar_base_addr, __tmem_base_addr, cluster_id, cta_rank, bitfield, buf_idx);
    } else if (warp_id == 3 && elect_thread()) {
      down::residual_warp<typename CONFIG::DOWN, CONFIG::STORE_PIPE_HANDOFF_BARRIER>(g.down_globals, __smem_base_addr, __mbar_base_addr, cluster_id, cta_rank);
    }
    return;
  } else if (warpgroup_id == 1) {
    // relinquish registers
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(24));
    return;
  } else {
    // request registers
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(224));

    uint32_t cluster_id;
    asm volatile("mov.u32 %0, %%clusterid.x;\n" : "=r"(cluster_id));

    uint32_t cta_rank;
    asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(cta_rank));

    uint32_t lane_id;
    asm volatile("mov.u32 %0, %%laneid;\n" : "=r"(lane_id));

    gate::store_warpgroup<typename CONFIG::GATE, CONFIG::STORE_PIPE_HANDOFF_BARRIER>(g.gate_globals, warpgroup_id, warp_id, __smem_base_addr, __mbar_base_addr, __tmem_base_addr, cluster_id, cta_rank, lane_id);
    down::store_warpgroup<typename CONFIG::DOWN>(g.down_globals, warpgroup_id, warp_id, __smem_base_addr, __mbar_base_addr, __tmem_base_addr, cluster_id, cta_rank, lane_id);
  }

  // guarantee store warpgroups are finished with tmem
  asm volatile("barrier.cta.sync %0, %1;\n" :: "n"(CONFIG::TMEM_DEALLOC_BARRIER), "n"(2 * WARPGROUP_SIZE) : "memory");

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
}

#ifndef TEST_COMPILE

#include <chrono>
#include <thread>
#include "sampler.cuh"

template<typename CONFIG>
__host__ void benchmark(uint32_t T, uint32_t D, uint32_t I) {
  std::cout << "Shape - Sequence Length: " << T << ", Hidden Dimension: " << D << ", MLP Intermediate Dimension: " << I << std::endl;

  gate::benchmark<typename CONFIG::GATE> gate_bench;
  down::benchmark<typename CONFIG::DOWN> down_bench;

  // cooldown between benchmarks
  std::this_thread::sleep_for(std::chrono::milliseconds(1000));

  // l2 cache eviction - multiple buffer groups
  int l2_cache_size;
  CHECK_CUDA(cudaDeviceGetAttribute(&l2_cache_size, cudaDevAttrL2CacheSize, 0));
  const size_t cache_footprint = gate_bench.cache_footprint(T, D, I) + down_bench.cache_footprint(T, D, I);
  const size_t min_cache_footprint = size_t(l2_cache_size) * 3;
  const size_t buf_count = (cache_footprint > min_cache_footprint) ? 1 : (min_cache_footprint / cache_footprint) + 1;

  // allocate device memory
  const size_t size_task_status = T / CONFIG::GATE::BM;
  std::vector<uint32_t*> task_status_ptrs(buf_count);
  for (size_t i = 0; i < buf_count; i++) {
    CHECK_CUDA(cudaMalloc(&task_status_ptrs[i], size_task_status * sizeof(uint32_t)));
  }
  gate_bench.allocate_device_memory(buf_count);
  down_bench.allocate_device_memory(buf_count, gate_bench.z_ptrs);
  std::cout << "Allocated device memory" << std::endl;

  // initialize device memory with random values
  constexpr uint64_t seed = 2024;
  for (size_t i = 0; i < buf_count; i++) {
    util::fill<uint32_t, util::FillMode::CONSTANT>(task_status_ptrs[i], size_task_status, 0.0f);
  }
  gate_bench.template initialize_device_memory<seed>(buf_count);
  down_bench.template initialize_device_memory<seed>(buf_count);
  CHECK_CUDA(cudaDeviceSynchronize());
  std::cout << "Initialized device memory" << std::endl;

  // prepare kernel inputs
  std::vector<gate::globals> gate_globals = gate_bench.prepare_kernel_inputs(T, D, I, buf_count, task_status_ptrs);
  std::vector<down::globals> down_globals = down_bench.prepare_kernel_inputs(T, D, I, buf_count, task_status_ptrs);

  std::vector<globals> g;
  for (size_t i = 0; i < buf_count; i++) {
    g.push_back(globals{gate_globals[i], down_globals[i]});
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

  // iters
  constexpr size_t warmup_iters = 250;
  constexpr size_t benchmark_iters = 100;

  // capture warmup graph
  CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
  for (size_t i = 0; i < warmup_iters; i++) {
    size_t idx = i % buf_count;
    CHECK_CUDA(cudaLaunchKernelEx(launch_config, kernel<CONFIG>, g[idx]));
    CHECK_CUDA(cudaMemsetAsync(task_status_ptrs[idx], 0, size_task_status * sizeof(uint32_t), stream));
  }
  CHECK_CUDA(cudaStreamEndCapture(stream, &warmup_graph));
  CHECK_CUDA(cudaGraphInstantiate(&warmup_exec, warmup_graph, 0));

  // capture benchmark graph
  CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
  for (size_t i = 0; i < benchmark_iters; i++) {
    size_t idx = i % buf_count;
    CHECK_CUDA(cudaLaunchKernelEx(launch_config, kernel<CONFIG>, g[idx]));
    CHECK_CUDA(cudaMemsetAsync(task_status_ptrs[idx], 0, size_task_status * sizeof(uint32_t), stream));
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
  const uint64_t flops = gate_bench.flops(T, D, I) + down_bench.flops(T, D, I);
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
    CHECK_CUDA(cudaFree(task_status_ptrs[i]));
  }
  gate_bench.clean_up(buf_count);
  down_bench.clean_up(buf_count);
}

__host__
int main() {
  benchmark<config<4, 2, 1, 4, 1, 4>>(8192, 8192, 8192);
}

#else

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

template<typename CONFIG>
__host__ void test(gate::test_params &gate_test_params, down::test_params &down_test_params, cudaStream_t stream) {
  gate::test<typename CONFIG::GATE> gate_test;
  down::test<typename CONFIG::DOWN> down_test;

  // prepare kernel inputs
  gate::globals gate_globals = gate_test.prepare_kernel_inputs(gate_test_params);
  down::globals down_globals = down_test.prepare_kernel_inputs(down_test_params);
  globals g{gate_globals, down_globals};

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

__host__
void test_entrypoint(const at::Tensor& X, const at::Tensor& WG, const at::Tensor& WU, at::Tensor& Z1, const at::Tensor& row_scale_ptr,
                     const at::Tensor& WD, const at::Tensor& R, at::Tensor& Z2, const at::Tensor& gamma_ptr, at::Tensor& ss_ptr,
                     uint32_t T, uint32_t D, uint32_t I,
                     at::Tensor& task_status_ptr) {
  gate::test_params gate_test_params{
    reinterpret_cast<__nv_bfloat16*>(X.data_ptr<at::BFloat16>()),
    reinterpret_cast<__nv_bfloat16*>(WG.data_ptr<at::BFloat16>()),
    reinterpret_cast<__nv_bfloat16*>(WU.data_ptr<at::BFloat16>()),
    reinterpret_cast<__nv_bfloat16*>(Z1.data_ptr<at::BFloat16>()),
    T, D, I,
    row_scale_ptr.data_ptr<float>(),
    reinterpret_cast<uint32_t*>(task_status_ptr.data_ptr<int32_t>())
  };
  down::test_params down_test_params{
    reinterpret_cast<__nv_bfloat16*>(Z1.data_ptr<at::BFloat16>()),
    reinterpret_cast<__nv_bfloat16*>(WD.data_ptr<at::BFloat16>()),
    reinterpret_cast<__nv_bfloat16*>(R.data_ptr<at::BFloat16>()),
    reinterpret_cast<__nv_bfloat16*>(Z2.data_ptr<at::BFloat16>()),
    T, D, I,
    gamma_ptr.data_ptr<float>(),
    ss_ptr.data_ptr<float>(),
    reinterpret_cast<uint32_t*>(task_status_ptr.data_ptr<int32_t>())
  };
  
  test<config<4, 2, 1, 4, 1, 4>>(gate_test_params, down_test_params, at::cuda::getCurrentCUDAStream());
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("test_entrypoint", &test_entrypoint,
        // gate params
        pybind11::arg("X"), pybind11::arg("WG"), pybind11::arg("WU"), pybind11::arg("Z1"), pybind11::arg("row_scale_ptr"),
        // down params
        pybind11::arg("WD"), pybind11::arg("R"), pybind11::arg("Z2"), pybind11::arg("gamma_ptr"), pybind11::arg("ss_ptr"),
        pybind11::arg("T"), pybind11::arg("D"), pybind11::arg("I"),
        pybind11::arg("task_status_ptr"));
}

#endif
