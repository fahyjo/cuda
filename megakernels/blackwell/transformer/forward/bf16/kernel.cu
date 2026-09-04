#include <cuda.h>
#include <cuda_bf16.h>
#include <iostream>
#include "common.cuh"
#include "macros.cuh"
#include "tasks/gate_up_scale_swiglu.cuh"
#include "util.cuh"

namespace gate = tasks::gate_up_scale_swiglu;
namespace util = bench::util;

template<typename _GATE>
struct config {
  // task configs
  using GATE = _GATE;

  // tmem config
  static constexpr uint32_t TMEM_DEALLOC_MBARS = 1;
  static constexpr uint32_t TMEM_DEALLOC_MBAR_OFFSET = GATE::TMEM_DEALLOC_MBAR_OFFSET;
  static constexpr uint32_t TMEM_COLS = 512;

  // totals
  static constexpr uint32_t MBARS = GATE::MBARS + TMEM_DEALLOC_MBARS;
  static constexpr uint32_t SMEM_SIZE = GATE::SMEM_SIZE;
};

struct globals {
  const gate::globals gate_globals;
};

template<typename CONFIG>
__cluster_dims__(2, 1, 1)
__block_size__((CTA_SIZE, 1, 1))
__launch_bounds__(CTA_SIZE, 1)
__global__ void kernel(const __grid_constant__ globals g) {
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
    // initialize gate mbarriers
    const uint32_t load_pipe_mbar_addr = __mbar_base_addr + CONFIG::GATE::LOAD_PIPE_MBAR_OFFSET;
    const uint32_t compute_pipe_mbar_addr = __mbar_base_addr + CONFIG::GATE::COMPUTE_PIPE_MBAR_OFFSET;
    const uint32_t tmem_dealloc_mbar_addr = __mbar_base_addr + CONFIG::GATE::TMEM_DEALLOC_MBAR_OFFSET;

    // initialize load pipe mbarriers
    #pragma unroll
    for (int i = 0; i < CONFIG::GATE::LOAD_PIPE_DEPTH; i++) {
      // cta 0 and cta 1 load warps send tma completion signal to cta 0
      const uint32_t tma_mbar_addr = load_pipe_mbar_addr + (i * 16);
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(tma_mbar_addr), "n"(2));

      // cta 0 compute warps send mma completion signal to both cta 0 and cta 1
      const uint32_t mma_mbar_addr = tma_mbar_addr + 8;
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(mma_mbar_addr), "n"(2));
    }

    // initialize compute pipe mbarriers
    #pragma unroll
    for (int i = 0; i < CONFIG::GATE::COMPUTE_PIPE_DEPTH; i++) {
      // cta 0 compute warps send compute completion signal to both cta 0 and cta 1
      const uint32_t compute_mbar_addr = compute_pipe_mbar_addr + (i * 16);
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(compute_mbar_addr), "n"(2));

      // cta 0 and cta 1 store warpgroup warps send store completion signal to cta 0
      const uint32_t store_mbar_addr = compute_mbar_addr + 8;
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(store_mbar_addr), "n"(16));
    }

    // initialize tmem dealloc mbarrier
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(tmem_dealloc_mbar_addr), "n"(1));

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

  // iterate through qkv projection tasks

  // iterate through attention tasks

  // iterate through out projection tasks

  // iterate through gate tasks
  gate::kernel<typename CONFIG::GATE>(g.gate_globals, __smem_base_addr, __mbar_base_addr, __tmem_base_addr);

  // iterate through down projection tasks
}

#ifndef TEST_COMPILE

#include <chrono>
#include <thread>
#include "sampler.cuh"

template<typename CONFIG>
__host__ void benchmark(uint32_t T, uint32_t D, uint32_t I) {
  std::cout << "Shape - Sequence Length: " << T << ", Hidden Dimension: " << D << ", MLP Intermediate Dimension: " << I << std::endl;

  gate::benchmark<typename CONFIG::GATE> gate_bench;

  // cooldown between benchmarks
  std::this_thread::sleep_for(std::chrono::milliseconds(1000));

  // l2 cache eviction - multiple buffer groups
  int l2_cache_size;
  CHECK_CUDA(cudaDeviceGetAttribute(&l2_cache_size, cudaDevAttrL2CacheSize, 0));
  const size_t cache_footprint = gate_bench.cache_footprint(T, D, I);
  const size_t min_cache_footprint = size_t(l2_cache_size) * 3;
  const size_t buf_count = (cache_footprint > min_cache_footprint) ? 1 : (min_cache_footprint / cache_footprint) + 1;

  // allocate device memory
  gate_bench.allocate_device_memory(buf_count);
  std::cout << "Allocated device memory" << std::endl;

  // initialize device memory with random values
  constexpr uint64_t seed = 2024;
  gate_bench.template initialize_device_memory<seed>(buf_count);
  CHECK_CUDA(cudaDeviceSynchronize());
  std::cout << "Initialized device memory" << std::endl;

  // prepare kernel inputs
  std::vector<gate::globals> gate_globals = gate_bench.prepare_kernel_inputs(T, D, I, buf_count);

  std::vector<globals> g;
  for (size_t i = 0; i < buf_count; i++) {
    g.push_back(globals{gate_globals[i]});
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
  constexpr size_t warmup_iters = 500;
  constexpr size_t benchmark_iters = 100;

  // capture warmup graph
  CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
  for (size_t i = 0; i < warmup_iters; i++) {
    size_t idx = i % buf_count;
    CHECK_CUDA(cudaLaunchKernelEx(launch_config, kernel<CONFIG>, g[idx]));
  }
  CHECK_CUDA(cudaStreamEndCapture(stream, &warmup_graph));
  CHECK_CUDA(cudaGraphInstantiate(&warmup_exec, warmup_graph, 0));

  // capture benchmark graph
  CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
  for (size_t i = 0; i < benchmark_iters; i++) {
    size_t idx = i % buf_count;
    CHECK_CUDA(cudaLaunchKernelEx(launch_config, kernel<CONFIG>, g[idx]));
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
  const uint64_t flops = gate_bench.flops(T, D, I);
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
  gate_bench.clean_up(buf_count);
}

__host__
int main() {
  using gate_config = gate::config<4, 2, 1, 4>;
  benchmark<config<gate_config>>(8192, 8192, 8192);
}

#else

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

template<typename CONFIG>
__host__ void test(gate::test_params &gate_test_params, cudaStream_t stream) {
  gate::test<typename CONFIG::GATE> gate_test;

  // prepare kernel inputs
  gate::globals gate_globals = gate_test.prepare_kernel_inputs(gate_test_params);
  globals g{gate_globals};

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
void test_entrypoint(const at::Tensor& X, const at::Tensor& WG, const at::Tensor& WU, at::Tensor& Z, uint32_t T, uint32_t D, uint32_t I, const at::Tensor& row_scale_ptr) {
  using gate_config = gate::config<4, 2, 1, 4>;
  gate::test_params gate_test_params{
    reinterpret_cast<__nv_bfloat16*>(X.data_ptr<at::BFloat16>()),
    reinterpret_cast<__nv_bfloat16*>(WG.data_ptr<at::BFloat16>()),
    reinterpret_cast<__nv_bfloat16*>(WU.data_ptr<at::BFloat16>()),
    reinterpret_cast<__nv_bfloat16*>(Z.data_ptr<at::BFloat16>()),
    T, D, I,
    row_scale_ptr.data_ptr<float>(),
  };
  test<config<gate_config>>(gate_test_params, at::cuda::getCurrentCUDAStream());
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("test_entrypoint", &test_entrypoint,
        pybind11::arg("X"), pybind11::arg("WG"), pybind11::arg("WU"), pybind11::arg("Z"),
        pybind11::arg("T"), pybind11::arg("D"), pybind11::arg("I"), pybind11::arg("row_scale_ptr"));
}

#endif
