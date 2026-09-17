#include <cudnn_frontend.h>
#include <cuda_bf16.h>
#include <cmath>
#include <iostream>
#include <unordered_map>
#include <vector>
#include "macros.cuh"
#include "util.cuh"

namespace cudnn = cudnn_frontend;
namespace util = bench::util;

struct CudnnSDPA {
  cudnn::graph::Graph g;
  cudnnHandle_t handle;
  std::vector<std::unordered_map<cudnn::graph::Tensor_attributes::uid_t, void*>> variant_packs;
  void* workspace_ptr;

  __host__
  void init(std::vector<__nv_bfloat16*> q_ptrs, std::vector<__nv_bfloat16*> k_ptrs, std::vector<__nv_bfloat16*> v_ptrs, std::vector<__nv_bfloat16*> o_ptrs,
            uint32_t B, uint32_t T, uint32_t h, uint32_t hd, size_t buf_count, cudaStream_t stream) {
    // build graph
    g.set_io_data_type(cudnn::DataType_t::BFLOAT16)
     .set_intermediate_data_type(cudnn::DataType_t::FLOAT)
     .set_compute_data_type(cudnn::DataType_t::FLOAT);

    // build inputs
    const int64_t stride_b = int64_t(h) * T * hd;
    const int64_t stride_t = int64_t(h) * hd;
    auto Q = g.tensor(cudnn::graph::Tensor_attributes()
              .set_name("Q")
              .set_dim({B, h, T, hd})
              .set_stride({stride_b, hd, stride_t, 1}));
    auto K = g.tensor(cudnn::graph::Tensor_attributes()
              .set_name("K")
              .set_dim({B, h, T, hd})
              .set_stride({stride_b, hd, stride_t, 1}));
    auto V = g.tensor(cudnn::graph::Tensor_attributes()
              .set_name("V")
              .set_dim({B, h, T, hd})
              .set_stride({stride_b, hd, stride_t, 1}));
    Q->set_uid(1);
    K->set_uid(2);
    V->set_uid(3);

    // build output
    auto opts = cudnn::graph::SDPA_attributes()
                  .set_name("sdpa")
                  .set_generate_stats(false)
                  .set_diagonal_alignment(cudnn::DiagonalAlignment_t::TOP_LEFT)
                  .set_diagonal_band_right_bound(0)
                  .set_attn_scale(1.0f / std::sqrt((float)hd));
    auto [O, stats] = g.sdpa(Q, K, V, opts);
    O->set_output(true).set_dim({B, h, T, hd}).set_stride({stride_b, hd, stride_t, 1});
    O->set_uid(4);

    // build graph
    CHECK_CUDNN(cudnnCreate(&handle));
    CHECK_CUDNN(cudnnSetStream(handle, stream));
    CHECK_CUDNN_FE(g.validate());
    CHECK_CUDNN_FE(g.build_operation_graph(handle));
    CHECK_CUDNN_FE(g.create_execution_plans({cudnn::HeurMode_t::A}));
    CHECK_CUDNN_FE(g.check_support(handle));
    CHECK_CUDNN_FE(g.build_plans(handle));

    // build variant packs
    for (size_t i = 0; i < buf_count; i++) {
      variant_packs.push_back({{1, q_ptrs[i]}, {2, k_ptrs[i]}, {3, v_ptrs[i]}, {4, o_ptrs[i]}});
    }

    // build workspace
    int64_t workspace_size = 0;
    CHECK_CUDNN_FE(g.get_workspace_size(workspace_size));

    workspace_ptr = nullptr;
    if (workspace_size > 0) {
      CHECK_CUDA(cudaMalloc(&workspace_ptr, workspace_size));
    }
  }

  __host__
  void launch(size_t idx) {
    CHECK_CUDNN_FE(g.execute(handle, variant_packs[idx], workspace_ptr));
  }

  __host__
  void destroy() {
    CHECK_CUDNN(cudnnDestroy(handle));
    CHECK_CUDA(cudaFree(workspace_ptr));
  }
};

#ifndef TEST_COMPILE

#include <chrono>
#include <thread>
#include "sampler.cuh"

__host__
void benchmark(uint32_t B, uint32_t T, uint32_t h, uint32_t hd) {
  std::cout << "Batch Size: " << B << ", Sequence Length: " << T << ", Heads: " << h << ", Head Dim: " << hd << std::endl;

  // cooldown between benchmarks
  std::this_thread::sleep_for(std::chrono::milliseconds(1000));

  int l2_cache_size;
  CHECK_CUDA(cudaDeviceGetAttribute(&l2_cache_size, cudaDevAttrL2CacheSize, 0));
  const size_t cache_footprint = size_t(4) * B * T * h * hd * sizeof(__nv_bfloat16);
  const size_t min_cache_footprint = size_t(l2_cache_size) * 3;
  const size_t buf_count = (cache_footprint > min_cache_footprint) ? 2 : (min_cache_footprint / cache_footprint) + 1;

  // allocate device memory
  std::vector<__nv_bfloat16*> q_ptrs(buf_count);
  std::vector<__nv_bfloat16*> k_ptrs(buf_count);
  std::vector<__nv_bfloat16*> v_ptrs(buf_count);
  std::vector<__nv_bfloat16*> o_ptrs(buf_count);

  const size_t size = size_t(B) * T * h * hd;
  for (size_t i = 0; i < buf_count; i++) {
    CHECK_CUDA(cudaMalloc(&q_ptrs[i], size * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&k_ptrs[i], size * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&v_ptrs[i], size * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&o_ptrs[i], size * sizeof(__nv_bfloat16)));
  }
  std::cout << "Allocated device memory" << std::endl;

  // initialize device memory with random values
  constexpr uint64_t seed = 2024;
  for (size_t i = 0; i < buf_count; i++) {
    util::fill<__nv_bfloat16, util::FillMode::UNIFORM>(q_ptrs[i], size, seed + i * 100, -1.0f, 1.0f);
    util::fill<__nv_bfloat16, util::FillMode::UNIFORM>(k_ptrs[i], size, seed + i * 100 + 1, -1.0f, 1.0f);
    util::fill<__nv_bfloat16, util::FillMode::UNIFORM>(v_ptrs[i], size, seed + i * 100 + 2, -1.0f, 1.0f);
    util::fill<__nv_bfloat16, util::FillMode::CONSTANT>(o_ptrs[i], size, 0.0f);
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

  // init sdpa
  CudnnSDPA sdpa;
  sdpa.init(q_ptrs, k_ptrs, v_ptrs, o_ptrs, B, T, h, hd, buf_count, stream);

  // iters
  constexpr size_t warmup_iters = 500;
  constexpr size_t benchmark_iters = 100;

  // eager launch every variant pack before graph capture
  for (size_t i = 0; i < buf_count; i++) {
    sdpa.launch(i);
  }
  CHECK_CUDA(cudaStreamSynchronize(stream));

  // capture warmup graph
  CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
  for (size_t i = 0; i < warmup_iters; i++) {
    size_t idx = i % buf_count;
    sdpa.launch(idx);
  }
  CHECK_CUDA(cudaStreamEndCapture(stream, &warmup_graph));
  CHECK_CUDA(cudaGraphInstantiate(&warmup_exec, warmup_graph, 0));

  // capture benchmark graph
  CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
  for (size_t i = 0; i < benchmark_iters; i++) {
    size_t idx = i % buf_count;
    sdpa.launch(idx);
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

  const double runtime_ms = double(ms) / benchmark_iters;
  const double runtime_us = runtime_ms * 1000.0;
  const double runtime_s = runtime_ms / 1000.0;
  const uint64_t flops = (uint64_t(2) * B * h * T * (T + 1) * hd);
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
    CHECK_CUDA(cudaFree(q_ptrs[i]));
    CHECK_CUDA(cudaFree(k_ptrs[i]));
    CHECK_CUDA(cudaFree(v_ptrs[i]));
    CHECK_CUDA(cudaFree(o_ptrs[i]));
  }
  sdpa.destroy();
}

__host__
int main() {
  benchmark(1, 32768, 32, 128);
}

#else

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

__host__
void test(__nv_bfloat16* Q, __nv_bfloat16* K, __nv_bfloat16* V, __nv_bfloat16* O,
          uint32_t B, uint32_t T, uint32_t h, uint32_t hd, cudaStream_t stream) {
  // init sdpa
  CudnnSDPA sdpa;
  sdpa.init({Q}, {K}, {V}, {O}, B, T, h, hd, 1, stream);

  // launch kernel
  sdpa.launch(0);
  CHECK_CUDA(cudaGetLastError());
  CHECK_CUDA(cudaStreamSynchronize(stream));

  // clean up
  sdpa.destroy();
}

__host__
void test_entrypoint(const at::Tensor& Q, const at::Tensor& K, const at::Tensor& V, at::Tensor& O,
                     uint32_t B, uint32_t T, uint32_t h, uint32_t hd) {
  test(reinterpret_cast<__nv_bfloat16*>(Q.data_ptr<at::BFloat16>()),
       reinterpret_cast<__nv_bfloat16*>(K.data_ptr<at::BFloat16>()),
       reinterpret_cast<__nv_bfloat16*>(V.data_ptr<at::BFloat16>()),
       reinterpret_cast<__nv_bfloat16*>(O.data_ptr<at::BFloat16>()),
       B, T, h, hd,
       at::cuda::getCurrentCUDAStream());
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("test_entrypoint", &test_entrypoint,
        pybind11::arg("Q"), pybind11::arg("K"), pybind11::arg("V"), pybind11::arg("O"),
        pybind11::arg("B"), pybind11::arg("T"), pybind11::arg("h"), pybind11::arg("hd"));
}

#endif
