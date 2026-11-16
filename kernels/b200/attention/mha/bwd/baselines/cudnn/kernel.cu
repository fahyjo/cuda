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

static constexpr uint32_t HEAD_DIM = 128;

struct CudnnSDPA {
  cudnn::graph::Graph g;
  cudnnHandle_t handle;
  std::vector<std::unordered_map<cudnn::graph::Tensor_attributes::uid_t, void*>> variant_packs;
  void* workspace_ptr;

  __host__
  void init(std::vector<__nv_bfloat16*> q_ptrs, std::vector<__nv_bfloat16*> k_ptrs, std::vector<__nv_bfloat16*> v_ptrs,
            std::vector<__nv_bfloat16*> o_ptrs, std::vector<__nv_bfloat16*> dO_ptrs, std::vector<float*> stats_ptrs,
            std::vector<__nv_bfloat16*> dQ_ptrs, std::vector<__nv_bfloat16*> dK_ptrs, std::vector<__nv_bfloat16*> dV_ptrs,
            uint32_t B, uint32_t T, uint32_t d_model, uint32_t d_kv, size_t buf_count, cudaStream_t stream) {
    const uint32_t h = d_model / HEAD_DIM;
    const uint32_t h_kv = d_kv / HEAD_DIM;

    // build graph
    g.set_io_data_type(cudnn::DataType_t::BFLOAT16)
     .set_intermediate_data_type(cudnn::DataType_t::FLOAT)
     .set_compute_data_type(cudnn::DataType_t::FLOAT);

    // build inputs
    auto Q = g.tensor(cudnn::graph::Tensor_attributes()
              .set_name("Q")
              .set_dim({B, h, T, HEAD_DIM})
              .set_stride({int64_t(T) * d_model, HEAD_DIM, d_model, 1}));
    auto K = g.tensor(cudnn::graph::Tensor_attributes()
              .set_name("K")
              .set_dim({B, h_kv, T, HEAD_DIM})
              .set_stride({int64_t(T) * d_kv, HEAD_DIM, d_kv, 1}));
    auto V = g.tensor(cudnn::graph::Tensor_attributes()
              .set_name("V")
              .set_dim({B, h_kv, T, HEAD_DIM})
              .set_stride({int64_t(T) * d_kv, HEAD_DIM, d_kv, 1}));
    auto O = g.tensor(cudnn::graph::Tensor_attributes()
              .set_name("O")
              .set_dim({B, h, T, HEAD_DIM})
              .set_stride({int64_t(T) * d_model, HEAD_DIM, d_model, 1}));
    auto dO = g.tensor(cudnn::graph::Tensor_attributes()
               .set_name("dO")
               .set_dim({B, h, T, HEAD_DIM})
               .set_stride({int64_t(T) * d_model, HEAD_DIM, d_model, 1}));
    auto stats = g.tensor(cudnn::graph::Tensor_attributes()
                  .set_name("stats")
                  .set_dim({B, h, T, 1})
                  .set_stride({int64_t(h) * T, T, 1, 1})
                  .set_data_type(cudnn::DataType_t::FLOAT));
    Q->set_uid(1);
    K->set_uid(2);
    V->set_uid(3);
    O->set_uid(4);
    dO->set_uid(5);
    stats->set_uid(6);

    auto opts = cudnn::graph::SDPA_backward_attributes()
                  .set_name("sdpa_bwd")
                  .set_attn_scale(1.0f / std::sqrt((float)HEAD_DIM))
                  .set_diagonal_band_right_bound(0)
                  .set_diagonal_alignment(cudnn::DiagonalAlignment_t::TOP_LEFT)
                  .set_deterministic_algorithm(true);
    auto [dQ, dK, dV] = g.sdpa_backward(Q, K, V, O, dO, stats, opts);
    dQ->set_output(true).set_dim({B, h, T, HEAD_DIM}).set_stride({int64_t(T) * d_model, HEAD_DIM, d_model, 1}).set_uid(7);
    dK->set_output(true).set_dim({B, h_kv, T, HEAD_DIM}).set_stride({int64_t(T) * d_kv, HEAD_DIM, d_kv, 1}).set_uid(8);
    dV->set_output(true).set_dim({B, h_kv, T, HEAD_DIM}).set_stride({int64_t(T) * d_kv, HEAD_DIM, d_kv, 1}).set_uid(9);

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
      variant_packs.push_back({{1, q_ptrs[i]}, {2, k_ptrs[i]}, {3, v_ptrs[i]},
                               {4, o_ptrs[i]}, {5, dO_ptrs[i]}, {6, stats_ptrs[i]},
                               {7, dQ_ptrs[i]}, {8, dK_ptrs[i]}, {9, dV_ptrs[i]}});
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

template<uint32_t WARMUP_ITERS, uint32_t BENCHMARK_ITERS>
__host__ void benchmark(uint32_t B, uint32_t T, uint32_t d_model, uint32_t d_kv) {
  const uint32_t h = d_model / HEAD_DIM;
  const uint32_t h_kv = d_kv / HEAD_DIM;

  std::cout << "Batch Size: " << B << ", Sequence Length: " << T << ", Model Dimension: " << d_model << ", Head Dimension: " << HEAD_DIM
            << ", Q Heads: " << h << ", KV Heads: " << h_kv  << std::endl;

  // cooldown between benchmarks
  std::this_thread::sleep_for(std::chrono::milliseconds(1000));

  int l2_cache_size;
  CHECK_CUDA(cudaDeviceGetAttribute(&l2_cache_size, cudaDevAttrL2CacheSize, 0));
  const size_t size_qo = size_t(B) * T * d_model;
  const size_t size_kv = size_t(B) * T * d_kv;
  const size_t size_lse = size_t(B) * T * h;
  const size_t cache_footprint = (4 * size_qo * sizeof(__nv_bfloat16)) + (4 * size_kv * sizeof(__nv_bfloat16)) + (size_lse * sizeof(float));
  const size_t min_cache_footprint = size_t(l2_cache_size) * 3;
  const size_t buf_count = (cache_footprint > min_cache_footprint) ? 2 : (min_cache_footprint / cache_footprint) + 1;

  // allocate device memory
  std::vector<__nv_bfloat16*> q_ptrs(buf_count);
  std::vector<__nv_bfloat16*> k_ptrs(buf_count);
  std::vector<__nv_bfloat16*> v_ptrs(buf_count);
  std::vector<__nv_bfloat16*> o_ptrs(buf_count);

  std::vector<__nv_bfloat16*> dQ_ptrs(buf_count);
  std::vector<__nv_bfloat16*> dK_ptrs(buf_count);
  std::vector<__nv_bfloat16*> dV_ptrs(buf_count);
  std::vector<__nv_bfloat16*> dO_ptrs(buf_count);

  std::vector<float*> lse_ptrs(buf_count);

  for (size_t i = 0; i < buf_count; i++) {
    CHECK_CUDA(cudaMalloc(&q_ptrs[i], size_qo * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&k_ptrs[i], size_kv * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&v_ptrs[i], size_kv * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&o_ptrs[i], size_qo * sizeof(__nv_bfloat16)));

    CHECK_CUDA(cudaMalloc(&dQ_ptrs[i], size_qo * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&dK_ptrs[i], size_kv * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&dV_ptrs[i], size_kv * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&dO_ptrs[i], size_qo * sizeof(__nv_bfloat16)));

    CHECK_CUDA(cudaMalloc(&lse_ptrs[i], size_lse * sizeof(float)));
  }
  std::cout << "Allocated device memory" << std::endl;

  // initialize device memory with random values
  constexpr uint64_t seed = 2024;
  for (size_t i = 0; i < buf_count; i++) {
    util::fill<__nv_bfloat16, util::FillMode::UNIFORM>(q_ptrs[i], size_qo, seed + i * 100, -1.0f, 1.0f);
    util::fill<__nv_bfloat16, util::FillMode::UNIFORM>(k_ptrs[i], size_kv, seed + i * 100 + 1, -1.0f, 1.0f);
    util::fill<__nv_bfloat16, util::FillMode::UNIFORM>(v_ptrs[i], size_kv, seed + i * 100 + 2, -1.0f, 1.0f);
    util::fill<__nv_bfloat16, util::FillMode::UNIFORM>(o_ptrs[i], size_qo, seed + i * 100 + 5, -1.0f, 1.0f);

    util::fill<__nv_bfloat16, util::FillMode::CONSTANT>(dQ_ptrs[i], size_qo, 0.0f);
    util::fill<__nv_bfloat16, util::FillMode::CONSTANT>(dK_ptrs[i], size_kv, 0.0f);
    util::fill<__nv_bfloat16, util::FillMode::CONSTANT>(dV_ptrs[i], size_kv, 0.0f);
    util::fill<__nv_bfloat16, util::FillMode::UNIFORM>(dO_ptrs[i], size_qo, seed + i * 100 + 3, -1.0f, 1.0f);

    util::fill<float, util::FillMode::UNIFORM>(lse_ptrs[i], size_lse, seed + i * 100 + 4, 0.02f, 0.08f);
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
  sdpa.init(q_ptrs, k_ptrs, v_ptrs, o_ptrs, dO_ptrs, lse_ptrs, dQ_ptrs, dK_ptrs, dV_ptrs, B, T, d_model, d_kv, buf_count, stream);

  // eager launch every variant pack before graph capture
  for (size_t i = 0; i < buf_count; i++) {
    sdpa.launch(i);
  }
  CHECK_CUDA(cudaStreamSynchronize(stream));

  // capture warmup graph
  CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
  for (size_t i = 0; i < WARMUP_ITERS; i++) {
    size_t idx = i % buf_count;
    sdpa.launch(idx);
  }
  CHECK_CUDA(cudaStreamEndCapture(stream, &warmup_graph));
  CHECK_CUDA(cudaGraphInstantiate(&warmup_exec, warmup_graph, 0));

  // capture benchmark graph
  CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
  for (size_t i = 0; i < BENCHMARK_ITERS; i++) {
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

  const double runtime_ms = double(ms) / BENCHMARK_ITERS;
  const double runtime_us = runtime_ms * 1000.0;
  const double runtime_s = runtime_ms / 1000.0;
  const uint64_t flops = uint64_t(5) * B * h * T * T * HEAD_DIM;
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
  sdpa.destroy();
  CHECK_CUDA(cudaStreamDestroy(stream));
  for (size_t i = 0; i < buf_count; i++) {
    CHECK_CUDA(cudaFree(q_ptrs[i]));
    CHECK_CUDA(cudaFree(k_ptrs[i]));
    CHECK_CUDA(cudaFree(v_ptrs[i]));
    CHECK_CUDA(cudaFree(o_ptrs[i]));

    CHECK_CUDA(cudaFree(dQ_ptrs[i]));
    CHECK_CUDA(cudaFree(dK_ptrs[i]));
    CHECK_CUDA(cudaFree(dV_ptrs[i]));
    CHECK_CUDA(cudaFree(dO_ptrs[i]));

    CHECK_CUDA(cudaFree(lse_ptrs[i]));
  }
}

__host__
int main() {
  benchmark<876, 438>(2, 8192, 4096, 1024);
  // benchmark<790, 395>(2, 16384, 4096, 1024);
  // benchmark<192, 96>(2, 32768, 4096, 1024);
  // benchmark<64, 32>(2, 65536, 4096, 1024);

  // benchmark<3000, 1500>(2, 8192, 4096, 4096);
  // benchmark<790, 395>(2, 16384, 4096, 4096);
  // benchmark<192, 96>(2, 32768, 4096, 4096);
  // benchmark<64, 32>(2, 65536, 4096, 4096);
}

#else

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

__host__
void test(__nv_bfloat16* q_ptr, __nv_bfloat16* k_ptr, __nv_bfloat16* v_ptr, __nv_bfloat16* o_ptr,
          __nv_bfloat16* dO_ptr, float* lse_ptr,
          __nv_bfloat16* dQ_ptr, __nv_bfloat16* dK_ptr, __nv_bfloat16* dV_ptr,
          uint32_t B, uint32_t T, uint32_t d_model, uint32_t d_kv, cudaStream_t stream) {
  // init sdpa
  CudnnSDPA sdpa;
  sdpa.init({q_ptr}, {k_ptr}, {v_ptr}, {o_ptr}, {dO_ptr}, {lse_ptr}, {dQ_ptr}, {dK_ptr}, {dV_ptr}, B, T, d_model, d_kv, 1, stream);

  // launch kernel
  sdpa.launch(0);
  CHECK_CUDA(cudaGetLastError());
  CHECK_CUDA(cudaStreamSynchronize(stream));

  // clean up
  sdpa.destroy();
}

__host__
void test_entrypoint(const at::Tensor& Q, const at::Tensor& K, const at::Tensor& V, const at::Tensor& O,
                     const at::Tensor& dO, const at::Tensor& lse, const at::Tensor& delta,
                     at::Tensor& dQ, at::Tensor& dK, at::Tensor& dV,
                     uint32_t B, uint32_t T, uint32_t d_model, uint32_t d_kv) {
  at::Tensor dQ_bf16 = at::empty_like(dQ, dQ.options().dtype(at::kBFloat16));
  at::Tensor dK_bf16 = at::empty_like(dK, dK.options().dtype(at::kBFloat16));
  at::Tensor dV_bf16 = at::empty_like(dV, dV.options().dtype(at::kBFloat16));

  test(reinterpret_cast<__nv_bfloat16*>(Q.data_ptr<at::BFloat16>()),
       reinterpret_cast<__nv_bfloat16*>(K.data_ptr<at::BFloat16>()),
       reinterpret_cast<__nv_bfloat16*>(V.data_ptr<at::BFloat16>()),
       reinterpret_cast<__nv_bfloat16*>(O.data_ptr<at::BFloat16>()),
       reinterpret_cast<__nv_bfloat16*>(dO.data_ptr<at::BFloat16>()),
       const_cast<float*>(lse.data_ptr<float>()),
       reinterpret_cast<__nv_bfloat16*>(dQ_bf16.data_ptr<at::BFloat16>()),
       reinterpret_cast<__nv_bfloat16*>(dK_bf16.data_ptr<at::BFloat16>()),
       reinterpret_cast<__nv_bfloat16*>(dV_bf16.data_ptr<at::BFloat16>()),
       B, T, d_model, d_kv,
       at::cuda::getCurrentCUDAStream());

  dQ.copy_(dQ_bf16);
  dK.copy_(dK_bf16);
  dV.copy_(dV_bf16);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("test_entrypoint", &test_entrypoint,
        pybind11::arg("Q"), pybind11::arg("K"), pybind11::arg("V"), pybind11::arg("O"),
        pybind11::arg("dO"), pybind11::arg("lse"), pybind11::arg("delta"),
        pybind11::arg("dQ"), pybind11::arg("dK"), pybind11::arg("dV"),
        pybind11::arg("B"), pybind11::arg("T"), pybind11::arg("d_model"), pybind11::arg("d_kv"));
}

#endif
