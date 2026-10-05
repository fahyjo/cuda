#include <cuda.h>
#include <cuda_bf16.h>
#include "../common.cuh"
#include "macros.cuh"
#include "util.cuh"

namespace util = bench::util;

namespace tasks::out_residual_norm {

template<uint32_t _TASK_MODE, uint32_t _GROUP_SIZE>
struct config {
  // output D tile dims
  static constexpr uint32_t BM = 128;
  static constexpr uint32_t BN = 256;
  static constexpr uint32_t BK = 64;

  // tma swizzle dims
  static constexpr uint32_t LOAD_TMA_K = 64;
  static constexpr uint32_t RESIDUAL_LOAD_TMA_K = 32;

  // mma contraction dim
  static constexpr uint32_t MMA_K = 16;

  // mma instruction descriptor
  static constexpr uint32_t I_DESC = (1U << 4U)               // D = f32
                                   | (1U << 7U)               // A = bf16
                                   | (1U << 10U)              // B = bf16
                                   | (BN >> 3U << 17U)        // N dim
                                   | ((BM * 2) >> 4U << 24U); // M dim

  // load pipe
  static constexpr uint32_t LOAD_PIPE_DEPTH = 6;
  static constexpr uint32_t LOAD_PIPE_OFFSET = 0;

  static constexpr uint32_t LOAD_PIPE_MBARS = LOAD_PIPE_DEPTH * 2;
  static constexpr uint32_t LOAD_PIPE_MBAR_OFFSET = 0;

  static constexpr uint32_t A_PARTITION_SIZE = BM * LOAD_TMA_K * sizeof(__nv_bfloat16);
  static constexpr uint32_t B_PARTITION_SIZE = (BN >> 1) * LOAD_TMA_K * sizeof(__nv_bfloat16);
  static constexpr uint32_t LOAD_PIPE_BUFFER_SIZE = A_PARTITION_SIZE + B_PARTITION_SIZE;

  // compute pipe
  static constexpr uint32_t COMPUTE_PIPE_DEPTH = 2;
  static constexpr uint32_t COMPUTE_PIPE_OFFSET = 0;

  static constexpr uint32_t COMPUTE_PIPE_MBARS = COMPUTE_PIPE_DEPTH * 2;
  static constexpr uint32_t COMPUTE_PIPE_MBAR_OFFSET = LOAD_PIPE_MBAR_OFFSET + (LOAD_PIPE_MBARS * 8);

  // store config
  static constexpr uint32_t STORE_STAGES = BN / RESIDUAL_LOAD_TMA_K;

  static constexpr uint32_t STORE_BARRIER = 1;

  // residual pipe
  static constexpr uint32_t RESIDUAL_PIPE_DEPTH = 2;
  static constexpr uint32_t RESIDUAL_PIPE_OFFSET = LOAD_PIPE_OFFSET + (LOAD_PIPE_DEPTH * LOAD_PIPE_BUFFER_SIZE);

  static constexpr uint32_t RESIDUAL_PIPE_MBARS = RESIDUAL_PIPE_DEPTH;
  static constexpr uint32_t RESIDUAL_PIPE_MBAR_OFFSET = COMPUTE_PIPE_MBAR_OFFSET + (COMPUTE_PIPE_MBARS * 8);

  static constexpr uint32_t RESIDUAL_PIPE_BUFFER_SIZE = BM * RESIDUAL_LOAD_TMA_K * sizeof(float);
  static constexpr uint32_t RESIDUAL_PIPE_BUFFER_WIDTH = RESIDUAL_LOAD_TMA_K * sizeof(float);

  static constexpr uint32_t RESIDUAL_PIPE_BUFFER_EMPTY_BARRIER = 4;

  // gamma pipe
  static constexpr uint32_t GAMMA_PIPE_DEPTH = 1;
  static constexpr uint32_t GAMMA_PIPE_OFFSET = RESIDUAL_PIPE_OFFSET + (RESIDUAL_PIPE_DEPTH * RESIDUAL_PIPE_BUFFER_SIZE);

  static constexpr uint32_t GAMMA_PIPE_MBARS = GAMMA_PIPE_DEPTH;
  static constexpr uint32_t GAMMA_PIPE_MBAR_OFFSET = RESIDUAL_PIPE_MBAR_OFFSET + (RESIDUAL_PIPE_MBARS * 8);

  static constexpr uint32_t GAMMA_PIPE_BUFFER_SIZE = BN * sizeof(__nv_bfloat16);

  // task id -> tile coordinate mapping
  static constexpr uint32_t TASK_SIZE = 2 * BM * BN;
  static constexpr uint32_t TASK_MODE = _TASK_MODE;
  static constexpr uint32_t GROUP_SIZE = _GROUP_SIZE;
  
  // tmem config
  static constexpr uint32_t TMEM_DEALLOC_MBARS = 1;
  static constexpr uint32_t TMEM_DEALLOC_MBAR_OFFSET = GAMMA_PIPE_MBAR_OFFSET + (GAMMA_PIPE_MBARS * 8);
  static constexpr uint32_t TMEM_COLS = 512;

  // totals
  static constexpr uint32_t MBARS = LOAD_PIPE_MBARS + COMPUTE_PIPE_MBARS + RESIDUAL_PIPE_MBARS + GAMMA_PIPE_MBARS + TMEM_DEALLOC_MBARS;
  static constexpr uint32_t SMEM_SIZE = (LOAD_PIPE_DEPTH * LOAD_PIPE_BUFFER_SIZE) + (RESIDUAL_PIPE_DEPTH * RESIDUAL_PIPE_BUFFER_SIZE) + (GAMMA_PIPE_DEPTH * GAMMA_PIPE_BUFFER_SIZE);
};

struct globals {
  const CUtensorMap x_tmap;
  const CUtensorMap w_tmap;
  const CUtensorMap r_tmap;

  const uint32_t T;
  const uint32_t d_model;
  const uint32_t K;
  
  __nv_bfloat16 const* gamma_ptr;
  float* rs_ptr;
  __nv_bfloat16* z_ptr;
  float* ss_ptr;
};

template<typename CONFIG>
struct benchmark {
  size_t size_x;
  size_t size_w;
  size_t size_r;
  size_t size_gamma;
  size_t size_rs;
  size_t size_z;
  size_t size_ss;

  std::vector<__nv_bfloat16*> x_ptrs;
  std::vector<__nv_bfloat16*> w_ptrs;
  std::vector<float*> r_ptrs;
  std::vector<__nv_bfloat16*> gamma_ptrs;
  std::vector<float*> rs_ptrs;
  std::vector<__nv_bfloat16*> z_ptrs;
  std::vector<float*> ss_ptrs;

  __host__
  size_t cache_footprint(uint32_t B, uint32_t T, uint32_t d_model) {
    size_x = size_t(B) * T * d_model;
    size_w = size_t(d_model) * d_model;
    size_r = size_t(B) * T * d_model;
    size_gamma = size_t(d_model);
    size_rs = size_t(B) * T * d_model;
    size_z = size_t(B) * T * d_model;
    size_ss = (size_t(B) * T * d_model) / CONFIG::BN;

    return ((size_x + size_w + size_z + size_gamma) * sizeof(__nv_bfloat16)) + ((size_r + size_rs + size_ss) * sizeof(float));
  }

  __host__
  void allocate_device_memory(size_t buf_count, const std::vector<__nv_bfloat16*> &_x_ptrs, const std::vector<float*> &_r_ptrs) {
    x_ptrs = _x_ptrs;
    w_ptrs.resize(buf_count);
    r_ptrs = _r_ptrs;
    gamma_ptrs.resize(buf_count);
    rs_ptrs.resize(buf_count);
    z_ptrs.resize(buf_count);
    ss_ptrs.resize(buf_count);

    for (size_t i = 0; i < buf_count; i++) {
      CHECK_CUDA(cudaMalloc(&w_ptrs[i], size_w * sizeof(__nv_bfloat16)));
      CHECK_CUDA(cudaMalloc(&gamma_ptrs[i], size_gamma * sizeof(__nv_bfloat16)));
      CHECK_CUDA(cudaMalloc(&rs_ptrs[i], size_rs * sizeof(float)));
      CHECK_CUDA(cudaMalloc(&z_ptrs[i], size_z * sizeof(__nv_bfloat16)));
      CHECK_CUDA(cudaMalloc(&ss_ptrs[i], size_ss * sizeof(float)));
    }
  }

  __host__
  void initialize_device_memory(size_t buf_count, uint64_t seed, size_t seed_offset) {
    for (size_t i = 0; i < buf_count; i++) {
      util::fill<__nv_bfloat16, util::FillMode::UNIFORM>(w_ptrs[i], size_w, seed + i * 100 + seed_offset, -1.0f, 1.0f);
      util::fill<__nv_bfloat16, util::FillMode::UNIFORM>(gamma_ptrs[i], size_gamma, seed + i * 100 + seed_offset + 1, 0.02f, 0.08f);
      util::fill<float, util::FillMode::CONSTANT>(rs_ptrs[i], size_rs, 0.0f);
      util::fill<__nv_bfloat16, util::FillMode::CONSTANT>(z_ptrs[i], size_z, 0.0f);
      util::fill<float, util::FillMode::CONSTANT>(ss_ptrs[i], size_ss, 0.0f);
    }
  }

  __host__
  std::vector<globals> prepare_kernel_inputs(size_t buf_count, uint32_t B, uint32_t T, uint32_t d_model) {
    constexpr uint32_t W_BOX_HEIGHT = CONFIG::BN >> 1;
    std::vector<CUtensorMap> x_tmaps(buf_count);
    std::vector<CUtensorMap> w_tmaps(buf_count);
    std::vector<CUtensorMap> r_tmaps(buf_count);

    for (size_t i = 0; i < buf_count; i++) {
      init_3d_tensor_map2<__nv_bfloat16, CONFIG::BM, CONFIG::LOAD_TMA_K, CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B>(&x_tmaps[i], x_ptrs[i], B * T, d_model);
      init_3d_tensor_map2<__nv_bfloat16, W_BOX_HEIGHT, CONFIG::LOAD_TMA_K, CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B>(&w_tmaps[i], w_ptrs[i], d_model, d_model);
      init_3d_tensor_map2<float, CONFIG::BM, CONFIG::RESIDUAL_LOAD_TMA_K, CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_FLOAT32, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B>(&r_tmaps[i], r_ptrs[i], B * T, d_model);
    }

    std::vector<globals> g;
    for (size_t i = 0; i < buf_count; i++) {
      g.push_back(globals{x_tmaps[i], w_tmaps[i], r_tmaps[i], T, d_model, d_model, gamma_ptrs[i], rs_ptrs[i], z_ptrs[i], ss_ptrs[i]});
    }

    return g;
  }

  __host__
  uint64_t flops(uint32_t B, uint32_t T, uint32_t d_model) {
    return uint64_t(2) * B * T * d_model * d_model;
  }

  __host__
  void clean_up(size_t buf_count) {
    for (size_t i = 0; i < buf_count; i++) {
      CHECK_CUDA(cudaFree(w_ptrs[i]));
      CHECK_CUDA(cudaFree(gamma_ptrs[i]));
      CHECK_CUDA(cudaFree(rs_ptrs[i]));
      CHECK_CUDA(cudaFree(z_ptrs[i]));
      CHECK_CUDA(cudaFree(ss_ptrs[i]));
    }
  }
};
}
