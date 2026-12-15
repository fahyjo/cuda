#include <cuda.h>
#include <cuda_bf16.h>
#include "../common.cuh"
#include "macros.cuh"
#include "util.cuh"

namespace util = bench::util;

namespace tasks::rms_norm {

template<uint32_t _MBAR_OFFSET>
struct config {
  // output D tile dims
  static constexpr uint32_t BM = 128;
  static constexpr uint32_t BN = 256;

  // tma swizzle dims
  static constexpr uint32_t LOAD_TMA_K = 32;
  static constexpr uint32_t STORE_TMA_K = 64;

  // load pipe
  static constexpr uint32_t LOAD_PIPE_DEPTH = 8;
  static constexpr uint32_t LOAD_PIPE_OFFSET = 0;

  static constexpr uint32_t LOAD_PIPE_MBARS = LOAD_PIPE_DEPTH * 2;
  static constexpr uint32_t LOAD_PIPE_MBAR_OFFSET = _MBAR_OFFSET;

  static constexpr uint32_t LOAD_PIPE_BUFFER_SIZE = BM * LOAD_TMA_K * sizeof(float);
  static constexpr uint32_t LOAD_PIPE_BUFFER_WIDTH = LOAD_TMA_K * sizeof(float);

  // store pipe
  static constexpr uint32_t STORE_PIPE_DEPTH = 4;
  static constexpr uint32_t STORE_PIPE_OFFSET = LOAD_PIPE_OFFSET + (LOAD_PIPE_DEPTH * LOAD_PIPE_BUFFER_SIZE);

  static constexpr uint32_t STORE_PIPE_MBARS = STORE_PIPE_DEPTH * 2;
  static constexpr uint32_t STORE_PIPE_MBAR_OFFSET = LOAD_PIPE_MBAR_OFFSET + (LOAD_PIPE_MBARS * 8);

  static constexpr uint32_t STORE_PIPE_BUFFER_SIZE = BM * STORE_TMA_K * sizeof(__nv_bfloat16);
  static constexpr uint32_t STORE_PIPE_BUFFER_WIDTH = STORE_TMA_K * sizeof(__nv_bfloat16);

  // load / store stages per task
  static constexpr uint32_t LOAD_STAGES = BN / LOAD_TMA_K;
  static constexpr uint32_t STORE_STAGES = BN / STORE_TMA_K;

  // task id -> tile coordinate mapping
  static constexpr uint32_t TASK_SIZE = BM * BN;

  // local totals
  static constexpr uint32_t MBARS = LOAD_PIPE_MBARS + STORE_PIPE_MBARS;
  static constexpr uint32_t SMEM_SIZE = STORE_PIPE_OFFSET + (STORE_PIPE_DEPTH * STORE_PIPE_BUFFER_SIZE);
};

struct globals {
  const CUtensorMap x_tmap;
  const CUtensorMap z_tmap;

  const uint32_t T;
  const uint32_t d_model;

  __nv_bfloat16 const* gamma_ptr;
  float* ss_ptr;
};

template<typename CONFIG>
__device__ __forceinline__
void mbarrier_init(const uint32_t __mbar_base_addr) {
  const uint32_t load_pipe_mbar_addr = __mbar_base_addr + CONFIG::LOAD_PIPE_MBAR_OFFSET;
  const uint32_t store_pipe_mbar_addr = __mbar_base_addr + CONFIG::STORE_PIPE_MBAR_OFFSET;

  // initialize load pipe mbarriers
  #pragma unroll
  for (int i = 0; i < CONFIG::LOAD_PIPE_DEPTH; i++) {
    // load warp sends full completion signal
    const uint32_t full_mbar_addr = load_pipe_mbar_addr + (i * 16);
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(full_mbar_addr), "n"(1));

    // each norm warp sends empty completion signal
    const uint32_t empty_mbar_addr = full_mbar_addr + 8;
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(empty_mbar_addr), "n"(4));
  }

  // initialize store pipe mbarriers
  #pragma unroll
  for (int i = 0; i < CONFIG::STORE_PIPE_DEPTH; i++) {
    // each norm warp sends full completion signal
    const uint32_t full_mbar_addr = store_pipe_mbar_addr + (i * 16);
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(full_mbar_addr), "n"(4));

    // store warp sends empty completion signal
    const uint32_t empty_mbar_addr = full_mbar_addr + 8;
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(empty_mbar_addr), "n"(1));
  }
}

template<typename CONFIG>
__device__ __forceinline__
void load_warp(const globals &g,
               const uint32_t __smem_base_addr, const uint32_t __mbar_base_addr,
               const uint32_t cluster_id, const uint32_t cta_rank) {
  const uint32_t grid_n = g.d_model / CONFIG::BN;

  const uint32_t problem_size = g.T * g.d_model;
  const uint32_t num_tasks = problem_size / CONFIG::TASK_SIZE;

  const uint32_t load_pipe_addr = __smem_base_addr + CONFIG::LOAD_PIPE_OFFSET;
  const uint32_t load_pipe_mbar_addr = __mbar_base_addr + CONFIG::LOAD_PIPE_MBAR_OFFSET;

  uint32_t bitfield = 0xFFFF0000;
  uint32_t buf_idx = 0;

  // create cache policy
  uint64_t cache_policy;
  constexpr float fraction = 1.0f;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, %1;\n" : "=l"(cache_policy) : "f"(fraction));

  for (int task_id = (cluster_id * 2) + cta_rank; task_id < num_tasks; task_id += 2 * NUM_CLUSTERS) {
    const uint32_t task_m = task_id / grid_n;
    const uint32_t task_n = task_id % grid_n;
    const uint32_t offset_m = task_m * CONFIG::BM;
    const uint32_t task_offset_col = task_n * CONFIG::LOAD_STAGES;

    #pragma unroll 1
    for (int iter_stage = 0; iter_stage < CONFIG::LOAD_STAGES; iter_stage++) {
      // wait on empty mbarrier
      const uint32_t full_mbar_addr = load_pipe_mbar_addr + (buf_idx * 16);
      const uint32_t empty_mbar_addr = full_mbar_addr + 8;
      mbarrier_try_wait(empty_mbar_addr, (bitfield >> 16) & 0x1);

      // execute arrive / expect-tx operation on full mbarrier
      asm volatile("mbarrier.arrive.expect_tx.relaxed.cta.shared::cta.b64 _, [%0], %1;\n"
                  :: "r"(full_mbar_addr), "n"(CONFIG::LOAD_PIPE_BUFFER_SIZE) : "memory");

      // issue tma
      // execute complete-tx operation on full mbarrier
      const uint32_t buf_addr = load_pipe_addr + (buf_idx * CONFIG::LOAD_PIPE_BUFFER_SIZE);
      const uint32_t offset_col = task_offset_col + iter_stage;
      asm volatile("cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint [%0], [%1, {%2, %3, %4}], [%5], %6;\n"
                  :: "r"(buf_addr), "l"((const void*)&g.x_tmap), "n"(0), "r"(offset_m), "r"(offset_col), "r"(full_mbar_addr), "l"(cache_policy) : "memory");

      // flip empty phase when cycle through buffers
      buf_idx = (buf_idx + 1) % CONFIG::LOAD_PIPE_DEPTH;
      if (buf_idx == 0) {
        bitfield ^= (0x1 << 16);
      }
    }
  }
}

template<typename CONFIG>
__device__ __forceinline__
void store_warp(const globals &g,
                const uint32_t __smem_base_addr, const uint32_t __mbar_base_addr,
                const uint32_t cluster_id, const uint32_t cta_rank) {
  const uint32_t grid_n = g.d_model / CONFIG::BN;

  const uint32_t problem_size = g.T * g.d_model;
  const uint32_t num_tasks = problem_size / CONFIG::TASK_SIZE;

  const uint32_t store_pipe_addr = __smem_base_addr + CONFIG::STORE_PIPE_OFFSET;
  const uint32_t store_pipe_mbar_addr = __mbar_base_addr + CONFIG::STORE_PIPE_MBAR_OFFSET;

  uint32_t bitfield = 0xFFFF0000;
  uint32_t buf_idx = 0;
  bool prev_buf_pending = false;

  // create cache policy
  uint64_t cache_policy;
  constexpr float fraction = 1.0f;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, %1;\n" : "=l"(cache_policy) : "f"(fraction));

  for (int task_id = (cluster_id * 2) + cta_rank; task_id < num_tasks; task_id += 2 * NUM_CLUSTERS) {
    const uint32_t task_m = task_id / grid_n;
    const uint32_t task_n = task_id % grid_n;
    const uint32_t offset_m = task_m * CONFIG::BM;
    const uint32_t task_offset_col = task_n * CONFIG::STORE_STAGES;

    #pragma unroll 1
    for (int iter_stage = 0; iter_stage < CONFIG::STORE_STAGES; iter_stage++) {
      // wait on full mbarrier
      const uint32_t full_mbar_addr = store_pipe_mbar_addr + (buf_idx * 16);
      mbarrier_try_wait(full_mbar_addr, bitfield & 0x1);

      // issue tma store (smem -> gmem)
      const uint32_t buf_addr = store_pipe_addr + (buf_idx * CONFIG::STORE_PIPE_BUFFER_SIZE);
      const uint32_t offset_col = task_offset_col + iter_stage;
      asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.tile.bulk_group.L2::cache_hint [%0, {%1, %2, %3}], [%4], %5;\n"
                  :: "l"((const void*)&g.z_tmap), "n"(0), "r"(offset_m), "r"(offset_col), "r"(buf_addr), "l"(cache_policy) : "memory");
      asm volatile("cp.async.bulk.commit_group;\n");

      // guarantee every tma store but the most recent has finished reading its store pipe buffer
      asm volatile("cp.async.bulk.wait_group.read %0;\n" :: "n"(1) : "memory");

      // execute mbarrier arrive operation on the previous buffer's empty mbarrier
      if (prev_buf_pending) {
        const uint32_t prev_buf_idx = (buf_idx + CONFIG::STORE_PIPE_DEPTH - 1) % CONFIG::STORE_PIPE_DEPTH;
        const uint32_t empty_mbar_addr = store_pipe_mbar_addr + (prev_buf_idx * 16) + 8;
        asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];\n" :: "r"(empty_mbar_addr) : "memory");
      }
      prev_buf_pending = true;

      // flip full phase when cycle through buffers
      buf_idx = (buf_idx + 1) % CONFIG::STORE_PIPE_DEPTH;
      if (buf_idx == 0) {
        bitfield ^= 0x1;
      }
    }
  }

  // guarantee all tma stores have completed
  asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
}

template<typename CONFIG>
__device__ __forceinline__
void norm_warpgroup(const globals &g,
                    const uint32_t warp_id,
                    const uint32_t __smem_base_addr, const uint32_t __mbar_base_addr,
                    const uint32_t cluster_id, const uint32_t cta_rank, const uint32_t lane_id) {
  const uint32_t norm_warp_id = warp_id % 4;
  const uint32_t norm_lane_id = (norm_warp_id * WARP_SIZE) + lane_id;

  const uint32_t grid_n = g.d_model / CONFIG::BN;

  const uint32_t problem_size = g.T * g.d_model;
  const uint32_t num_tasks = problem_size / CONFIG::TASK_SIZE;

  const uint64_t gamma_base_addr = static_cast<uint64_t>(__cvta_generic_to_global(g.gamma_ptr));
  const uint64_t ss_base_addr = static_cast<uint64_t>(__cvta_generic_to_global(g.ss_ptr));

  const uint32_t load_pipe_addr = __smem_base_addr + CONFIG::LOAD_PIPE_OFFSET;
  const uint32_t store_pipe_addr = __smem_base_addr + CONFIG::STORE_PIPE_OFFSET;

  const uint32_t load_pipe_mbar_addr = __mbar_base_addr + CONFIG::LOAD_PIPE_MBAR_OFFSET;
  const uint32_t store_pipe_mbar_addr = __mbar_base_addr + CONFIG::STORE_PIPE_MBAR_OFFSET;

  uint32_t bitfield = 0xFFFF0000;
  uint32_t load_pipe_buf_idx = 0;
  uint32_t store_pipe_buf_idx = 0;

  for (int task_id = (cluster_id * 2) + cta_rank; task_id < num_tasks; task_id += 2 * NUM_CLUSTERS) {
    const uint32_t task_n = task_id % grid_n;
    const uint32_t offset_n = task_n * CONFIG::BN;

    // tile-local, row-wise, squared-sum
    float ss = 0;

    #pragma unroll
    for (int iter_stage = 0; iter_stage < CONFIG::LOAD_STAGES; iter_stage++) {
      // load gamma (gmem -> rmem)
      uint32_t gamma[CONFIG::LOAD_TMA_K >> 1];
      const uint64_t gamma_addr = gamma_base_addr + ((offset_n + (iter_stage * CONFIG::LOAD_TMA_K)) * sizeof(__nv_bfloat16));
      #pragma unroll
      for (int i = 0; i < CONFIG::LOAD_TMA_K >> 3; i++) {
        const uint32_t idx = i * 4;
        asm volatile("ld.global.nc.v4.b32 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(gamma[idx]), "=r"(gamma[idx+1]), "=r"(gamma[idx+2]), "=r"(gamma[idx+3])
                    : "l"(gamma_addr + (i * 4 * sizeof(uint32_t))) : "memory");
      }

      // wait on full mbarrier
      const uint32_t load_full_mbar_addr = load_pipe_mbar_addr + (load_pipe_buf_idx * 16);
      mbarrier_try_wait(load_full_mbar_addr, bitfield & 0x1);

      // load activation (smem -> rmem)
      float x[CONFIG::LOAD_TMA_K];
      const uint32_t load_row_addr = load_pipe_addr + (load_pipe_buf_idx * CONFIG::LOAD_PIPE_BUFFER_SIZE) + (norm_lane_id * CONFIG::LOAD_PIPE_BUFFER_WIDTH);
      #pragma unroll
      for (int i = 0; i < CONFIG::LOAD_TMA_K >> 2; i++) {
        const uint32_t swizzle_col = i ^ (lane_id & 0x7);
        const uint32_t swizzle_addr = load_row_addr + (swizzle_col * 16);
        const uint32_t idx = i * 4;
        asm volatile("ld.shared::cta.v4.f32 {%0, %1, %2, %3}, [%4];\n"
                    : "=f"(x[idx]), "=f"(x[idx+1]), "=f"(x[idx+2]), "=f"(x[idx+3])
                    : "r"(swizzle_addr) : "memory");
      }

      // guarantee all prior generic proxy reads are ordered before all subsequent async proxy writes
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");

      // guarantee every lane's generic proxy reads are ordered before the arrive below
      asm volatile("bar.warp.sync %0;\n" :: "n"(0xFFFFFFFF) : "memory");

      // each norm warp executes mbarrier arrive operation on empty mbarrier
      if (elect_thread()) {
        const uint32_t load_empty_mbar_addr = load_pipe_mbar_addr + (load_pipe_buf_idx * 16) + 8;
        asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];\n" :: "r"(load_empty_mbar_addr) : "memory");
      }

      // compute squared-sum
      float ss0, ss1, ss2, ss3;
      mul2(ss0, ss1, x[0], x[1], x[0], x[1]);
      mul2(ss2, ss3, x[2], x[3], x[2], x[3]);
      #pragma unroll
      for (int i = 4; i < CONFIG::LOAD_TMA_K; i += 4) {
        fma2(ss0, ss1, x[i], x[i+1], x[i], x[i+1], ss0, ss1);
        fma2(ss2, ss3, x[i+2], x[i+3], x[i+2], x[i+3], ss2, ss3);
      }
      add2(ss0, ss1, ss0, ss1, ss2, ss3);
      ss += ss0;
      ss += ss1;

      // apply gamma
      #pragma unroll
      for (int i = 0; i < CONFIG::LOAD_TMA_K >> 1; i++) {
        const float hi = __uint_as_float(gamma[i] & 0xFFFF0000u);
        const float lo = __uint_as_float(gamma[i] << 16);
        mul2(x[i*2], x[i*2+1], x[i*2], x[i*2+1], lo, hi);
      }

      // f32 -> bf16
      uint32_t x_bf16[CONFIG::LOAD_TMA_K >> 1];
      #pragma unroll
      for (int i = 0; i < CONFIG::LOAD_TMA_K >> 1; i++) {
        nv_bfloat162 packed = __float22bfloat162_rn({x[i*2], x[i*2+1]});
        x_bf16[i] = *reinterpret_cast<uint32_t*>(&packed);
      }

      if ((iter_stage & 1) == 0) {
        // wait on empty mbarrier
        const uint32_t store_empty_mbar_addr = store_pipe_mbar_addr + (store_pipe_buf_idx * 16) + 8;
        mbarrier_try_wait(store_empty_mbar_addr, (bitfield >> 16) & 0x1);
      }

      // store activation (rmem -> smem)
      const uint32_t store_row_addr = store_pipe_addr + (store_pipe_buf_idx * CONFIG::STORE_PIPE_BUFFER_SIZE) + (norm_lane_id * CONFIG::STORE_PIPE_BUFFER_WIDTH);
      #pragma unroll
      for (int i = 0; i < CONFIG::LOAD_TMA_K >> 3; i++) {
        const uint32_t swizzle_col = (((iter_stage & 1) * (CONFIG::LOAD_TMA_K >> 3)) + i) ^ (lane_id & 0x7);
        const uint32_t swizzle_addr = store_row_addr + (swizzle_col * 16);
        const uint32_t idx = i * 4;
        asm volatile("st.shared::cta.v4.b32 [%0], {%1, %2, %3, %4};\n"
                    :: "r"(swizzle_addr), "r"(x_bf16[idx]), "r"(x_bf16[idx+1]), "r"(x_bf16[idx+2]), "r"(x_bf16[idx+3]) : "memory");
      }

      if ((iter_stage & 1) == 1) {
        // guarantee all prior generic proxy writes are ordered before all subsequent async proxy reads
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");

        // guarantee every lane's generic proxy writes are ordered before the arrive below
        asm volatile("bar.warp.sync %0;\n" :: "n"(0xFFFFFFFF) : "memory");

        // each norm warp executes mbarrier arrive operation on full mbarrier
        if (elect_thread()) {
          const uint32_t store_full_mbar_addr = store_pipe_mbar_addr + (store_pipe_buf_idx * 16);
          asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];\n" :: "r"(store_full_mbar_addr) : "memory");
        }

        // flip empty phase when cycle through store pipe buffers
        store_pipe_buf_idx = (store_pipe_buf_idx + 1) % CONFIG::STORE_PIPE_DEPTH;
        if (store_pipe_buf_idx == 0) {
          bitfield ^= (0x1 << 16);
        }
      }

      // flip full phase when cycle through load pipe buffers
      load_pipe_buf_idx = (load_pipe_buf_idx + 1) % CONFIG::LOAD_PIPE_DEPTH;
      if (load_pipe_buf_idx == 0) {
        bitfield ^= 0x1;
      }
    }

    // store tile-local, row-wise, squared-sum (rmem -> gmem)
    const uint64_t ss_addr = ss_base_addr + (((task_id * CONFIG::BM) + norm_lane_id) * sizeof(float));
    asm volatile("st.global.L1::no_allocate.f32 [%0], %1;\n" :: "l"(ss_addr), "f"(ss));
  }
}

template<typename CONFIG, bool SOLO>
struct benchmark {
  size_t size_x;
  size_t size_gamma;
  size_t size_ss;
  size_t size_z;

  std::vector<float*> x_ptrs;
  std::vector<__nv_bfloat16*> gamma_ptrs;
  std::vector<float*> ss_ptrs;
  std::vector<__nv_bfloat16*> z_ptrs;

  __host__
  size_t cache_footprint(uint32_t B, uint32_t T, uint32_t d_model) {
    size_x = size_t(B) * T * d_model;
    size_gamma = size_t(d_model);
    size_ss = (size_t(B) * T * d_model) / CONFIG::BN;
    size_z = size_t(B) * T * d_model;

    return ((size_gamma + size_z) * sizeof(__nv_bfloat16)) + ((size_x + size_ss) * sizeof(float));
  }

  __host__
  void allocate_device_memory(size_t buf_count) {
    if constexpr (SOLO) {
      x_ptrs.resize(buf_count);
    }
    gamma_ptrs.resize(buf_count);
    ss_ptrs.resize(buf_count);
    z_ptrs.resize(buf_count);

    for (size_t i = 0; i < buf_count; i++) {
      if constexpr (SOLO) {
        CHECK_CUDA(cudaMalloc(&x_ptrs[i], size_x * sizeof(float)));
      }
      CHECK_CUDA(cudaMalloc(&gamma_ptrs[i], size_gamma * sizeof(__nv_bfloat16)));
      CHECK_CUDA(cudaMalloc(&ss_ptrs[i], size_ss * sizeof(float)));
      CHECK_CUDA(cudaMalloc(&z_ptrs[i], size_z * sizeof(__nv_bfloat16)));
    }
  }

  __host__
  void initialize_device_memory(size_t buf_count, uint64_t seed) {
    for (size_t i = 0; i < buf_count; i++) {
      if constexpr (SOLO) {
        util::fill<float, util::FillMode::UNIFORM>(x_ptrs[i], size_x, seed + i * 100, -1.0f, 1.0f);
      }
      util::fill<__nv_bfloat16, util::FillMode::UNIFORM>(gamma_ptrs[i], size_gamma, seed + i * 100 + 1, 0.02f, 0.08f);
      util::fill<float, util::FillMode::CONSTANT>(ss_ptrs[i], size_ss, 0.0f);
      util::fill<__nv_bfloat16, util::FillMode::CONSTANT>(z_ptrs[i], size_z, 0.0f);
    }
  }

  __host__
  std::vector<globals> prepare_kernel_inputs(size_t buf_count, uint32_t B, uint32_t T, uint32_t d_model,
                                             const std::vector<float*> &_x_ptrs = {}) {
    if constexpr (!SOLO) {
      if (_x_ptrs.size() != buf_count) {
        throw std::runtime_error("rms norm benchmark: expected " + std::to_string(buf_count) + " x input buffers, got " + std::to_string(_x_ptrs.size()));
      }
      x_ptrs = _x_ptrs;
    }

    std::vector<CUtensorMap> x_tmaps(buf_count);
    std::vector<CUtensorMap> z_tmaps(buf_count);

    for (size_t i = 0; i < buf_count; i++) {
      init_3d_tensor_map2<float, CONFIG::BM, CONFIG::LOAD_TMA_K, CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_FLOAT32, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B>(&x_tmaps[i], x_ptrs[i], B * T, d_model);
      init_3d_tensor_map2<__nv_bfloat16, CONFIG::BM, CONFIG::STORE_TMA_K, CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B>(&z_tmaps[i], z_ptrs[i], B * T, d_model);
    }

    std::vector<globals> g;
    for (size_t i = 0; i < buf_count; i++) {
      g.push_back(globals{x_tmaps[i], z_tmaps[i], B * T, d_model, gamma_ptrs[i], ss_ptrs[i]});
    }

    return g;
  }

  __host__
  void clean_up(size_t buf_count) {
    for (size_t i = 0; i < buf_count; i++) {
      if constexpr (SOLO) {
        CHECK_CUDA(cudaFree(x_ptrs[i]));
      }
      CHECK_CUDA(cudaFree(gamma_ptrs[i]));
      CHECK_CUDA(cudaFree(ss_ptrs[i]));
      CHECK_CUDA(cudaFree(z_ptrs[i]));
    }
  }
};

struct test_params {
  uint32_t B;
  uint32_t T;
  uint32_t d_model;

  float* x_ptr;
  __nv_bfloat16* gamma_ptr;
  float* ss_ptr;
  __nv_bfloat16* z_ptr;
};

template<typename CONFIG>
struct test {
  __host__ globals prepare_kernel_inputs(test_params &params) {
    const uint32_t rows = params.B * params.T;

    // prepare kernel inputs
    CUtensorMap x_tmap;
    init_3d_tensor_map2<float, CONFIG::BM, CONFIG::LOAD_TMA_K, CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_FLOAT32, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B>(&x_tmap, params.x_ptr, rows, params.d_model);

    CUtensorMap z_tmap;
    init_3d_tensor_map2<__nv_bfloat16, CONFIG::BM, CONFIG::STORE_TMA_K, CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B>(&z_tmap, params.z_ptr, rows, params.d_model);

    globals g{x_tmap, z_tmap, rows, params.d_model, params.gamma_ptr, params.ss_ptr};
    return g;
  }
};

}
