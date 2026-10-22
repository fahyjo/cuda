#include <cuda.h>
#include <cuda_bf16.h>
#include "../common.cuh"
#include "macros.cuh"
#include "util.cuh"

namespace util = bench::util;

namespace tasks::out_residual_norm {

template<uint32_t _GAMMA_PIPE_MBAR_OFFSET, uint32_t _COMPUTE_PIPE_MBAR_OFFSET,
         uint32_t _MBAR_OFFSET, uint32_t _TASK_MODE, uint32_t _GROUP_SIZE>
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
  static constexpr uint32_t LOAD_PIPE_MBAR_OFFSET = _MBAR_OFFSET;

  static constexpr uint32_t A_PARTITION_SIZE = BM * LOAD_TMA_K * sizeof(__nv_bfloat16);
  static constexpr uint32_t B_PARTITION_SIZE = (BN >> 1) * LOAD_TMA_K * sizeof(__nv_bfloat16);
  static constexpr uint32_t LOAD_PIPE_BUFFER_SIZE = A_PARTITION_SIZE + B_PARTITION_SIZE;

  // compute pipe
  static constexpr uint32_t COMPUTE_PIPE_DEPTH = 2;
  static constexpr uint32_t COMPUTE_PIPE_OFFSET = 0;

  static constexpr uint32_t COMPUTE_PIPE_MBARS = COMPUTE_PIPE_DEPTH * 2;
  static constexpr uint32_t COMPUTE_PIPE_MBAR_OFFSET = _COMPUTE_PIPE_MBAR_OFFSET;

  // store config
  static constexpr uint32_t STORE_STAGES = BN / RESIDUAL_LOAD_TMA_K;

  static constexpr uint32_t STORE_BARRIER = 1;

  // residual pipe
  static constexpr uint32_t RESIDUAL_PIPE_DEPTH = 2;
  static constexpr uint32_t RESIDUAL_PIPE_OFFSET = LOAD_PIPE_OFFSET + (LOAD_PIPE_DEPTH * LOAD_PIPE_BUFFER_SIZE);

  static constexpr uint32_t RESIDUAL_PIPE_MBARS = RESIDUAL_PIPE_DEPTH;
  static constexpr uint32_t RESIDUAL_PIPE_MBAR_OFFSET = LOAD_PIPE_MBAR_OFFSET + (LOAD_PIPE_MBARS * 8);

  static constexpr uint32_t RESIDUAL_PIPE_BUFFER_SIZE = BM * RESIDUAL_LOAD_TMA_K * sizeof(float);
  static constexpr uint32_t RESIDUAL_PIPE_BUFFER_WIDTH = RESIDUAL_LOAD_TMA_K * sizeof(float);

  // residual pipe buffer 0 / 1 empty barriers
  static constexpr uint32_t RESIDUAL_PIPE_BUFFER_EMPTY_BARRIER_0 = 11;
  static constexpr uint32_t RESIDUAL_PIPE_BUFFER_EMPTY_BARRIER_1 = 15;

  // gamma pipe
  static constexpr uint32_t GAMMA_PIPE_DEPTH = 1;
  static constexpr uint32_t GAMMA_PIPE_OFFSET = RESIDUAL_PIPE_OFFSET + (RESIDUAL_PIPE_DEPTH * RESIDUAL_PIPE_BUFFER_SIZE);

  static constexpr uint32_t GAMMA_PIPE_MBARS = GAMMA_PIPE_DEPTH;
  static constexpr uint32_t GAMMA_PIPE_MBAR_OFFSET = _GAMMA_PIPE_MBAR_OFFSET;

  static constexpr uint32_t GAMMA_PIPE_BUFFER_SIZE = BN * sizeof(__nv_bfloat16);

  // task id -> tile coordinate mapping
  static constexpr uint32_t TASK_SIZE = 2 * BM * BN;
  static constexpr uint32_t TASK_MODE = _TASK_MODE;
  static constexpr uint32_t GROUP_SIZE = _GROUP_SIZE;

  // local totals
  static constexpr uint32_t MBARS = LOAD_PIPE_MBARS + RESIDUAL_PIPE_MBARS;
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
__device__ __forceinline__
void mbarrier_init(const uint32_t __mbar_base_addr) {
  const uint32_t load_pipe_mbar_addr = __mbar_base_addr + CONFIG::LOAD_PIPE_MBAR_OFFSET;
  const uint32_t residual_pipe_mbar_addr = __mbar_base_addr + CONFIG::RESIDUAL_PIPE_MBAR_OFFSET;

  // initialize load pipe mbarriers
  #pragma unroll
  for (int i = 0; i < CONFIG::LOAD_PIPE_DEPTH; i++) {
    // cta 0 and cta 1 load warps send tma completion signal to cta 0
    const uint32_t tma_mbar_addr = load_pipe_mbar_addr + (i * 16);
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(tma_mbar_addr), "n"(2));

    // cta 0 compute warp sends mma completion signal to both cta 0 and cta 1
    const uint32_t mma_mbar_addr = tma_mbar_addr + 8;
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(mma_mbar_addr), "n"(1));
  }

  // initialize residual pipe mbarriers
  #pragma unroll
  for (int i = 0; i < CONFIG::RESIDUAL_PIPE_DEPTH; i++) {
    // cta 0 / cta 1 load warps send tma completion signal to cta 0 / cta 1
    const uint32_t tma_mbar_addr = residual_pipe_mbar_addr + (i * 8);
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(tma_mbar_addr), "n"(1));
  }
}

template<typename CONFIG>
__device__ __forceinline__
void load_warp(const globals &g,
               const uint32_t __smem_base_addr, const uint32_t __mbar_base_addr,
               const uint32_t cluster_id, const uint32_t cta_rank) {
  const uint32_t grid_m = g.T / CONFIG::BM;
  const uint32_t grid_n = g.d_model / CONFIG::BN;
  const uint32_t grid_k = g.K / CONFIG::BK;

  const uint32_t problem_size = g.T * g.d_model;
  const uint32_t num_tasks = problem_size / CONFIG::TASK_SIZE;

  const uint32_t load_pipe_addr = __smem_base_addr + CONFIG::LOAD_PIPE_OFFSET;
  const uint32_t load_pipe_mbar_addr = __mbar_base_addr + CONFIG::LOAD_PIPE_MBAR_OFFSET;

  uint32_t bitfield = 0xFFFF0000;
  uint32_t buf_idx = 0;

  // create cache policy
  uint64_t cache_policy;
  constexpr float fraction = 1.0f;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, %1;\n" : "=l"(cache_policy) : "f"(fraction));

  for (int task_id = cluster_id; task_id < num_tasks; task_id += NUM_CLUSTERS) {
    const auto [task_m, task_n] = compute_task_coords<CONFIG>(task_id, grid_m >> 1, grid_n);
    const uint32_t offset_m = (task_m * 2 * CONFIG::BM) + (cta_rank * CONFIG::BM);
    const uint32_t offset_n = (task_n * CONFIG::BN) + (cta_rank * (CONFIG::BN >> 1));

    for (int iter_k = 0; iter_k < grid_k; iter_k++) {
      // wait on mma mbarrier
      const uint32_t mma_mbar_addr = load_pipe_mbar_addr + (buf_idx * 16) + 8;
      mbarrier_try_wait(mma_mbar_addr, (bitfield >> 16) & 0x1);

      // cta 0 and cta 1 execute arrive / expect-tx operation on cta 0 tma mbarrier
      const uint32_t tma_mbar_addr = (load_pipe_mbar_addr + (buf_idx * 16)) & 0xFEFFFFFF;
      asm volatile("mbarrier.arrive.expect_tx.relaxed.cta.shared::cluster.b64 _, [%0], %1;\n"
                  :: "r"(tma_mbar_addr), "n"(CONFIG::LOAD_PIPE_BUFFER_SIZE) : "memory");

      // issue tmas
      // cta 0 and cta 1 execute complete-tx operation on cta 0 tma mbarrier
      const uint32_t a_partition_addr = load_pipe_addr + (buf_idx * CONFIG::LOAD_PIPE_BUFFER_SIZE);
      const uint32_t b_partition_addr = a_partition_addr + CONFIG::A_PARTITION_SIZE;
      asm volatile("cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint [%0], [%1, {%2, %3, %4}], [%5], %6;\n"
                  :: "r"(a_partition_addr), "l"((const void*)&g.x_tmap), "n"(0), "r"(offset_m), "r"(iter_k), "r"(tma_mbar_addr), "l"(cache_policy) : "memory");
      asm volatile("cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint [%0], [%1, {%2, %3, %4}], [%5], %6;\n"
                  :: "r"(b_partition_addr), "l"((const void*)&g.w_tmap), "n"(0), "r"(offset_n), "r"(iter_k), "r"(tma_mbar_addr), "l"(cache_policy) : "memory");

      // flip mma phase when cycle through buffers
      buf_idx = (buf_idx + 1) % CONFIG::LOAD_PIPE_DEPTH;
      if (buf_idx == 0) {
        bitfield ^= (0x1 << 16);
      }
    }
  }
}

template<typename CONFIG>
__device__ __forceinline__
void compute_warp(const globals &g,
                  const uint32_t __smem_base_addr, const uint32_t __mbar_base_addr, const uint32_t __tmem_base_addr,
                  const uint32_t cluster_id,
                  uint32_t &global_bitfield) {
  const uint32_t grid_k = g.K / CONFIG::BK;

  const uint32_t problem_size = g.T * g.d_model;
  const uint32_t num_tasks = problem_size / CONFIG::TASK_SIZE;

  const uint32_t load_pipe_addr = __smem_base_addr + CONFIG::LOAD_PIPE_OFFSET;
  const uint32_t load_pipe_mbar_addr = __mbar_base_addr + CONFIG::LOAD_PIPE_MBAR_OFFSET;

  uint32_t bitfield = 0xFFFF0000;
  uint32_t buf_idx = 0;

  uint32_t compute_pipe_buf_idx = 0;
  const uint32_t compute_pipe_addr = __tmem_base_addr;
  const uint32_t compute_pipe_mbar_addr = __mbar_base_addr + CONFIG::COMPUTE_PIPE_MBAR_OFFSET;

  for (int task_id = cluster_id; task_id < num_tasks; task_id += NUM_CLUSTERS) {
    // wait on store mbarrier
    const uint32_t store_mbar_addr = compute_pipe_mbar_addr + (compute_pipe_buf_idx * 16) + 8;
    mbarrier_try_wait(store_mbar_addr, (global_bitfield >> 17) & 0x1);

    // guarantee all subsequent tcgen05.mma operations are ordered after all prior tcgen05.ld operations
    asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

    const uint32_t compute_buf_addr = compute_pipe_addr + (compute_pipe_buf_idx * CONFIG::BN);

    for (int iter_k = 0; iter_k < grid_k; iter_k++) {
      // wait on tma mbarrier
      const uint32_t tma_mbar_addr = load_pipe_mbar_addr + (buf_idx * 16);
      mbarrier_try_wait(tma_mbar_addr, bitfield & 0x1);

      // issue mma
      const uint32_t a_partition_addr = load_pipe_addr + (buf_idx * CONFIG::LOAD_PIPE_BUFFER_SIZE);
      const uint32_t b_partition_addr = a_partition_addr + CONFIG::A_PARTITION_SIZE;

      #pragma unroll
      for (int iter_mma = 0; iter_mma < 4; iter_mma++) {
        const uint64_t a_desc = make_tile_desc<CONFIG::LOAD_TMA_K>(a_partition_addr + (iter_mma * CONFIG::MMA_K * sizeof(__nv_bfloat16)));
        const uint64_t b_desc = make_tile_desc<CONFIG::LOAD_TMA_K>(b_partition_addr + (iter_mma * CONFIG::MMA_K * sizeof(__nv_bfloat16)));
        asm volatile(
          "{\n\t"
          ".reg .pred p;\n\t"
          "setp.ne.b32 p, %4, 0;\n\t"
          "tcgen05.mma.cta_group::2.kind::f16 [%0], %1, %2, %3, p;\n\t"
          "}\n\t"
          :: "r"(compute_buf_addr), "l"(a_desc), "l"(b_desc), "n"(CONFIG::I_DESC), "r"(iter_k | iter_mma)
        );
      }

      // commit mma
      // cta 0 executes mbarrier arrive operation on cta 0 and cta 1 mma mbarrier
      const uint32_t mma_mbar_addr = tma_mbar_addr + 8;
      constexpr uint16_t cta_mask = 0x0003;
      asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;\n"
                  :: "r"(mma_mbar_addr), "h"(cta_mask) : "memory");

      // flip tma phase when cycle through buffers
      buf_idx = (buf_idx + 1) % CONFIG::LOAD_PIPE_DEPTH;
      if (buf_idx == 0) {
        bitfield ^= 0x1;
      }
    }

    // cta 0 executes final mbarrier arrive operation on cta 0 and cta 1 compute mbarrier
    const uint32_t compute_mbar_addr = compute_pipe_mbar_addr + (compute_pipe_buf_idx * 16);
    constexpr uint16_t cta_mask = 0x0003;
    asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;\n"
                :: "r"(compute_mbar_addr), "h"(cta_mask) : "memory");

    // flip store phase when cycle through compute pipe buffers
    compute_pipe_buf_idx = (compute_pipe_buf_idx + 1) % CONFIG::COMPUTE_PIPE_DEPTH;
    if (compute_pipe_buf_idx == 0) {
      global_bitfield ^= (0x1 << 17);
    }
  }

  // restore compute pipe parity
  if (compute_pipe_buf_idx == 1) {
    // wait on buffer 1 store mbarrier
    const uint32_t store_mbar_addr = compute_pipe_mbar_addr + 16 + 8;
    mbarrier_try_wait(store_mbar_addr, (global_bitfield >> 17) & 0x1);

    // cta 0 executes mbarrier arrive operation on cta 0 and cta 1 buffer 1 compute mbarrier
    const uint32_t compute_mbar_addr = compute_pipe_mbar_addr + 16;
    constexpr uint16_t cta_mask = 0x0003;
    asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;\n"
                :: "r"(compute_mbar_addr), "h"(cta_mask) : "memory");

    // flip store phase
    global_bitfield ^= (0x1 << 17);
  }
}

template<typename CONFIG>
__device__ __forceinline__
void compute_warp_dead(const globals &g,
                       const uint32_t cluster_id,
                       uint32_t &global_bitfield) {
  const uint32_t problem_size = g.T * g.d_model;
  const uint32_t num_tasks = problem_size / CONFIG::TASK_SIZE;

  // flip store phase once per buffer 1 use
  const uint32_t cluster_tasks = (num_tasks - cluster_id + NUM_CLUSTERS - 1) / NUM_CLUSTERS;
  global_bitfield ^= (((cluster_tasks + 1) >> 1) & 0x1) << 17;
}

template<typename CONFIG>
__device__ __forceinline__
void residual_warp(const globals &g,
                   const uint32_t __smem_base_addr, const uint32_t __mbar_base_addr,
                   const uint32_t cluster_id, const uint32_t cta_rank) {
  const uint32_t grid_m = g.T / CONFIG::BM;
  const uint32_t grid_n = g.d_model / CONFIG::BN;

  const uint32_t problem_size = g.T * g.d_model;
  const uint32_t num_tasks = problem_size / CONFIG::TASK_SIZE;

  uint32_t buf_idx = 0;

  // create cache policy
  uint64_t cache_policy;
  constexpr float fraction = 1.0f;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, %1;\n" : "=l"(cache_policy) : "f"(fraction));

  const uint32_t residual_pipe_addr = __smem_base_addr + CONFIG::RESIDUAL_PIPE_OFFSET;
  const uint32_t residual_pipe_mbar_addr = __mbar_base_addr + CONFIG::RESIDUAL_PIPE_MBAR_OFFSET;

  for (int task_id = cluster_id; task_id < num_tasks; task_id += NUM_CLUSTERS) {
    const auto [task_m, task_n] = compute_task_coords<CONFIG>(task_id, grid_m >> 1, grid_n);
    const uint32_t offset_m = (task_m * 2 * CONFIG::BM) + (cta_rank * CONFIG::BM);
    const uint32_t task_offset_col = task_n * CONFIG::STORE_STAGES;

    #pragma unroll 1
    for (int iter_stage = 0; iter_stage < CONFIG::STORE_STAGES; iter_stage++) {
      // wait on store warpgroup buffer empty barrier
      const uint32_t barrier = buf_idx ? CONFIG::RESIDUAL_PIPE_BUFFER_EMPTY_BARRIER_1 : CONFIG::RESIDUAL_PIPE_BUFFER_EMPTY_BARRIER_0;
      asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(barrier), "n"(WARP_SIZE + WARPGROUP_SIZE) : "memory");

      // cta 0 / cta 1 execute arrive / expect-tx operation on cta 0 / cta 1 tma mbarrier
      const uint32_t tma_mbar_addr = residual_pipe_mbar_addr + (buf_idx * 8);
      asm volatile("mbarrier.arrive.expect_tx.relaxed.cta.shared::cta.b64 _, [%0], %1;\n"
                  :: "r"(tma_mbar_addr), "n"(CONFIG::RESIDUAL_PIPE_BUFFER_SIZE) : "memory");

      // issue tma
      // cta 0 / cta 1 execute complete-tx operation on cta 0 / cta 1 tma mbarrier
      const uint32_t buf_addr = residual_pipe_addr + (buf_idx * CONFIG::RESIDUAL_PIPE_BUFFER_SIZE);
      const uint32_t offset_col = task_offset_col + iter_stage;
      asm volatile("cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint [%0], [%1, {%2, %3, %4}], [%5], %6;\n"
                  :: "r"(buf_addr), "l"((const void*)&g.r_tmap), "n"(0), "r"(offset_m), "r"(offset_col), "r"(tma_mbar_addr), "l"(cache_policy) : "memory");

      // cycle through residual pipe buffers
      buf_idx = (buf_idx + 1) % CONFIG::RESIDUAL_PIPE_DEPTH;
    }
  }

  // consume the store warpgroup's final barrier arrivals so the residual pipe buffer empty barriers are left clean
  asm volatile("barrier.cta.sync %0, %1;\n" :: "n"(CONFIG::RESIDUAL_PIPE_BUFFER_EMPTY_BARRIER_0), "n"(WARP_SIZE + WARPGROUP_SIZE) : "memory");
  asm volatile("barrier.cta.sync %0, %1;\n" :: "n"(CONFIG::RESIDUAL_PIPE_BUFFER_EMPTY_BARRIER_1), "n"(WARP_SIZE + WARPGROUP_SIZE) : "memory");
}

template<typename CONFIG>
__device__ __forceinline__
void store_warpgroup(const globals &g,
                     const uint32_t warp_id,
                     const uint32_t __smem_base_addr, const uint32_t __mbar_base_addr, const uint32_t __tmem_base_addr,
                     const uint32_t cluster_id, const uint32_t cta_rank, const uint32_t lane_id,
                     uint32_t &global_bitfield) {
  const uint32_t store_warp_id = warp_id % 4;
  const uint32_t store_lane_id = (store_warp_id * WARP_SIZE) + lane_id;

  const uint32_t grid_m = g.T / CONFIG::BM;
  const uint32_t grid_n = g.d_model / CONFIG::BN;

  const uint32_t problem_size = g.T * g.d_model;
  const uint32_t num_tasks = problem_size / CONFIG::TASK_SIZE;

  const uint64_t gamma_base_addr = static_cast<uint64_t>(__cvta_generic_to_global(g.gamma_ptr));
  const uint64_t rs_base_addr = static_cast<uint64_t>(__cvta_generic_to_global(g.rs_ptr));
  const uint64_t z_base_addr = static_cast<uint64_t>(__cvta_generic_to_global(g.z_ptr));
  const uint64_t ss_base_addr = static_cast<uint64_t>(__cvta_generic_to_global(g.ss_ptr));

  const uint32_t compute_pipe_addr = __tmem_base_addr + CONFIG::COMPUTE_PIPE_OFFSET + (((cta_rank * 128) + (store_warp_id * 32)) << 16);
  const uint32_t residual_pipe_addr = __smem_base_addr + CONFIG::RESIDUAL_PIPE_OFFSET;
  const uint32_t gamma_pipe_addr = __smem_base_addr + CONFIG::GAMMA_PIPE_OFFSET;

  const uint32_t compute_pipe_mbar_addr = __mbar_base_addr + CONFIG::COMPUTE_PIPE_MBAR_OFFSET;
  const uint32_t residual_pipe_mbar_addr = __mbar_base_addr + CONFIG::RESIDUAL_PIPE_MBAR_OFFSET;
  const uint32_t gamma_pipe_mbar_addr = __mbar_base_addr + CONFIG::GAMMA_PIPE_MBAR_OFFSET;

  uint32_t bitfield = 0xFFFF0000;
  uint32_t compute_pipe_buf_idx = 0;
  uint32_t residual_pipe_buf_idx = 0;

  // arrive on residual buffer empty barrier
  asm volatile("barrier.cta.arrive %0, %1;\n" :: "r"(CONFIG::RESIDUAL_PIPE_BUFFER_EMPTY_BARRIER_0), "n"(WARP_SIZE + WARPGROUP_SIZE) : "memory");
  asm volatile("barrier.cta.arrive %0, %1;\n" :: "r"(CONFIG::RESIDUAL_PIPE_BUFFER_EMPTY_BARRIER_1), "n"(WARP_SIZE + WARPGROUP_SIZE) : "memory");

  for (int task_id = cluster_id; task_id < num_tasks; task_id += NUM_CLUSTERS) {
    const auto [task_m, task_n] = compute_task_coords<CONFIG>(task_id, grid_m >> 1, grid_n);
    const uint32_t tile_id = (((task_m * 2 + cta_rank) * grid_n) + task_n);
    const uint32_t offset_m = (task_m * 2 * CONFIG::BM) + (cta_rank * CONFIG::BM) + store_lane_id;
    const uint32_t offset_n = task_n * CONFIG::BN;
    const uint32_t compute_buf_addr = compute_pipe_addr + (compute_pipe_buf_idx * CONFIG::BN);

    const uint64_t rs_row_addr = rs_base_addr + ((uint64_t(offset_m) * g.d_model + offset_n) * sizeof(float));
    const uint64_t z_row_addr = z_base_addr + ((uint64_t(offset_m) * g.d_model + offset_n) * sizeof(__nv_bfloat16));

    // guarantee gamma buffer is empty
    asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(CONFIG::STORE_BARRIER), "n"(WARPGROUP_SIZE) : "memory");

    // load gamma (gmem -> smem)
    if (store_warp_id == 0 && elect_thread()) {
      // guarantee all prior generic proxy reads are ordered before all subsequent async proxy writes
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");

      // cta 0 / cta 1 execute arrive / expect-tx operation on cta 0 / cta load mbarrier
      const uint32_t load_mbar_addr = gamma_pipe_mbar_addr;
      asm volatile("mbarrier.arrive.expect_tx.relaxed.cta.shared::cluster.b64 _, [%0], %1;\n"
                  :: "r"(load_mbar_addr), "n"(CONFIG::GAMMA_PIPE_BUFFER_SIZE) : "memory");

      // issue load
      const uint64_t gamma_addr = gamma_base_addr + (offset_n * sizeof(__nv_bfloat16));
      asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                  :: "r"(gamma_pipe_addr), "l"(gamma_addr), "n"(CONFIG::GAMMA_PIPE_BUFFER_SIZE), "r"(load_mbar_addr) : "memory");
    }

    // tile-local, row-wise, squared-sum
    float ss = 0;

    // wait on gamma load mbarrier
    const uint32_t load_mbar_addr = gamma_pipe_mbar_addr;
    mbarrier_try_wait(load_mbar_addr, (global_bitfield >> 2) & 0x1);

    // wait on compute mbarrier
    const uint32_t compute_mbar_addr = compute_pipe_mbar_addr + (compute_pipe_buf_idx * 16);
    mbarrier_try_wait(compute_mbar_addr, (global_bitfield >> 1) & 0x1);

    // guarantee all subsequent tcgen05.ld operations are ordered after all prior tcgen05.mma operations
    asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

    #pragma unroll
    for (int iter_stage = 0; iter_stage < CONFIG::STORE_STAGES; iter_stage++) {
      // load gamma (smem -> rmem)
      uint32_t gamma[CONFIG::RESIDUAL_LOAD_TMA_K >> 1];
      const uint32_t gamma_stage_offset = iter_stage * CONFIG::RESIDUAL_LOAD_TMA_K * sizeof(__nv_bfloat16);
      #pragma unroll
      for (int i = 0; i < CONFIG::RESIDUAL_LOAD_TMA_K >> 3; i++) {
        const uint32_t buf_addr = gamma_pipe_addr + gamma_stage_offset + (i * 4 * sizeof(uint32_t));
        const uint32_t idx = i * 4;
        asm volatile("ld.shared::cta.v4.b32 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(gamma[idx]),   "=r"(gamma[idx+1]), "=r"(gamma[idx+2]), "=r"(gamma[idx+3])
                    : "r"(buf_addr) : "memory");
      }

      // load mma (tmem -> rmem)
      float mma[CONFIG::RESIDUAL_LOAD_TMA_K];
      asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];\n"
                  : "=f"(mma[0]),   "=f"(mma[1]),   "=f"(mma[2]),   "=f"(mma[3]),
                    "=f"(mma[4]),   "=f"(mma[5]),   "=f"(mma[6]),   "=f"(mma[7]),
                    "=f"(mma[8]),   "=f"(mma[9]),   "=f"(mma[10]),  "=f"(mma[11]),
                    "=f"(mma[12]),  "=f"(mma[13]),  "=f"(mma[14]),  "=f"(mma[15]),
                    "=f"(mma[16]),  "=f"(mma[17]),  "=f"(mma[18]),  "=f"(mma[19]),
                    "=f"(mma[20]),  "=f"(mma[21]),  "=f"(mma[22]),  "=f"(mma[23]),
                    "=f"(mma[24]),  "=f"(mma[25]),  "=f"(mma[26]),  "=f"(mma[27]),
                    "=f"(mma[28]),  "=f"(mma[29]),  "=f"(mma[30]),  "=f"(mma[31])
                  : "r"(compute_buf_addr + (iter_stage * 32)));

      if (iter_stage == CONFIG::STORE_STAGES - 1) {
        // guarantee all prior tcgen05.ld operations have been executed
        asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");

        // guarantee all prior tcgen05.ld operations are ordered before all subsequent tcgen05.mma operations
        asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");

        // cta 0 and cta 1 execute mbarrier arrive operation on cta 0 store mbarrier
        if (elect_thread()) {
          const uint32_t store_mbar_addr = (compute_mbar_addr + 8) & 0xFEFFFFFF;
          asm volatile("mbarrier.arrive.relaxed.cta.shared::cluster.b64 _, [%0];\n" :: "r"(store_mbar_addr) : "memory");
        }
      }

      // wait on tma mbarrier
      const uint32_t tma_mbar_addr = residual_pipe_mbar_addr + (residual_pipe_buf_idx * 8);
      mbarrier_try_wait(tma_mbar_addr, (bitfield >> 1) & 0x1);

      // load residual (smem -> rmem)
      float r[CONFIG::RESIDUAL_LOAD_TMA_K];
      const uint32_t row_addr = residual_pipe_addr + (residual_pipe_buf_idx * CONFIG::RESIDUAL_PIPE_BUFFER_SIZE) + (store_lane_id * CONFIG::RESIDUAL_PIPE_BUFFER_WIDTH);
      #pragma unroll
      for (int i = 0; i < CONFIG::RESIDUAL_LOAD_TMA_K >> 2; i++) {
        const uint32_t swizzle_col = i ^ (lane_id & 0x7);
        const uint32_t swizzle_addr = row_addr + (swizzle_col * 16);
        const uint32_t idx = i * 4;
        asm volatile("ld.shared::cta.v4.f32 {%0, %1, %2, %3}, [%4];\n"
                    : "=f"(r[idx]), "=f"(r[idx+1]), "=f"(r[idx+2]), "=f"(r[idx+3])
                    : "r"(swizzle_addr) : "memory");
      }

      // guarantee all prior generic proxy reads are ordered before all subsequent async proxy writes
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");

      // arrive on residual buffer empty barrier
      const uint32_t residual_pipe_buffer_empty_barrier = residual_pipe_buf_idx ? CONFIG::RESIDUAL_PIPE_BUFFER_EMPTY_BARRIER_1 : CONFIG::RESIDUAL_PIPE_BUFFER_EMPTY_BARRIER_0;
      asm volatile("barrier.cta.arrive %0, %1;\n" :: "r"(residual_pipe_buffer_empty_barrier), "n"(WARP_SIZE + WARPGROUP_SIZE) : "memory");

      // compute residual
      #pragma unroll
      for (int i = 0; i < CONFIG::RESIDUAL_LOAD_TMA_K >> 1; i++) {
        add2(mma[i*2], mma[i*2+1], mma[i*2], mma[i*2+1], r[i*2], r[i*2+1]);
      }

      // store residual sum (rmem -> gmem)
      const uint64_t rs_stage_addr = rs_row_addr + (iter_stage * CONFIG::RESIDUAL_LOAD_TMA_K * sizeof(float));
      #pragma unroll
      for (int i = 0; i < CONFIG::RESIDUAL_LOAD_TMA_K >> 3; i++) {
        const uint32_t idx = i * 8;
        asm volatile("st.global.v8.f32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};\n"
                    :: "l"(rs_stage_addr + (i * 8 * sizeof(float))),
                        "f"(mma[idx]),   "f"(mma[idx+1]), "f"(mma[idx+2]), "f"(mma[idx+3]),
                        "f"(mma[idx+4]), "f"(mma[idx+5]), "f"(mma[idx+6]), "f"(mma[idx+7]) : "memory");
      }

      // compute squared-sum
      float ss0, ss1, ss2, ss3;
      mul2(ss0, ss1, mma[0], mma[1], mma[0], mma[1]);
      mul2(ss2, ss3, mma[2], mma[3], mma[2], mma[3]);
      #pragma unroll
      for (int i = 4; i < CONFIG::RESIDUAL_LOAD_TMA_K; i += 4) {
        fma2(ss0, ss1, mma[i], mma[i+1], mma[i], mma[i+1], ss0, ss1);
        fma2(ss2, ss3, mma[i+2], mma[i+3], mma[i+2], mma[i+3], ss2, ss3);
      }
      add2(ss0, ss1, ss0, ss1, ss2, ss3);
      ss += ss0;
      ss += ss1;

      // apply gamma
      #pragma unroll
      for (int i = 0; i < CONFIG::RESIDUAL_LOAD_TMA_K >> 1; i++) {
        const float hi = __uint_as_float(gamma[i] & 0xFFFF0000u);
        const float lo = __uint_as_float(gamma[i] << 16);
        mul2(mma[i*2], mma[i*2+1], mma[i*2], mma[i*2+1], lo, hi);
      }

      // f32 -> bf16
      uint32_t mma_bf16[CONFIG::RESIDUAL_LOAD_TMA_K >> 1];
      #pragma unroll
      for (int i = 0; i < CONFIG::RESIDUAL_LOAD_TMA_K >> 1; i++) {
        nv_bfloat162 packed = __float22bfloat162_rn({mma[i*2], mma[i*2+1]});
        mma_bf16[i] = *reinterpret_cast<uint32_t*>(&packed);
      }

      // store activation (rmem -> gmem)
      const uint64_t z_stage_addr = z_row_addr + (iter_stage * CONFIG::RESIDUAL_LOAD_TMA_K * sizeof(__nv_bfloat16));
      #pragma unroll
      for (int i = 0; i < CONFIG::RESIDUAL_LOAD_TMA_K >> 4; i++) {
        const uint32_t idx = i * 8;
        asm volatile("st.global.L1::no_allocate.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};\n"
                    :: "l"(z_stage_addr + (i * 8 * sizeof(uint32_t))),
                        "r"(mma_bf16[idx]),   "r"(mma_bf16[idx+1]), "r"(mma_bf16[idx+2]), "r"(mma_bf16[idx+3]),
                        "r"(mma_bf16[idx+4]), "r"(mma_bf16[idx+5]), "r"(mma_bf16[idx+6]), "r"(mma_bf16[idx+7]) : "memory");
      }

      // flip tma phase when cycle through residual pipe buffers
      residual_pipe_buf_idx = (residual_pipe_buf_idx + 1) % CONFIG::RESIDUAL_PIPE_DEPTH;
      if (residual_pipe_buf_idx == 0) {
        bitfield ^= (0x1 << 1);
      }
    }

    // flip compute phase when cycle through compute pipe buffers
    compute_pipe_buf_idx = (compute_pipe_buf_idx + 1) % CONFIG::COMPUTE_PIPE_DEPTH;
    if (compute_pipe_buf_idx == 0) {
      global_bitfield ^= (0x1 << 1);
    }

    // flip gamma load phase
    global_bitfield ^= (0x1 << 2);

    // store tile-local, row-wise, squared-sum
    const uint64_t ss_addr = ss_base_addr + (((tile_id * CONFIG::BM) + store_lane_id) * sizeof(float));
    asm volatile("st.global.L1::no_allocate.f32 [%0], %1;\n" :: "l"(ss_addr), "f"(ss));
  }

  // restore compute pipe parity
  if (compute_pipe_buf_idx == 1) {
    // wait on buffer 1 compute mbarrier
    const uint32_t compute_mbar_addr = compute_pipe_mbar_addr + 16;
    mbarrier_try_wait(compute_mbar_addr, (global_bitfield >> 1) & 0x1);

    // cta 0 and cta 1 execute mbarrier arrive operation on cta 0 buffer 1 store mbarrier
    if (elect_thread()) {
      const uint32_t store_mbar_addr = (compute_mbar_addr + 8) & 0xFEFFFFFF;
      asm volatile("mbarrier.arrive.relaxed.cta.shared::cluster.b64 _, [%0];\n" :: "r"(store_mbar_addr) : "memory");
    }

    // flip compute phase
    global_bitfield ^= (0x1 << 1);
  }
}

template<typename CONFIG>
__device__ __forceinline__
void store_warpgroup_dead(const globals &g,
                          const uint32_t cluster_id,
                          uint32_t &global_bitfield) {
  const uint32_t problem_size = g.T * g.d_model;
  const uint32_t num_tasks = problem_size / CONFIG::TASK_SIZE;

  // flip compute phase once per buffer 1 use
  const uint32_t cluster_tasks = (num_tasks - cluster_id + NUM_CLUSTERS - 1) / NUM_CLUSTERS;
  global_bitfield ^= (((cluster_tasks + 1) >> 1) & 0x1) << 1;
}

template<typename CONFIG, bool SOLO>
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
  void allocate_device_memory(size_t buf_count) {
    if constexpr (SOLO) {
      x_ptrs.resize(buf_count);
      r_ptrs.resize(buf_count);
    }
    w_ptrs.resize(buf_count);
    gamma_ptrs.resize(buf_count);
    rs_ptrs.resize(buf_count);
    z_ptrs.resize(buf_count);
    ss_ptrs.resize(buf_count);

    for (size_t i = 0; i < buf_count; i++) {
      if constexpr (SOLO) {
        CHECK_CUDA(cudaMalloc(&x_ptrs[i], size_x * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&r_ptrs[i], size_r * sizeof(float)));
      }
      CHECK_CUDA(cudaMalloc(&w_ptrs[i], size_w * sizeof(__nv_bfloat16)));
      CHECK_CUDA(cudaMalloc(&gamma_ptrs[i], size_gamma * sizeof(__nv_bfloat16)));
      CHECK_CUDA(cudaMalloc(&rs_ptrs[i], size_rs * sizeof(float)));
      CHECK_CUDA(cudaMalloc(&z_ptrs[i], size_z * sizeof(__nv_bfloat16)));
      CHECK_CUDA(cudaMalloc(&ss_ptrs[i], size_ss * sizeof(float)));
    }
  }

  __host__
  void initialize_device_memory(size_t buf_count, uint64_t seed) {
    for (size_t i = 0; i < buf_count; i++) {
      if constexpr (SOLO) {
        util::fill<__nv_bfloat16, util::FillMode::UNIFORM>(x_ptrs[i], size_x, seed + i * 100, -1.0f, 1.0f);
        util::fill<float, util::FillMode::UNIFORM>(r_ptrs[i], size_r, seed + i * 100 + 2, -1.0f, 1.0f);
      }
      util::fill<__nv_bfloat16, util::FillMode::UNIFORM>(w_ptrs[i], size_w, seed + i * 100 + 1, -1.0f, 1.0f);
      util::fill<__nv_bfloat16, util::FillMode::UNIFORM>(gamma_ptrs[i], size_gamma, seed + i * 100 + 3, 0.02f, 0.08f);
      util::fill<float, util::FillMode::CONSTANT>(rs_ptrs[i], size_rs, 0.0f);
      util::fill<__nv_bfloat16, util::FillMode::CONSTANT>(z_ptrs[i], size_z, 0.0f);
      util::fill<float, util::FillMode::CONSTANT>(ss_ptrs[i], size_ss, 0.0f);
    }
  }

  __host__
  std::vector<globals> prepare_kernel_inputs(size_t buf_count, uint32_t B, uint32_t T, uint32_t d_model,
                                             const std::vector<__nv_bfloat16*> &_x_ptrs = {},
                                             const std::vector<float*> &_r_ptrs = {}) {
    if constexpr (!SOLO) {
      if (_x_ptrs.size() != buf_count) {
        throw std::runtime_error("out benchmark: expected " + std::to_string(buf_count) + " x input buffers, got " + std::to_string(_x_ptrs.size()));
      }
      if (_r_ptrs.size() != buf_count) {
        throw std::runtime_error("out benchmark: expected " + std::to_string(buf_count) + " r input buffers, got " + std::to_string(_r_ptrs.size()));
      }
      x_ptrs = _x_ptrs;
      r_ptrs = _r_ptrs;
    }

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
      g.push_back(globals{x_tmaps[i], w_tmaps[i], r_tmaps[i], B * T, d_model, d_model, gamma_ptrs[i], rs_ptrs[i], z_ptrs[i], ss_ptrs[i]});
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
      if constexpr (SOLO) {
        CHECK_CUDA(cudaFree(x_ptrs[i]));
        CHECK_CUDA(cudaFree(r_ptrs[i]));
      }
      CHECK_CUDA(cudaFree(w_ptrs[i]));
      CHECK_CUDA(cudaFree(gamma_ptrs[i]));
      CHECK_CUDA(cudaFree(rs_ptrs[i]));
      CHECK_CUDA(cudaFree(z_ptrs[i]));
      CHECK_CUDA(cudaFree(ss_ptrs[i]));
    }
  }
};

struct test_params {
  __nv_bfloat16* x_ptr;
  __nv_bfloat16* w_ptr;
  float* r_ptr;
  __nv_bfloat16* gamma_ptr;
  float* rs_ptr;
  float* ss_ptr;
  __nv_bfloat16* z_ptr;

  uint32_t B;
  uint32_t T;
  uint32_t d_model;
};

template<typename CONFIG>
struct test {
  __host__ globals prepare_kernel_inputs(test_params &params) {
    const uint32_t rows = params.B * params.T;

    // prepare kernel inputs
    CUtensorMap x_tmap;
    init_3d_tensor_map2<__nv_bfloat16, CONFIG::BM, CONFIG::LOAD_TMA_K, CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B>(&x_tmap, params.x_ptr, rows, params.d_model);

    constexpr uint32_t W_BOX_HEIGHT = CONFIG::BN >> 1;
    CUtensorMap w_tmap;
    init_3d_tensor_map2<__nv_bfloat16, W_BOX_HEIGHT, CONFIG::LOAD_TMA_K, CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B>(&w_tmap, params.w_ptr, params.d_model, params.d_model);

    CUtensorMap r_tmap;
    init_3d_tensor_map2<float, CONFIG::BM, CONFIG::RESIDUAL_LOAD_TMA_K, CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_FLOAT32, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B>(&r_tmap, params.r_ptr, rows, params.d_model);

    globals g{x_tmap, w_tmap, r_tmap, rows, params.d_model, params.d_model, params.gamma_ptr, params.rs_ptr, params.z_ptr, params.ss_ptr};
    return g;
  }
};
}
