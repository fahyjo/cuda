#include <cuda.h>
#include <cuda_bf16.h>
#include "../common.cuh"
#include "macros.cuh"
#include "util.cuh"

namespace util = bench::util;

namespace tasks::down_residual_norm {

template<uint32_t _LOAD_PIPE_DEPTH, uint32_t _LOAD_PIPE_OFFSET, uint32_t _LOAD_PIPE_MBARS, uint32_t _LOAD_PIPE_MBAR_OFFSET,
         uint32_t _STORE_PIPE_DEPTH, uint32_t _STORE_PIPE_OFFSET,
         uint32_t _COMPUTE_PIPE_DEPTH, uint32_t _COMPUTE_PIPE_MBARS, uint32_t _COMPUTE_PIPE_MBAR_OFFSET,
         uint32_t _DOWN_MBAR_OFFSET, uint32_t _DOWN_SMEM_OFFSET, uint32_t _TASK_MODE, uint32_t _GROUP_SIZE>
struct config {
  // output D tile dims
  static constexpr uint32_t BM = 128;
  static constexpr uint32_t BN = 256;
  static constexpr uint32_t BK = 64;

  // tma swizzle dims
  static constexpr uint32_t LOAD_TMA_K = 64;
  static constexpr uint32_t STORE_TMA_K = 32;

  // mma contraction dim
  static constexpr uint32_t MMA_K = 16;

  // mma instruction descriptor
  static constexpr uint32_t I_DESC = (1U << 4U)               // D = f32
                                   | (1U << 7U)               // A = bf16
                                   | (1U << 10U)              // B = bf16
                                   | (BN >> 3U << 17U)        // N dim
                                   | ((BM * 2) >> 4U << 24U); // M dim

  // global load pipe
  static constexpr uint32_t LOAD_PIPE_DEPTH = _LOAD_PIPE_DEPTH;
  static constexpr uint32_t LOAD_PIPE_OFFSET = _LOAD_PIPE_OFFSET;

  static constexpr uint32_t LOAD_PIPE_MBARS = _LOAD_PIPE_MBARS;
  static constexpr uint32_t LOAD_PIPE_MBAR_OFFSET = _LOAD_PIPE_MBAR_OFFSET;

  static constexpr uint32_t A_PARTITION_SIZE = BM * LOAD_TMA_K * sizeof(__nv_bfloat16);
  static constexpr uint32_t B_PARTITION_SIZE = (BN >> 1) * LOAD_TMA_K * sizeof(__nv_bfloat16);
  static constexpr uint32_t LOAD_PIPE_BUFFER_SIZE = A_PARTITION_SIZE + 2 * B_PARTITION_SIZE;

  // global store pipe
  static constexpr uint32_t STORE_PIPE_DEPTH = _STORE_PIPE_DEPTH;
  static constexpr uint32_t STORE_PIPE_OFFSET = _STORE_PIPE_OFFSET;

  static constexpr uint32_t STORE_STAGES = BN / STORE_TMA_K;
  static constexpr uint32_t STORE_PIPE_BUFFER_SIZE = BM * STORE_TMA_K * sizeof(__nv_bfloat16);
  static constexpr uint32_t STORE_PIPE_BUFFER_WIDTH = STORE_TMA_K * sizeof(__nv_bfloat16);

  static constexpr uint32_t STORE_WARPGROUPS = 2;
  static constexpr uint32_t STORE_WARPGROUP_BARRIER = 1;

  // global compute pipe
  static constexpr uint32_t COMPUTE_PIPE_DEPTH = _COMPUTE_PIPE_DEPTH;

  static constexpr uint32_t COMPUTE_PIPE_MBARS = _COMPUTE_PIPE_MBARS;
  static constexpr uint32_t COMPUTE_PIPE_MBAR_OFFSET = _COMPUTE_PIPE_MBAR_OFFSET;

  // local residual pipe
  static constexpr uint32_t RESIDUAL_PIPE_DEPTH = STORE_WARPGROUPS * STORE_PIPE_DEPTH;
  static constexpr uint32_t RESIDUAL_PIPE_OFFSET = STORE_PIPE_OFFSET;

  static constexpr uint32_t RESIDUAL_PIPE_MBARS = RESIDUAL_PIPE_DEPTH;
  static constexpr uint32_t RESIDUAL_PIPE_MBAR_OFFSET = _DOWN_MBAR_OFFSET;

  static constexpr uint32_t RESIDUAL_STAGES = STORE_STAGES >> 1;
  static constexpr uint32_t RESIDUAL_PIPE_BUFFER_SIZE = STORE_PIPE_BUFFER_SIZE;

  static constexpr uint32_t RESIDUAL_PIPE_BUFFER_FULL_BARRIER = 3;

  // local gamma pipe
  static constexpr uint32_t GAMMA_PIPE_DEPTH = 2;
  static constexpr uint32_t GAMMA_PIPE_OFFSET = _DOWN_SMEM_OFFSET;

  static constexpr uint32_t GAMMA_PIPE_MBARS = GAMMA_PIPE_DEPTH * 1;
  static constexpr uint32_t GAMMA_PIPE_MBAR_OFFSET = RESIDUAL_PIPE_MBAR_OFFSET + (RESIDUAL_PIPE_MBARS * 8);

  static constexpr uint32_t GAMMA_PIPE_BUFFER_SIZE = BN * sizeof(__nv_bfloat16);

  // task id -> tile coordinate mapping
  static constexpr uint32_t TASK_SIZE = 2 * BM * 2 * BN;
  static constexpr uint32_t TASK_MODE = _TASK_MODE;
  static constexpr uint32_t GROUP_SIZE = _GROUP_SIZE;

  // local totals
  static constexpr uint32_t MBARS = RESIDUAL_PIPE_MBARS + GAMMA_PIPE_MBARS;
  static constexpr uint32_t SMEM_SIZE = GAMMA_PIPE_DEPTH * GAMMA_PIPE_BUFFER_SIZE;
};

struct globals {
  const CUtensorMap x_tmap;
  const CUtensorMap wd_tmap;
  const CUtensorMap r_tmap;
  const CUtensorMap z_tmap;

  const uint32_t T;
  const uint32_t d_model;
  const uint32_t d_mlp;

  __nv_bfloat16 const* gamma_ptr;
  float* ss_ptr;
};

template<typename CONFIG, uint32_t GATE_TASK_N>
__device__ __forceinline__
void load_warp(const globals &g, uint32_t* gate_out_ptr,
               const uint32_t __smem_base_addr, const uint32_t __mbar_base_addr,
               const uint32_t cluster_id, const uint32_t cta_rank,
               uint32_t &bitfield, uint32_t &buf_idx) {
  const uint32_t grid_m = g.T / CONFIG::BM;
  const uint32_t grid_n = g.d_model / CONFIG::BN;
  const uint32_t grid_k = g.d_mlp / CONFIG::BK;

  const uint32_t problem_size = g.T * g.d_model;
  const uint32_t num_tasks = problem_size / CONFIG::TASK_SIZE;

  const uint32_t load_pipe_addr = __smem_base_addr + CONFIG::LOAD_PIPE_OFFSET;
  const uint32_t load_pipe_mbar_addr = __mbar_base_addr + CONFIG::LOAD_PIPE_MBAR_OFFSET;

  const uint64_t gate_out_base_addr = static_cast<uint64_t>(__cvta_generic_to_global(gate_out_ptr));

  // create cache policy
  uint64_t cache_policy;
  constexpr float fraction = 1.0f;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, %1;\n" : "=l"(cache_policy) : "f"(fraction));

  for (int task_id = cluster_id; task_id < num_tasks; task_id += NUM_CLUSTERS) {
    const auto [task_m, task_n] = compute_task_coords<CONFIG>(task_id, grid_m >> 1, grid_n >> 1);
    const uint32_t offset_m = (task_m * 2 * CONFIG::BM) + (cta_rank * CONFIG::BM);
    const uint32_t offset_n1 = (task_n * 2 * CONFIG::BN) + (cta_rank * (CONFIG::BN >> 1));
    const uint32_t offset_n2 = offset_n1 + CONFIG::BN;

    // block until input is ready
    const uint64_t gate_out_addr = gate_out_base_addr + (((task_m * 2) + cta_rank) * sizeof(uint32_t));
    const uint32_t target = (g.d_mlp / GATE_TASK_N) * 2;
    uint32_t count;
    do {
      asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\n" : "=r"(count) : "l"(gate_out_addr) : "memory"); 
      if (count < target) __nanosleep(64);
    } while (count < target);

    // guarantee input is visible to asnyc proxy
    asm volatile("fence.proxy.async.global;\n" ::: "memory");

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
      const uint32_t b1_partition_addr = a_partition_addr + CONFIG::A_PARTITION_SIZE;
      const uint32_t b2_partition_addr = b1_partition_addr + CONFIG::B_PARTITION_SIZE;
      asm volatile("cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint [%0], [%1, {%2, %3, %4}], [%5], %6;\n"
                  :: "r"(a_partition_addr), "l"((const void*)&g.x_tmap), "n"(0), "r"(offset_m), "r"(iter_k), "r"(tma_mbar_addr), "l"(cache_policy) : "memory");
      asm volatile("cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint [%0], [%1, {%2, %3, %4}], [%5], %6;\n"
                  :: "r"(b1_partition_addr), "l"((const void*)&g.wd_tmap), "n"(0), "r"(offset_n1), "r"(iter_k), "r"(tma_mbar_addr), "l"(cache_policy) : "memory");
      asm volatile("cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint [%0], [%1, {%2, %3, %4}], [%5], %6;\n"
                  :: "r"(b2_partition_addr), "l"((const void*)&g.wd_tmap), "n"(0), "r"(offset_n2), "r"(iter_k), "r"(tma_mbar_addr), "l"(cache_policy) : "memory");

      // flip mma phase when cycle through buffers
      buf_idx = (buf_idx + 1) % CONFIG::LOAD_PIPE_DEPTH;
      if (buf_idx == 0) {
        bitfield ^= (0x1 << 16);
      }
    }
  }
}

template<typename CONFIG, uint32_t GATE_COMPUTE_PIPE_MBAR_OFFSET>
__device__ __forceinline__
void compute_warp(const globals &g,
                  const uint32_t warp_id,
                  const uint32_t __smem_base_addr, const uint32_t __mbar_base_addr, const uint32_t __tmem_base_addr,
                  const uint32_t cluster_id, const uint32_t cta_rank,
                  uint32_t &bitfield, uint32_t &buf_idx) {
  const uint32_t grid_k = g.d_mlp / CONFIG::BK;

  const uint32_t problem_size = g.T * g.d_model;
  const uint32_t num_tasks = problem_size / CONFIG::TASK_SIZE;

  const uint32_t load_pipe_addr = __smem_base_addr + CONFIG::LOAD_PIPE_OFFSET;
  const uint32_t load_pipe_mbar_addr = __mbar_base_addr + CONFIG::LOAD_PIPE_MBAR_OFFSET;

  const uint32_t compute_warp_id = warp_id - 1;
  const uint32_t compute_pipe_addr = __tmem_base_addr + (compute_warp_id * CONFIG::BN);
  const uint32_t compute_pipe_mbar_addr = __mbar_base_addr + CONFIG::COMPUTE_PIPE_MBAR_OFFSET + (compute_warp_id * 16);

  // wait on gate store mbarrier and reset store phase
  const uint32_t gate_store_mbar_addr = __mbar_base_addr + GATE_COMPUTE_PIPE_MBAR_OFFSET + 8;
  mbarrier_try_wait(gate_store_mbar_addr, (bitfield >> 16) & 0x1);
  bitfield |= (0x1 << 16);

  for (int task_id = cluster_id; task_id < num_tasks; task_id += NUM_CLUSTERS) {
    // wait on store mbarrier
    const uint32_t store_mbar_addr = compute_pipe_mbar_addr + 8;
    mbarrier_try_wait(store_mbar_addr, (bitfield >> 16) & 0x1);

    // guarantee all subsequent tcgen05.mma operations are ordered after all prior tcgen05.ld operations
    asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

    for (int iter_k = 0; iter_k < grid_k; iter_k++) {
      // wait on tma mbarrier
      const uint32_t tma_mbar_addr = load_pipe_mbar_addr + (buf_idx * 16);
      mbarrier_try_wait(tma_mbar_addr, bitfield & 0x1);

      // issue mma
      const uint32_t a_partition_addr = load_pipe_addr + (buf_idx * CONFIG::LOAD_PIPE_BUFFER_SIZE);
      const uint32_t b_partition_addr = a_partition_addr + CONFIG::A_PARTITION_SIZE + (compute_warp_id * CONFIG::B_PARTITION_SIZE);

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
          :: "r"(compute_pipe_addr), "l"(a_desc), "l"(b_desc), "n"(CONFIG::I_DESC), "r"(iter_k | iter_mma)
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
    const uint32_t compute_mbar_addr = compute_pipe_mbar_addr;
    constexpr uint16_t cta_mask = 0x0003;
    asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;\n"
                :: "r"(compute_mbar_addr), "h"(cta_mask) : "memory");

    // flip store phase
    bitfield ^= (0x1 << 16);
  }
}

template<typename CONFIG, uint32_t STORE_PIPE_HANDOFF_BARRIER>
__device__ __forceinline__
void residual_warp(const globals &g,
                        const uint32_t __smem_base_addr, const uint32_t __mbar_base_addr,
                        const uint32_t cluster_id, const uint32_t cta_rank) {
  const uint32_t grid_m = g.T / CONFIG::BM;
  const uint32_t grid_n = g.d_model / CONFIG::BN;

  const uint32_t problem_size = g.T * g.d_model;
  const uint32_t num_tasks = problem_size / CONFIG::TASK_SIZE;

  // create cache policy
  uint64_t cache_policy;
  constexpr float fraction = 1.0f;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, %1;\n" : "=l"(cache_policy) : "f"(fraction));

  const uint32_t residual_pipe_addr = __smem_base_addr + CONFIG::RESIDUAL_PIPE_OFFSET;
  const uint32_t residual_pipe_mbar_addr = __mbar_base_addr + CONFIG::RESIDUAL_PIPE_MBAR_OFFSET;

  // wait for store pipe to be free
  asm volatile("barrier.cta.sync %0, %1;\n" :: "n"(STORE_PIPE_HANDOFF_BARRIER), "n"(WARP_SIZE + 2 * WARPGROUP_SIZE) : "memory");

  for (int task_id = cluster_id; task_id < num_tasks; task_id += NUM_CLUSTERS) {
    const auto [task_m, task_n] = compute_task_coords<CONFIG>(task_id, grid_m >> 1, grid_n >> 1);
    const uint32_t offset_m = (task_m * 2 * CONFIG::BM) + (cta_rank * CONFIG::BM);
    const uint32_t task_offset_col1 = task_n * 2 * CONFIG::STORE_STAGES;
    const uint32_t task_offset_col2 = task_offset_col1 + CONFIG::STORE_STAGES;

    #pragma unroll 1
    for (int iter_stage = 0; iter_stage < CONFIG::RESIDUAL_STAGES; iter_stage++) {
      const uint32_t stage_offset_col = iter_stage * 2;

      // buffer 0
      {
        // wait until there are at most three open, committed tma groups
        asm volatile("cp.async.bulk.wait_group.read %0;\n" :: "n"(3) : "memory");
        
        // cta 0 / cta 1 execute arrive / exect-tx operation on cta 0 / cta 1 tma mbarrier
        const uint32_t tma_mbar_addr = residual_pipe_mbar_addr;
        asm volatile("mbarrier.arrive.expect_tx.relaxed.cta.shared::cta.b64 _, [%0], %1;\n"
                    :: "r"(tma_mbar_addr), "n"(CONFIG::RESIDUAL_PIPE_BUFFER_SIZE) : "memory");

        // issue tma
        // cta 0 / cta 1 execute complete-tx operation on cta 0 / cta 1 tma mbarrier
        const uint32_t buf_addr = residual_pipe_addr;
        const uint32_t offset_col = task_offset_col1 + stage_offset_col;
        asm volatile("cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint [%0], [%1, {%2, %3, %4}], [%5], %6;\n"
                    :: "r"(buf_addr), "l"((const void*)&g.r_tmap), "n"(0), "r"(offset_m), "r"(offset_col), "r"(tma_mbar_addr), "l"(cache_policy) : "memory");
      }

      // buffer 2
      {
        // wait until there are at most two open, committed tma groups
        asm volatile("cp.async.bulk.wait_group.read %0;\n" :: "n"(2) : "memory");
        
        // cta 0 / cta 1 execute arrive / exect-tx operation on cta 0 / cta 1 tma mbarrier
        const uint32_t tma_mbar_addr = residual_pipe_mbar_addr + 16;
        asm volatile("mbarrier.arrive.expect_tx.relaxed.cta.shared::cta.b64 _, [%0], %1;\n"
                    :: "r"(tma_mbar_addr), "n"(CONFIG::RESIDUAL_PIPE_BUFFER_SIZE) : "memory");

        // issue tma
        // cta 0 / cta 1 execute complete-tx operation on cta 0 / cta 1 tma mbarrier
        const uint32_t buf_addr = residual_pipe_addr + (2 * CONFIG::RESIDUAL_PIPE_BUFFER_SIZE);
        const uint32_t offset_col = task_offset_col2 + stage_offset_col;
        asm volatile("cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint [%0], [%1, {%2, %3, %4}], [%5], %6;\n"
                    :: "r"(buf_addr), "l"((const void*)&g.r_tmap), "n"(0), "r"(offset_m), "r"(offset_col), "r"(tma_mbar_addr), "l"(cache_policy) : "memory");
      }

      // buffer 1
      {
        // wait until there is at most one open, committed tma groups
        asm volatile("cp.async.bulk.wait_group.read %0;\n" :: "n"(1) : "memory");
        
        // cta 0 / cta 1 execute arrive / exect-tx operation on cta 0 / cta 1 tma mbarrier
        const uint32_t tma_mbar_addr = residual_pipe_mbar_addr + 8;
        asm volatile("mbarrier.arrive.expect_tx.relaxed.cta.shared::cta.b64 _, [%0], %1;\n"
                    :: "r"(tma_mbar_addr), "n"(CONFIG::RESIDUAL_PIPE_BUFFER_SIZE) : "memory");

        // issue tma
        // cta 0 / cta 1 execute complete-tx operation on cta 0 / cta 1 tma mbarrier
        const uint32_t buf_addr = residual_pipe_addr + CONFIG::RESIDUAL_PIPE_BUFFER_SIZE;
        const uint32_t offset_col = task_offset_col1 + stage_offset_col + 1;
        asm volatile("cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint [%0], [%1, {%2, %3, %4}], [%5], %6;\n"
                    :: "r"(buf_addr), "l"((const void*)&g.r_tmap), "n"(0), "r"(offset_m), "r"(offset_col), "r"(tma_mbar_addr), "l"(cache_policy) : "memory");
      }

      // buffer 3
      {
        // wait until there are zero open, committed tma groups
        asm volatile("cp.async.bulk.wait_group.read %0;\n" :: "n"(0) : "memory");

        // cta 0 / cta 1 execute arrive / exect-tx operation on cta 0 / cta 1 tma mbarrier
        const uint32_t tma_mbar_addr = residual_pipe_mbar_addr + 24;
        asm volatile("mbarrier.arrive.expect_tx.relaxed.cta.shared::cta.b64 _, [%0], %1;\n"
                    :: "r"(tma_mbar_addr), "n"(CONFIG::RESIDUAL_PIPE_BUFFER_SIZE) : "memory");

        // issue tma
        // cta 0 / cta 1 execute complete-tx operation on cta 0 / cta 1 tma mbarrier
        const uint32_t buf_addr = residual_pipe_addr + (3 * CONFIG::RESIDUAL_PIPE_BUFFER_SIZE);
        const uint32_t offset_col = task_offset_col2 + stage_offset_col + 1;
        asm volatile("cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint [%0], [%1, {%2, %3, %4}], [%5], %6;\n"
                    :: "r"(buf_addr), "l"((const void*)&g.r_tmap), "n"(0), "r"(offset_m), "r"(offset_col), "r"(tma_mbar_addr), "l"(cache_policy) : "memory");
      }

      // buffer 0
      {
        // wait on warpgroup buffer full barrier
        const uint32_t barrier = CONFIG::RESIDUAL_PIPE_BUFFER_FULL_BARRIER;
        asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(barrier), "n"(WARP_SIZE + WARPGROUP_SIZE) : "memory");

        // issue tma
        const uint32_t buf_addr = residual_pipe_addr;
        const uint32_t offset_col = task_offset_col1 + stage_offset_col;
        asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.tile.bulk_group.L2::cache_hint [%0, {%1, %2, %3}], [%4], %5;\n"
                    :: "l"((const void*)&g.z_tmap), "r"(0), "r"(offset_m), "r"(offset_col), "r"(buf_addr), "l"(cache_policy) : "memory");

        // commit tma
        asm volatile("cp.async.bulk.commit_group;\n");
      }

      // buffer 2
      {
        // wait on warpgroup buffer full barrier
        const uint32_t barrier = CONFIG::RESIDUAL_PIPE_BUFFER_FULL_BARRIER + 2;
        asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(barrier), "n"(WARP_SIZE + WARPGROUP_SIZE) : "memory");

        // issue tma
        const uint32_t buf_addr = residual_pipe_addr + (2 * CONFIG::RESIDUAL_PIPE_BUFFER_SIZE);
        const uint32_t offset_col = task_offset_col2 + stage_offset_col;
        asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.tile.bulk_group.L2::cache_hint [%0, {%1, %2, %3}], [%4], %5;\n"
                    :: "l"((const void*)&g.z_tmap), "r"(0), "r"(offset_m), "r"(offset_col), "r"(buf_addr), "l"(cache_policy) : "memory");

        // commit tma
        asm volatile("cp.async.bulk.commit_group;\n");
      }

      // buffer 1
      {
        // wait on warpgroup buffer full barrier
        const uint32_t barrier = CONFIG::RESIDUAL_PIPE_BUFFER_FULL_BARRIER + 1;
        asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(barrier), "n"(WARP_SIZE + WARPGROUP_SIZE) : "memory");

        // issue tma
        const uint32_t buf_addr = residual_pipe_addr + CONFIG::RESIDUAL_PIPE_BUFFER_SIZE;
        const uint32_t offset_col = task_offset_col1 + stage_offset_col + 1;
        asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.tile.bulk_group.L2::cache_hint [%0, {%1, %2, %3}], [%4], %5;\n"
                    :: "l"((const void*)&g.z_tmap), "r"(0), "r"(offset_m), "r"(offset_col), "r"(buf_addr), "l"(cache_policy) : "memory");

        // commit tma
        asm volatile("cp.async.bulk.commit_group;\n");
      }

      // buffer 3
      {
        // wait on warpgroup buffer full barrier
        const uint32_t barrier = CONFIG::RESIDUAL_PIPE_BUFFER_FULL_BARRIER + 3;
        asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(barrier), "n"(WARP_SIZE + WARPGROUP_SIZE) : "memory");

        // issue tma
        const uint32_t buf_addr = residual_pipe_addr + (3 * CONFIG::RESIDUAL_PIPE_BUFFER_SIZE);
        const uint32_t offset_col = task_offset_col2 + stage_offset_col + 1;
        asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.tile.bulk_group.L2::cache_hint [%0, {%1, %2, %3}], [%4], %5;\n"
                    :: "l"((const void*)&g.z_tmap), "r"(0), "r"(offset_m), "r"(offset_col), "r"(buf_addr), "l"(cache_policy) : "memory");

        // commit tma
        asm volatile("cp.async.bulk.commit_group;\n");
      }
    }
  }

  // wait for all open, committed tma groups to complete
  asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
}

template<typename CONFIG>
__device__ __forceinline__
void store_warpgroup(const globals &g,
                     const uint32_t warpgroup_id, const uint32_t warp_id,
                     const uint32_t __smem_base_addr, const uint32_t __mbar_base_addr, const uint32_t __tmem_base_addr,
                     const uint32_t cluster_id, const uint32_t cta_rank, const uint32_t lane_id) {
  const uint32_t store_warpgroup_id = warpgroup_id - 2;
  const uint32_t store_warp_id = warp_id % 4;
  const uint32_t store_lane_id = (store_warp_id * WARP_SIZE) + lane_id;

  const uint32_t grid_m = g.T / CONFIG::BM;
  const uint32_t grid_n = g.d_model / CONFIG::BN;

  const uint32_t problem_size = g.T * g.d_model;
  const uint32_t num_tasks = problem_size / CONFIG::TASK_SIZE;

  const uint64_t gamma_base_addr = static_cast<uint64_t>(__cvta_generic_to_global(g.gamma_ptr));
  const uint64_t ss_base_addr = static_cast<uint64_t>(__cvta_generic_to_global(g.ss_ptr));

  const uint32_t compute_pipe_addr = __tmem_base_addr + (((cta_rank * 128) + (store_warp_id * 32)) << 16) + (store_warpgroup_id * CONFIG::BN);
  const uint32_t store_pipe_addr = __smem_base_addr + CONFIG::STORE_PIPE_OFFSET + (store_warpgroup_id * CONFIG::STORE_PIPE_DEPTH * CONFIG::STORE_PIPE_BUFFER_SIZE);
  const uint32_t gamma_pipe_addr = __smem_base_addr + CONFIG::GAMMA_PIPE_OFFSET + (store_warpgroup_id * CONFIG::GAMMA_PIPE_BUFFER_SIZE);

  const uint32_t compute_pipe_mbar_addr = __mbar_base_addr + CONFIG::COMPUTE_PIPE_MBAR_OFFSET + (store_warpgroup_id * 16);
  const uint32_t residual_pipe_mbar_addr = __mbar_base_addr + CONFIG::RESIDUAL_PIPE_MBAR_OFFSET + (store_warpgroup_id * 16);
  const uint32_t gamma_pipe_mbar_addr = __mbar_base_addr + CONFIG::GAMMA_PIPE_MBAR_OFFSET + (store_warpgroup_id * 8);

  uint32_t bitfield = 0xFFFF0000;
  uint32_t buf_idx = 0;

  for (int task_id = cluster_id; task_id < num_tasks; task_id += NUM_CLUSTERS) {
    const auto [task_m, task_n] = compute_task_coords<CONFIG>(task_id, grid_m >> 1, grid_n >> 1);
    const uint32_t tile_id = (((task_m * 2 + cta_rank) * grid_n) + (task_n * 2 + store_warpgroup_id));
    const uint32_t offset_n = (task_n * 2 * CONFIG::BN) + (store_warpgroup_id * CONFIG::BN);

    // guarantee gamma buffer is empty
    asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(CONFIG::STORE_WARPGROUP_BARRIER + store_warpgroup_id), "n"(WARPGROUP_SIZE) : "memory");

    // load gamma (gmem -> smem)
    if (store_warp_id == 0 && elect_thread()) {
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
    mbarrier_try_wait(load_mbar_addr, (bitfield >> 2) & 0x1);

    // wait on compute mbarrier
    const uint32_t compute_mbar_addr = compute_pipe_mbar_addr;
    mbarrier_try_wait(compute_mbar_addr, bitfield & 0x1);

    // guarantee all subsequent tcgen05.ld operations are ordered after all prior tcgen05.mma operations
    asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

    #pragma unroll
    for (int iter_stage = 0; iter_stage < CONFIG::STORE_STAGES; iter_stage++) {
      // load gamma (smem -> rmem)
      uint32_t gamma[CONFIG::STORE_TMA_K >> 1];
      const uint32_t gamma_stage_offset = iter_stage * CONFIG::STORE_TMA_K * sizeof(__nv_bfloat16);
      #pragma unroll
      for (int i = 0; i < CONFIG::STORE_TMA_K >> 3; i++) {
        const uint32_t buf_addr = gamma_pipe_addr + gamma_stage_offset + (i * 4 * sizeof(uint32_t));
        const uint32_t idx = i * 4;
        asm volatile("ld.shared::cta.v4.b32 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(gamma[idx]),   "=r"(gamma[idx+1]), "=r"(gamma[idx+2]), "=r"(gamma[idx+3])
                    : "r"(buf_addr));
      }

      // load down (tmem -> rmem)
      float down[CONFIG::STORE_TMA_K];
      asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];\n"
                  : "=f"(down[0]),   "=f"(down[1]),   "=f"(down[2]),   "=f"(down[3]),
                    "=f"(down[4]),   "=f"(down[5]),   "=f"(down[6]),   "=f"(down[7]),
                    "=f"(down[8]),   "=f"(down[9]),   "=f"(down[10]),  "=f"(down[11]),
                    "=f"(down[12]),  "=f"(down[13]),  "=f"(down[14]),  "=f"(down[15]),
                    "=f"(down[16]),  "=f"(down[17]),  "=f"(down[18]),  "=f"(down[19]),
                    "=f"(down[20]),  "=f"(down[21]),  "=f"(down[22]),  "=f"(down[23]),
                    "=f"(down[24]),  "=f"(down[25]),  "=f"(down[26]),  "=f"(down[27]),
                    "=f"(down[28]),  "=f"(down[29]),  "=f"(down[30]),  "=f"(down[31])
                  : "r"(compute_pipe_addr + (iter_stage * 32)));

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

      const uint32_t store_buf_base_addr = store_pipe_addr + (buf_idx * CONFIG::STORE_PIPE_BUFFER_SIZE);
      const uint32_t warp_base_addr = store_buf_base_addr + (store_warp_id * 32 * CONFIG::STORE_PIPE_BUFFER_WIDTH);
      const uint32_t swizzle_base_addr = warp_base_addr + ((lane_id >> 3) * 8 * CONFIG::STORE_PIPE_BUFFER_WIDTH);

      // wait on tma mbarrier
      const uint32_t tma_mbar_addr = residual_pipe_mbar_addr + (buf_idx * 8);
      mbarrier_try_wait(tma_mbar_addr, (bitfield >> 1) & 0x1);

      // load residual (smem -> rmem)
      uint32_t r[CONFIG::STORE_TMA_K >> 1];
      const uint32_t row = lane_id & 0x7;
      const uint32_t row_offset = row * CONFIG::STORE_PIPE_BUFFER_WIDTH;
      #pragma unroll
      for (int i = 0; i < CONFIG::STORE_TMA_K >> 3; i++) {
        const uint32_t swizzle_col = i ^ ((row & 0b110) >> 1);
        const uint32_t swizzle_offset = row_offset + (swizzle_col * 16);

        const uint32_t swizzle_addr = swizzle_base_addr + swizzle_offset;
        const uint32_t idx = i * 4;
        asm volatile("ld.shared::cta.v4.b32 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(r[idx]), "=r"(r[idx+1]), "=r"(r[idx+2]), "=r"(r[idx+3])
                    : "r"(swizzle_addr) : "memory");
      }

      // compute residual
      #pragma unroll
      for (int i = 0; i < CONFIG::STORE_TMA_K >> 1; i++) {
        const float hi = __uint_as_float(r[i] & 0xFFFF0000u);
        const float lo = __uint_as_float(r[i] << 16);
        add2(down[i*2], down[i*2+1], down[i*2], down[i*2+1], lo, hi);
      }

      // compute squared-sum
      float ss0, ss1, ss2, ss3;
      mul2(ss0, ss1, down[0], down[1], down[0], down[1]);
      mul2(ss2, ss3, down[2], down[3], down[2], down[3]);
      #pragma unroll
      for (int i = 4; i < CONFIG::STORE_TMA_K; i += 4) {
        fma2(ss0, ss1, down[i], down[i+1], down[i], down[i+1], ss0, ss1);
        fma2(ss2, ss3, down[i+2], down[i+3], down[i+2], down[i+3], ss2, ss3);
      }
      add2(ss0, ss1, ss0, ss1, ss2, ss3);
      ss += ss0;
      ss += ss1;

      // apply gamma
      #pragma unroll
      for (int i = 0; i < CONFIG::STORE_TMA_K >> 1; i++) {
        const float hi = __uint_as_float(gamma[i] & 0xFFFF0000u);
        const float lo = __uint_as_float(gamma[i] << 16);
        mul2(down[i*2], down[i*2+1], down[i*2], down[i*2+1], lo, hi);
      }

      // f32 -> bf16
      uint32_t down_bf16[CONFIG::STORE_TMA_K >> 1];
      #pragma unroll
      for (int i = 0; i < CONFIG::STORE_TMA_K >> 1; i++) {
        nv_bfloat162 packed = __float22bfloat162_rn({down[i*2], down[i*2+1]});
        down_bf16[i] = *reinterpret_cast<uint32_t*>(&packed);
      }

      // rmem -> smem
      #pragma unroll
      for (int i = 0; i < CONFIG::STORE_TMA_K >> 3; i++) {
        const uint32_t swizzle_col = i ^ ((row & 0b110) >> 1);
        const uint32_t swizzle_offset = row_offset + (swizzle_col * 16);

        const uint32_t swizzle_addr = swizzle_base_addr + swizzle_offset;
        const uint32_t idx = i * 4;
        asm volatile("st.shared::cta.v4.b32 [%0], {%1, %2, %3, %4};\n"
                    :: "r"(swizzle_addr), "r"(down_bf16[idx]), "r"(down_bf16[idx+1]), "r"(down_bf16[idx+2]), "r"(down_bf16[idx+3]) : "memory");
      }

      // guarantee all st.shared operations are visible to async proxy
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");

      // arrive on buffer full barrier
      const uint32_t barrier = CONFIG::RESIDUAL_PIPE_BUFFER_FULL_BARRIER + (store_warpgroup_id * 2) + buf_idx;
      asm volatile("barrier.cta.arrive %0, %1;\n" :: "r"(barrier), "n"(WARP_SIZE + WARPGROUP_SIZE) : "memory");

      // flip tma phase when cycle through store pipe buffers
      buf_idx = (buf_idx + 1) % CONFIG::STORE_PIPE_DEPTH;
      if (buf_idx == 0) {
        bitfield ^= (0x1 << 1);
      }
    }

    // flip compute phase
    bitfield ^= 0x1;

    // flip gamma load phase
    bitfield ^= (0x1 << 2);

    // store tile-local, row-wise, squared-sum
    const uint64_t ss_addr = ss_base_addr + (((tile_id * CONFIG::BM) + store_lane_id) * sizeof(float));
    asm volatile("st.global.L1::no_allocate.f32 [%0], %1;\n" :: "l"(ss_addr), "f"(ss));
  }
}

template<typename CONFIG>
struct benchmark {
  size_t size_x;
  size_t size_wd;
  size_t size_r;
  size_t size_z;
  size_t size_gamma;
  size_t size_ss;

  std::vector<__nv_bfloat16*> x_ptrs;
  std::vector<__nv_bfloat16*> wd_ptrs;
  std::vector<__nv_bfloat16*> r_ptrs;
  std::vector<__nv_bfloat16*> z_ptrs;
  std::vector<__nv_bfloat16*> gamma_ptrs;
  std::vector<float*> ss_ptrs;

  std::vector<CUtensorMap> x_tmaps;
  std::vector<CUtensorMap> wd_tmaps;
  std::vector<CUtensorMap> r_tmaps;
  std::vector<CUtensorMap> z_tmaps;

  __host__
  size_t cache_footprint(uint32_t T, uint32_t d_model, uint32_t d_mlp) {
    size_x = size_t(T) * d_mlp;
    size_wd = size_t(d_mlp) * d_model;
    size_r = size_t(T) * d_model;
    size_z = size_t(T) * d_model;
    size_gamma = size_t(d_model);
    size_ss = (size_t(T) * d_model) / CONFIG::BN;

    return ((size_x + size_wd + size_r + size_z + size_gamma) * sizeof(__nv_bfloat16)) + (size_ss * sizeof(float));
  }

  __host__
  void allocate_device_memory(size_t buf_count, const std::vector<__nv_bfloat16*> &gate_z_ptrs) {
    x_ptrs = gate_z_ptrs;
    wd_ptrs.resize(buf_count);
    r_ptrs.resize(buf_count);
    z_ptrs.resize(buf_count);
    gamma_ptrs.resize(buf_count);
    ss_ptrs.resize(buf_count);

    for (size_t i = 0; i < buf_count; i++) {
      CHECK_CUDA(cudaMalloc(&wd_ptrs[i], size_wd * sizeof(__nv_bfloat16)));
      CHECK_CUDA(cudaMalloc(&r_ptrs[i], size_r * sizeof(__nv_bfloat16)));
      CHECK_CUDA(cudaMalloc(&z_ptrs[i], size_z * sizeof(__nv_bfloat16)));
      CHECK_CUDA(cudaMalloc(&gamma_ptrs[i], size_gamma * sizeof(__nv_bfloat16)));
      CHECK_CUDA(cudaMalloc(&ss_ptrs[i], size_ss * sizeof(float)));
    }
  }

  template<uint64_t SEED>
  __host__ void initialize_device_memory(size_t buf_count) {
    for (size_t i = 0; i < buf_count; i++) {
      util::fill<__nv_bfloat16, util::FillMode::UNIFORM>(wd_ptrs[i], size_wd, SEED + i * 100 + 1, -1.0f, 1.0f);
      util::fill<__nv_bfloat16, util::FillMode::UNIFORM>(r_ptrs[i], size_r, SEED + i * 100 + 2, -1.0f, 1.0f);
      util::fill<__nv_bfloat16, util::FillMode::CONSTANT>(z_ptrs[i], size_z, 0.0f);
      util::fill<__nv_bfloat16, util::FillMode::UNIFORM>(gamma_ptrs[i], size_gamma, SEED + i * 100 + 3, 0.02f, 0.08f);
      util::fill<float, util::FillMode::CONSTANT>(ss_ptrs[i], size_ss, 0.0f);
    }
  }

  __host__
  std::vector<globals> prepare_kernel_inputs(uint32_t T, uint32_t d_model, uint32_t d_mlp, size_t buf_count) {
    x_tmaps.resize(buf_count);
    wd_tmaps.resize(buf_count);
    r_tmaps.resize(buf_count);
    z_tmaps.resize(buf_count);

    constexpr uint32_t WD_BOX_HEIGHT = CONFIG::BN >> 1;
    for (size_t i = 0; i < buf_count; i++) {
      init_3d_tensor_map<CONFIG::BM, CONFIG::LOAD_TMA_K, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B>(&x_tmaps[i], x_ptrs[i], T, d_mlp);
      init_3d_tensor_map<WD_BOX_HEIGHT, CONFIG::LOAD_TMA_K, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B>(&wd_tmaps[i], wd_ptrs[i], d_model, d_mlp);
      init_3d_tensor_map<CONFIG::BM, CONFIG::STORE_TMA_K, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_64B>(&r_tmaps[i], r_ptrs[i], T, d_model);
      init_3d_tensor_map<CONFIG::BM, CONFIG::STORE_TMA_K, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_64B>(&z_tmaps[i], z_ptrs[i], T, d_model);
    }

    std::vector<globals> g;
    for (size_t i = 0; i < buf_count; i++) {
      g.push_back(globals{x_tmaps[i], wd_tmaps[i], r_tmaps[i], z_tmaps[i], T, d_model, d_mlp, gamma_ptrs[i], ss_ptrs[i]});
    }

    return g;
  }

  __host__
  uint64_t flops(uint32_t T, uint32_t d_model, uint32_t d_mlp) {
    return uint64_t(2) * T * d_model * d_mlp;
  }

  __host__
  void clean_up(size_t buf_count) {
    for (size_t i = 0; i < buf_count; i++) {
      CHECK_CUDA(cudaFree(wd_ptrs[i]));
      CHECK_CUDA(cudaFree(r_ptrs[i]));
      CHECK_CUDA(cudaFree(z_ptrs[i]));
      CHECK_CUDA(cudaFree(gamma_ptrs[i]));
      CHECK_CUDA(cudaFree(ss_ptrs[i]));
    }
  }
};

struct test_params {
  __nv_bfloat16* X;
  __nv_bfloat16* WD;
  __nv_bfloat16* R;
  __nv_bfloat16* Z;

  uint32_t T;
  uint32_t d_model;
  uint32_t d_mlp;

  __nv_bfloat16 const* gamma_ptr;
  float* ss_ptr;
};

template<typename CONFIG>
struct test {
  CUtensorMap x_tmap;
  CUtensorMap wd_tmap;
  CUtensorMap r_tmap;
  CUtensorMap z_tmap;

  __host__
  globals prepare_kernel_inputs(test_params &params) {
    constexpr uint32_t WD_BOX_HEIGHT = CONFIG::BN >> 1;
    init_3d_tensor_map<CONFIG::BM, CONFIG::LOAD_TMA_K, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B>(&x_tmap, params.X, params.T, params.d_mlp);
    init_3d_tensor_map<WD_BOX_HEIGHT, CONFIG::LOAD_TMA_K, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B>(&wd_tmap, params.WD, params.d_model, params.d_mlp);
    init_3d_tensor_map<CONFIG::BM, CONFIG::STORE_TMA_K, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_64B>(&r_tmap, params.R, params.T, params.d_model);
    init_3d_tensor_map<CONFIG::BM, CONFIG::STORE_TMA_K, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_64B>(&z_tmap, params.Z, params.T, params.d_model);

    return globals{x_tmap, wd_tmap, r_tmap, z_tmap, params.T, params.d_model, params.d_mlp, params.gamma_ptr, params.ss_ptr};
  }
};

}
