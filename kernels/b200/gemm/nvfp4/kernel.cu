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

static constexpr uint32_t WARP_SIZE = 32;
static constexpr uint32_t WARPGROUP_SIZE = WARP_SIZE * 4;
static constexpr uint32_t CTA_SIZE = WARPGROUP_SIZE * 3;
static constexpr uint32_t CLUSTER_SIZE = 2;

template<uint32_t _TASK_MODE, uint32_t _GROUP_SIZE, uint32_t _LOAD_PIPE_DEPTH>
struct config {
  // output D tile dims
  static constexpr uint32_t BM = 128;
  static constexpr uint32_t BN = 256;
  static constexpr uint32_t BK = 256;

  // tma swizzle dim
  static constexpr uint32_t LOAD_TMA_K = 256;

  // mma contraction dim
  static constexpr uint32_t MMA_K = 64;

  // mma instruction descriptor
  static constexpr uint32_t I_DESC = (1U << 7U)                // A = e2m1
                                   | (1U << 10U)               // B = e2m1
                                   | (BN >> 3U << 17U)         // N dim
                                   | ((BM * 2) >> 4U << 24U);  // M dim

  // scale config
  static constexpr uint32_t SF_BLOCK_SIZE = 16;
  static constexpr uint32_t SF_ATOM_SIZE = 512;
  static constexpr uint32_t SF_ROW_SIZE = 256;
  static constexpr uint32_t SF_ATOM_TMEM_COLS = 4;
  static constexpr uint32_t SF_TILE_HEIGHT = 128;
  static constexpr uint32_t SF_TILE_WIDTH = 4;

  // load pipe
  static constexpr uint32_t LOAD_PIPE_DEPTH = _LOAD_PIPE_DEPTH;
  static constexpr uint32_t LOAD_PIPE_OFFSET = 0;

  static constexpr uint32_t LOAD_PIPE_MBARS = LOAD_PIPE_DEPTH * 2;
  static constexpr uint32_t LOAD_PIPE_MBAR_OFFSET = 0;

  static constexpr uint32_t A_PARTITION_SIZE = (BM * LOAD_TMA_K) >> 1;
  static constexpr uint32_t B_PARTITION_SIZE = ((BN >> 1) * LOAD_TMA_K) >> 1;
  static constexpr uint32_t LOAD_PIPE_BUFFER_SIZE = A_PARTITION_SIZE + B_PARTITION_SIZE;

  // sf load pipe
  static constexpr uint32_t SF_LOAD_PIPE_DEPTH = 5;
  static constexpr uint32_t SF_LOAD_PIPE_OFFSET = LOAD_PIPE_OFFSET + (LOAD_PIPE_DEPTH * LOAD_PIPE_BUFFER_SIZE);

  static constexpr uint32_t SF_LOAD_PIPE_MBARS = SF_LOAD_PIPE_DEPTH * 2;
  static constexpr uint32_t SF_LOAD_PIPE_MBAR_OFFSET = LOAD_PIPE_MBAR_OFFSET + (LOAD_PIPE_MBARS * 8);

  static constexpr uint32_t SFA_PARTITION_SIZE = BM * (LOAD_TMA_K / SF_BLOCK_SIZE);
  static constexpr uint32_t SFB_PARTITION_SIZE = (BN >> 1) * (LOAD_TMA_K / SF_BLOCK_SIZE);
  static constexpr uint32_t SF_LOAD_PIPE_BUFFER_SIZE = SFA_PARTITION_SIZE + (2 * SFB_PARTITION_SIZE);

  // compute pipe
  static constexpr uint32_t COMPUTE_PIPE_DEPTH = 1;

  static constexpr uint32_t COMPUTE_PIPE_MBARS = COMPUTE_PIPE_DEPTH * 2;
  static constexpr uint32_t COMPUTE_PIPE_MBAR_OFFSET = SF_LOAD_PIPE_MBAR_OFFSET + (SF_LOAD_PIPE_MBARS * 8);

  static constexpr uint32_t SFA_TMEM_OFFSET = 256;
  static constexpr uint32_t SFB_TMEM_OFFSET = SFA_TMEM_OFFSET + 16;

  // task config
  static constexpr uint32_t TASK_SIZE = 2 * BM * BN;
  static constexpr uint32_t TASK_MODE = _TASK_MODE;
  static constexpr uint32_t GROUP_SIZE = _GROUP_SIZE;

  // tmem config
  static constexpr uint32_t TMEM_DEALLOC_BARRIER = 1;
  static constexpr uint32_t TMEM_DEALLOC_MBARS = 1;
  static constexpr uint32_t TMEM_DEALLOC_MBAR_OFFSET = COMPUTE_PIPE_MBAR_OFFSET + (COMPUTE_PIPE_MBARS * 8);
  static constexpr uint32_t TMEM_COLS = 512;

  // totals
  static constexpr uint32_t MBARS = LOAD_PIPE_MBARS + SF_LOAD_PIPE_MBARS + COMPUTE_PIPE_MBARS + TMEM_DEALLOC_MBARS;
  static constexpr uint32_t SMEM_SIZE = (LOAD_PIPE_DEPTH * LOAD_PIPE_BUFFER_SIZE) + (SF_LOAD_PIPE_DEPTH * SF_LOAD_PIPE_BUFFER_SIZE);

  // dynamic + 1 KiB static smem must fit the 227 KiB per block opt-in limit
  static_assert(SMEM_SIZE + 1024 <= 232448, "smem over the per block limit (LOAD_PIPE_DEPTH <= 6)");
};

struct globals {
  const CUtensorMap a_tmap;
  const CUtensorMap b_tmap;
  const CUtensorMap sfa_tmap;
  const CUtensorMap sfb_tmap;

  __nv_bfloat16* d_ptr;

  const float alpha;

  const uint32_t M;
  const uint32_t N;
  const uint32_t K;

  const uint64_t K_BLOCKS;

  const uint32_t task_grid_m;
  const uint32_t task_m_offset;
  const uint32_t num_clusters;
};

__device__ __forceinline__
uint32_t elect_thread() {
  uint32_t pred = 0;
  asm volatile(
    "{\n\t"
    ".reg .pred %%px;\n\t"
    "elect.sync _|%%px, %1;\n\t"
    "@%%px mov.s32 %0, 1;\n\t"
    "}\n\t"
    : "+r"(pred)
    : "r"(0xFFFFFFFF)
  );
  return pred;
}

__device__ __forceinline__
void mbarrier_try_wait(uint32_t addr, uint32_t phase) {
  const uint32_t ticks = 0x989680;
  asm volatile(
    "{\n\t"
    ".reg .pred P1;\n\t"
    "LAB_WAIT:\n\t"
    "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 P1, [%0], %1, %2;\n\t"
    "@P1 bra DONE;\n\t"
    "bra.uni LAB_WAIT;\n\t"
    "DONE:\n\t"
    "}\n\t"
    :: "r"(addr), "r"(phase), "r"(ticks)
    : "memory"
  );
}

__device__ __forceinline__
void mul2(float &d0, float &d1, float a0, float a1, const float b0, const float b1) {
  asm(
    "{\n\t"
    ".reg .b64 a, b, d;\n\t"
    "mov.b64 a, {%2, %3};\n\t"
    "mov.b64 b, {%4, %5};\n\t"
    "mul.rn.ftz.f32x2 d, a, b;\n\t"
    "mov.b64 {%0, %1}, d;\n\t"
    "}"
    : "=f"(d0), "=f"(d1)
    : "f"(a0), "f"(a1), "f"(b0), "f"(b1)
  );
}

__device__ __forceinline__
std::pair<uint32_t, uint32_t> compute_task_coords_raster_order(uint32_t task_id, uint32_t task_grid_n) {
  const uint32_t shift  = __ffs(task_grid_n) - 1;
  const uint32_t task_m = task_id >> shift;
  const uint32_t task_n = task_id & (task_grid_n - 1);
  return {task_m, task_n};
}

template<uint32_t GROUP_SIZE>
__device__ __forceinline__
std::pair<uint32_t, uint32_t> compute_task_coords_cta_swizzle(uint32_t task_id, uint32_t task_grid_m, uint32_t task_grid_n) {
  const uint32_t tasks_per_group = task_grid_m * GROUP_SIZE;
  const uint32_t group_idx = task_id / tasks_per_group;
  const uint32_t local_group_idx = task_id % tasks_per_group;
  const uint32_t local_group_size = std::min(GROUP_SIZE, task_grid_n - (group_idx * GROUP_SIZE));
  const uint32_t task_row = local_group_idx / local_group_size;
  const uint32_t task_col = (group_idx * GROUP_SIZE) + (local_group_idx % local_group_size);
  const uint32_t task_m = group_idx % 2 == 0 ? task_row : task_grid_m - 1 - task_row;
  return {task_m, task_col};
}

template<uint32_t GROUP_SIZE>
__device__ __forceinline__
std::pair<uint32_t, uint32_t> compute_task_coords_cta_swizzle_horizontal(uint32_t task_id, uint32_t task_grid_m, uint32_t task_grid_n) {
  const uint32_t tasks_per_group = task_grid_n * GROUP_SIZE;
  const uint32_t group_idx = task_id / tasks_per_group;
  const uint32_t local_group_idx = task_id % tasks_per_group;
  const uint32_t local_group_size = std::min(GROUP_SIZE, task_grid_m - (group_idx * GROUP_SIZE));
  const uint32_t task_col = local_group_idx / local_group_size;
  const uint32_t task_row = (group_idx * GROUP_SIZE) + (local_group_idx % local_group_size);
  const uint32_t task_n = group_idx % 2 == 0 ? task_col : task_grid_n - 1 - task_col;
  return {task_row, task_n};
}

template<typename CONFIG>
__device__ __forceinline__
std::pair<uint32_t, uint32_t> compute_task_coords(uint32_t task_id, uint32_t task_grid_m, uint32_t task_grid_n) {
  if constexpr (CONFIG::TASK_MODE == 0) {
    return compute_task_coords_raster_order(task_id, task_grid_n);
  } else if constexpr (CONFIG::TASK_MODE == 1) {
    return compute_task_coords_cta_swizzle<CONFIG::GROUP_SIZE>(task_id, task_grid_m, task_grid_n);
  } else {
    static_assert(CONFIG::TASK_MODE == 2, "TASK_MODE must be 0 (raster), 1 (vertical cta swizzle) or 2 (horizontal cta swizzle)");
    return compute_task_coords_cta_swizzle_horizontal<CONFIG::GROUP_SIZE>(task_id, task_grid_m, task_grid_n);
  }
}

__device__ __forceinline__
uint64_t encode_desc(uint64_t desc) {
  return (desc & 0x3FFFFULL) >> 4ULL;
}

template<uint32_t TMA_K>
__device__ __forceinline__
uint64_t make_tile_desc(uint32_t addr) {
  constexpr uint64_t SBO = 8 * (TMA_K >> 1);
  return encode_desc((uint64_t) addr)
        | (encode_desc(SBO) << 32ULL) 
        | (1ULL << 46ULL)              // fixed constant
        | (2ULL << 61ULL);             // 128B swizzling
}

__device__ __forceinline__
uint64_t make_sf_desc(uint32_t addr) {
  constexpr uint64_t SBO = 128;
  constexpr uint64_t LBO = 128;
  return encode_desc((uint64_t) addr)
        | (encode_desc(LBO) << 16ULL)
        | (encode_desc(SBO) << 32ULL)
        | (1ULL << 46ULL);              // fixed constant
}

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
    const uint32_t sf_load_pipe_mbar_addr = __mbar_base_addr + CONFIG::SF_LOAD_PIPE_MBAR_OFFSET;
    const uint32_t compute_pipe_mbar_addr = __mbar_base_addr + CONFIG::COMPUTE_PIPE_MBAR_OFFSET;
    const uint32_t tmem_dealloc_mbar_addr = __mbar_base_addr + CONFIG::TMEM_DEALLOC_MBAR_OFFSET;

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

    // initialize sf load pipe mbarriers
    #pragma unroll
    for (int i = 0; i < CONFIG::SF_LOAD_PIPE_DEPTH; i++) {
      // cta 0 and cta 1 load warps send load completion signal to cta 0
      const uint32_t load_mbar_addr = sf_load_pipe_mbar_addr + (i * 16);
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(load_mbar_addr), "n"(2));

      // cta 0 compute warp sends mma completion signal to both cta 0 and cta 1
      const uint32_t mma_mbar_addr = load_mbar_addr + 8;
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(mma_mbar_addr), "n"(1));
    }

    // initialize compute pipe mbarriers
    #pragma unroll
    for (int i = 0; i < CONFIG::COMPUTE_PIPE_DEPTH; i++) {
      // cta 0 compute warp sends compute completion signal to both cta 0 and cta 1
      const uint32_t compute_mbar_addr = compute_pipe_mbar_addr + (i * 16);
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(compute_mbar_addr), "n"(1));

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
  } else if (warp_id == 4) {
    // allocate tmem
    const uint32_t tmem_base_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&__tmem_base_addr));
    asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], %1;\n" :: "r"(tmem_base_addr), "r"(CONFIG::TMEM_COLS));
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;\n");

    // guarantee tcgen05.alloc operation is ordered before cluster sync
    asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");
  }

  // cluster sync
  asm volatile("barrier.cluster.arrive.release.aligned;\n");
  asm volatile("barrier.cluster.wait.acquire.aligned;\n");

  // guarantee all subsequent tcgen05 operations are ordered after tcgen05.alloc operation
  asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

  if (warpgroup_id == 0) {
    // relinquish registers
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(40));

    uint32_t cluster_id;
    asm volatile("mov.u32 %0, %%clusterid.x;\n" : "=r"(cluster_id));
    
    uint32_t cta_rank;
    asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(cta_rank));

    const uint32_t task_grid_m = g.task_grid_m;
    const uint32_t task_grid_n = g.N / CONFIG::BN;
    const uint32_t grid_k = g.K / CONFIG::BK;

    const uint32_t num_clusters = g.num_clusters;
    const uint32_t num_tasks = task_grid_m * task_grid_n;
    const uint32_t task_m_offset = g.task_m_offset;

    uint32_t bitfield = 0xFFFF0000;
    uint32_t buf_idx = 0;

    if (warp_id == 0 && elect_thread()) {
      const uint32_t load_pipe_addr = __smem_base_addr + CONFIG::LOAD_PIPE_OFFSET;
      const uint32_t load_pipe_mbar_addr = __mbar_base_addr + CONFIG::LOAD_PIPE_MBAR_OFFSET;

      // create cache policy
      uint64_t cache_policy;
      constexpr float fraction = 1.0f;
      asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, %1;\n" : "=l"(cache_policy) : "f"(fraction));

      for (int task_id = cluster_id; task_id < num_tasks; task_id += num_clusters) {
        const auto [task_m, task_n] = compute_task_coords<CONFIG>(task_id, task_grid_m, task_grid_n);
        const uint32_t offset_m = ((task_m_offset + task_m) * 2 * CONFIG::BM) + (cta_rank * CONFIG::BM);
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
          asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint [%0], [%1, {%2, %3, %4}], [%5], %6;\n"
                      :: "r"(a_partition_addr), "l"((const void*)&g.a_tmap), "n"(0), "r"(offset_m), "r"(iter_k), "r"(tma_mbar_addr), "l"(cache_policy) : "memory");
          asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint [%0], [%1, {%2, %3, %4}], [%5], %6;\n"
                      :: "r"(b_partition_addr), "l"((const void*)&g.b_tmap), "n"(0), "r"(offset_n), "r"(iter_k), "r"(tma_mbar_addr), "l"(cache_policy) : "memory");

          // flip mma phase when cycle through buffers
          buf_idx = (buf_idx + 1) % CONFIG::LOAD_PIPE_DEPTH;
          if (buf_idx == 0) {
            bitfield ^= (0x1 << 16);
          }
        }
      }
    } else if (warp_id == 1 && elect_thread()) {
      const uint32_t sf_load_pipe_addr = __smem_base_addr + CONFIG::SF_LOAD_PIPE_OFFSET;
      const uint32_t sf_load_pipe_mbar_addr = __mbar_base_addr + CONFIG::SF_LOAD_PIPE_MBAR_OFFSET;

      // create cache policy
      uint64_t cache_policy;
      constexpr float fraction = 1.0f;
      asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, %1;\n" : "=l"(cache_policy) : "f"(fraction));

      for (int task_id = cluster_id; task_id < num_tasks; task_id += num_clusters) {
        const auto [task_m, task_n] = compute_task_coords<CONFIG>(task_id, task_grid_m, task_grid_n);
        const uint32_t offset_m = ((task_m_offset + task_m) * 2 * CONFIG::BM) + (cta_rank * CONFIG::BM);
        const uint32_t offset_n = task_n * CONFIG::BN;

        const uint32_t sfa_box_offset = (offset_m / CONFIG::SF_TILE_HEIGHT) * g.K_BLOCKS;
        const uint32_t sfb_box_offset1 = (offset_n / CONFIG::SF_TILE_HEIGHT) * g.K_BLOCKS;
        const uint32_t sfb_box_offset2 = ((offset_n / CONFIG::SF_TILE_HEIGHT) + 1) * g.K_BLOCKS;

        for (int iter_k = 0; iter_k < grid_k; iter_k++) {
          // wait on mma mbarrier
          const uint32_t mma_mbar_addr = sf_load_pipe_mbar_addr + (buf_idx * 16) + 8;
          mbarrier_try_wait(mma_mbar_addr, (bitfield >> 16) & 0x1);

          // cta 0 and cta 1 execute arrive / expect-tx operation on cta 0 tma mbarrier
          const uint32_t tma_mbar_addr = (sf_load_pipe_mbar_addr + (buf_idx * 16)) & 0xFEFFFFFF;
          asm volatile("mbarrier.arrive.expect_tx.relaxed.cta.shared::cluster.b64 _, [%0], %1;\n"
                      :: "r"(tma_mbar_addr), "n"(CONFIG::SF_LOAD_PIPE_BUFFER_SIZE) : "memory");

          // issue tmas
          // cta 0 and cta 1 execute complete-tx operation on cta 0 tma mbarrier
          const uint32_t k_box_offset = iter_k * (CONFIG::BK / CONFIG::SF_BLOCK_SIZE / CONFIG::SF_TILE_WIDTH);
          const uint32_t sfa_offset = ((sfa_box_offset + k_box_offset) * CONFIG::SF_ATOM_SIZE) / CONFIG::SF_ROW_SIZE;
          const uint32_t sfb_offset1 = ((sfb_box_offset1 + k_box_offset) * CONFIG::SF_ATOM_SIZE) / CONFIG::SF_ROW_SIZE;
          const uint32_t sfb_offset2 = ((sfb_box_offset2 + k_box_offset) * CONFIG::SF_ATOM_SIZE) / CONFIG::SF_ROW_SIZE;
          const uint32_t sfa_partition_addr = sf_load_pipe_addr + (buf_idx * CONFIG::SF_LOAD_PIPE_BUFFER_SIZE);
          const uint32_t sfb_partition_addr1 = sfa_partition_addr + CONFIG::SFA_PARTITION_SIZE;
          const uint32_t sfb_partition_addr2 = sfb_partition_addr1 + CONFIG::SFB_PARTITION_SIZE;
          asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint [%0], [%1, {%2, %3}], [%4], %5;\n"
                      :: "r"(sfa_partition_addr), "l"((const void*)&g.sfa_tmap), "n"(0), "r"(sfa_offset), "r"(tma_mbar_addr), "l"(cache_policy) : "memory");
          asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint [%0], [%1, {%2, %3}], [%4], %5;\n"
                      :: "r"(sfb_partition_addr1), "l"((const void*)&g.sfb_tmap), "n"(0), "r"(sfb_offset1), "r"(tma_mbar_addr), "l"(cache_policy) : "memory");
          asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint [%0], [%1, {%2, %3}], [%4], %5;\n"
                      :: "r"(sfb_partition_addr2), "l"((const void*)&g.sfb_tmap), "n"(0), "r"(sfb_offset2), "r"(tma_mbar_addr), "l"(cache_policy) : "memory");

          // flip mma phase when cycle through buffers
          buf_idx = (buf_idx + 1) % CONFIG::SF_LOAD_PIPE_DEPTH;
          if (buf_idx == 0) {
            bitfield ^= (0x1 << 16);
          }
        }
      }
    } else if (cta_rank == 0 && warp_id == 2 && elect_thread()) {
      const uint32_t load_pipe_addr = __smem_base_addr + CONFIG::LOAD_PIPE_OFFSET;
      const uint32_t load_pipe_mbar_addr = __mbar_base_addr + CONFIG::LOAD_PIPE_MBAR_OFFSET;

      const uint32_t sf_load_pipe_addr = __smem_base_addr + CONFIG::SF_LOAD_PIPE_OFFSET;
      const uint32_t sf_load_pipe_mbar_addr = __mbar_base_addr + CONFIG::SF_LOAD_PIPE_MBAR_OFFSET;

      const uint32_t compute_pipe_addr = __tmem_base_addr;
      const uint32_t compute_pipe_mbar_addr = __mbar_base_addr + CONFIG::COMPUTE_PIPE_MBAR_OFFSET;

      const uint32_t sfa_taddr = __tmem_base_addr + CONFIG::SFA_TMEM_OFFSET;
      const uint32_t sfb_taddr = __tmem_base_addr + CONFIG::SFB_TMEM_OFFSET;

      uint32_t sf_buf_idx = 0;

      for (int task_id = cluster_id; task_id < num_tasks; task_id += num_clusters) {
        // wait on store mbarrier
        const uint32_t store_mbar_addr = compute_pipe_mbar_addr + 8;
        mbarrier_try_wait(store_mbar_addr, (bitfield >> 16) & 0x1);

        // guarantee all subsequent tcgen05.mma operations are ordered after all prior tcgen05.ld operations
        asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

        for (int iter_k = 0; iter_k < grid_k; iter_k++) {
          // wait on sf tma mbarrier
          const uint32_t sf_tma_mbar_addr = sf_load_pipe_mbar_addr + (sf_buf_idx * 16);
          mbarrier_try_wait(sf_tma_mbar_addr, bitfield & 0x1);

          // issue cp
          const uint32_t sfa_partition_addr = sf_load_pipe_addr + (sf_buf_idx * CONFIG::SF_LOAD_PIPE_BUFFER_SIZE);
          const uint32_t sfb_partition_addr1 = sfa_partition_addr + CONFIG::SFA_PARTITION_SIZE;
          const uint32_t sfb_partition_addr2 = sfb_partition_addr1 + CONFIG::SFB_PARTITION_SIZE;

          #pragma unroll
          for (int iter_cp = 0; iter_cp < CONFIG::BK / CONFIG::MMA_K; iter_cp++) {
            const uint64_t sfa_desc = make_sf_desc(sfa_partition_addr + (iter_cp * CONFIG::SF_ATOM_SIZE));
            const uint64_t sfb1_desc = make_sf_desc(sfb_partition_addr1 + (iter_cp * CONFIG::SF_ATOM_SIZE));
            const uint64_t sfb2_desc = make_sf_desc(sfb_partition_addr2 + (iter_cp * CONFIG::SF_ATOM_SIZE));

            asm volatile("tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;\n\t" :: "r"(sfa_taddr + (iter_cp * CONFIG::SF_ATOM_TMEM_COLS)), "l"(sfa_desc));
            asm volatile("tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;\n\t" :: "r"(sfb_taddr + (iter_cp * CONFIG::SF_ATOM_TMEM_COLS * 2)), "l"(sfb1_desc));
            asm volatile("tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;\n\t" :: "r"(sfb_taddr + (iter_cp * CONFIG::SF_ATOM_TMEM_COLS * 2) + CONFIG::SF_ATOM_TMEM_COLS), "l"(sfb2_desc));
          }

          // wait on tma mbarrier
          const uint32_t tma_mbar_addr = load_pipe_mbar_addr + (buf_idx * 16);
          mbarrier_try_wait(tma_mbar_addr, (bitfield >> 1) & 0x1);

          // issue mma
          const uint32_t a_partition_addr = load_pipe_addr + (buf_idx * CONFIG::LOAD_PIPE_BUFFER_SIZE);
          const uint32_t b_partition_addr = a_partition_addr + CONFIG::A_PARTITION_SIZE;

          #pragma unroll
          for (int iter_mma = 0; iter_mma < CONFIG::BK / CONFIG::MMA_K; iter_mma++) {
            const uint64_t a_desc = make_tile_desc<CONFIG::LOAD_TMA_K>(a_partition_addr + ((iter_mma * CONFIG::MMA_K) >> 1));
            const uint64_t b_desc = make_tile_desc<CONFIG::LOAD_TMA_K>(b_partition_addr + ((iter_mma * CONFIG::MMA_K) >> 1));
            asm volatile(
              "{\n\t"
              ".reg .pred p;\n\t"
              "setp.ne.b32 p, %6, 0;\n\t"
              "tcgen05.mma.cta_group::2.kind::mxf4nvf4.block_scale.scale_vec::4X [%0], %1, %2, %3, [%4], [%5], p;\n\t"
              "}\n\t"
              :: "r"(compute_pipe_addr), "l"(a_desc), "l"(b_desc), "r"(CONFIG::I_DESC), "r"(sfa_taddr + (iter_mma * 4)), "r"(sfb_taddr + (iter_mma * 8)), "r"(iter_k | iter_mma)
            );
          }

          // commit mma
          // cta 0 executes mbarrier arrive operation on cta 0 and cta 1 mma mbarrier
          const uint32_t mma_mbar_addr = tma_mbar_addr + 8;
          constexpr uint16_t cta_mask = 0x0003;
          asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;\n"
                      :: "r"(mma_mbar_addr), "h"(cta_mask) : "memory");

          // cta 0 executes mbarrier arrive operation on cta 0 and cta 1 sf mma mbarrier
          const uint32_t sf_mma_mbar_addr = sf_tma_mbar_addr + 8;
          constexpr uint16_t sf_cta_mask = 0x0003;
          asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;\n"
                      :: "r"(sf_mma_mbar_addr), "h"(sf_cta_mask) : "memory");

          // flip tma phase when cycle through load pipe buffers
          buf_idx = (buf_idx + 1) % CONFIG::LOAD_PIPE_DEPTH;
          if (buf_idx == 0) {
            bitfield ^= (0x1 << 1);
          }

          // flip sf tma phase when cycle through sf load pipe buffers
          sf_buf_idx = (sf_buf_idx + 1) % CONFIG::SF_LOAD_PIPE_DEPTH;
          if (sf_buf_idx == 0) {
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
  } else {
    // request registers
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(232));

    uint32_t cluster_id;
    asm volatile("mov.u32 %0, %%clusterid.x;\n" : "=r"(cluster_id));

    uint32_t cta_rank;
    asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(cta_rank));

    uint32_t lane_id;
    asm volatile("mov.u32 %0, %%laneid;\n" : "=r"(lane_id));

    const uint64_t d_base_addr = static_cast<uint64_t>(__cvta_generic_to_global(g.d_ptr));

    const uint32_t store_warpgroup_id = warpgroup_id - 1;
    const uint32_t store_warp_id = warp_id % 4;

    const uint32_t task_grid_m = g.task_grid_m;
    const uint32_t task_grid_n = g.N / CONFIG::BN;

    const uint32_t num_clusters = g.num_clusters;
    const uint32_t num_tasks = task_grid_m * task_grid_n;
    const uint32_t task_m_offset = g.task_m_offset;

    const uint32_t compute_pipe_addr = __tmem_base_addr + (store_warpgroup_id * (CONFIG::BN >> 1)) + (((cta_rank * 128) + (store_warp_id * 32)) << 16);
    const uint32_t compute_pipe_mbar_addr = __mbar_base_addr + CONFIG::COMPUTE_PIPE_MBAR_OFFSET;

    uint32_t bitfield = 0xFFFF0000;

    for (int task_id = cluster_id; task_id < num_tasks; task_id += num_clusters) {
      const auto [task_m, task_n] = compute_task_coords<CONFIG>(task_id, task_grid_m, task_grid_n);
      const uint32_t offset_m = ((task_m_offset + task_m) * 2 * CONFIG::BM) + (cta_rank * CONFIG::BM);
      const uint32_t offset_n = (task_n * CONFIG::BN) + (store_warpgroup_id * (CONFIG::BN >> 1));

      const uint64_t task_d_addr = d_base_addr + ((((uint64_t(offset_m) + (store_warp_id * 32) + lane_id) * g.N) + offset_n) * sizeof(__nv_bfloat16));

      // wait on compute mbarrier
      const uint32_t compute_mbar_addr = compute_pipe_mbar_addr;
      mbarrier_try_wait(compute_mbar_addr, bitfield & 0x1);

      // guarantee all subsequent tcgen05.ld operations are ordered after all prior tcgen05.mma operations
      asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

      // load d (tmem -> rmem)
      float d[CONFIG::BN >> 1];
      asm volatile("tcgen05.ld.sync.aligned.32x32b.x64.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, [%64];\n"
                  : "=f"(d[0]),   "=f"(d[1]),   "=f"(d[2]),   "=f"(d[3]),
                    "=f"(d[4]),   "=f"(d[5]),   "=f"(d[6]),   "=f"(d[7]),
                    "=f"(d[8]),   "=f"(d[9]),   "=f"(d[10]),  "=f"(d[11]),
                    "=f"(d[12]),  "=f"(d[13]),  "=f"(d[14]),  "=f"(d[15]),
                    "=f"(d[16]),  "=f"(d[17]),  "=f"(d[18]),  "=f"(d[19]),
                    "=f"(d[20]),  "=f"(d[21]),  "=f"(d[22]),  "=f"(d[23]),
                    "=f"(d[24]),  "=f"(d[25]),  "=f"(d[26]),  "=f"(d[27]),
                    "=f"(d[28]),  "=f"(d[29]),  "=f"(d[30]),  "=f"(d[31]),
                    "=f"(d[32]),  "=f"(d[33]),  "=f"(d[34]),  "=f"(d[35]),
                    "=f"(d[36]),  "=f"(d[37]),  "=f"(d[38]),  "=f"(d[39]),
                    "=f"(d[40]),  "=f"(d[41]),  "=f"(d[42]),  "=f"(d[43]),
                    "=f"(d[44]),  "=f"(d[45]),  "=f"(d[46]),  "=f"(d[47]),
                    "=f"(d[48]),  "=f"(d[49]),  "=f"(d[50]),  "=f"(d[51]),
                    "=f"(d[52]),  "=f"(d[53]),  "=f"(d[54]),  "=f"(d[55]),
                    "=f"(d[56]),  "=f"(d[57]),  "=f"(d[58]),  "=f"(d[59]),
                    "=f"(d[60]),  "=f"(d[61]),  "=f"(d[62]),  "=f"(d[63])
                  : "r"(compute_pipe_addr));

      asm volatile("tcgen05.ld.sync.aligned.32x32b.x64.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, [%64];\n"
                  : "=f"(d[64]),  "=f"(d[65]),  "=f"(d[66]),  "=f"(d[67]),
                    "=f"(d[68]),  "=f"(d[69]),  "=f"(d[70]),  "=f"(d[71]),
                    "=f"(d[72]),  "=f"(d[73]),  "=f"(d[74]),  "=f"(d[75]),
                    "=f"(d[76]),  "=f"(d[77]),  "=f"(d[78]),  "=f"(d[79]),
                    "=f"(d[80]),  "=f"(d[81]),  "=f"(d[82]),  "=f"(d[83]),
                    "=f"(d[84]),  "=f"(d[85]),  "=f"(d[86]),  "=f"(d[87]),
                    "=f"(d[88]),  "=f"(d[89]),  "=f"(d[90]),  "=f"(d[91]),
                    "=f"(d[92]),  "=f"(d[93]),  "=f"(d[94]),  "=f"(d[95]),
                    "=f"(d[96]),  "=f"(d[97]),  "=f"(d[98]),  "=f"(d[99]),
                    "=f"(d[100]), "=f"(d[101]), "=f"(d[102]), "=f"(d[103]),
                    "=f"(d[104]), "=f"(d[105]), "=f"(d[106]), "=f"(d[107]),
                    "=f"(d[108]), "=f"(d[109]), "=f"(d[110]), "=f"(d[111]),
                    "=f"(d[112]), "=f"(d[113]), "=f"(d[114]), "=f"(d[115]),
                    "=f"(d[116]), "=f"(d[117]), "=f"(d[118]), "=f"(d[119]),
                    "=f"(d[120]), "=f"(d[121]), "=f"(d[122]), "=f"(d[123]),
                    "=f"(d[124]), "=f"(d[125]), "=f"(d[126]), "=f"(d[127])
                  : "r"(compute_pipe_addr + 64));

      // guarantee all prior tcgen05.ld operations have been executed
      asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");

      // guarantee all prior tcgen05.ld operations are ordered before all subsequent tcgen05.mma operations
      asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");

      // cta 0 and cta 1 execute arrive operation on cta 0 store mbarrier
      if (elect_thread()) {
        const uint32_t store_mbar_addr = (compute_mbar_addr + 8) & 0xFEFFFFFF;
        asm volatile("mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [%0];\n" :: "r"(store_mbar_addr) : "memory");
      }

      // scale by alpha
      #pragma unroll
      for (int i = 0; i < CONFIG::BN >> 1; i += 2) {
        mul2(d[i], d[i+1], d[i], d[i+1], g.alpha, g.alpha);
      }

      // f32 -> bf16
      uint32_t d_bf16[CONFIG::BN >> 2];
      #pragma unroll
      for (int i = 0; i < CONFIG::BN >> 2; i++) {
        asm volatile("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(d_bf16[i]) : "f"(d[i*2+1]), "f"(d[i*2]));
      }

      // store d (rmem -> gmem)
      #pragma unroll
      for (int i = 0; i < (CONFIG::BN >> 2) >> 3; i++) {
        const uint64_t d_addr = task_d_addr + (i * 8 * sizeof(uint32_t));
        asm volatile("st.global.L1::no_allocate.L2::evict_first.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};\n"
                    :: "l"(d_addr),
                       "r"(d_bf16[i*8]),   "r"(d_bf16[i*8+1]), "r"(d_bf16[i*8+2]), "r"(d_bf16[i*8+3]),
                       "r"(d_bf16[i*8+4]), "r"(d_bf16[i*8+5]), "r"(d_bf16[i*8+6]), "r"(d_bf16[i*8+7]) : "memory");
      }

      // flip compute phase
       bitfield ^= 0x1;
    }

    // guarantee store warpgroup is finished with tmem
    asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(CONFIG::TMEM_DEALLOC_BARRIER), "n"(2 * WARPGROUP_SIZE) : "memory");

    // deallocate tmem
    if (warp_id == 4) {
      // cta 0 and cta 1 execute arrive operation on peer tmem dealloc mbarrier
      const uint32_t tmem_dealloc_mbar_addr = __mbar_base_addr + CONFIG::TMEM_DEALLOC_MBAR_OFFSET;
      if (elect_thread()) {
        asm volatile("mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [%0];\n" :: "r"(tmem_dealloc_mbar_addr ^ (1 << 24)) : "memory");
      }

      // wait on tmem dealloc mbarrier
      mbarrier_try_wait(tmem_dealloc_mbar_addr, 0);

      // order all subsequent tcgen05.dealloc operations after all prior tcgen05.ld operations
      asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

      // deallocate tmem
      asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, %1;\n" :: "r"(__tmem_base_addr), "n"(CONFIG::TMEM_COLS));
    }
  }
}

template<uint32_t BOX_HEIGHT, uint32_t BOX_WIDTH, CUtensorMapSwizzle SWIZZLE>
__host__ void init_3d_tensor_map(CUtensorMap* tmap, uint8_t* ptr, uint64_t global_height, uint64_t global_width) {
  constexpr uint32_t tensor_rank = 3;

  const uint64_t global_dim[tensor_rank] = {uint64_t(BOX_WIDTH), global_height, global_width / uint64_t(BOX_WIDTH)};
  const uint64_t global_strides[tensor_rank-1] = {global_width * sizeof(uint8_t), uint64_t(BOX_WIDTH) * sizeof(uint8_t)};

  const uint32_t box_dim[tensor_rank] = {BOX_WIDTH, BOX_HEIGHT, 1};
  const uint32_t element_strides[tensor_rank] = {1, 1, 1};

  CHECK_CU(cuTensorMapEncodeTiled(
    tmap,
    CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_UINT8,
    tensor_rank,
    (void*) ptr,
    global_dim,
    global_strides,
    box_dim,
    element_strides,
    CUtensorMapInterleave_enum::CU_TENSOR_MAP_INTERLEAVE_NONE,
    SWIZZLE,
    CUtensorMapL2promotion_enum::CU_TENSOR_MAP_L2_PROMOTION_NONE,
    CUtensorMapFloatOOBfill_enum::CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE
  ));
}

template<typename CONFIG>
__host__ void init_sf_tensor_map(CUtensorMap* tmap, uint8_t* ptr, uint64_t rows, uint64_t cols) {
  constexpr uint32_t tensor_rank = 2;
  constexpr uint64_t ROW_BYTES = 256;

  const uint64_t row_blocks = (rows + 127) / 128;
  const uint64_t k_blocks = (cols + 63) / 64;
  const uint64_t total_bytes = row_blocks * k_blocks * 512;

  const uint64_t global_dim[tensor_rank] = {ROW_BYTES, total_bytes / ROW_BYTES};
  const uint64_t global_strides[tensor_rank-1] = {ROW_BYTES};

  constexpr uint32_t BOX_BYTES = (CONFIG::BK / 64) * 512;
  const uint32_t box_dim[tensor_rank] = {ROW_BYTES, BOX_BYTES / ROW_BYTES};
  const uint32_t element_strides[tensor_rank] = {1, 1};

  CHECK_CU(cuTensorMapEncodeTiled(
    tmap,
    CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_UINT8,
    tensor_rank,
    (void*) ptr,
    global_dim,
    global_strides,
    box_dim,
    element_strides,
    CUtensorMapInterleave_enum::CU_TENSOR_MAP_INTERLEAVE_NONE,
    CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_NONE,
    CUtensorMapL2promotion_enum::CU_TENSOR_MAP_L2_PROMOTION_NONE,
    CUtensorMapFloatOOBfill_enum::CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE
  ));
}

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

#ifndef TEST_COMPILE

#include <chrono>
#include <thread>
#include "sampler.cuh"

template<typename CONFIG, size_t WARMUP_ITERS, size_t BENCHMARK_ITERS>
__host__ void benchmark(uint32_t M, uint32_t N, uint32_t K) {
  assert(M % (2 * CONFIG::BM) == 0);
  assert(N % CONFIG::BN == 0);
  assert(K % CONFIG::BK == 0);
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
  const auto task_rows = task_row_split(M / (2 * CONFIG::BM), N / CONFIG::BN, clusters);
  std::cout << "Die SMs: " << die_sms[0].sm.smCount << " / " << die_sms[1].sm.smCount << ", task rows: " << task_rows[0] << " / " << task_rows[1] << std::endl;

  // l2 cache eviction - multiple buffer groups
  int l2_cache_size;
  CHECK_CUDA(cudaDeviceGetAttribute(&l2_cache_size, cudaDevAttrL2CacheSize, 0));
  const size_t size_a = size_t(M) * K;
  const size_t size_b = size_t(N) * K;
  const size_t size_sfa = size_t(M) * (K / CONFIG::SF_BLOCK_SIZE);
  const size_t size_sfb = size_t(N) * (K / CONFIG::SF_BLOCK_SIZE);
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
  
  const size_t a_counts[2] = {(size_t)task_rows[0] * CONFIG::BM * 2 * (K >> 1), (size_t)task_rows[1] * CONFIG::BM * 2 * (K >> 1)};
  const size_t b_counts[2] = {size_b >> 1, size_b >> 1};
  const size_t sfa_counts[2] = {(size_t)task_rows[0] * (CONFIG::BM * 2 / CONFIG::SF_TILE_HEIGHT) * (K / 64) * CONFIG::SF_ATOM_SIZE,
                                (size_t)task_rows[1] * (CONFIG::BM * 2 / CONFIG::SF_TILE_HEIGHT) * (K / 64) * CONFIG::SF_ATOM_SIZE};
  const size_t sfb_counts[2] = {size_sfb, size_sfb};
  const size_t d_counts[2] = {(size_t)task_rows[0] * CONFIG::BM * 2 * N, (size_t)task_rows[1] * CONFIG::BM * 2 * N};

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

  // prepare kernel inputs
  constexpr uint32_t BOX_WIDTH = CONFIG::LOAD_TMA_K >> 1;
  constexpr uint32_t B_BOX_HEIGHT = CONFIG::BN >> 1;
  std::vector<CUtensorMap> a_tmaps(buf_count);
  std::vector<std::array<CUtensorMap, 2>> b_tmaps(buf_count);
  std::vector<CUtensorMap> sfa_tmaps(buf_count);
  std::vector<std::array<CUtensorMap, 2>> sfb_tmaps(buf_count);
  for (size_t i = 0; i < buf_count; i++) {
    init_3d_tensor_map<CONFIG::BM, BOX_WIDTH, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B>(&a_tmaps[i], a_ptrs[i], M, K >> 1);
    init_3d_tensor_map<B_BOX_HEIGHT, BOX_WIDTH, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B>(&b_tmaps[i][0], b_ptrs[i], N, K >> 1);
    init_3d_tensor_map<B_BOX_HEIGHT, BOX_WIDTH, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B>(&b_tmaps[i][1], b_ptrs[i] + b_size[0], N, K >> 1);
    init_sf_tensor_map<CONFIG>(&sfa_tmaps[i], sfa_ptrs[i], M, K);
    init_sf_tensor_map<CONFIG>(&sfb_tmaps[i][0], sfb_ptrs[i], N, K);
    init_sf_tensor_map<CONFIG>(&sfb_tmaps[i][1], sfb_ptrs[i] + sfb_size[0], N, K);
  }

  constexpr float alpha = (4.f / 2688.f) * (4.f / 2688.f);

  std::vector<std::array<globals, 2>> g;
  for (size_t i = 0; i < buf_count; i++) {
    g.push_back({globals{a_tmaps[i], b_tmaps[i][0], sfa_tmaps[i], sfb_tmaps[i][0], d_ptrs[i], alpha, M, N, K, K / 64, task_rows[0], 0, clusters[0]},
                 globals{a_tmaps[i], b_tmaps[i][1], sfa_tmaps[i], sfb_tmaps[i][1], d_ptrs[i], alpha, M, N, K, K / 64, task_rows[1], task_rows[0], clusters[1]}});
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
  cudaEvent_t start, stop, fork, join[2];
  CHECK_CUDA(cudaEventCreate(&start));
  CHECK_CUDA(cudaEventCreate(&stop));
  CHECK_CUDA(cudaEventCreateWithFlags(&fork, cudaEventDisableTiming));
  CHECK_CUDA(cudaEventCreateWithFlags(&join[0], cudaEventDisableTiming));
  CHECK_CUDA(cudaEventCreateWithFlags(&join[1], cudaEventDisableTiming));

  // prepare kernel launch config
  dim3 grids[2] = {dim3(clusters[0]), dim3(clusters[1])};
  dim3 block(CTA_SIZE);
  util::LaunchConfig configs[2] = {
    util::LaunchConfig(grids[0], block, CONFIG::SMEM_SIZE, streams[0], dim3(0, 0, 0), CLUSTER_SIZE, false),
    util::LaunchConfig(grids[1], block, CONFIG::SMEM_SIZE, streams[1], dim3(0, 0, 0), CLUSTER_SIZE, false)
  };

  // capture warmup graph
  CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
  for (size_t i = 0; i < WARMUP_ITERS; i++) {
    // fork main stream
    CHECK_CUDA(cudaEventRecord(fork, stream));

    // wait for main stream fork on die streams
    CHECK_CUDA(cudaStreamWaitEvent(streams[0], fork, 0));
    CHECK_CUDA(cudaStreamWaitEvent(streams[1], fork, 0));

    // launch kernel on die streams
    CHECK_CUDA(cudaLaunchKernelEx(configs[0], kernel<CONFIG>, g[i % buf_count][0]));
    CHECK_CUDA(cudaLaunchKernelEx(configs[1], kernel<CONFIG>, g[i % buf_count][1]));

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
    // fork main stream
    CHECK_CUDA(cudaEventRecord(fork, stream));

    // wait for main stream fork on die streams
    CHECK_CUDA(cudaStreamWaitEvent(streams[0], fork, 0));
    CHECK_CUDA(cudaStreamWaitEvent(streams[1], fork, 0));

    // launch kernel on die streams
    CHECK_CUDA(cudaLaunchKernelEx(configs[0], kernel<CONFIG>, g[i % buf_count][0]));
    CHECK_CUDA(cudaLaunchKernelEx(configs[1], kernel<CONFIG>, g[i % buf_count][1]));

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
  // config<TASK_MODE, GROUP_SIZE, LOAD_PIPE_DEPTH>
  benchmark<config<0, 0, 5>, 12000, 6000>(2048, 2048, 2048);
  benchmark<config<0, 0, 5>, 12000, 6000>(4096, 4096, 4096);
  benchmark<config<1, 4, 5>, 12000, 6000>(8192, 8192, 8192);
  benchmark<config<2, 16, 4>, 1600, 800>(16384, 16384, 16384);
  benchmark<config<2, 8, 4>, 200, 100>(32768, 32768, 32768);
}

#else

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

template<typename CONFIG>
__host__ void test(uint8_t* a_ptr, uint8_t* b_ptr, uint8_t* sfa_ptr, uint8_t* sfb_ptr, __nv_bfloat16* d_ptr, float alpha, uint32_t M, uint32_t N, uint32_t K, cudaStream_t stream) {
  assert(M % (2 * CONFIG::BM) == 0);
  assert(N % CONFIG::BN == 0);
  assert(K % CONFIG::BK == 0);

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
  const auto task_rows = task_row_split(M / (2 * CONFIG::BM), N / CONFIG::BN, clusters);

  // prepare kernel inputs
  constexpr uint32_t BOX_WIDTH = CONFIG::LOAD_TMA_K >> 1;
  constexpr uint32_t B_BOX_HEIGHT = CONFIG::BN >> 1;

  CUtensorMap a_tmap;
  init_3d_tensor_map<CONFIG::BM, BOX_WIDTH, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B>(&a_tmap, a_ptr, M, K >> 1);

  CUtensorMap b_tmap;
  init_3d_tensor_map<B_BOX_HEIGHT, BOX_WIDTH, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B>(&b_tmap, b_ptr, N, K >> 1);

  CUtensorMap sfa_tmap;
  init_sf_tensor_map<CONFIG>(&sfa_tmap, sfa_ptr, M, K);

  CUtensorMap sfb_tmap;
  init_sf_tensor_map<CONFIG>(&sfb_tmap, sfb_ptr, N, K);

  globals g[2] = {globals{a_tmap, b_tmap, sfa_tmap, sfb_tmap, d_ptr, alpha, M, N, K, K / 64, task_rows[0], 0, clusters[0]},
                  globals{a_tmap, b_tmap, sfa_tmap, sfb_tmap, d_ptr, alpha, M, N, K, K / 64, task_rows[1], task_rows[0], clusters[1]}};

  // set kernel attributes
  constexpr int smem_size = CONFIG::SMEM_SIZE;
  CHECK_CUDA(cudaFuncSetAttribute(kernel<CONFIG>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size));

  // create cuda events
  cudaEvent_t fork, join[2];
  CHECK_CUDA(cudaEventCreateWithFlags(&fork, cudaEventDisableTiming));
  CHECK_CUDA(cudaEventCreateWithFlags(&join[0], cudaEventDisableTiming));
  CHECK_CUDA(cudaEventCreateWithFlags(&join[1], cudaEventDisableTiming));

  // prepare kernel launch config
  dim3 grids[2] = {dim3(clusters[0]), dim3(clusters[1])};
  dim3 block(CTA_SIZE);
  util::LaunchConfig configs[2] = {
    util::LaunchConfig(grids[0], block, CONFIG::SMEM_SIZE, streams[0], dim3(0, 0, 0), CLUSTER_SIZE, false),
    util::LaunchConfig(grids[1], block, CONFIG::SMEM_SIZE, streams[1], dim3(0, 0, 0), CLUSTER_SIZE, false)
  };

  // fork main stream
  CHECK_CUDA(cudaEventRecord(fork, stream));

  // wait for main stream fork on die streams
  CHECK_CUDA(cudaStreamWaitEvent(streams[0], fork, 0));
  CHECK_CUDA(cudaStreamWaitEvent(streams[1], fork, 0));

  // launch kernel on die streams
  CHECK_CUDA(cudaLaunchKernelEx(configs[0], kernel<CONFIG>, g[0]));
  CHECK_CUDA(cudaLaunchKernelEx(configs[1], kernel<CONFIG>, g[1]));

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
  CHECK_CU(cuStreamDestroy(cu_streams[0]));
  CHECK_CU(cuStreamDestroy(cu_streams[1]));
  CHECK_CU(cuGreenCtxDestroy(ctx[0]));
  CHECK_CU(cuGreenCtxDestroy(ctx[1]));
}

__host__
void test_entrypoint(const at::Tensor& A, const at::Tensor& B, const at::Tensor& SFA, const at::Tensor& SFB, at::Tensor& D, float alpha, uint32_t M, uint32_t N, uint32_t K) {
  test<config<0, 0, 5>>(A.data_ptr<uint8_t>(),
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
