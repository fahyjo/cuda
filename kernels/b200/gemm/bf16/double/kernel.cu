#include <cuda.h>
#include <cuda_bf16.h>
#include <array>
#include <cmath>
#include <iostream>
#include "macros.cuh"
#include "util.cuh"

namespace util = bench::util;

static constexpr uint32_t WARP_SIZE = 32;
static constexpr uint32_t WARPGROUP_SIZE = WARP_SIZE * 4;
static constexpr uint32_t CTA_SIZE = WARPGROUP_SIZE * 3;
static constexpr uint32_t CLUSTER_SIZE = 2;

template<uint32_t _TASK_MODE, uint32_t _GROUP_SIZE>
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

  // load pipe
  static constexpr uint32_t LOAD_PIPE_DEPTH = 4;
  static constexpr uint32_t LOAD_PIPE_OFFSET = 0;

  static constexpr uint32_t LOAD_PIPE_MBARS = LOAD_PIPE_DEPTH * 2;
  static constexpr uint32_t LOAD_PIPE_MBAR_OFFSET = 0;

  static constexpr uint32_t A_PARTITION_SIZE = BM * LOAD_TMA_K * sizeof(__nv_bfloat16);
  static constexpr uint32_t B_PARTITION_SIZE = (BN >> 1) * LOAD_TMA_K * sizeof(__nv_bfloat16);
  static constexpr uint32_t LOAD_PIPE_BUFFER_SIZE = A_PARTITION_SIZE + 2 * B_PARTITION_SIZE;

  // compute pipe
  static constexpr uint32_t COMPUTE_PIPE_DEPTH = 2;
  static constexpr uint32_t COMPUTE_PIPE_OFFSET = 0;

  static constexpr uint32_t COMPUTE_PIPE_MBARS = COMPUTE_PIPE_DEPTH * 2;
  static constexpr uint32_t COMPUTE_PIPE_MBAR_OFFSET = LOAD_PIPE_MBAR_OFFSET + (LOAD_PIPE_MBARS * 8);

  // store pipe
  static constexpr uint32_t STORE_PIPE_DEPTH = 2;
  static constexpr uint32_t STORE_PIPE_OFFSET = LOAD_PIPE_OFFSET + (LOAD_PIPE_DEPTH * LOAD_PIPE_BUFFER_SIZE);

  static constexpr uint32_t STORE_STAGES = BN / STORE_TMA_K;
  static constexpr uint32_t STORE_PIPE_BUFFER_SIZE = BM * STORE_TMA_K * sizeof(__nv_bfloat16);
  static constexpr uint32_t STORE_PIPE_BUFFER_WIDTH = STORE_TMA_K * sizeof(__nv_bfloat16);

  static constexpr uint32_t STORE_WARPGROUPS = 2;
  static constexpr uint32_t STORE_EXIT_BARRIER = 3;

  // task id -> tile coordinate mapping
  static constexpr uint32_t TASK_SIZE = 2 * BM * 2 * BN;
  static constexpr uint32_t TASK_MODE = _TASK_MODE;
  static constexpr uint32_t GROUP_SIZE = _GROUP_SIZE;
  
  // tmem config
  static constexpr uint32_t TMEM_DEALLOC_MBARS = 1;
  static constexpr uint32_t TMEM_DEALLOC_MBAR_OFFSET = COMPUTE_PIPE_MBAR_OFFSET + (COMPUTE_PIPE_MBARS * 8);
  static constexpr uint32_t TMEM_COLS = 512;

  // totals
  static constexpr uint32_t MBARS = LOAD_PIPE_MBARS + COMPUTE_PIPE_MBARS + TMEM_DEALLOC_MBARS;
  static constexpr uint32_t SMEM_SIZE = (LOAD_PIPE_DEPTH * LOAD_PIPE_BUFFER_SIZE) + (STORE_WARPGROUPS * STORE_PIPE_DEPTH * STORE_PIPE_BUFFER_SIZE);
};

struct globals {
  const CUtensorMap a_tmap;
  const CUtensorMap b_tmap;
  const CUtensorMap d_tmap;

  const uint32_t M;
  const uint32_t N;
  const uint32_t K;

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
void mbarrier_try_wait(const uint32_t addr, const uint32_t phase) {
  const uint32_t ticks = 0x989680;
  asm volatile(
    "{\n\t"
    ".reg .pred P1;\n\t"
    "LAB_WAIT:\n\t"
    "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 P1, [%0], %1, %2;\n\t"
    "@P1 bra.uni DONE;\n\t"
    "bra.uni LAB_WAIT;\n\t"
    "DONE:\n\t"
    "}\n\t"
    :: "r"(addr), "r"(phase), "r"(ticks)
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
  constexpr uint64_t SBO = 8 * TMA_K * sizeof(__nv_bfloat16);
  return encode_desc(uint64_t(addr))
        | (encode_desc(SBO) << 32ULL) 
        | (1ULL << 46ULL)              // fixed constant
        | (2ULL << 61ULL);             // 128B swizzling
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

    // guarantee mbarrier init visible to rest of threads in cluster via generic proxy
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");

    // guarantee mbarrier init visible to async proxy in cluster
    asm volatile("fence.proxy.async.shared::cluster;\n" ::: "memory");
  } else if (warp_id == 4) {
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

    const uint32_t task_grid_m = g.task_grid_m;
    const uint32_t task_grid_n = g.N / (CONFIG::BN * 2);
    const uint32_t grid_k = g.K / CONFIG::BK;

    const uint32_t num_clusters = g.num_clusters;
    const uint32_t num_tasks = task_grid_m * task_grid_n;
    const uint32_t task_m_offset = g.task_m_offset;

    const uint32_t load_pipe_addr = __smem_base_addr + CONFIG::LOAD_PIPE_OFFSET;
    const uint32_t load_pipe_mbar_addr = __mbar_base_addr + CONFIG::LOAD_PIPE_MBAR_OFFSET;

    uint32_t bitfield = 0xFFFF0000;
    uint32_t buf_idx = 0;

    if (warp_id == 0 && elect_thread()) {
      // create cache policy
      uint64_t cache_policy;
      constexpr float fraction = 1.0f;
      asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, %1;\n" : "=l"(cache_policy) : "f"(fraction));

      for (int task_id = cluster_id; task_id < num_tasks; task_id += num_clusters) {
        const auto [task_m, task_n] = compute_task_coords<CONFIG>(task_id, task_grid_m, task_grid_n);
        const uint32_t offset_m = ((task_m_offset + task_m) * 2 * CONFIG::BM) + (cta_rank * CONFIG::BM);
        const uint32_t offset_n1 = (task_n * 2 * CONFIG::BN) + (cta_rank * (CONFIG::BN >> 1));
        const uint32_t offset_n2 = offset_n1 + CONFIG::BN;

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
                      :: "r"(a_partition_addr), "l"((const void*)&g.a_tmap), "n"(0), "r"(offset_m), "r"(iter_k), "r"(tma_mbar_addr), "l"(cache_policy) : "memory");
          asm volatile("cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint [%0], [%1, {%2, %3, %4}], [%5], %6;\n"
                      :: "r"(b1_partition_addr), "l"((const void*)&g.b_tmap), "n"(0), "r"(offset_n1), "r"(iter_k), "r"(tma_mbar_addr), "l"(cache_policy) : "memory");
          asm volatile("cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint [%0], [%1, {%2, %3, %4}], [%5], %6;\n"
                      :: "r"(b2_partition_addr), "l"((const void*)&g.b_tmap), "n"(0), "r"(offset_n2), "r"(iter_k), "r"(tma_mbar_addr), "l"(cache_policy) : "memory");

          // flip mma phase when cycle through buffers
          buf_idx = (buf_idx + 1) % CONFIG::LOAD_PIPE_DEPTH;
          if (buf_idx == 0) {
            bitfield ^= (0x1 << 16);
          }
        }
      }
    } else if (cta_rank == 0 && (warp_id == 1 || warp_id == 2) && elect_thread()) {
      const uint32_t compute_warp_id = warp_id - 1;
      const uint32_t compute_pipe_addr = __tmem_base_addr + (compute_warp_id * CONFIG::BN);
      const uint32_t compute_pipe_mbar_addr = __mbar_base_addr + CONFIG::COMPUTE_PIPE_MBAR_OFFSET + (compute_warp_id * 16);

      for (int task_id = cluster_id; task_id < num_tasks; task_id += num_clusters) {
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
  } else {
    // request registers
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(232));

    uint32_t cluster_id;
    asm volatile("mov.u32 %0, %%clusterid.x;\n" : "=r"(cluster_id));

    uint32_t cta_rank;
    asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(cta_rank));

    uint32_t lane_id;
    asm volatile("mov.u32 %0, %%laneid;\n" : "=r"(lane_id));

    const uint32_t store_warpgroup_id = warpgroup_id - 1;
    const uint32_t store_warp_id = warp_id % 4;

    const uint32_t task_grid_m = g.task_grid_m;
    const uint32_t task_grid_n = g.N / (CONFIG::BN * 2);
    const uint32_t grid_k = g.K / CONFIG::BK;

    const uint32_t num_clusters = g.num_clusters;
    const uint32_t num_tasks = task_grid_m * task_grid_n;
    const uint32_t task_m_offset = g.task_m_offset;

    const uint32_t compute_pipe_addr = __tmem_base_addr + CONFIG::COMPUTE_PIPE_OFFSET + (((cta_rank * 128) + (store_warp_id * 32)) << 16) + (store_warpgroup_id * CONFIG::BN);
    const uint32_t store_pipe_addr = __smem_base_addr + CONFIG::STORE_PIPE_OFFSET + (store_warpgroup_id * CONFIG::STORE_PIPE_DEPTH * CONFIG::STORE_PIPE_BUFFER_SIZE);

    const uint32_t compute_pipe_mbar_addr = __mbar_base_addr + CONFIG::COMPUTE_PIPE_MBAR_OFFSET + (store_warpgroup_id * 16);
    const uint32_t tmem_dealloc_mbar_addr = __mbar_base_addr + CONFIG::TMEM_DEALLOC_MBAR_OFFSET;

    uint32_t bitfield = 0xFFFF0000;
    uint32_t buf_idx = 0;

    // create cache policy
    uint64_t cache_policy;
    constexpr float fraction = 1.0f;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, %1;\n" : "=l"(cache_policy) : "f"(fraction));

    for (int task_id = cluster_id; task_id < num_tasks; task_id += num_clusters) {
      const auto [task_m, task_n] = compute_task_coords<CONFIG>(task_id, task_grid_m, task_grid_n);
      const uint32_t offset_m = ((task_m_offset + task_m) * 2 * CONFIG::BM) + (cta_rank * CONFIG::BM);
      const uint32_t task_offset_col = (task_n * 2 * CONFIG::STORE_STAGES) + (store_warpgroup_id * CONFIG::STORE_STAGES);

      // wait on compute mbarrier
      const uint32_t compute_mbar_addr = compute_pipe_mbar_addr;
      mbarrier_try_wait(compute_mbar_addr, bitfield & 0x1);

      // guarantee all subsequent tcgen05.ld operations are ordered after all prior tcgen05.mma operations
      asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

      // tmem -> rmem
      uint32_t mma_bf16[CONFIG::BN >> 1];

      // tmem cols 0-127
      {
        float mma[CONFIG::BN >> 1];
        asm volatile("tcgen05.ld.sync.aligned.32x32b.x64.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, [%64];\n"
                    : "=f"(mma[0]),   "=f"(mma[1]),   "=f"(mma[2]),   "=f"(mma[3]),
                      "=f"(mma[4]),   "=f"(mma[5]),   "=f"(mma[6]),   "=f"(mma[7]),
                      "=f"(mma[8]),   "=f"(mma[9]),   "=f"(mma[10]),  "=f"(mma[11]),
                      "=f"(mma[12]),  "=f"(mma[13]),  "=f"(mma[14]),  "=f"(mma[15]),
                      "=f"(mma[16]),  "=f"(mma[17]),  "=f"(mma[18]),  "=f"(mma[19]),
                      "=f"(mma[20]),  "=f"(mma[21]),  "=f"(mma[22]),  "=f"(mma[23]),
                      "=f"(mma[24]),  "=f"(mma[25]),  "=f"(mma[26]),  "=f"(mma[27]),
                      "=f"(mma[28]),  "=f"(mma[29]),  "=f"(mma[30]),  "=f"(mma[31]),
                      "=f"(mma[32]),  "=f"(mma[33]),  "=f"(mma[34]),  "=f"(mma[35]),
                      "=f"(mma[36]),  "=f"(mma[37]),  "=f"(mma[38]),  "=f"(mma[39]),
                      "=f"(mma[40]),  "=f"(mma[41]),  "=f"(mma[42]),  "=f"(mma[43]),
                      "=f"(mma[44]),  "=f"(mma[45]),  "=f"(mma[46]),  "=f"(mma[47]),
                      "=f"(mma[48]),  "=f"(mma[49]),  "=f"(mma[50]),  "=f"(mma[51]),
                      "=f"(mma[52]),  "=f"(mma[53]),  "=f"(mma[54]),  "=f"(mma[55]),
                      "=f"(mma[56]),  "=f"(mma[57]),  "=f"(mma[58]),  "=f"(mma[59]),
                      "=f"(mma[60]),  "=f"(mma[61]),  "=f"(mma[62]),  "=f"(mma[63])
                    : "r"(compute_pipe_addr));
        asm volatile("tcgen05.ld.sync.aligned.32x32b.x64.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, [%64];\n"
                    : "=f"(mma[64]),  "=f"(mma[65]),  "=f"(mma[66]),  "=f"(mma[67]),
                      "=f"(mma[68]),  "=f"(mma[69]),  "=f"(mma[70]),  "=f"(mma[71]),
                      "=f"(mma[72]),  "=f"(mma[73]),  "=f"(mma[74]),  "=f"(mma[75]),
                      "=f"(mma[76]),  "=f"(mma[77]),  "=f"(mma[78]),  "=f"(mma[79]),
                      "=f"(mma[80]),  "=f"(mma[81]),  "=f"(mma[82]),  "=f"(mma[83]),
                      "=f"(mma[84]),  "=f"(mma[85]),  "=f"(mma[86]),  "=f"(mma[87]),
                      "=f"(mma[88]),  "=f"(mma[89]),  "=f"(mma[90]),  "=f"(mma[91]),
                      "=f"(mma[92]),  "=f"(mma[93]),  "=f"(mma[94]),  "=f"(mma[95]),
                      "=f"(mma[96]),  "=f"(mma[97]),  "=f"(mma[98]),  "=f"(mma[99]),
                      "=f"(mma[100]), "=f"(mma[101]), "=f"(mma[102]), "=f"(mma[103]),
                      "=f"(mma[104]), "=f"(mma[105]), "=f"(mma[106]), "=f"(mma[107]),
                      "=f"(mma[108]), "=f"(mma[109]), "=f"(mma[110]), "=f"(mma[111]),
                      "=f"(mma[112]), "=f"(mma[113]), "=f"(mma[114]), "=f"(mma[115]),
                      "=f"(mma[116]), "=f"(mma[117]), "=f"(mma[118]), "=f"(mma[119]),
                      "=f"(mma[120]), "=f"(mma[121]), "=f"(mma[122]), "=f"(mma[123]),
                      "=f"(mma[124]), "=f"(mma[125]), "=f"(mma[126]), "=f"(mma[127])
                    : "r"(compute_pipe_addr + 64));

        // f32 -> bf16
        #pragma unroll
        for (int iter_pack = 0; iter_pack < CONFIG::BN >> 2; iter_pack++) {
          nv_bfloat162 packed = __float22bfloat162_rn({mma[iter_pack * 2], mma[iter_pack * 2 + 1]});
          mma_bf16[iter_pack] = *reinterpret_cast<uint32_t*>(&packed);
        }
      }

      // tmem cols 128-255
      {
        float mma[CONFIG::BN >> 1];
        asm volatile("tcgen05.ld.sync.aligned.32x32b.x64.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, [%64];\n"
                    : "=f"(mma[0]),   "=f"(mma[1]),   "=f"(mma[2]),   "=f"(mma[3]),
                      "=f"(mma[4]),   "=f"(mma[5]),   "=f"(mma[6]),   "=f"(mma[7]),
                      "=f"(mma[8]),   "=f"(mma[9]),   "=f"(mma[10]),  "=f"(mma[11]),
                      "=f"(mma[12]),  "=f"(mma[13]),  "=f"(mma[14]),  "=f"(mma[15]),
                      "=f"(mma[16]),  "=f"(mma[17]),  "=f"(mma[18]),  "=f"(mma[19]),
                      "=f"(mma[20]),  "=f"(mma[21]),  "=f"(mma[22]),  "=f"(mma[23]),
                      "=f"(mma[24]),  "=f"(mma[25]),  "=f"(mma[26]),  "=f"(mma[27]),
                      "=f"(mma[28]),  "=f"(mma[29]),  "=f"(mma[30]),  "=f"(mma[31]),
                      "=f"(mma[32]),  "=f"(mma[33]),  "=f"(mma[34]),  "=f"(mma[35]),
                      "=f"(mma[36]),  "=f"(mma[37]),  "=f"(mma[38]),  "=f"(mma[39]),
                      "=f"(mma[40]),  "=f"(mma[41]),  "=f"(mma[42]),  "=f"(mma[43]),
                      "=f"(mma[44]),  "=f"(mma[45]),  "=f"(mma[46]),  "=f"(mma[47]),
                      "=f"(mma[48]),  "=f"(mma[49]),  "=f"(mma[50]),  "=f"(mma[51]),
                      "=f"(mma[52]),  "=f"(mma[53]),  "=f"(mma[54]),  "=f"(mma[55]),
                      "=f"(mma[56]),  "=f"(mma[57]),  "=f"(mma[58]),  "=f"(mma[59]),
                      "=f"(mma[60]),  "=f"(mma[61]),  "=f"(mma[62]),  "=f"(mma[63])
                    : "r"(compute_pipe_addr + 128));
        asm volatile("tcgen05.ld.sync.aligned.32x32b.x64.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, [%64];\n"
                    : "=f"(mma[64]),  "=f"(mma[65]),  "=f"(mma[66]),  "=f"(mma[67]),
                      "=f"(mma[68]),  "=f"(mma[69]),  "=f"(mma[70]),  "=f"(mma[71]),
                      "=f"(mma[72]),  "=f"(mma[73]),  "=f"(mma[74]),  "=f"(mma[75]),
                      "=f"(mma[76]),  "=f"(mma[77]),  "=f"(mma[78]),  "=f"(mma[79]),
                      "=f"(mma[80]),  "=f"(mma[81]),  "=f"(mma[82]),  "=f"(mma[83]),
                      "=f"(mma[84]),  "=f"(mma[85]),  "=f"(mma[86]),  "=f"(mma[87]),
                      "=f"(mma[88]),  "=f"(mma[89]),  "=f"(mma[90]),  "=f"(mma[91]),
                      "=f"(mma[92]),  "=f"(mma[93]),  "=f"(mma[94]),  "=f"(mma[95]),
                      "=f"(mma[96]),  "=f"(mma[97]),  "=f"(mma[98]),  "=f"(mma[99]),
                      "=f"(mma[100]), "=f"(mma[101]), "=f"(mma[102]), "=f"(mma[103]),
                      "=f"(mma[104]), "=f"(mma[105]), "=f"(mma[106]), "=f"(mma[107]),
                      "=f"(mma[108]), "=f"(mma[109]), "=f"(mma[110]), "=f"(mma[111]),
                      "=f"(mma[112]), "=f"(mma[113]), "=f"(mma[114]), "=f"(mma[115]),
                      "=f"(mma[116]), "=f"(mma[117]), "=f"(mma[118]), "=f"(mma[119]),
                      "=f"(mma[120]), "=f"(mma[121]), "=f"(mma[122]), "=f"(mma[123]),
                      "=f"(mma[124]), "=f"(mma[125]), "=f"(mma[126]), "=f"(mma[127])
                    : "r"(compute_pipe_addr + 192));

        // guarantee all prior tcgen05.ld operations have been executed
        asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");

        // guarantee all prior tcgen05.ld operations are ordered before all subsequent tcgen05.mma operations
        asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");

        // cta 0 and cta 1 execute mbarrier arrive operation on cta 0 store mbarrier
        if (elect_thread()) {
          const uint32_t store_mbar_addr = (compute_mbar_addr + 8) & 0xFEFFFFFF;
          asm volatile("mbarrier.arrive.relaxed.cta.shared::cluster.b64 _, [%0];\n" :: "r"(store_mbar_addr) : "memory");
        }

        // f32 -> bf16
        #pragma unroll
        for (int iter_pack = 0; iter_pack < CONFIG::BN >> 2; iter_pack++) {
          nv_bfloat162 packed = __float22bfloat162_rn({mma[iter_pack * 2], mma[iter_pack * 2 + 1]});
          mma_bf16[(CONFIG::BN >> 2) + iter_pack] = *reinterpret_cast<uint32_t*>(&packed);
        }
      }

      // rmem -> gmem
      #pragma unroll
      for (int iter_stage = 0; iter_stage < CONFIG::STORE_STAGES; iter_stage++) {
        const uint32_t stage_offset_idx = iter_stage * (CONFIG::STORE_TMA_K >> 1);

        const uint32_t store_buf_base_addr = store_pipe_addr + (buf_idx * CONFIG::STORE_PIPE_BUFFER_SIZE);
        const uint32_t warp_base_addr = store_buf_base_addr + (store_warp_id * 32 * CONFIG::STORE_PIPE_BUFFER_WIDTH);
        const uint32_t swizzle_base_addr = warp_base_addr + ((lane_id >> 3) * 8 * CONFIG::STORE_PIPE_BUFFER_WIDTH);

        // wait until there is at least one open store pipe buffer
        asm volatile("cp.async.bulk.wait_group.read %0;\n" :: "n"(CONFIG::STORE_PIPE_DEPTH - 1) : "memory");
        asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(store_warpgroup_id + 1), "n"(WARPGROUP_SIZE) : "memory");

        // rmem -> smem
        const uint32_t row = lane_id & 0x7;
        const uint32_t row_offset = row * CONFIG::STORE_PIPE_BUFFER_WIDTH;
        #pragma unroll
        for (int n = 0; n < CONFIG::STORE_TMA_K >> 3; n++) {
          const uint32_t swizzle_col = n ^ ((row & 0b110) >> 1);
          const uint32_t swizzle_offset = row_offset + (swizzle_col * 16);

          const uint32_t swizzle_addr = swizzle_base_addr + swizzle_offset;
          const uint32_t idx = stage_offset_idx + (n * 4);
          asm volatile("st.shared::cta.v4.b32 [%0], {%1, %2, %3, %4};\n"
                      :: "r"(swizzle_addr), "r"(mma_bf16[idx]), "r"(mma_bf16[idx + 1]), "r"(mma_bf16[idx + 2]), "r"(mma_bf16[idx + 3]) : "memory");
        }

        // guarantee all st.shared::cta operations have been executed and are visible to every other thread in warpgroup
        asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(store_warpgroup_id + 1), "n"(WARPGROUP_SIZE) : "memory");

        // smem -> gmem
        if (store_warp_id == 0 && elect_thread()) {
          // guarantee all st.shared::cta operations are visible to async proxy
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");

          // issue tma store
          const uint32_t offset_col = task_offset_col + iter_stage;
          asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.tile.bulk_group.L2::cache_hint [%0, {%1, %2, %3}], [%4], %5;\n"
                      :: "l"((const void*)&g.d_tmap), "n"(0), "r"(offset_m), "r"(offset_col), "r"(store_buf_base_addr), "l"(cache_policy) : "memory");

          // commit tma
          asm volatile("cp.async.bulk.commit_group;\n");
        }

        // cycle through store pipe buffers
        buf_idx = (buf_idx + 1) % CONFIG::STORE_PIPE_DEPTH;
      }

      // flip compute phase
      bitfield ^= 0x1;
    }

    // guarantee store warpgroup 0 and store warpgroup 1 are finished with tmem
    asm volatile("barrier.cta.sync %0, %1;\n" :: "n"(CONFIG::STORE_EXIT_BARRIER), "n"(2 * WARPGROUP_SIZE) : "memory");

    if (store_warpgroup_id == 0 && store_warp_id == 0) {
      // cta 0 and cta 1 execute mbarrier arrive operation on peer tmem dealloc mbarrier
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

template<uint32_t BOX_HEIGHT, uint32_t BOX_WIDTH, CUtensorMapSwizzle SWIZZLE>
__host__ void init_3d_tensor_map(CUtensorMap* tmap, __nv_bfloat16* ptr, uint64_t global_height, uint64_t global_width) {
  constexpr uint32_t tensor_rank = 3;

  const uint64_t global_dim[tensor_rank] = {uint64_t(BOX_WIDTH), global_height, global_width / uint64_t(BOX_WIDTH)};
  const uint64_t global_strides[tensor_rank-1] = {global_width * sizeof(__nv_bfloat16), uint64_t(BOX_WIDTH) * sizeof(__nv_bfloat16)};

  const uint32_t box_dim[tensor_rank] = {BOX_WIDTH, BOX_HEIGHT, 1};
  const uint32_t element_strides[tensor_rank] = {1, 1, 1};

  CHECK_CU(cuTensorMapEncodeTiled(
    tmap,
    CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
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
  const auto task_rows = task_row_split(M / (2 * CONFIG::BM), N / (2 * CONFIG::BN), clusters);
  std::cout << "Die SMs: " << die_sms[0].sm.smCount << " / " << die_sms[1].sm.smCount << ", task rows: " << task_rows[0] << " / " << task_rows[1] << std::endl;

  // l2 cache eviction - multiple buffer groups
  int l2_cache_size;
  CHECK_CUDA(cudaDeviceGetAttribute(&l2_cache_size, cudaDevAttrL2CacheSize, 0));
  const size_t cache_footprint = ((size_t(M) + N) * K * sizeof(__nv_bfloat16)) + (size_t(M) * N * sizeof(__nv_bfloat16));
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
  std::vector<CUdeviceptr> d_dev_ptrs(buf_count);

  std::vector<std::array<CUmemGenericAllocationHandle, 2>> a_handles(buf_count);
  std::vector<std::array<CUmemGenericAllocationHandle, 2>> b_handles(buf_count);
  std::vector<std::array<CUmemGenericAllocationHandle, 2>> d_handles(buf_count);

  std::vector<__nv_bfloat16*> a_ptrs(buf_count);
  std::vector<__nv_bfloat16*> b_ptrs(buf_count);
  std::vector<__nv_bfloat16*> d_ptrs(buf_count);

  const size_t a_count = size_t(M) * K;
  const size_t b_count = size_t(N) * K;
  const size_t d_count = size_t(M) * N;

  const size_t a_counts[2] = {(size_t)task_rows[0] * CONFIG::BM * 2 * K, (size_t)task_rows[1] * CONFIG::BM * 2 * K};
  const size_t b_counts[2] = {b_count, b_count};
  const size_t d_counts[2] = {(size_t)task_rows[0] * CONFIG::BM * 2 * N, (size_t)task_rows[1] * CONFIG::BM * 2 * N};

  const size_t a_size[2] = {round_up(a_counts[0] * sizeof(__nv_bfloat16), granularity), round_up(a_counts[1] * sizeof(__nv_bfloat16), granularity)};
  const size_t b_size[2] = {round_up(b_counts[0] * sizeof(__nv_bfloat16), granularity), round_up(b_counts[1] * sizeof(__nv_bfloat16), granularity)};
  const size_t d_size[2] = {round_up(d_counts[0] * sizeof(__nv_bfloat16), granularity), round_up(d_counts[1] * sizeof(__nv_bfloat16), granularity)};

  CUmemAccessDesc access = {};
  access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  access.location.id = 0;
  access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  for (size_t i = 0; i < buf_count; i++) {
    // reserve virtual address ranges
    CHECK_CU(cuMemAddressReserve(&a_dev_ptrs[i], a_size[0] + a_size[1], 0, 0, 0));
    CHECK_CU(cuMemAddressReserve(&b_dev_ptrs[i], b_size[0] + b_size[1], 0, 0, 0));
    CHECK_CU(cuMemAddressReserve(&d_dev_ptrs[i], d_size[0] + d_size[1], 0, 0, 0));

    // allocate physical memory
    prop.location.localized.localityDomainId = 0;
    CHECK_CU(cuMemCreate(&a_handles[i][0], a_size[0], &prop, 0));
    CHECK_CU(cuMemCreate(&b_handles[i][0], b_size[0], &prop, 0));
    CHECK_CU(cuMemCreate(&d_handles[i][0], d_size[0], &prop, 0));

    prop.location.localized.localityDomainId = 1;
    CHECK_CU(cuMemCreate(&a_handles[i][1], a_size[1], &prop, 0));
    CHECK_CU(cuMemCreate(&b_handles[i][1], b_size[1], &prop, 0));
    CHECK_CU(cuMemCreate(&d_handles[i][1], d_size[1], &prop, 0));

    // map physical memory
    CHECK_CU(cuMemMap(a_dev_ptrs[i], a_size[0], 0, a_handles[i][0], 0));
    CHECK_CU(cuMemMap(b_dev_ptrs[i], b_size[0], 0, b_handles[i][0], 0));
    CHECK_CU(cuMemMap(d_dev_ptrs[i], d_size[0], 0, d_handles[i][0], 0));

    CHECK_CU(cuMemMap(a_dev_ptrs[i] + a_size[0], a_size[1], 0, a_handles[i][1], 0));
    CHECK_CU(cuMemMap(b_dev_ptrs[i] + b_size[0], b_size[1], 0, b_handles[i][1], 0));
    CHECK_CU(cuMemMap(d_dev_ptrs[i] + d_size[0], d_size[1], 0, d_handles[i][1], 0));

    // set access
    CHECK_CU(cuMemSetAccess(a_dev_ptrs[i], a_size[0] + a_size[1], &access, 1));
    CHECK_CU(cuMemSetAccess(b_dev_ptrs[i], b_size[0] + b_size[1], &access, 1));
    CHECK_CU(cuMemSetAccess(d_dev_ptrs[i], d_size[0] + d_size[1], &access, 1));

    // cast to __nv_bfloat16*
    a_ptrs[i] = reinterpret_cast<__nv_bfloat16*>(a_dev_ptrs[i]);
    b_ptrs[i] = reinterpret_cast<__nv_bfloat16*>(b_dev_ptrs[i]);
    d_ptrs[i] = reinterpret_cast<__nv_bfloat16*>(d_dev_ptrs[i]);
  }
  std::cout << "Allocated device memory" << std::endl;

  // initialize device memory with random values
  constexpr uint64_t seed = 2024;
  for (size_t i = 0; i < buf_count; i++) {
    util::fill<__nv_bfloat16, util::FillMode::UNIFORM>(a_ptrs[i], a_count, seed + i * 100, -1.0f, 1.0f);
    util::fill<__nv_bfloat16, util::FillMode::UNIFORM>(b_ptrs[i], b_count, seed + i * 100 + 1, -1.0f, 1.0f);
    util::fill<__nv_bfloat16, util::FillMode::CONSTANT>(d_ptrs[i], d_count, 0.0f);
    CHECK_CUDA(cudaMemcpy(b_ptrs[i] + b_size[0] / sizeof(__nv_bfloat16), b_ptrs[i], b_counts[1] * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice));
  }
  CHECK_CUDA(cudaDeviceSynchronize());
  std::cout << "Initialized device memory" << std::endl;

  // prepare kernel inputs
  constexpr uint32_t B_BOX_HEIGHT = CONFIG::BN >> 1;
  std::vector<CUtensorMap> a_tmaps(buf_count);
  std::vector<std::array<CUtensorMap, 2>> b_tmaps(buf_count);
  std::vector<CUtensorMap> d_tmaps(buf_count);
  for (size_t i = 0; i < buf_count; i++) {
    init_3d_tensor_map<CONFIG::BM, CONFIG::LOAD_TMA_K, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B>(&a_tmaps[i], a_ptrs[i], M, K);
    init_3d_tensor_map<B_BOX_HEIGHT, CONFIG::LOAD_TMA_K, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B>(&b_tmaps[i][0], b_ptrs[i], N, K);
    init_3d_tensor_map<B_BOX_HEIGHT, CONFIG::LOAD_TMA_K, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B>(&b_tmaps[i][1], b_ptrs[i] + b_size[0] / sizeof(__nv_bfloat16), N, K);
    init_3d_tensor_map<CONFIG::BM, CONFIG::STORE_TMA_K, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_64B>(&d_tmaps[i], d_ptrs[i], M, N);
  }

  std::vector<std::array<globals, 2>> g;
  for (size_t i = 0; i < buf_count; i++) {
    g.push_back({globals{a_tmaps[i], b_tmaps[i][0], d_tmaps[i], M, N, K, task_rows[0], 0, clusters[0]},
                 globals{a_tmaps[i], b_tmaps[i][1], d_tmaps[i], M, N, K, task_rows[1], task_rows[0], clusters[1]}});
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
    CHECK_CU(cuMemUnmap(d_dev_ptrs[i], d_size[0] + d_size[1]));

    // release physical memory allocations
    CHECK_CU(cuMemRelease(a_handles[i][0]));
    CHECK_CU(cuMemRelease(b_handles[i][0]));
    CHECK_CU(cuMemRelease(d_handles[i][0]));

    CHECK_CU(cuMemRelease(a_handles[i][1]));
    CHECK_CU(cuMemRelease(b_handles[i][1]));
    CHECK_CU(cuMemRelease(d_handles[i][1]));

    // free virtual address ranges
    CHECK_CU(cuMemAddressFree(a_dev_ptrs[i], a_size[0] + a_size[1]));
    CHECK_CU(cuMemAddressFree(b_dev_ptrs[i], b_size[0] + b_size[1]));
    CHECK_CU(cuMemAddressFree(d_dev_ptrs[i], d_size[0] + d_size[1]));
  }
}

__host__
int main() {
  // config<TASK_MODE, GROUP_SIZE>
  benchmark<config<0, 0>, 12000, 8000>(2048, 2048, 2048);
  benchmark<config<0, 0>, 12000, 8000>(4096, 4096, 4096);
  benchmark<config<1, 4>, 3000, 2000>(8192, 8192, 8192);
  benchmark<config<1, 4>, 500, 333>(16384, 16384, 16384);
  benchmark<config<2, 12>, 50, 33>(32768, 32768, 32768);

  // benchmark<config<0, 0>, 12000, 8000>(8192, 4096, 4096);
  // benchmark<config<0, 0>, 6000, 4000>(16384, 4096, 4096);

  // benchmark<config<1, 4>, 3000, 2000>(8192, 4096, 16384);
  // benchmark<config<0, 0>, 1500, 1000>(16384, 4096, 16384);

  // benchmark<config<2, 16>, 3000, 2000>(8192, 16384, 4096);
  // benchmark<config<2, 16>, 1500, 1000>(16384, 16384, 4096);
}

#else

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

template<typename CONFIG>
__host__ void test(__nv_bfloat16* a_ptr, __nv_bfloat16* b_ptr, __nv_bfloat16* d_ptr, uint32_t M, uint32_t N, uint32_t K, cudaStream_t stream) {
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
  const auto task_rows = task_row_split(M / (2 * CONFIG::BM), N / (2 * CONFIG::BN), clusters);

  // prepare kernel inputs
  CUtensorMap a_tmap;
  init_3d_tensor_map<CONFIG::BM, CONFIG::LOAD_TMA_K, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B>(&a_tmap, a_ptr, M, K);

  CUtensorMap b_tmap;
  constexpr uint32_t B_BOX_HEIGHT = CONFIG::BN >> 1;
  init_3d_tensor_map<B_BOX_HEIGHT, CONFIG::LOAD_TMA_K, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B>(&b_tmap, b_ptr, N, K);

  CUtensorMap d_tmap;
  init_3d_tensor_map<CONFIG::BM, CONFIG::STORE_TMA_K, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_64B>(&d_tmap, d_ptr, M, N);

  globals g[2] = {globals{a_tmap, b_tmap, d_tmap, M, N, K, task_rows[0], 0, clusters[0]},
                  globals{a_tmap, b_tmap, d_tmap, M, N, K, task_rows[1], task_rows[0], clusters[1]}};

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
void test_entrypoint(const at::Tensor& A, const at::Tensor& B, at::Tensor& D, uint32_t M, uint32_t N, uint32_t K) {
  test<config<1, 4>>(reinterpret_cast<__nv_bfloat16*>(A.data_ptr<at::BFloat16>()),
                     reinterpret_cast<__nv_bfloat16*>(B.data_ptr<at::BFloat16>()),
                     reinterpret_cast<__nv_bfloat16*>(D.data_ptr<at::BFloat16>()),
                     M, N, K, at::cuda::getCurrentCUDAStream());
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("test_entrypoint", &test_entrypoint,
        pybind11::arg("A"), pybind11::arg("B"), pybind11::arg("D"),
        pybind11::arg("M"), pybind11::arg("N"), pybind11::arg("K"));
}

#endif
