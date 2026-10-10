#include <cuda.h>
#include <cuda_bf16.h>
#include <iostream>
#include "macros.cuh"
#include "util.cuh"

namespace util = bench::util;

static constexpr uint32_t WARP_SIZE = 32;
static constexpr uint32_t WARPGROUP_SIZE = WARP_SIZE * 4;
static constexpr uint32_t CTA_SIZE = WARPGROUP_SIZE * 3;
static constexpr uint32_t CLUSTER_SIZE = 2;
static constexpr uint32_t NUM_CLUSTERS = 74;

template<uint32_t _TASK_MODE, uint32_t _GROUP_SIZE>
struct config {
  // attention / rope config
  static constexpr uint32_t HEAD_DIM = 128;
  static constexpr uint32_t ROPE_DIM = HEAD_DIM >> 1;
  static constexpr uint32_t ROPE_K = 16;

  static constexpr float QK_NORM_EPS = 1e-6f;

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
  const CUtensorMap x_tmap;
  const CUtensorMap w_tmap;
  const CUtensorMap z_tmap;

  float gamma[2][128];
  float const* row_scale_ptr;
  float const* rope_ptr;

  const uint32_t T;
  const uint32_t d_model;
  const uint32_t d_kv;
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
void add2(float &d0, float &d1, float a0, float a1, const float b0, const float b1) {
  asm(
    "{\n\t"
    ".reg .b64 a, b, d;\n\t"
    "mov.b64 a, {%2, %3};\n\t"
    "mov.b64 b, {%4, %5};\n\t"
    "add.rn.ftz.f32x2 d, a, b;\n\t"
    "mov.b64 {%0, %1}, d;\n\t"
    "}"
    : "=f"(d0), "=f"(d1)
    : "f"(a0), "f"(a1), "f"(b0), "f"(b1)
  );
}

__device__ __forceinline__
void mul2(float &d0, float &d1, float a0, float a1, const float b0, const float b1) {
  asm volatile(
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
void fma2(float &d0, float &d1, float a0, float a1, const float b0, const float b1, const float c0, const float c1) {
  asm(
    "{\n\t"
    ".reg .b64 a, b, c, d;\n\t"
    "mov.b64 a, {%2, %3};\n\t"
    "mov.b64 b, {%4, %5};\n\t"
    "mov.b64 c, {%6, %7};\n\t"
    "fma.rn.ftz.f32x2 d, a, b, c;\n\t"
    "mov.b64 {%0, %1}, d;\n\t"
    "}"
    : "=f"(d0), "=f"(d1)
    : "f"(a0), "f"(a1), "f"(b0), "f"(b1), "f"(c0), "f"(c1)
  );
}

__device__ __forceinline__
void block_break(uint32_t v) {
  asm volatile("mov.u32 %0, %0;\n" : "+r"(v));
  while (__builtin_expect(v == 0xFFFFFFFFU, false)) {
    asm volatile("nanosleep.u32 1000;");
  }
}

__device__ __forceinline__
std::pair<uint32_t, uint32_t> compute_task_coords_raster_order(uint32_t task_id, uint32_t task_grid_n) {
  const uint32_t task_m = task_id / task_grid_n;
  const uint32_t task_n = task_id % task_grid_n;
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

    const uint32_t grid_m = g.T / CONFIG::BM;
    const uint32_t grid_n = (g.d_model + g.d_kv + g.d_kv) / CONFIG::BN;
    const uint32_t grid_k = g.d_model / CONFIG::BK;

    const uint32_t problem_size = g.T * (g.d_model + g.d_kv + g.d_kv);
    const uint32_t num_tasks = problem_size / CONFIG::TASK_SIZE;

    const uint32_t load_pipe_addr = __smem_base_addr + CONFIG::LOAD_PIPE_OFFSET;
    const uint32_t load_pipe_mbar_addr = __mbar_base_addr + CONFIG::LOAD_PIPE_MBAR_OFFSET;

    uint32_t bitfield = 0xFFFF0000;
    uint32_t buf_idx = 0;

    if (warp_id == 0 && elect_thread()) {
      // create cache policy
      uint64_t cache_policy;
      constexpr float fraction = 1.0f;
      asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, %1;\n" : "=l"(cache_policy) : "f"(fraction));

      for (int task_id = cluster_id; task_id < num_tasks; task_id += NUM_CLUSTERS) {
        const auto [task_m, task_n] = compute_task_coords<CONFIG>(task_id, grid_m >> 1, grid_n >> 1);
        const uint32_t offset_m = (task_m * 2 * CONFIG::BM) + (cta_rank * CONFIG::BM);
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
                      :: "r"(a_partition_addr), "l"((const void*)&g.x_tmap), "n"(0), "r"(offset_m), "r"(iter_k), "r"(tma_mbar_addr), "l"(cache_policy) : "memory");
          asm volatile("cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint [%0], [%1, {%2, %3, %4}], [%5], %6;\n"
                      :: "r"(b1_partition_addr), "l"((const void*)&g.w_tmap), "n"(0), "r"(offset_n1), "r"(iter_k), "r"(tma_mbar_addr), "l"(cache_policy) : "memory");
          asm volatile("cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint [%0], [%1, {%2, %3, %4}], [%5], %6;\n"
                      :: "r"(b2_partition_addr), "l"((const void*)&g.w_tmap), "n"(0), "r"(offset_n2), "r"(iter_k), "r"(tma_mbar_addr), "l"(cache_policy) : "memory");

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
    const uint32_t store_lane_id = (store_warp_id * WARP_SIZE) + lane_id;

    const uint32_t grid_m = g.T / CONFIG::BM;
    const uint32_t grid_n = (g.d_model + g.d_kv + g.d_kv) / CONFIG::BN;

    const uint32_t problem_size = g.T * (g.d_model + g.d_kv + g.d_kv);
    const uint32_t num_tasks = problem_size / CONFIG::TASK_SIZE;

    const uint64_t row_scale_base_addr = static_cast<uint64_t>(__cvta_generic_to_global(g.row_scale_ptr));
    const uint64_t rope_base_addr = static_cast<uint64_t>(__cvta_generic_to_global(g.rope_ptr));

    const uint32_t compute_pipe_addr = __tmem_base_addr + CONFIG::COMPUTE_PIPE_OFFSET + (store_warpgroup_id * CONFIG::BN) + (((cta_rank * 128) + (store_warp_id * 32)) << 16);
    const uint32_t store_pipe_addr = __smem_base_addr + CONFIG::STORE_PIPE_OFFSET + (store_warpgroup_id * CONFIG::STORE_PIPE_DEPTH * CONFIG::STORE_PIPE_BUFFER_SIZE);

    const uint32_t compute_pipe_mbar_addr = __mbar_base_addr + CONFIG::COMPUTE_PIPE_MBAR_OFFSET + (store_warpgroup_id * 16);
    const uint32_t tmem_dealloc_mbar_addr = __mbar_base_addr + CONFIG::TMEM_DEALLOC_MBAR_OFFSET;

    uint32_t bitfield = 0xFFFF0000;
    uint32_t buf_idx = 0;

    // create cache policy
    uint64_t cache_policy;
    constexpr float fraction = 1.0f;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, %1;\n" : "=l"(cache_policy) : "f"(fraction));

    // create rope table cache policy: every q/k column tile of a row block re-reads the same rope rows, so keep them in l2
    uint64_t rope_cache_policy;
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, %1;\n" : "=l"(rope_cache_policy) : "f"(fraction));

    for (int task_id = cluster_id; task_id < num_tasks; task_id += NUM_CLUSTERS) {
      const auto [task_m, task_n] = compute_task_coords<CONFIG>(task_id, grid_m >> 1, grid_n >> 1);
      const uint32_t offset_m = (task_m * 2 * CONFIG::BM) + (cta_rank * CONFIG::BM);
      const uint32_t offset_n = (task_n * 2 * CONFIG::BN) + (store_warpgroup_id * CONFIG::BN);
      const uint32_t task_offset_col = (task_n * 2 * CONFIG::STORE_STAGES) + (store_warpgroup_id * CONFIG::STORE_STAGES);

      const bool q_head = offset_n < g.d_model;
      const bool k_head = g.d_model <= offset_n && offset_n < (g.d_model + g.d_kv);

      // load row scale (gmem -> rmem)
      float row_scale;
      const uint64_t row_scale_addr = row_scale_base_addr + ((offset_m + store_lane_id) * sizeof(float));
      asm volatile("ld.global.b32 %0, [%1];\n" : "=f"(row_scale) : "l"(row_scale_addr) : "memory");

      // tmem -> rmem
      uint32_t head_bf16[CONFIG::BN >> 1];
      if (q_head || k_head) {
        // load rope table for first drain stage (gmem -> rmem)
        float rope[2][CONFIG::ROPE_K];
        const uint64_t rope_addr = rope_base_addr + ((offset_m + store_lane_id) * CONFIG::ROPE_DIM * 2 * sizeof(float));
        #pragma unroll
        for (int i = 0; i < CONFIG::ROPE_K; i += 8) {
          const uint32_t offset = i * sizeof(float);
          asm volatile("ld.global.nc.L1::evict_last.L2::cache_hint.v8.f32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8], %9;\n"
                      : "=f"(rope[0][i]),   "=f"(rope[0][i+1]), "=f"(rope[0][i+2]), "=f"(rope[0][i+3]),
                        "=f"(rope[0][i+4]), "=f"(rope[0][i+5]), "=f"(rope[0][i+6]), "=f"(rope[0][i+7])
                      : "l"(rope_addr + offset), "l"(rope_cache_policy));
        }

        // wait on compute mbarrier
        const uint32_t compute_mbar_addr = compute_pipe_mbar_addr;
        mbarrier_try_wait(compute_mbar_addr, bitfield & 0x1);

        // guarantee all subsequent tcgen05.ld operations are ordered after all prior tcgen05.mma operations
        asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

        // compute ss
        float ss[2] = {0};
        float head[2][CONFIG::HEAD_DIM >> 1];
        #pragma unroll 1
        for (int i = (CONFIG::HEAD_DIM >> 6) - 1; i >= 0; i--) {
          // tmem -> rmem
          const uint32_t offset = i * (CONFIG::HEAD_DIM >> 1);
          asm volatile("tcgen05.ld.sync.aligned.32x32b.x64.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, [%64];\n"
                      : "=f"(head[0][0]),   "=f"(head[0][1]),   "=f"(head[0][2]),   "=f"(head[0][3]),
                        "=f"(head[0][4]),   "=f"(head[0][5]),   "=f"(head[0][6]),   "=f"(head[0][7]),
                        "=f"(head[0][8]),   "=f"(head[0][9]),   "=f"(head[0][10]),  "=f"(head[0][11]),
                        "=f"(head[0][12]),  "=f"(head[0][13]),  "=f"(head[0][14]),  "=f"(head[0][15]),
                        "=f"(head[0][16]),  "=f"(head[0][17]),  "=f"(head[0][18]),  "=f"(head[0][19]),
                        "=f"(head[0][20]),  "=f"(head[0][21]),  "=f"(head[0][22]),  "=f"(head[0][23]),
                        "=f"(head[0][24]),  "=f"(head[0][25]),  "=f"(head[0][26]),  "=f"(head[0][27]),
                        "=f"(head[0][28]),  "=f"(head[0][29]),  "=f"(head[0][30]),  "=f"(head[0][31]),
                        "=f"(head[0][32]),  "=f"(head[0][33]),  "=f"(head[0][34]),  "=f"(head[0][35]),
                        "=f"(head[0][36]),  "=f"(head[0][37]),  "=f"(head[0][38]),  "=f"(head[0][39]),
                        "=f"(head[0][40]),  "=f"(head[0][41]),  "=f"(head[0][42]),  "=f"(head[0][43]),
                        "=f"(head[0][44]),  "=f"(head[0][45]),  "=f"(head[0][46]),  "=f"(head[0][47]),
                        "=f"(head[0][48]),  "=f"(head[0][49]),  "=f"(head[0][50]),  "=f"(head[0][51]),
                        "=f"(head[0][52]),  "=f"(head[0][53]),  "=f"(head[0][54]),  "=f"(head[0][55]),
                        "=f"(head[0][56]),  "=f"(head[0][57]),  "=f"(head[0][58]),  "=f"(head[0][59]),
                        "=f"(head[0][60]),  "=f"(head[0][61]),  "=f"(head[0][62]),  "=f"(head[0][63])
                      : "r"(compute_pipe_addr + offset));
          asm volatile("tcgen05.ld.sync.aligned.32x32b.x64.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, [%64];\n"
                      : "=f"(head[1][0]),   "=f"(head[1][1]),   "=f"(head[1][2]),   "=f"(head[1][3]),
                        "=f"(head[1][4]),   "=f"(head[1][5]),   "=f"(head[1][6]),   "=f"(head[1][7]),
                        "=f"(head[1][8]),   "=f"(head[1][9]),   "=f"(head[1][10]),  "=f"(head[1][11]),
                        "=f"(head[1][12]),  "=f"(head[1][13]),  "=f"(head[1][14]),  "=f"(head[1][15]),
                        "=f"(head[1][16]),  "=f"(head[1][17]),  "=f"(head[1][18]),  "=f"(head[1][19]),
                        "=f"(head[1][20]),  "=f"(head[1][21]),  "=f"(head[1][22]),  "=f"(head[1][23]),
                        "=f"(head[1][24]),  "=f"(head[1][25]),  "=f"(head[1][26]),  "=f"(head[1][27]),
                        "=f"(head[1][28]),  "=f"(head[1][29]),  "=f"(head[1][30]),  "=f"(head[1][31]),
                        "=f"(head[1][32]),  "=f"(head[1][33]),  "=f"(head[1][34]),  "=f"(head[1][35]),
                        "=f"(head[1][36]),  "=f"(head[1][37]),  "=f"(head[1][38]),  "=f"(head[1][39]),
                        "=f"(head[1][40]),  "=f"(head[1][41]),  "=f"(head[1][42]),  "=f"(head[1][43]),
                        "=f"(head[1][44]),  "=f"(head[1][45]),  "=f"(head[1][46]),  "=f"(head[1][47]),
                        "=f"(head[1][48]),  "=f"(head[1][49]),  "=f"(head[1][50]),  "=f"(head[1][51]),
                        "=f"(head[1][52]),  "=f"(head[1][53]),  "=f"(head[1][54]),  "=f"(head[1][55]),
                        "=f"(head[1][56]),  "=f"(head[1][57]),  "=f"(head[1][58]),  "=f"(head[1][59]),
                        "=f"(head[1][60]),  "=f"(head[1][61]),  "=f"(head[1][62]),  "=f"(head[1][63])
                      : "r"(compute_pipe_addr + CONFIG::HEAD_DIM + offset));

          // compute row-wise, squared sum
          float ss0, ss1, ss2, ss3, ss4, ss5, ss6, ss7;
          mul2(ss0, ss1, head[0][0], head[0][1], head[0][0], head[0][1]);
          mul2(ss2, ss3, head[0][2], head[0][3], head[0][2], head[0][3]);
          mul2(ss4, ss5, head[1][0], head[1][1], head[1][0], head[1][1]);
          mul2(ss6, ss7, head[1][2], head[1][3], head[1][2], head[1][3]);
          #pragma unroll
          for (int j = 4; j < (CONFIG::HEAD_DIM >> 1); j += 4) {
            fma2(ss0, ss1, head[0][j],   head[0][j+1], head[0][j],   head[0][j+1], ss0, ss1);
            fma2(ss2, ss3, head[0][j+2], head[0][j+3], head[0][j+2], head[0][j+3], ss2, ss3);
            fma2(ss4, ss5, head[1][j],   head[1][j+1], head[1][j],   head[1][j+1], ss4, ss5);
            fma2(ss6, ss7, head[1][j+2], head[1][j+3], head[1][j+2], head[1][j+3], ss6, ss7);
          }
          add2(ss0, ss4, ss0, ss4, ss2, ss6);
          add2(ss1, ss5, ss1, ss5, ss3, ss7);
          add2(ss0, ss4, ss0, ss4, ss1, ss5);
          add2(ss[0], ss[1], ss[0], ss[1], ss0, ss4);
        }

        // compute rms factor
        // norm(s * x) = x / sqrt(mean(x^2) + eps / s^2), so the row scale only enters via the epsilon
        const float eps_row = CONFIG::QK_NORM_EPS / (row_scale * row_scale);
        float inv_rms[2];
        inv_rms[0] = rsqrtf(fmaf(ss[0], 1.f / CONFIG::HEAD_DIM, eps_row));
        inv_rms[1] = rsqrtf(fmaf(ss[1], 1.f / CONFIG::HEAD_DIM, eps_row));

        #pragma unroll
        for (int iter_stage = 0; iter_stage < (CONFIG::HEAD_DIM >> 1) / CONFIG::ROPE_K; iter_stage++) {
          const uint32_t offset = iter_stage * CONFIG::ROPE_K;

          // load rope table for next stage (gmem -> rmem)
          #pragma unroll
          for (int i = 0; i < CONFIG::ROPE_K; i += 8) {
            const uint32_t rope_offset = (offset + CONFIG::ROPE_K + i) * sizeof(float);
            asm volatile("ld.global.nc.L1::evict_last.L2::cache_hint.v8.f32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8], %9;\n"
                        : "=f"(rope[(iter_stage + 1) & 1][i]),   "=f"(rope[(iter_stage + 1) & 1][i+1]), "=f"(rope[(iter_stage + 1) & 1][i+2]), "=f"(rope[(iter_stage + 1) & 1][i+3]),
                          "=f"(rope[(iter_stage + 1) & 1][i+4]), "=f"(rope[(iter_stage + 1) & 1][i+5]), "=f"(rope[(iter_stage + 1) & 1][i+6]), "=f"(rope[(iter_stage + 1) & 1][i+7])
                        : "l"(rope_addr + rope_offset), "l"(rope_cache_policy));
          }

          // apply rms factor
          #pragma unroll
          for (int i = 0; i < CONFIG::ROPE_K; i += 2) {
            mul2(head[0][offset + i], head[0][offset + i+1], head[0][offset + i], head[0][offset + i+1], inv_rms[0], inv_rms[0]);
            mul2(head[1][offset + i], head[1][offset + i+1], head[1][offset + i], head[1][offset + i+1], inv_rms[1], inv_rms[1]);
          }

          // apply gamma
          #pragma unroll
          for (int i = 0; i < CONFIG::ROPE_K; i += 2) {
            mul2(head[0][offset + i], head[0][offset + i+1], head[0][offset + i], head[0][offset + i+1], g.gamma[k_head][offset + i], g.gamma[k_head][offset + i+1]);
            mul2(head[1][offset + i], head[1][offset + i+1], head[1][offset + i], head[1][offset + i+1], g.gamma[k_head][offset + i], g.gamma[k_head][offset + i+1]);
          }

          // apply rope
          #pragma unroll
          for (int i = 0; i < CONFIG::ROPE_K >> 1; i++) {
            const float cos_theta = rope[iter_stage & 1][i*2];
            const float sin_theta = rope[iter_stage & 1][i*2+1];

            const float temp1 = head[0][offset + i*2];
            head[0][offset + i*2] = head[0][offset + i*2] * cos_theta - head[0][offset + i*2+1] * sin_theta;
            head[0][offset + i*2+1] = temp1 * sin_theta + head[0][offset + i*2+1] * cos_theta;

            const float temp2 = head[1][offset + i*2];
            head[1][offset + i*2] = head[1][offset + i*2] * cos_theta - head[1][offset + i*2+1] * sin_theta;
            head[1][offset + i*2+1] = temp2 * sin_theta + head[1][offset + i*2+1] * cos_theta;
          }

          // f32 -> bf16
          #pragma unroll
          for (int i = 0; i < CONFIG::ROPE_K >> 1; i++) {
            nv_bfloat162 packed1 = __float22bfloat162_rn({head[0][offset + i*2], head[0][offset + i*2+1]});
            head_bf16[(offset >> 1) + i] = *reinterpret_cast<uint32_t*>(&packed1);

            nv_bfloat162 packed2 = __float22bfloat162_rn({head[1][offset + i*2], head[1][offset + i*2+1]});
            head_bf16[((CONFIG::HEAD_DIM + offset) >> 1) + i] = *reinterpret_cast<uint32_t*>(&packed2);
          }
        }

        #pragma unroll
        for (int iter_stage = 0; iter_stage < (CONFIG::HEAD_DIM >> 1) / CONFIG::ROPE_K; iter_stage++) {
          const uint32_t stage_offset = iter_stage * CONFIG::ROPE_K;
          const uint32_t offset = (CONFIG::HEAD_DIM >> 1) + stage_offset;

          // load rope table for next drain stage (gmem -> rmem)
          if (iter_stage + 1 < ((CONFIG::HEAD_DIM >> 1) / CONFIG::ROPE_K)) {
            #pragma unroll
            for (int i = 0; i < CONFIG::ROPE_K; i += 8) {
              const uint32_t rope_offset = (offset + CONFIG::ROPE_K + i) * sizeof(float);
              asm volatile("ld.global.nc.L1::evict_last.L2::cache_hint.v8.f32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8], %9;\n"
                          : "=f"(rope[(iter_stage + 1) & 1][i]),   "=f"(rope[(iter_stage + 1) & 1][i+1]), "=f"(rope[(iter_stage + 1) & 1][i+2]), "=f"(rope[(iter_stage + 1) & 1][i+3]),
                            "=f"(rope[(iter_stage + 1) & 1][i+4]), "=f"(rope[(iter_stage + 1) & 1][i+5]), "=f"(rope[(iter_stage + 1) & 1][i+6]), "=f"(rope[(iter_stage + 1) & 1][i+7])
                          : "l"(rope_addr + rope_offset), "l"(rope_cache_policy));
            }
          }

          // tmem -> rmem
          asm volatile("tcgen05.ld.sync.aligned.32x32b.x16.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, [%16];\n"
                      : "=f"(head[0][stage_offset + 0]),   "=f"(head[0][stage_offset + 1]),   "=f"(head[0][stage_offset + 2]),   "=f"(head[0][stage_offset + 3]),
                        "=f"(head[0][stage_offset + 4]),   "=f"(head[0][stage_offset + 5]),   "=f"(head[0][stage_offset + 6]),   "=f"(head[0][stage_offset + 7]),
                        "=f"(head[0][stage_offset + 8]),   "=f"(head[0][stage_offset + 9]),   "=f"(head[0][stage_offset + 10]),  "=f"(head[0][stage_offset + 11]),
                        "=f"(head[0][stage_offset + 12]),  "=f"(head[0][stage_offset + 13]),  "=f"(head[0][stage_offset + 14]),  "=f"(head[0][stage_offset + 15])
                      : "r"(compute_pipe_addr + offset));
          asm volatile("tcgen05.ld.sync.aligned.32x32b.x16.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, [%16];\n"
                      : "=f"(head[1][stage_offset + 0]),   "=f"(head[1][stage_offset + 1]),   "=f"(head[1][stage_offset + 2]),   "=f"(head[1][stage_offset + 3]),
                        "=f"(head[1][stage_offset + 4]),   "=f"(head[1][stage_offset + 5]),   "=f"(head[1][stage_offset + 6]),   "=f"(head[1][stage_offset + 7]),
                        "=f"(head[1][stage_offset + 8]),   "=f"(head[1][stage_offset + 9]),   "=f"(head[1][stage_offset + 10]),  "=f"(head[1][stage_offset + 11]),
                        "=f"(head[1][stage_offset + 12]),  "=f"(head[1][stage_offset + 13]),  "=f"(head[1][stage_offset + 14]),  "=f"(head[1][stage_offset + 15])
                      : "r"(compute_pipe_addr + CONFIG::HEAD_DIM + offset));

          if (iter_stage == (((CONFIG::HEAD_DIM >> 1) / CONFIG::ROPE_K) - 1)) {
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

          // apply rms factor
          #pragma unroll
          for (int i = 0; i < CONFIG::ROPE_K; i += 2) {
            mul2(head[0][stage_offset + i], head[0][stage_offset + i+1], head[0][stage_offset + i], head[0][stage_offset + i+1], inv_rms[0], inv_rms[0]);
            mul2(head[1][stage_offset + i], head[1][stage_offset + i+1], head[1][stage_offset + i], head[1][stage_offset + i+1], inv_rms[1], inv_rms[1]);
          }

          // apply gamma
          #pragma unroll
          for (int i = 0; i < CONFIG::ROPE_K; i += 2) {
            mul2(head[0][stage_offset + i], head[0][stage_offset + i+1], head[0][stage_offset + i], head[0][stage_offset + i+1], g.gamma[k_head][offset + i], g.gamma[k_head][offset + i+1]);
            mul2(head[1][stage_offset + i], head[1][stage_offset + i+1], head[1][stage_offset + i], head[1][stage_offset + i+1], g.gamma[k_head][offset + i], g.gamma[k_head][offset + i+1]);
          }

          // apply rope
          #pragma unroll
          for (int i = 0; i < CONFIG::ROPE_K >> 1; i++) {
            const float cos_theta = rope[iter_stage & 1][i*2];
            const float sin_theta = rope[iter_stage & 1][i*2+1];

            const float temp1 = head[0][stage_offset + i*2];
            head[0][stage_offset + i*2] = head[0][stage_offset + i*2] * cos_theta - head[0][stage_offset + i*2+1] * sin_theta;
            head[0][stage_offset + i*2+1] = temp1 * sin_theta + head[0][stage_offset + i*2+1] * cos_theta;

            const float temp2 = head[1][stage_offset + i*2];
            head[1][stage_offset + i*2] = head[1][stage_offset + i*2] * cos_theta - head[1][stage_offset + i*2+1] * sin_theta;
            head[1][stage_offset + i*2+1] = temp2 * sin_theta + head[1][stage_offset + i*2+1] * cos_theta;
          }

          // f32 -> bf16
          #pragma unroll
          for (int i = 0; i < CONFIG::ROPE_K >> 1; i++) {
            nv_bfloat162 packed1 = __float22bfloat162_rn({head[0][stage_offset + i*2], head[0][stage_offset + i*2+1]});
            head_bf16[(offset >> 1) + i] = *reinterpret_cast<uint32_t*>(&packed1);

            nv_bfloat162 packed2 = __float22bfloat162_rn({head[1][stage_offset + i*2], head[1][stage_offset + i*2+1]});
            head_bf16[((CONFIG::HEAD_DIM + offset) >> 1) + i] = *reinterpret_cast<uint32_t*>(&packed2);
          }

          block_break(bitfield);
        }
      } else {
        // wait on compute mbarrier
        const uint32_t compute_mbar_addr = compute_pipe_mbar_addr;
        mbarrier_try_wait(compute_mbar_addr, bitfield & 0x1);

        // guarantee all subsequent tcgen05.ld operations are ordered after all prior tcgen05.mma operations
        asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

        // tmem -> rmem
        float head[CONFIG::HEAD_DIM];
        asm volatile("tcgen05.ld.sync.aligned.32x32b.x64.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, [%64];\n"
                    : "=f"(head[0]),   "=f"(head[1]),   "=f"(head[2]),   "=f"(head[3]),
                      "=f"(head[4]),   "=f"(head[5]),   "=f"(head[6]),   "=f"(head[7]),
                      "=f"(head[8]),   "=f"(head[9]),   "=f"(head[10]),  "=f"(head[11]),
                      "=f"(head[12]),  "=f"(head[13]),  "=f"(head[14]),  "=f"(head[15]),
                      "=f"(head[16]),  "=f"(head[17]),  "=f"(head[18]),  "=f"(head[19]),
                      "=f"(head[20]),  "=f"(head[21]),  "=f"(head[22]),  "=f"(head[23]),
                      "=f"(head[24]),  "=f"(head[25]),  "=f"(head[26]),  "=f"(head[27]),
                      "=f"(head[28]),  "=f"(head[29]),  "=f"(head[30]),  "=f"(head[31]),
                      "=f"(head[32]),  "=f"(head[33]),  "=f"(head[34]),  "=f"(head[35]),
                      "=f"(head[36]),  "=f"(head[37]),  "=f"(head[38]),  "=f"(head[39]),
                      "=f"(head[40]),  "=f"(head[41]),  "=f"(head[42]),  "=f"(head[43]),
                      "=f"(head[44]),  "=f"(head[45]),  "=f"(head[46]),  "=f"(head[47]),
                      "=f"(head[48]),  "=f"(head[49]),  "=f"(head[50]),  "=f"(head[51]),
                      "=f"(head[52]),  "=f"(head[53]),  "=f"(head[54]),  "=f"(head[55]),
                      "=f"(head[56]),  "=f"(head[57]),  "=f"(head[58]),  "=f"(head[59]),
                      "=f"(head[60]),  "=f"(head[61]),  "=f"(head[62]),  "=f"(head[63])
                    : "r"(compute_pipe_addr));
        asm volatile("tcgen05.ld.sync.aligned.32x32b.x64.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, [%64];\n"
                    : "=f"(head[64]),  "=f"(head[65]),  "=f"(head[66]),  "=f"(head[67]),
                      "=f"(head[68]),  "=f"(head[69]),  "=f"(head[70]),  "=f"(head[71]),
                      "=f"(head[72]),  "=f"(head[73]),  "=f"(head[74]),  "=f"(head[75]),
                      "=f"(head[76]),  "=f"(head[77]),  "=f"(head[78]),  "=f"(head[79]),
                      "=f"(head[80]),  "=f"(head[81]),  "=f"(head[82]),  "=f"(head[83]),
                      "=f"(head[84]),  "=f"(head[85]),  "=f"(head[86]),  "=f"(head[87]),
                      "=f"(head[88]),  "=f"(head[89]),  "=f"(head[90]),  "=f"(head[91]),
                      "=f"(head[92]),  "=f"(head[93]),  "=f"(head[94]),  "=f"(head[95]),
                      "=f"(head[96]),  "=f"(head[97]),  "=f"(head[98]),  "=f"(head[99]),
                      "=f"(head[100]), "=f"(head[101]), "=f"(head[102]), "=f"(head[103]),
                      "=f"(head[104]), "=f"(head[105]), "=f"(head[106]), "=f"(head[107]),
                      "=f"(head[108]), "=f"(head[109]), "=f"(head[110]), "=f"(head[111]),
                      "=f"(head[112]), "=f"(head[113]), "=f"(head[114]), "=f"(head[115]),
                      "=f"(head[116]), "=f"(head[117]), "=f"(head[118]), "=f"(head[119]),
                      "=f"(head[120]), "=f"(head[121]), "=f"(head[122]), "=f"(head[123]),
                      "=f"(head[124]), "=f"(head[125]), "=f"(head[126]), "=f"(head[127])
                    : "r"(compute_pipe_addr + 64));

        // apply row scale
        #pragma unroll
        for (int i = 0; i < CONFIG::HEAD_DIM; i += 2) {
          mul2(head[i], head[i+1], head[i], head[i+1], row_scale, row_scale);
        }

        // f32 -> bf16
        #pragma unroll
        for (int i = 0; i < CONFIG::HEAD_DIM >> 1; i++) {
          nv_bfloat162 packed = __float22bfloat162_rn({head[i*2], head[i*2+1]});
          head_bf16[i] = *reinterpret_cast<uint32_t*>(&packed);
        }

        // tmem -> rmem
        asm volatile("tcgen05.ld.sync.aligned.32x32b.x64.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, [%64];\n"
                    : "=f"(head[0]),   "=f"(head[1]),   "=f"(head[2]),   "=f"(head[3]),
                      "=f"(head[4]),   "=f"(head[5]),   "=f"(head[6]),   "=f"(head[7]),
                      "=f"(head[8]),   "=f"(head[9]),   "=f"(head[10]),  "=f"(head[11]),
                      "=f"(head[12]),  "=f"(head[13]),  "=f"(head[14]),  "=f"(head[15]),
                      "=f"(head[16]),  "=f"(head[17]),  "=f"(head[18]),  "=f"(head[19]),
                      "=f"(head[20]),  "=f"(head[21]),  "=f"(head[22]),  "=f"(head[23]),
                      "=f"(head[24]),  "=f"(head[25]),  "=f"(head[26]),  "=f"(head[27]),
                      "=f"(head[28]),  "=f"(head[29]),  "=f"(head[30]),  "=f"(head[31]),
                      "=f"(head[32]),  "=f"(head[33]),  "=f"(head[34]),  "=f"(head[35]),
                      "=f"(head[36]),  "=f"(head[37]),  "=f"(head[38]),  "=f"(head[39]),
                      "=f"(head[40]),  "=f"(head[41]),  "=f"(head[42]),  "=f"(head[43]),
                      "=f"(head[44]),  "=f"(head[45]),  "=f"(head[46]),  "=f"(head[47]),
                      "=f"(head[48]),  "=f"(head[49]),  "=f"(head[50]),  "=f"(head[51]),
                      "=f"(head[52]),  "=f"(head[53]),  "=f"(head[54]),  "=f"(head[55]),
                      "=f"(head[56]),  "=f"(head[57]),  "=f"(head[58]),  "=f"(head[59]),
                      "=f"(head[60]),  "=f"(head[61]),  "=f"(head[62]),  "=f"(head[63])
                    : "r"(compute_pipe_addr + 128));
        asm volatile("tcgen05.ld.sync.aligned.32x32b.x64.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, [%64];\n"
                    : "=f"(head[64]),  "=f"(head[65]),  "=f"(head[66]),  "=f"(head[67]),
                      "=f"(head[68]),  "=f"(head[69]),  "=f"(head[70]),  "=f"(head[71]),
                      "=f"(head[72]),  "=f"(head[73]),  "=f"(head[74]),  "=f"(head[75]),
                      "=f"(head[76]),  "=f"(head[77]),  "=f"(head[78]),  "=f"(head[79]),
                      "=f"(head[80]),  "=f"(head[81]),  "=f"(head[82]),  "=f"(head[83]),
                      "=f"(head[84]),  "=f"(head[85]),  "=f"(head[86]),  "=f"(head[87]),
                      "=f"(head[88]),  "=f"(head[89]),  "=f"(head[90]),  "=f"(head[91]),
                      "=f"(head[92]),  "=f"(head[93]),  "=f"(head[94]),  "=f"(head[95]),
                      "=f"(head[96]),  "=f"(head[97]),  "=f"(head[98]),  "=f"(head[99]),
                      "=f"(head[100]), "=f"(head[101]), "=f"(head[102]), "=f"(head[103]),
                      "=f"(head[104]), "=f"(head[105]), "=f"(head[106]), "=f"(head[107]),
                      "=f"(head[108]), "=f"(head[109]), "=f"(head[110]), "=f"(head[111]),
                      "=f"(head[112]), "=f"(head[113]), "=f"(head[114]), "=f"(head[115]),
                      "=f"(head[116]), "=f"(head[117]), "=f"(head[118]), "=f"(head[119]),
                      "=f"(head[120]), "=f"(head[121]), "=f"(head[122]), "=f"(head[123]),
                      "=f"(head[124]), "=f"(head[125]), "=f"(head[126]), "=f"(head[127])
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

        // apply row scale
        #pragma unroll
        for (int i = 0; i < CONFIG::HEAD_DIM; i += 2) {
          mul2(head[i], head[i+1], head[i], head[i+1], row_scale, row_scale);
        }

        // f32 -> bf16
        #pragma unroll
        for (int i = 0; i < CONFIG::HEAD_DIM >> 1; i++) {
          nv_bfloat162 packed = __float22bfloat162_rn({head[i*2], head[i*2+1]});
          head_bf16[(CONFIG::HEAD_DIM >> 1) + i] = *reinterpret_cast<uint32_t*>(&packed);
        }
      }

      // rmem -> smem -> gmem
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
                      :: "r"(swizzle_addr), "r"(head_bf16[idx]), "r"(head_bf16[idx+1]), "r"(head_bf16[idx+2]), "r"(head_bf16[idx+3]) : "memory");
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
                      :: "l"((const void*)&g.z_tmap), "n"(0), "r"(offset_m), "r"(offset_col), "r"(store_buf_base_addr), "l"(cache_policy) : "memory");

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

#ifndef TEST_COMPILE

#include <chrono>
#include <thread>
#include "sampler.cuh"

template<typename CONFIG, size_t WARMUP_ITERS, size_t BENCHMARK_ITERS>
__host__ void benchmark(uint32_t T, uint32_t d_model, uint32_t d_kv) {
  std::cout << "Sequence Length: " << T << ", Model Dimension: " << d_model << ", Attention KV Dimension: " << d_kv << std::endl;

  // cooldown between benchmarks
  std::this_thread::sleep_for(std::chrono::milliseconds(1000));

  // l2 cache eviction - multiple buffer groups
  int l2_cache_size;
  CHECK_CUDA(cudaDeviceGetAttribute(&l2_cache_size, cudaDevAttrL2CacheSize, 0));
  const size_t size_x = size_t(T) * d_model;
  const size_t size_w = size_t(d_model) * (d_model + d_kv + d_kv);
  const size_t size_row_scale = size_t(T);
  const size_t size_rope = size_t(T) * CONFIG::ROPE_DIM * 2;
  const size_t size_z = size_t(T) * (d_model + d_kv + d_kv);
  const size_t cache_footprint = ((size_x + size_w + size_z) * sizeof(__nv_bfloat16)) + ((size_row_scale + size_rope) * sizeof(float));
  const size_t min_cache_footprint = size_t(l2_cache_size) * 3;
  const size_t buf_count = (cache_footprint > min_cache_footprint) ? 2 : (min_cache_footprint / cache_footprint) + 1;

  // allocate device memory
  std::vector<__nv_bfloat16*> x_ptrs(buf_count);
  std::vector<__nv_bfloat16*> w_ptrs(buf_count);
  std::vector<float*> row_scale_ptrs(buf_count);
  std::vector<float*> rope_ptrs(buf_count);
  std::vector<__nv_bfloat16*> z_ptrs(buf_count);
  __nv_bfloat16* gamma_q_ptr;
  __nv_bfloat16* gamma_k_ptr;

  for (size_t i = 0; i < buf_count; i++) {
    CHECK_CUDA(cudaMalloc(&x_ptrs[i], size_x * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&w_ptrs[i], size_w * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&row_scale_ptrs[i], size_row_scale * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&rope_ptrs[i], size_rope * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&z_ptrs[i], size_z * sizeof(__nv_bfloat16)));
  }
  CHECK_CUDA(cudaMalloc(&gamma_q_ptr, CONFIG::HEAD_DIM * sizeof(__nv_bfloat16)));
  CHECK_CUDA(cudaMalloc(&gamma_k_ptr, CONFIG::HEAD_DIM * sizeof(__nv_bfloat16)));
  std::cout << "Allocated device memory" << std::endl;

  // initialize device memory with random values
  constexpr uint64_t seed = 2024;
  for (size_t i = 0; i < buf_count; i++) {
    util::fill<__nv_bfloat16, util::FillMode::UNIFORM>(x_ptrs[i], size_x, seed + i * 100, -1.0f, 1.0f);
    util::fill<__nv_bfloat16, util::FillMode::UNIFORM>(w_ptrs[i], size_w, seed + i * 100 + 1, -1.0f, 1.0f);
    util::fill<float, util::FillMode::UNIFORM>(row_scale_ptrs[i], size_row_scale, seed + i * 100 + 2, 0.02f, 0.08f);
    util::fill<__nv_bfloat16, util::FillMode::CONSTANT>(z_ptrs[i], size_z, 0.0f);
  }
  util::fill<__nv_bfloat16, util::FillMode::UNIFORM>(gamma_q_ptr, CONFIG::HEAD_DIM, seed + 3, 0.02f, 0.08f);
  util::fill<__nv_bfloat16, util::FillMode::UNIFORM>(gamma_k_ptr, CONFIG::HEAD_DIM, seed + 4, 0.02f, 0.08f);
  CHECK_CUDA(cudaDeviceSynchronize());

  // copy gamma back to host
  std::vector<__nv_bfloat16> gamma_q_host(CONFIG::HEAD_DIM);
  std::vector<__nv_bfloat16> gamma_k_host(CONFIG::HEAD_DIM);
  CHECK_CUDA(cudaMemcpy(gamma_q_host.data(), gamma_q_ptr, CONFIG::HEAD_DIM * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(gamma_k_host.data(), gamma_k_ptr, CONFIG::HEAD_DIM * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

  // init rope table
  std::vector<float> rope(size_rope);
  for (int k = 0; k < CONFIG::ROPE_DIM; k++) {
    const float freq = (float)std::exp(-std::log(10000.0) * (2.0 * k) / (double)CONFIG::HEAD_DIM);
    for (uint32_t t = 0; t < T; t++) {
      const double theta = (double)((float)t * freq);
      rope[(size_t(t) * CONFIG::ROPE_DIM + k) * 2] = (float)std::cos(theta);
      rope[(size_t(t) * CONFIG::ROPE_DIM + k) * 2 + 1] = (float)std::sin(theta);
    }
  }
  for (size_t i = 0; i < buf_count; i++) {
    CHECK_CUDA(cudaMemcpy(rope_ptrs[i], rope.data(), size_rope * sizeof(float), cudaMemcpyHostToDevice));
  }
  std::cout << "Initialized device memory" << std::endl;

  // prepare kernel inputs
  constexpr uint32_t W_BOX_HEIGHT = CONFIG::BN >> 1;
  std::vector<CUtensorMap> x_tmaps(buf_count);
  std::vector<CUtensorMap> w_tmaps(buf_count);
  std::vector<CUtensorMap> z_tmaps(buf_count);
  for (size_t i = 0; i < buf_count; i++) {
    init_3d_tensor_map<CONFIG::BM, CONFIG::LOAD_TMA_K, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B>(&x_tmaps[i], x_ptrs[i], T, d_model);
    init_3d_tensor_map<W_BOX_HEIGHT, CONFIG::LOAD_TMA_K, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B>(&w_tmaps[i], w_ptrs[i], d_model + d_kv + d_kv, d_model);
    init_3d_tensor_map<CONFIG::BM, CONFIG::STORE_TMA_K, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_64B>(&z_tmaps[i], z_ptrs[i], T, d_model + d_kv + d_kv);
  }

  float gamma_q[CONFIG::HEAD_DIM];
  float gamma_k[CONFIG::HEAD_DIM];
  for (int i = 0; i < CONFIG::HEAD_DIM; i++) {
    gamma_q[i] = __bfloat162float(gamma_q_host[i]);
    gamma_k[i] = __bfloat162float(gamma_k_host[i]);
  }

  std::vector<globals> g;
  for (size_t i = 0; i < buf_count; i++) {
    g.push_back(globals{x_tmaps[i], w_tmaps[i], z_tmaps[i], {}, row_scale_ptrs[i], rope_ptrs[i], T, d_model, d_kv});
    std::copy(std::begin(gamma_q), std::end(gamma_q), g[i].gamma[0]);
    std::copy(std::begin(gamma_k), std::end(gamma_k), g[i].gamma[1]);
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
  const size_t num_tasks = size_z / CONFIG::TASK_SIZE;
  const uint32_t num_clusters = std::min(uint32_t(num_tasks), NUM_CLUSTERS);
  dim3 grid(num_clusters);
  dim3 block(CTA_SIZE);
  util::LaunchConfig launch_config(grid, block, smem_size, stream, CLUSTER_SIZE, CLUSTER_SIZE);

  // capture warmup graph
  CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
  for (size_t i = 0; i < WARMUP_ITERS; i++) {
    size_t idx = i % buf_count;
    CHECK_CUDA(cudaLaunchKernelEx(launch_config, kernel<CONFIG>, g[idx]));
  }
  CHECK_CUDA(cudaStreamEndCapture(stream, &warmup_graph));
  CHECK_CUDA(cudaGraphInstantiate(&warmup_exec, warmup_graph, 0));

  // capture benchmark graph
  CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
  for (size_t i = 0; i < BENCHMARK_ITERS; i++) {
    size_t idx = i % buf_count;
    CHECK_CUDA(cudaLaunchKernelEx(launch_config, kernel<CONFIG>, g[idx]));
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
  const uint64_t flops = uint64_t(2) * T * (d_model + d_kv + d_kv) * d_model;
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
    CHECK_CUDA(cudaFree(x_ptrs[i]));
    CHECK_CUDA(cudaFree(w_ptrs[i]));
    CHECK_CUDA(cudaFree(row_scale_ptrs[i]));
    CHECK_CUDA(cudaFree(rope_ptrs[i]));
    CHECK_CUDA(cudaFree(z_ptrs[i]));
  }
  CHECK_CUDA(cudaFree(gamma_q_ptr));
  CHECK_CUDA(cudaFree(gamma_k_ptr));
}

__host__
int main() {
  // config<TASK_MODE, GROUP_SIZE>
  benchmark<config<1, 8>, 3900, 2600>(16384, 4096, 1024);
}

#else

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

template<typename CONFIG>
__host__ void test(__nv_bfloat16* x_ptr, __nv_bfloat16* w_ptr, float* row_scale_ptr, float* rope_ptr, const float* gamma_q, const float* gamma_k,
                   __nv_bfloat16* z_ptr, uint32_t T, uint32_t d_model, uint32_t d_kv, cudaStream_t stream) {
  // prepare kernel inputs
  CUtensorMap x_tmap;
  init_3d_tensor_map<CONFIG::BM, CONFIG::LOAD_TMA_K, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B>(&x_tmap, x_ptr, T, d_model);

  CUtensorMap w_tmap;
  constexpr uint32_t W_BOX_HEIGHT = CONFIG::BN >> 1;
  init_3d_tensor_map<W_BOX_HEIGHT, CONFIG::LOAD_TMA_K, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B>(&w_tmap, w_ptr, d_model + d_kv + d_kv, d_model);

  CUtensorMap z_tmap;
  init_3d_tensor_map<CONFIG::BM, CONFIG::STORE_TMA_K, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_64B>(&z_tmap, z_ptr, T, d_model + d_kv + d_kv);

  globals g{x_tmap, w_tmap, z_tmap, {}, row_scale_ptr, rope_ptr, T, d_model, d_kv};
  std::copy(gamma_q, gamma_q + CONFIG::HEAD_DIM, g.gamma[0]);
  std::copy(gamma_k, gamma_k + CONFIG::HEAD_DIM, g.gamma[1]);

  // set kernel attributes
  constexpr int smem_size = CONFIG::SMEM_SIZE;
  CHECK_CUDA(cudaFuncSetAttribute(kernel<CONFIG>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size));

  // prepare kernel launch config
  const size_t num_tasks = (size_t(T) * (d_model + d_kv + d_kv)) / CONFIG::TASK_SIZE;
  const uint32_t num_clusters = std::min(uint32_t(num_tasks), NUM_CLUSTERS);
  dim3 grid(num_clusters);
  dim3 block(CTA_SIZE);
  util::LaunchConfig launch_config(grid, block, smem_size, stream, CLUSTER_SIZE, CLUSTER_SIZE);

  // launch kernel
  CHECK_CUDA(cudaLaunchKernelEx(launch_config, kernel<CONFIG>, g));
  CHECK_CUDA(cudaGetLastError());
  CHECK_CUDA(cudaStreamSynchronize(stream));
}

__host__
void test_entrypoint(const at::Tensor& X, const at::Tensor& W, const at::Tensor& ROW_SCALE, const at::Tensor& ROPE, const at::Tensor& GAMMA_Q, const at::Tensor& GAMMA_K,
                     at::Tensor& Z, uint32_t T, uint32_t d_model, uint32_t d_kv, uint32_t task_mode) {
  TORCH_CHECK(task_mode == 0 || task_mode == 1, "task_mode must be 0 (config<0, 0>) or 1 (config<1, 4>)");

  auto x_ptr = reinterpret_cast<__nv_bfloat16*>(X.data_ptr<at::BFloat16>());
  auto w_ptr = reinterpret_cast<__nv_bfloat16*>(W.data_ptr<at::BFloat16>());
  auto z_ptr = reinterpret_cast<__nv_bfloat16*>(Z.data_ptr<at::BFloat16>());
  auto stream = at::cuda::getCurrentCUDAStream();

  // task_mode 0: config<0, 0> (raster), task_mode 1: config<1, 4> (vertical cta swizzle)
  if (task_mode == 0) {
    test<config<0, 0>>(x_ptr, w_ptr, ROW_SCALE.data_ptr<float>(), ROPE.data_ptr<float>(), GAMMA_Q.data_ptr<float>(), GAMMA_K.data_ptr<float>(), z_ptr, T, d_model, d_kv, stream);
  } else {
    test<config<1, 4>>(x_ptr, w_ptr, ROW_SCALE.data_ptr<float>(), ROPE.data_ptr<float>(), GAMMA_Q.data_ptr<float>(), GAMMA_K.data_ptr<float>(), z_ptr, T, d_model, d_kv, stream);
  }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("test_entrypoint", &test_entrypoint,
        pybind11::arg("X"), pybind11::arg("W"), pybind11::arg("ROW_SCALE"), pybind11::arg("ROPE"), pybind11::arg("GAMMA_Q"), pybind11::arg("GAMMA_K"),
        pybind11::arg("Z"), pybind11::arg("T"), pybind11::arg("d_model"), pybind11::arg("d_kv"), pybind11::arg("task_mode"));
}

#endif
