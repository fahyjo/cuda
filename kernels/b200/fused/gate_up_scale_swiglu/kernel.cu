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
  static constexpr uint32_t COMPUTE_PIPE_DEPTH = 1;
  static constexpr uint32_t GATE_BUF_OFFSET = 0;
  static constexpr uint32_t VALUE_BUF_OFFSET = 256;

  static constexpr uint32_t COMPUTE_PIPE_MBARS = COMPUTE_PIPE_DEPTH * 2;
  static constexpr uint32_t COMPUTE_PIPE_MBAR_OFFSET = LOAD_PIPE_MBAR_OFFSET + (LOAD_PIPE_MBARS * 8);

  // store pipe
  static constexpr uint32_t STORE_PIPE_DEPTH = 2;
  static constexpr uint32_t STORE_PIPE_OFFSET = LOAD_PIPE_OFFSET + (LOAD_PIPE_DEPTH * LOAD_PIPE_BUFFER_SIZE);

  static constexpr uint32_t STORE_STAGES = (BN >> 1) / STORE_TMA_K;
  static constexpr uint32_t STORE_PIPE_BUFFER_SIZE = BM * STORE_TMA_K * sizeof(__nv_bfloat16);
  static constexpr uint32_t STORE_PIPE_BUFFER_WIDTH = STORE_TMA_K * sizeof(__nv_bfloat16);

  static constexpr uint32_t STORE_WARPGROUPS = 2;
  static constexpr uint32_t STORE_EXIT_BARRIER = 3;

  // task id -> tile coordinate mapping
  static constexpr uint32_t TASK_SIZE = 2 * BM * BN;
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
  const CUtensorMap wg_tmap;
  const CUtensorMap wu_tmap;
  const CUtensorMap z_tmap;

  const uint32_t T;
  const uint32_t d_model;
  const uint32_t d_mlp;

  float const* row_scale_ptr;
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
float tanhh(const float x) {
  float y;
  asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__
void mul2(float &d0, float &d1, const float a0, const float a1, const float b0, const float b1) {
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
void fma2(float &d0, float &d1, const float a0, const float a1, const float b0, const float b1, const float c0, const float c1) {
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
  } else if (warp_id == 4) {
    // allocate tmem
    const uint32_t tmem_base_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&__tmem_base_addr));
    asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], %1;\n" :: "r"(tmem_base_addr), "n"(CONFIG::TMEM_COLS));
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
    const uint32_t grid_n = g.d_mlp / CONFIG::BN;
    const uint32_t grid_k = g.d_model / CONFIG::BK;

    const uint32_t problem_size = g.T * g.d_mlp;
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
          const uint32_t b1_partition_addr = a_partition_addr + CONFIG::A_PARTITION_SIZE;
          const uint32_t b2_partition_addr = b1_partition_addr + CONFIG::B_PARTITION_SIZE;
          asm volatile("cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint [%0], [%1, {%2, %3, %4}], [%5], %6;\n"
                      :: "r"(a_partition_addr), "l"((const void*)&g.x_tmap), "n"(0), "r"(offset_m), "r"(iter_k), "r"(tma_mbar_addr), "l"(cache_policy) : "memory");
          asm volatile("cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint [%0], [%1, {%2, %3, %4}], [%5], %6;\n"
                      :: "r"(b1_partition_addr), "l"((const void*)&g.wg_tmap), "n"(0), "r"(offset_n), "r"(iter_k), "r"(tma_mbar_addr), "l"(cache_policy) : "memory");
          asm volatile("cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint [%0], [%1, {%2, %3, %4}], [%5], %6;\n"
                      :: "r"(b2_partition_addr), "l"((const void*)&g.wu_tmap), "n"(0), "r"(offset_n), "r"(iter_k), "r"(tma_mbar_addr), "l"(cache_policy) : "memory");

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
      const uint32_t compute_pipe_mbar_addr = __mbar_base_addr + CONFIG::COMPUTE_PIPE_MBAR_OFFSET;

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
    const uint32_t grid_n = g.d_mlp / CONFIG::BN;

    const uint32_t problem_size = g.T * g.d_mlp;
    const uint32_t num_tasks = problem_size / CONFIG::TASK_SIZE;

    const uint64_t row_scale_base_addr = static_cast<uint64_t>(__cvta_generic_to_global(g.row_scale_ptr));

    const uint32_t gate_buf_addr = __tmem_base_addr + CONFIG::GATE_BUF_OFFSET + (((cta_rank * 128) + (store_warp_id * 32)) << 16) + (store_warpgroup_id * (CONFIG::BN >> 1));
    const uint32_t value_buf_addr = __tmem_base_addr + CONFIG::VALUE_BUF_OFFSET + (((cta_rank * 128) + (store_warp_id * 32)) << 16) + (store_warpgroup_id * (CONFIG::BN >> 1));
    const uint32_t store_pipe_addr = __smem_base_addr + CONFIG::STORE_PIPE_OFFSET + (store_warpgroup_id * CONFIG::STORE_PIPE_DEPTH * CONFIG::STORE_PIPE_BUFFER_SIZE);

    const uint32_t compute_pipe_mbar_addr = __mbar_base_addr + CONFIG::COMPUTE_PIPE_MBAR_OFFSET;
    const uint32_t tmem_dealloc_mbar_addr = __mbar_base_addr + CONFIG::TMEM_DEALLOC_MBAR_OFFSET;

    uint32_t bitfield = 0xFFFF0000;
    uint32_t buf_idx = 0;

    // create store cache policy
    uint64_t store_cache_policy;
    constexpr float store_fraction = 1.0f;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, %1;\n" : "=l"(store_cache_policy) : "f"(store_fraction));

    // create row scale cache policy
    uint64_t row_scale_cache_policy;
    constexpr float row_scale_fraction = 1.0f;
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, %1;\n" : "=l"(row_scale_cache_policy) : "f"(row_scale_fraction));

    for (int task_id = cluster_id; task_id < num_tasks; task_id += NUM_CLUSTERS) {
      const auto [task_m, task_n] = compute_task_coords<CONFIG>(task_id, grid_m >> 1, grid_n);
      const uint32_t offset_m = (task_m * 2 * CONFIG::BM) + (cta_rank * CONFIG::BM);
      const uint32_t task_offset_col = (task_n * 2 * CONFIG::STORE_STAGES) + (store_warpgroup_id * CONFIG::STORE_STAGES);

      // load row scale
      const uint64_t row_scale_addr = row_scale_base_addr + ((offset_m + store_lane_id) * sizeof(float));
      float row_scale;
      asm volatile("ld.global.nc.L1::evict_last.L2::cache_hint.b32 %0, [%1], %2;\n" : "=f"(row_scale) : "l"(row_scale_addr), "l"(row_scale_cache_policy) : "memory");
      const float row_scale_half = row_scale * 0.5f;

      // wait on compute mbarrier
      const uint32_t compute_mbar_addr = compute_pipe_mbar_addr;
      mbarrier_try_wait(compute_mbar_addr, bitfield & 0x1);

      // guarantee all subsequent tcgen05.ld operations are ordered after all prior tcgen05.mma operations
      asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

      // tmem -> rmem
      uint32_t value_bf16[CONFIG::BN >> 2];

      // Z cols 0-64
      {
        float gate[CONFIG::BN >> 2];
        asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];\n"
                    : "=f"(gate[0]),   "=f"(gate[1]),   "=f"(gate[2]),   "=f"(gate[3]),
                      "=f"(gate[4]),   "=f"(gate[5]),   "=f"(gate[6]),   "=f"(gate[7]),
                      "=f"(gate[8]),   "=f"(gate[9]),   "=f"(gate[10]),  "=f"(gate[11]),
                      "=f"(gate[12]),  "=f"(gate[13]),  "=f"(gate[14]),  "=f"(gate[15]),
                      "=f"(gate[16]),  "=f"(gate[17]),  "=f"(gate[18]),  "=f"(gate[19]),
                      "=f"(gate[20]),  "=f"(gate[21]),  "=f"(gate[22]),  "=f"(gate[23]),
                      "=f"(gate[24]),  "=f"(gate[25]),  "=f"(gate[26]),  "=f"(gate[27]),
                      "=f"(gate[28]),  "=f"(gate[29]),  "=f"(gate[30]),  "=f"(gate[31])
                    : "r"(gate_buf_addr));
        asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];\n"
                    : "=f"(gate[32]),  "=f"(gate[33]),  "=f"(gate[34]),  "=f"(gate[35]),
                      "=f"(gate[36]),  "=f"(gate[37]),  "=f"(gate[38]),  "=f"(gate[39]),
                      "=f"(gate[40]),  "=f"(gate[41]),  "=f"(gate[42]),  "=f"(gate[43]),
                      "=f"(gate[44]),  "=f"(gate[45]),  "=f"(gate[46]),  "=f"(gate[47]),
                      "=f"(gate[48]),  "=f"(gate[49]),  "=f"(gate[50]),  "=f"(gate[51]),
                      "=f"(gate[52]),  "=f"(gate[53]),  "=f"(gate[54]),  "=f"(gate[55]),
                      "=f"(gate[56]),  "=f"(gate[57]),  "=f"(gate[58]),  "=f"(gate[59]),
                      "=f"(gate[60]),  "=f"(gate[61]),  "=f"(gate[62]),  "=f"(gate[63])
                    : "r"(gate_buf_addr + 32));

        float value[CONFIG::BN >> 2];
        asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];\n"
                    : "=f"(value[0]),   "=f"(value[1]),   "=f"(value[2]),   "=f"(value[3]),
                      "=f"(value[4]),   "=f"(value[5]),   "=f"(value[6]),   "=f"(value[7]),
                      "=f"(value[8]),   "=f"(value[9]),   "=f"(value[10]),  "=f"(value[11]),
                      "=f"(value[12]),  "=f"(value[13]),  "=f"(value[14]),  "=f"(value[15]),
                      "=f"(value[16]),  "=f"(value[17]),  "=f"(value[18]),  "=f"(value[19]),
                      "=f"(value[20]),  "=f"(value[21]),  "=f"(value[22]),  "=f"(value[23]),
                      "=f"(value[24]),  "=f"(value[25]),  "=f"(value[26]),  "=f"(value[27]),
                      "=f"(value[28]),  "=f"(value[29]),  "=f"(value[30]),  "=f"(value[31])
                    : "r"(value_buf_addr));
        asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];\n"
                    : "=f"(value[32]),  "=f"(value[33]),  "=f"(value[34]),  "=f"(value[35]),
                      "=f"(value[36]),  "=f"(value[37]),  "=f"(value[38]),  "=f"(value[39]),
                      "=f"(value[40]),  "=f"(value[41]),  "=f"(value[42]),  "=f"(value[43]),
                      "=f"(value[44]),  "=f"(value[45]),  "=f"(value[46]),  "=f"(value[47]),
                      "=f"(value[48]),  "=f"(value[49]),  "=f"(value[50]),  "=f"(value[51]),
                      "=f"(value[52]),  "=f"(value[53]),  "=f"(value[54]),  "=f"(value[55]),
                      "=f"(value[56]),  "=f"(value[57]),  "=f"(value[58]),  "=f"(value[59]),
                      "=f"(value[60]),  "=f"(value[61]),  "=f"(value[62]),  "=f"(value[63])
                    : "r"(value_buf_addr + 32));

        // apply row scale and silu gate
        // let h = gate * (row_scale / 2)
        // then h * tanh(h) + h
        // = h * (1 + tanh(h))
        // = gate * row_scale * 0.5 * sigmoid(gate * row_scale / 2)
        // = silu(gate * row_scale)
        #pragma unroll
        for (int i = 0; i < CONFIG::BN >> 2; i += 2) {
          float h1, h2;
          mul2(h1, h2, gate[i], gate[i+1], row_scale_half, row_scale_half);
          fma2(gate[i], gate[i+1], h1, h2, tanhh(h1), tanhh(h2), h1, h2);
        }

        // apply row scale to value
        #pragma unroll
        for (int i = 0; i < CONFIG::BN >> 2; i += 2) {
          mul2(value[i], value[i+1], value[i], value[i+1], row_scale, row_scale);
        }

        // apply gate
        #pragma unroll
        for (int i = 0; i < CONFIG::BN >> 2; i += 2) {
          mul2(value[i], value[i+1], value[i], value[i+1], gate[i], gate[i+1]);
        }

        // f32 -> bf16
        #pragma unroll
        for (int i = 0; i < CONFIG::BN >> 3; i++) {
          nv_bfloat162 packed = __float22bfloat162_rn({value[i * 2], value[i * 2 + 1]});
          value_bf16[i] = *reinterpret_cast<uint32_t*>(&packed);
        }
      }

      // Z cols 64-128
      {
        float gate[CONFIG::BN >> 2];
        asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];\n"
                    : "=f"(gate[0]),   "=f"(gate[1]),   "=f"(gate[2]),   "=f"(gate[3]),
                      "=f"(gate[4]),   "=f"(gate[5]),   "=f"(gate[6]),   "=f"(gate[7]),
                      "=f"(gate[8]),   "=f"(gate[9]),   "=f"(gate[10]),  "=f"(gate[11]),
                      "=f"(gate[12]),  "=f"(gate[13]),  "=f"(gate[14]),  "=f"(gate[15]),
                      "=f"(gate[16]),  "=f"(gate[17]),  "=f"(gate[18]),  "=f"(gate[19]),
                      "=f"(gate[20]),  "=f"(gate[21]),  "=f"(gate[22]),  "=f"(gate[23]),
                      "=f"(gate[24]),  "=f"(gate[25]),  "=f"(gate[26]),  "=f"(gate[27]),
                      "=f"(gate[28]),  "=f"(gate[29]),  "=f"(gate[30]),  "=f"(gate[31])
                    : "r"(gate_buf_addr + 64));
        asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];\n"
                    : "=f"(gate[32]),  "=f"(gate[33]),  "=f"(gate[34]),  "=f"(gate[35]),
                      "=f"(gate[36]),  "=f"(gate[37]),  "=f"(gate[38]),  "=f"(gate[39]),
                      "=f"(gate[40]),  "=f"(gate[41]),  "=f"(gate[42]),  "=f"(gate[43]),
                      "=f"(gate[44]),  "=f"(gate[45]),  "=f"(gate[46]),  "=f"(gate[47]),
                      "=f"(gate[48]),  "=f"(gate[49]),  "=f"(gate[50]),  "=f"(gate[51]),
                      "=f"(gate[52]),  "=f"(gate[53]),  "=f"(gate[54]),  "=f"(gate[55]),
                      "=f"(gate[56]),  "=f"(gate[57]),  "=f"(gate[58]),  "=f"(gate[59]),
                      "=f"(gate[60]),  "=f"(gate[61]),  "=f"(gate[62]),  "=f"(gate[63])
                    : "r"(gate_buf_addr + 96));

        float value[CONFIG::BN >> 2];
        asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];\n"
                    : "=f"(value[0]),   "=f"(value[1]),   "=f"(value[2]),   "=f"(value[3]),
                      "=f"(value[4]),   "=f"(value[5]),   "=f"(value[6]),   "=f"(value[7]),
                      "=f"(value[8]),   "=f"(value[9]),   "=f"(value[10]),  "=f"(value[11]),
                      "=f"(value[12]),  "=f"(value[13]),  "=f"(value[14]),  "=f"(value[15]),
                      "=f"(value[16]),  "=f"(value[17]),  "=f"(value[18]),  "=f"(value[19]),
                      "=f"(value[20]),  "=f"(value[21]),  "=f"(value[22]),  "=f"(value[23]),
                      "=f"(value[24]),  "=f"(value[25]),  "=f"(value[26]),  "=f"(value[27]),
                      "=f"(value[28]),  "=f"(value[29]),  "=f"(value[30]),  "=f"(value[31])
                    : "r"(value_buf_addr + 64));
        asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];\n"
                    : "=f"(value[32]),  "=f"(value[33]),  "=f"(value[34]),  "=f"(value[35]),
                      "=f"(value[36]),  "=f"(value[37]),  "=f"(value[38]),  "=f"(value[39]),
                      "=f"(value[40]),  "=f"(value[41]),  "=f"(value[42]),  "=f"(value[43]),
                      "=f"(value[44]),  "=f"(value[45]),  "=f"(value[46]),  "=f"(value[47]),
                      "=f"(value[48]),  "=f"(value[49]),  "=f"(value[50]),  "=f"(value[51]),
                      "=f"(value[52]),  "=f"(value[53]),  "=f"(value[54]),  "=f"(value[55]),
                      "=f"(value[56]),  "=f"(value[57]),  "=f"(value[58]),  "=f"(value[59]),
                      "=f"(value[60]),  "=f"(value[61]),  "=f"(value[62]),  "=f"(value[63])
                    : "r"(value_buf_addr + 96));

        // guarantee all prior tcgen05.ld operations have been executed
        asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");

        // guarantee all prior tcgen05.ld operations are ordered before all subsequent tcgen05.mma operations
        asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");

        // cta 0 and cta 1 execute mbarrier arrive operation on cta 0 store mbarrier
        if (elect_thread()) {
          const uint32_t store_mbar_addr = (compute_mbar_addr + 8) & 0xFEFFFFFF;
          asm volatile("mbarrier.arrive.relaxed.cta.shared::cluster.b64 _, [%0];\n" :: "r"(store_mbar_addr) : "memory");
        }

        // apply row scale and silu gate
        // let h = gate * (row_scale / 2)
        // then h * tanh(h) + h
        // = h * (1 + tanh(h))
        // = gate * row_scale * 0.5 * sigmoid(gate * row_scale / 2)
        // = silu(gate * row_scale)
        #pragma unroll
        for (int i = 0; i < CONFIG::BN >> 2; i += 2) {
          float h1, h2;
          mul2(h1, h2, gate[i], gate[i+1], row_scale_half, row_scale_half);
          fma2(gate[i], gate[i+1], h1, h2, tanhh(h1), tanhh(h2), h1, h2);
        }

        // apply row scale to gate
        #pragma unroll
        for (int i = 0; i < CONFIG::BN >> 2; i += 2) {
          mul2(gate[i], gate[i+1], gate[i], gate[i+1], row_scale, row_scale);
        }

        // apply gate
        #pragma unroll
        for (int i = 0; i < CONFIG::BN >> 2; i += 2) {
          mul2(value[i], value[i+1], value[i], value[i+1], gate[i], gate[i+1]);
        }

        // f32 -> bf16
        #pragma unroll
        for (int i = 0; i < CONFIG::BN >> 3; i++) {
          nv_bfloat162 packed = __float22bfloat162_rn({value[i * 2], value[i * 2 + 1]});
          value_bf16[(CONFIG::BN >> 3) + i] = *reinterpret_cast<uint32_t*>(&packed);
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
                      :: "r"(swizzle_addr), "r"(value_bf16[idx]), "r"(value_bf16[idx + 1]), "r"(value_bf16[idx + 2]), "r"(value_bf16[idx + 3]) : "memory");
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
                      :: "l"((const void*)&g.z_tmap), "n"(0), "r"(offset_m), "r"(offset_col), "r"(store_buf_base_addr), "l"(store_cache_policy) : "memory");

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

template<typename CONFIG, uint32_t WARMUP_ITERS, uint32_t BENCHMARK_ITERS>
__host__ void benchmark(uint32_t T, uint32_t d_model, uint32_t d_mlp) {
  std::cout << "Sequence Length: " << T << ", Model Dimension: " << d_model << ", MLP Dimension: " << d_mlp << std::endl;

  // cooldown between benchmarks
  std::this_thread::sleep_for(std::chrono::milliseconds(1000));

  // l2 cache eviction - multiple buffer groups
  int l2_cache_size;
  CHECK_CUDA(cudaDeviceGetAttribute(&l2_cache_size, cudaDevAttrL2CacheSize, 0));
  const size_t size_x = size_t(T) * d_model;
  const size_t size_wg = size_t(d_model) * d_mlp;
  const size_t size_wu = size_t(d_model) * d_mlp;
  const size_t size_z = size_t(T) * d_mlp;
  const size_t size_row_scale = size_t(T);
  const size_t cache_footprint = ((size_x + size_wg + size_wu + size_z) * sizeof(__nv_bfloat16)) + (size_row_scale * sizeof(float));
  const size_t min_cache_footprint = size_t(l2_cache_size) * 3;
  const size_t buf_count = (cache_footprint > min_cache_footprint) ? 2 : (min_cache_footprint / cache_footprint) + 1;

  // allocate device memory
  std::vector<__nv_bfloat16*> x_ptrs(buf_count);
  std::vector<__nv_bfloat16*> wg_ptrs(buf_count);
  std::vector<__nv_bfloat16*> wu_ptrs(buf_count);
  std::vector<__nv_bfloat16*> z_ptrs(buf_count);
  std::vector<float*> row_scale_ptrs(buf_count);

  for (size_t i = 0; i < buf_count; i++) {
    CHECK_CUDA(cudaMalloc(&x_ptrs[i], size_x * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&wg_ptrs[i], size_wg * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&wu_ptrs[i], size_wu * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&z_ptrs[i], size_z * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&row_scale_ptrs[i], size_row_scale * sizeof(float)));
  }
  std::cout << "Allocated device memory" << std::endl;

  // initialize device memory with random values
  constexpr uint64_t seed = 2024;
  for (size_t i = 0; i < buf_count; i++) {
    util::fill<__nv_bfloat16, util::FillMode::UNIFORM>(x_ptrs[i], size_x, seed + i * 100, -1.0f, 1.0f);
    util::fill<__nv_bfloat16, util::FillMode::UNIFORM>(wg_ptrs[i], size_wg, seed + i * 100 + 1, -1.0f, 1.0f);
    util::fill<__nv_bfloat16, util::FillMode::UNIFORM>(wu_ptrs[i], size_wu, seed + i * 100 + 2, -1.0f, 1.0f);
    util::fill<__nv_bfloat16, util::FillMode::CONSTANT>(z_ptrs[i], size_z, 0.0f);
    util::fill<float, util::FillMode::UNIFORM>(row_scale_ptrs[i], size_row_scale, seed + i * 100 + 3, 0.02f, 0.08f);
  }
  CHECK_CUDA(cudaDeviceSynchronize());
  std::cout << "Initialized device memory" << std::endl;

  // prepare kernel inputs
  constexpr uint32_t W_BOX_HEIGHT = CONFIG::BN >> 1;
  std::vector<CUtensorMap> x_tmaps(buf_count);
  std::vector<CUtensorMap> wg_tmaps(buf_count);
  std::vector<CUtensorMap> wu_tmaps(buf_count);
  std::vector<CUtensorMap> z_tmaps(buf_count);
  for (size_t i = 0; i < buf_count; i++) {
    init_3d_tensor_map<CONFIG::BM, CONFIG::LOAD_TMA_K, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B>(&x_tmaps[i], x_ptrs[i], T, d_model);
    init_3d_tensor_map<W_BOX_HEIGHT, CONFIG::LOAD_TMA_K, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B>(&wg_tmaps[i], wg_ptrs[i], d_mlp, d_model);
    init_3d_tensor_map<W_BOX_HEIGHT, CONFIG::LOAD_TMA_K, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B>(&wu_tmaps[i], wu_ptrs[i], d_mlp, d_model);
    init_3d_tensor_map<CONFIG::BM, CONFIG::STORE_TMA_K, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_64B>(&z_tmaps[i], z_ptrs[i], T, d_mlp);
  }

  std::vector<globals> g;
  for (size_t i = 0; i < buf_count; i++) {
    g.push_back(globals{x_tmaps[i], wg_tmaps[i], wu_tmaps[i], z_tmaps[i], T, d_model, d_mlp, row_scale_ptrs[i]});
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
  const uint64_t flops = uint64_t(4) * T * d_mlp * d_model;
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
    CHECK_CUDA(cudaFree(wg_ptrs[i]));
    CHECK_CUDA(cudaFree(wu_ptrs[i]));
    CHECK_CUDA(cudaFree(z_ptrs[i]));
    CHECK_CUDA(cudaFree(row_scale_ptrs[i]));
  }
}

__host__
int main() {
  // config<TASK_MODE, GROUP_SIZE>
  // benchmark<config<0, 0>, 6000, 4000>(4096, 4096, 4096);
  // benchmark<config<1, 4>, 1500, 1000>(8192, 8192, 8192);
  // benchmark<config<1, 8>, 250, 166>(16384, 16384, 16384);
  benchmark<config<1, 8>, 750, 500>(16384, 4096, 16384);
}

#else

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

template<typename CONFIG>
__host__ void test(__nv_bfloat16* x_ptr, __nv_bfloat16* wg_ptr, __nv_bfloat16* wu_ptr, __nv_bfloat16* z_ptr,
                   uint32_t T, uint32_t d_model, uint32_t d_mlp, float* row_scale_ptr, cudaStream_t stream) {
  // prepare kernel inputs
  CUtensorMap x_tmap;
  CUtensorMap wg_tmap;
  CUtensorMap wu_tmap;
  CUtensorMap z_tmap;

  constexpr uint32_t W_BOX_HEIGHT = CONFIG::BN >> 1;
  init_3d_tensor_map<CONFIG::BM, CONFIG::LOAD_TMA_K, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B>(&x_tmap, x_ptr, T, d_model);
  init_3d_tensor_map<W_BOX_HEIGHT, CONFIG::LOAD_TMA_K, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B>(&wg_tmap, wg_ptr, d_mlp, d_model);
  init_3d_tensor_map<W_BOX_HEIGHT, CONFIG::LOAD_TMA_K, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B>(&wu_tmap, wu_ptr, d_mlp, d_model);
  init_3d_tensor_map<CONFIG::BM, CONFIG::STORE_TMA_K, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_64B>(&z_tmap, z_ptr, T, d_mlp);

  globals g{x_tmap, wg_tmap, wu_tmap, z_tmap, T, d_model, d_mlp, row_scale_ptr};

  // set kernel attributes
  constexpr int smem_size = CONFIG::SMEM_SIZE;
  CHECK_CUDA(cudaFuncSetAttribute(kernel<CONFIG>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size));

  // prepare kernel launch config
  const size_t num_tasks = (size_t(T) * d_mlp) / CONFIG::TASK_SIZE;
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
void test_entrypoint(const at::Tensor& X, const at::Tensor& WG, const at::Tensor& WU, at::Tensor& Z,
                     uint32_t T, uint32_t d_model, uint32_t d_mlp, const at::Tensor& row_scale_ptr) {
  test<config<1, 8>>(reinterpret_cast<__nv_bfloat16*>(X.data_ptr<at::BFloat16>()),
                     reinterpret_cast<__nv_bfloat16*>(WG.data_ptr<at::BFloat16>()),
                     reinterpret_cast<__nv_bfloat16*>(WU.data_ptr<at::BFloat16>()),
                     reinterpret_cast<__nv_bfloat16*>(Z.data_ptr<at::BFloat16>()),
                     T, d_model, d_mlp,
                     row_scale_ptr.data_ptr<float>(),
                     at::cuda::getCurrentCUDAStream());
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("test_entrypoint", &test_entrypoint,
        pybind11::arg("X"), pybind11::arg("WG"), pybind11::arg("WU"), pybind11::arg("Z"),
        pybind11::arg("T"), pybind11::arg("d_model"), pybind11::arg("d_mlp"), pybind11::arg("row_scale_ptr"));
}

#endif
