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

template<uint32_t _LOAD_PIPE_DEPTH, uint32_t _STORE_PIPE_DEPTH, uint32_t _TASK_MODE, uint32_t _GROUP_SIZE>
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
  static constexpr uint32_t LOAD_PIPE_DEPTH = _LOAD_PIPE_DEPTH;
  static constexpr uint32_t LOAD_PIPE_OFFSET = 0;

  static constexpr uint32_t LOAD_PIPE_MBARS = _LOAD_PIPE_DEPTH * 2;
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
  static constexpr uint32_t STORE_PIPE_DEPTH = _STORE_PIPE_DEPTH;
  static constexpr uint32_t STORE_PIPE_OFFSET = LOAD_PIPE_OFFSET + (LOAD_PIPE_DEPTH * LOAD_PIPE_BUFFER_SIZE);

  static constexpr uint32_t STORE_STAGES = BN / STORE_TMA_K;
  static constexpr uint32_t STORE_PIPE_BUFFER_SIZE = BM * STORE_TMA_K * sizeof(__nv_bfloat16);
  static constexpr uint32_t STORE_PIPE_BUFFER_WIDTH = STORE_TMA_K * sizeof(__nv_bfloat16);

  static constexpr uint32_t STORE_WARPGROUPS = 2;
  static constexpr uint32_t STORE_BARRIER = 1;
  static constexpr uint32_t STORE_EXIT_BARRIER = 3;

  // residual pipe
  static constexpr uint32_t RESIDUAL_PIPE_DEPTH = STORE_WARPGROUPS * STORE_PIPE_DEPTH;
  static constexpr uint32_t RESIDUAL_PIPE_OFFSET = STORE_PIPE_OFFSET;

  static constexpr uint32_t RESIDUAL_PIPE_MBARS = RESIDUAL_PIPE_DEPTH;
  static constexpr uint32_t RESIDUAL_PIPE_MBAR_OFFSET = COMPUTE_PIPE_MBAR_OFFSET + (COMPUTE_PIPE_MBARS * 8);

  static constexpr uint32_t RESIDUAL_STAGES = STORE_STAGES >> 1;
  static constexpr uint32_t RESIDUAL_PIPE_BUFFER_SIZE = STORE_PIPE_BUFFER_SIZE;

  static constexpr uint32_t RESIDUAL_PIPE_BUFFER_FULL_BARRIER = 4;

  // gamma pipe
  static constexpr uint32_t GAMMA_PIPE_DEPTH = 2;
  static constexpr uint32_t GAMMA_PIPE_OFFSET = RESIDUAL_PIPE_OFFSET + (RESIDUAL_PIPE_DEPTH * RESIDUAL_PIPE_BUFFER_SIZE);

  static constexpr uint32_t GAMMA_PIPE_MBARS = GAMMA_PIPE_DEPTH * 1;
  static constexpr uint32_t GAMMA_PIPE_MBAR_OFFSET = RESIDUAL_PIPE_MBAR_OFFSET + (RESIDUAL_PIPE_MBARS * 8);

  static constexpr uint32_t GAMMA_PIPE_BUFFER_SIZE = BN * sizeof(__nv_bfloat16);

  // task id -> tile coordinate mapping
  static constexpr uint32_t TASK_SIZE = 2 * BM * 2 * BN;
  static constexpr uint32_t TASK_MODE = _TASK_MODE;
  static constexpr uint32_t GROUP_SIZE = _GROUP_SIZE;
  
  // tmem config
  static constexpr uint32_t TMEM_DEALLOC_MBARS = 1;
  static constexpr uint32_t TMEM_DEALLOC_MBAR_OFFSET = GAMMA_PIPE_MBAR_OFFSET + (GAMMA_PIPE_MBARS * 8);
  static constexpr uint32_t TMEM_COLS = 512;

  // totals
  static constexpr uint32_t MBARS = LOAD_PIPE_MBARS + COMPUTE_PIPE_MBARS + RESIDUAL_PIPE_MBARS + GAMMA_PIPE_MBARS + TMEM_DEALLOC_MBARS;
  static constexpr uint32_t SMEM_SIZE = (LOAD_PIPE_DEPTH * LOAD_PIPE_BUFFER_SIZE) + (STORE_WARPGROUPS * STORE_PIPE_DEPTH * STORE_PIPE_BUFFER_SIZE) + (GAMMA_PIPE_DEPTH * GAMMA_PIPE_BUFFER_SIZE);
};

struct globals {
  const CUtensorMap x_tmap;
  const CUtensorMap wd_tmap;
  const CUtensorMap r_tmap;
  const CUtensorMap z_tmap;

  const uint32_t T;
  const uint32_t d_model;
  const uint32_t K;

  __nv_bfloat16 const* gamma_ptr;
  float* ss_ptr;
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
void add2(float &d0, float &d1, const float a0, const float a1, const float b0, const float b1) {
  asm(
    "{\n\t"
    ".reg .b64 a, b, d;\n\t"
    "mov.b64 a, {%2, %3};\n\t"
    "mov.b64 b, {%4, %5};\n\t"
    "add.f32x2 d, a, b;\n\t"
    "mov.b64 {%0, %1}, d;\n\t"
    "}"
    : "=f"(d0), "=f"(d1)
    : "f"(a0), "f"(a1), "f"(b0), "f"(b1)
  );
}

__device__ __forceinline__
void mul2(float &d0, float &d1, const float a0, const float a1, const float b0, const float b1) {
  asm(
    "{\n\t"
    ".reg .b64 a, b, d;\n\t"
    "mov.b64 a, {%2, %3};\n\t"
    "mov.b64 b, {%4, %5};\n\t"
    "mul.f32x2 d, a, b;\n\t"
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
    "fma.rn.f32x2 d, a, b, c;\n\t"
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

template<typename CONFIG>
__device__ __forceinline__
std::pair<uint32_t, uint32_t> compute_task_coords(uint32_t task_id, uint32_t task_grid_m, uint32_t task_grid_n) {
  if constexpr (CONFIG::TASK_MODE == 0) {
    return compute_task_coords_raster_order(task_id, task_grid_n);
  } else {
    return compute_task_coords_cta_swizzle<CONFIG::GROUP_SIZE>(task_id, task_grid_m, task_grid_n);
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
    const uint32_t residual_pipe_mbar_addr = __mbar_base_addr + CONFIG::RESIDUAL_PIPE_MBAR_OFFSET;
    const uint32_t gamma_pipe_mbar_addr = __mbar_base_addr + CONFIG::GAMMA_PIPE_MBAR_OFFSET;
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

    // initialize residual pipe mbarriers
    #pragma unroll
    for (int i = 0; i < CONFIG::RESIDUAL_PIPE_DEPTH; i++) {
      // cta 0 / cta 1 load warps send tma completion signal to cta 0 / cta 1
      const uint32_t tma_mbar_addr = residual_pipe_mbar_addr + (i * 8);
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(tma_mbar_addr), "n"(1));
    }

    // initialize gamma pipe mbarriers
    #pragma unroll
    for (int i = 0; i < CONFIG::GAMMA_PIPE_DEPTH; i++) {
      // cta 0 / cta 1 store warpgroups send cp.async completion signal to cta 0 / cta 1
      const uint32_t load_mbar_addr = gamma_pipe_mbar_addr + (i * 8);
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(load_mbar_addr), "n"(1));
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
    const uint32_t grid_n = g.d_model / CONFIG::BN;
    const uint32_t grid_k = g.K / CONFIG::BK;

    const uint32_t problem_size = g.T * g.d_model;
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
    } else if (warp_id == 3 && elect_thread()) {
      // create cache policy
      uint64_t cache_policy;
      constexpr float fraction = 1.0f;
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, %1;\n" : "=l"(cache_policy) : "f"(fraction));

      const uint32_t residual_pipe_addr = __smem_base_addr + CONFIG::RESIDUAL_PIPE_OFFSET;
      const uint32_t residual_pipe_mbar_addr = __mbar_base_addr + CONFIG::RESIDUAL_PIPE_MBAR_OFFSET;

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
      asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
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
    const uint32_t grid_n = g.d_model / CONFIG::BN;

    const uint32_t problem_size = g.T * g.d_model;
    const uint32_t num_tasks = problem_size / CONFIG::TASK_SIZE;

    const uint64_t gamma_base_addr = static_cast<uint64_t>(__cvta_generic_to_global(g.gamma_ptr));
    const uint64_t ss_base_addr = static_cast<uint64_t>(__cvta_generic_to_global(g.ss_ptr));

    const uint32_t compute_pipe_addr = __tmem_base_addr + CONFIG::COMPUTE_PIPE_OFFSET + (((cta_rank * 128) + (store_warp_id * 32)) << 16) + (store_warpgroup_id * CONFIG::BN);
    const uint32_t store_pipe_addr = __smem_base_addr + CONFIG::STORE_PIPE_OFFSET + (store_warpgroup_id * CONFIG::STORE_PIPE_DEPTH * CONFIG::STORE_PIPE_BUFFER_SIZE);
    const uint32_t gamma_pipe_addr = __smem_base_addr + CONFIG::GAMMA_PIPE_OFFSET + (store_warpgroup_id * CONFIG::GAMMA_PIPE_BUFFER_SIZE);

    const uint32_t compute_pipe_mbar_addr = __mbar_base_addr + CONFIG::COMPUTE_PIPE_MBAR_OFFSET + (store_warpgroup_id * 16);
    const uint32_t residual_pipe_mbar_addr = __mbar_base_addr + CONFIG::RESIDUAL_PIPE_MBAR_OFFSET + (store_warpgroup_id * 16);
    const uint32_t gamma_pipe_mbar_addr = __mbar_base_addr + CONFIG::GAMMA_PIPE_MBAR_OFFSET + (store_warpgroup_id * 8);
    const uint32_t tmem_dealloc_mbar_addr = __mbar_base_addr + CONFIG::TMEM_DEALLOC_MBAR_OFFSET;

    uint32_t bitfield = 0xFFFF0000;
    uint32_t buf_idx = 0;

    for (int task_id = cluster_id; task_id < num_tasks; task_id += NUM_CLUSTERS) {
      const auto [task_m, task_n] = compute_task_coords<CONFIG>(task_id, grid_m >> 1, grid_n >> 1);
      const uint32_t tile_id = (((task_m * 2 + cta_rank) * grid_n) + (task_n * 2 + store_warpgroup_id));
      const uint32_t offset_n = (task_n * 2 * CONFIG::BN) + (store_warpgroup_id * CONFIG::BN);

      // guarantee gamma buffer is empty
      asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(CONFIG::STORE_BARRIER + store_warpgroup_id), "n"(WARPGROUP_SIZE) : "memory");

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
__host__ void benchmark(uint32_t T, uint32_t d_model, uint32_t K) {
  std::cout << "Sequence Length: " << T << ", Model Dimension: " << d_model << ", Contraction Dimension: " << K << std::endl;

  // cooldown between benchmarks
  std::this_thread::sleep_for(std::chrono::milliseconds(1000));

  // l2 cache eviction - multiple buffer groups
  int l2_cache_size;
  CHECK_CUDA(cudaDeviceGetAttribute(&l2_cache_size, cudaDevAttrL2CacheSize, 0));
  const size_t size_x = size_t(T) * K;
  const size_t size_w = size_t(K) * d_model;
  const size_t size_r = size_t(T) * d_model;
  const size_t size_z = size_t(T) * d_model;
  const size_t size_gamma = size_t(d_model);
  const size_t size_ss = (size_t(T) * d_model) / CONFIG::BN;
  const size_t cache_footprint = ((size_x + size_w + size_r + size_z + size_gamma) * sizeof(__nv_bfloat16)) + (size_ss * sizeof(float));
  const size_t min_cache_footprint = size_t(l2_cache_size) * 3;
  const size_t buf_count = (cache_footprint > min_cache_footprint) ? 2 : (min_cache_footprint / cache_footprint) + 1;

  // allocate device memory
  std::vector<__nv_bfloat16*> x_ptrs(buf_count);
  std::vector<__nv_bfloat16*> w_ptrs(buf_count);
  std::vector<__nv_bfloat16*> r_ptrs(buf_count);
  std::vector<__nv_bfloat16*> z_ptrs(buf_count);
  std::vector<__nv_bfloat16*> gamma_ptrs(buf_count);
  std::vector<float*> ss_ptrs(buf_count);

  for (size_t i = 0; i < buf_count; i++) {
    CHECK_CUDA(cudaMalloc(&x_ptrs[i], size_x * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&w_ptrs[i], size_w * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&r_ptrs[i], size_r * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&z_ptrs[i], size_z * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&gamma_ptrs[i], size_gamma * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&ss_ptrs[i], size_ss * sizeof(float)));
  }
  std::cout << "Allocated device memory" << std::endl;

  // initialize device memory with random values
  constexpr uint64_t seed = 2024;
  for (size_t i = 0; i < buf_count; i++) {
    util::fill<__nv_bfloat16, util::FillMode::UNIFORM>(x_ptrs[i], size_x, seed + i * 100, -1.0f, 1.0f);
    util::fill<__nv_bfloat16, util::FillMode::UNIFORM>(w_ptrs[i], size_w, seed + i * 100 + 1, -1.0f, 1.0f);
    util::fill<__nv_bfloat16, util::FillMode::UNIFORM>(r_ptrs[i], size_r, seed + i * 100 + 2, -1.0f, 1.0f);
    util::fill<__nv_bfloat16, util::FillMode::CONSTANT>(z_ptrs[i], size_z, 0.0f);
    util::fill<__nv_bfloat16, util::FillMode::UNIFORM>(gamma_ptrs[i], size_gamma, seed + i * 100 + 3, 0.02f, 0.08f);
    util::fill<float, util::FillMode::CONSTANT>(ss_ptrs[i], size_ss, 0.0f);
  }
  CHECK_CUDA(cudaDeviceSynchronize());
  std::cout << "Initialized device memory" << std::endl;

  // prepare kernel inputs
  constexpr uint32_t W_BOX_HEIGHT = CONFIG::BN >> 1;
  std::vector<CUtensorMap> x_tmaps(buf_count);
  std::vector<CUtensorMap> w_tmaps(buf_count);
  std::vector<CUtensorMap> r_tmaps(buf_count);
  std::vector<CUtensorMap> z_tmaps(buf_count);
  for (size_t i = 0; i < buf_count; i++) {
    init_3d_tensor_map<CONFIG::BM, CONFIG::LOAD_TMA_K, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B>(&x_tmaps[i], x_ptrs[i], T, K);
    init_3d_tensor_map<W_BOX_HEIGHT, CONFIG::LOAD_TMA_K, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B>(&w_tmaps[i], w_ptrs[i], d_model, K);
    init_3d_tensor_map<CONFIG::BM, CONFIG::STORE_TMA_K, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_64B>(&r_tmaps[i], r_ptrs[i], T, d_model);
    init_3d_tensor_map<CONFIG::BM, CONFIG::STORE_TMA_K, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_64B>(&z_tmaps[i], z_ptrs[i], T, d_model);
  }

  std::vector<globals> g;
  for (size_t i = 0; i < buf_count; i++) {
    g.push_back(globals{x_tmaps[i], w_tmaps[i], r_tmaps[i], z_tmaps[i], T, d_model, K, gamma_ptrs[i], ss_ptrs[i]});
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
  const uint64_t flops = uint64_t(2) * T * d_model * K;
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
    CHECK_CUDA(cudaFree(r_ptrs[i]));
    CHECK_CUDA(cudaFree(z_ptrs[i]));
    CHECK_CUDA(cudaFree(gamma_ptrs[i]));
    CHECK_CUDA(cudaFree(ss_ptrs[i]));
  }
}

__host__
int main() {
  // config<LOAD_PIPE_DEPTH, STORE_PIPE_DEPTH, TASK_MODE, GROUP_SIZE>
  // benchmark<config<4, 2, 0, 0>, 12000, 8000>(4096, 4096, 4096);
  // benchmark<config<4, 2, 1, 4>, 3000, 2000>(8192, 8192, 8192);
  // benchmark<config<4, 2, 1, 8>, 500, 333>(16384, 16384, 16384);
  // benchmark<config<4, 2, 0, 0>, 10000, 5000>(8192, 4096, 4096);
  benchmark<config<4, 2, 1, 4>, 3000, 2000>(8192, 4096, 16384);
}

#else

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

template<typename CONFIG>
__host__ void test(__nv_bfloat16* X, __nv_bfloat16* W, __nv_bfloat16* R, __nv_bfloat16* Z,
                   __nv_bfloat16* gamma_ptr, float* ss_ptr, uint32_t T, uint32_t d_model, uint32_t K, cudaStream_t stream) {
  // prepare kernel inputs
  CUtensorMap x_tmap;
  init_3d_tensor_map<CONFIG::BM, CONFIG::LOAD_TMA_K, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B>(&x_tmap, X, T, K);

  constexpr uint32_t W_BOX_HEIGHT = CONFIG::BN >> 1;
  CUtensorMap w_tmap;
  init_3d_tensor_map<W_BOX_HEIGHT, CONFIG::LOAD_TMA_K, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B>(&w_tmap, W, d_model, K);

  CUtensorMap r_tmap;
  init_3d_tensor_map<CONFIG::BM, CONFIG::STORE_TMA_K, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_64B>(&r_tmap, R, T, d_model);

  CUtensorMap z_tmap;
  init_3d_tensor_map<CONFIG::BM, CONFIG::STORE_TMA_K, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_64B>(&z_tmap, Z, T, d_model);

  globals g{x_tmap, w_tmap, r_tmap, z_tmap, T, d_model, K, gamma_ptr, ss_ptr};

  // set kernel attributes
  constexpr int smem_size = CONFIG::SMEM_SIZE;
  CHECK_CUDA(cudaFuncSetAttribute(kernel<CONFIG>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size));

  // prepare kernel launch config
  const size_t num_tasks = (size_t(T) * d_model) / CONFIG::TASK_SIZE;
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
void test_entrypoint(const at::Tensor& X, const at::Tensor& W, const at::Tensor& R, at::Tensor& Z,
                     const at::Tensor& gamma_ptr, at::Tensor& ss_ptr, uint32_t T, uint32_t d_model, uint32_t K) {
  test<config<4, 2, 0, 0>>(reinterpret_cast<__nv_bfloat16*>(X.data_ptr<at::BFloat16>()),
                           reinterpret_cast<__nv_bfloat16*>(W.data_ptr<at::BFloat16>()),
                           reinterpret_cast<__nv_bfloat16*>(R.data_ptr<at::BFloat16>()),
                           reinterpret_cast<__nv_bfloat16*>(Z.data_ptr<at::BFloat16>()),
                           reinterpret_cast<__nv_bfloat16*>(gamma_ptr.data_ptr<at::BFloat16>()),
                           ss_ptr.data_ptr<float>(),
                           T, d_model, K,
                           at::cuda::getCurrentCUDAStream()); 
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("test_entrypoint", &test_entrypoint,
        pybind11::arg("X"), pybind11::arg("W"), pybind11::arg("R"), pybind11::arg("Z"),
        pybind11::arg("gamma_ptr"), pybind11::arg("ss_ptr"),
        pybind11::arg("T"), pybind11::arg("d_model"), pybind11::arg("K"));
}

#endif
