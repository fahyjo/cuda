#include <cuda.h>
#include <cuda_bf16.h>
#include <chrono>
#include <iostream>
#include <thread>
#include "linalg.cuh"
#include "macros.cuh"
#include "sampler.cuh"
#include "util.cuh"

namespace linalg = bench::linalg;
namespace util = bench::util;

static constexpr uint32_t WARP_SIZE = 32;
static constexpr uint32_t WARPGROUP_SIZE = WARP_SIZE * 4;
static constexpr uint32_t CTA_SIZE = WARP_SIZE * 12;
static constexpr uint32_t CLUSTER_SIZE = 2;
static constexpr uint32_t NUM_CLUSTERS = 74;

template<uint32_t _BM, uint32_t _BN, uint32_t _BK, uint32_t _LOAD_TMA_K, uint32_t _STORE_TMA_K, uint32_t _TAIL_STORE_TMA_K, uint32_t _MMA_K, uint32_t _LOAD_PIPE_DEPTH, uint32_t _STORE_PIPE_DEPTH, uint32_t _TASK_MODE, uint32_t _GROUP_SIZE>
struct config {
  // output D tile dims
  static constexpr uint32_t BM = _BM;
  static constexpr uint32_t BN = _BN;
  static constexpr uint32_t BK = _BK;

  // tma swizzle dims
  static constexpr uint32_t LOAD_TMA_K = _LOAD_TMA_K;
  static constexpr uint32_t STORE_TMA_K = _STORE_TMA_K;
  static constexpr uint32_t TAIL_STORE_TMA_K = _TAIL_STORE_TMA_K;

  // mma contraction dim
  static constexpr uint32_t MMA_K = _MMA_K;

  // load pipe
  static constexpr uint32_t LOAD_PIPE_DEPTH = _LOAD_PIPE_DEPTH;
  static constexpr uint32_t LOAD_PIPE_MBARRIERS = _LOAD_PIPE_DEPTH * 2;

  static constexpr uint32_t A_PARTITION_SIZE = _BM * _LOAD_TMA_K * sizeof(__nv_bfloat16);
  static constexpr uint32_t B_PARTITION_SIZE = (_BN >> 1) * _LOAD_TMA_K * sizeof(__nv_bfloat16);

  static constexpr uint32_t LOAD_PIPE_BUFFER_SIZE = A_PARTITION_SIZE + 2 * B_PARTITION_SIZE;

  // compute pipe
  static constexpr uint32_t COMPUTE_PIPE_DEPTH = 2;
  static constexpr uint32_t COMPUTE_PIPE_MBARRIERS = COMPUTE_PIPE_DEPTH * 2;

  // store pipe
  static constexpr uint32_t STORE_PIPE_DEPTH = _STORE_PIPE_DEPTH;
  static constexpr uint32_t STORE_STAGES = _BN / _STORE_TMA_K;
  static constexpr uint32_t TAIL_STORE_PIPE_DEPTH = _BN / _TAIL_STORE_TMA_K;
  static constexpr uint32_t TAIL_STORE_STAGES = _BN / _TAIL_STORE_TMA_K;

  static constexpr uint32_t STORE_PIPE_BUFFER_SIZE = _BM * _STORE_TMA_K * sizeof(__nv_bfloat16);
  static constexpr uint32_t STORE_PIPE_BUFFER_WIDTH = _STORE_TMA_K * sizeof(__nv_bfloat16);
  static constexpr uint32_t TAIL_STORE_PIPE_BUFFER_SIZE = _BM * _TAIL_STORE_TMA_K * sizeof(__nv_bfloat16);
  static constexpr uint32_t TAIL_STORE_PIPE_BUFFER_WIDTH = _TAIL_STORE_TMA_K * sizeof(__nv_bfloat16);

  static constexpr uint32_t STORE_WARPGROUPS = 2;

  // task id -> tile coordinate mapping
  static constexpr uint32_t TASK_MODE = _TASK_MODE;
  static constexpr uint32_t GROUP_SIZE = _GROUP_SIZE;
  static constexpr uint32_t TASK_SIZE = 2 * _BM * 2 * _BN;

  // tmem deallocate mbarrier
  static constexpr uint32_t TMEM_MBARRIERS = 1;

  static_assert(_BM == 128);
  static_assert(_BN == 256);
  static_assert(_BK == 64);
  static_assert(_LOAD_TMA_K == 64);
  static_assert(_STORE_TMA_K == 32);
  static_assert(_TAIL_STORE_TMA_K == 64);
  static_assert(_MMA_K == 16);
  static_assert(STORE_STAGES % STORE_PIPE_DEPTH == 0);
};

struct globals {
  const CUtensorMap a_tmap;
  const CUtensorMap b_tmap;
  const CUtensorMap d_tmap;
  const CUtensorMap d_tail_tmap;

  const uint32_t M;
  const uint32_t N;
  const uint32_t K;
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

__device__ __forceinline__
std::pair<uint32_t, uint32_t> compute_task_coords_z_order(uint32_t task_id) {
  uint32_t task_m = task_id;
  task_m &= 0x55555555;
  task_m = (task_m | (task_m >> 1)) & 0x33333333;
  task_m = (task_m | (task_m >> 2)) & 0x0f0f0f0f;
  task_m = (task_m | (task_m >> 4)) & 0x00ff00ff;
  task_m = (task_m | (task_m >> 8)) & 0x0000ffff;

  uint32_t task_n = task_id >> 1;
  task_n &= 0x55555555;
  task_n = (task_n | (task_n >> 1)) & 0x33333333;
  task_n = (task_n | (task_n >> 2)) & 0x0f0f0f0f;
  task_n = (task_n | (task_n >> 4)) & 0x00ff00ff;
  task_n = (task_n | (task_n >> 8)) & 0x0000ffff;

  return {task_m, task_n};
}

template<typename CONFIG>
__device__ __forceinline__
std::pair<uint32_t, uint32_t> compute_task_coords(uint32_t task_id, uint32_t task_grid_m, uint32_t task_grid_n) {
  if constexpr (CONFIG::TASK_MODE == 0) {
    return compute_task_coords_raster_order(task_id, task_grid_n);
  } else if constexpr (CONFIG::TASK_MODE == 1) {
    return compute_task_coords_cta_swizzle<CONFIG::GROUP_SIZE>(task_id, task_grid_m, task_grid_n);
  } else {
    return compute_task_coords_z_order(task_id);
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
__launch_bounds__(CTA_SIZE, 1)
__global__ void kernel(const __grid_constant__ globals g) {
  const uint32_t warpgroup_id = threadIdx.x / WARPGROUP_SIZE;
  const uint32_t warp_id = threadIdx.x / WARP_SIZE;

  // set up smem
  extern __shared__ __align__(1024) char __smem[];
  const uint32_t __store_pipe_addr = static_cast<uint32_t>(__cvta_generic_to_shared(__smem));
  const uint32_t load_pipe_addr = __store_pipe_addr + (CONFIG::STORE_WARPGROUPS * CONFIG::STORE_PIPE_DEPTH * CONFIG::STORE_PIPE_BUFFER_SIZE);

  // set up mbarriers
  __shared__ __align__(8) uint64_t __mbars[CONFIG::LOAD_PIPE_MBARRIERS + CONFIG::COMPUTE_PIPE_MBARRIERS + CONFIG::TMEM_MBARRIERS];
  const uint32_t load_pipe_mbar_addr = static_cast<uint32_t>(__cvta_generic_to_shared(__mbars));
  const uint32_t compute_pipe_mbar_addr = load_pipe_mbar_addr + (CONFIG::LOAD_PIPE_MBARRIERS * 8);
  const uint32_t tmem_dealloc_mbar_addr = compute_pipe_mbar_addr + (CONFIG::COMPUTE_PIPE_MBARRIERS * 8);

  // set up tmem
  __shared__ uint32_t __tmem_base_addr;

  if (warp_id == 0 && elect_thread()) {
    // initialize load pipe mbarriers
    #pragma unroll
    for (int i = 0; i < CONFIG::LOAD_PIPE_DEPTH; i++) {
      // cta 0 and cta 1 load warps send tma completion signal to cta 0
      const uint32_t tma_mbar_addr = load_pipe_mbar_addr + (i * 16);
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(tma_mbar_addr), "r"(2));

      // cta 0 compute warps send mma completion signal to both cta 0 and cta 1
      const uint32_t mma_mbar_addr = tma_mbar_addr + 8;
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(mma_mbar_addr), "r"(2));
    }

    // initialize compute pipe mbarriers
    #pragma unroll
    for (int i = 0; i < CONFIG::COMPUTE_PIPE_DEPTH; i++) {
      // cta 0 compute warps send compute completion signal to both cta 0 and cta 1
      const uint32_t compute_mbar_addr = compute_pipe_mbar_addr + (i * 16);
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(compute_mbar_addr), "r"(1));

      // cta 0 and cta 1 store warpgroups send store completion signal to cta 0
      const uint32_t store_mbar_addr = compute_mbar_addr + 8;
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(store_mbar_addr), "r"(2));
    }

    // initialize tmem dealloc mbarrier
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(tmem_dealloc_mbar_addr), "r"(1));

    // guarantee mbarrier init visible to rest of threads in cluster via generic proxy
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");

    // guarantee mbarrier init visible to async proxy in cluster
    asm volatile("fence.proxy.async.shared::cluster;\n" ::: "memory");
  } else if (warp_id == 4) {
    // allocate tmem
    const uint32_t tmem_base_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&__tmem_base_addr));
    asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], %1;\n" :: "r"(tmem_base_addr), "r"(CONFIG::BN * 2));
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

    const uint32_t grid_m = g.M / CONFIG::BM;
    const uint32_t grid_n = g.N / CONFIG::BN;
    const uint32_t grid_k = g.K / CONFIG::BK;

    const uint32_t problem_size = g.M * g.N;
    const uint32_t num_tasks = problem_size / CONFIG::TASK_SIZE;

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
                      :: "r"(tma_mbar_addr), "r"(CONFIG::LOAD_PIPE_BUFFER_SIZE) : "memory");

          // issue tmas
          // cta 0 and cta 1 execute complete-tx operation on cta 0 tma mbarrier
          const uint32_t a_partition_addr = load_pipe_addr + (buf_idx * CONFIG::LOAD_PIPE_BUFFER_SIZE);
          const uint32_t b1_partition_addr = a_partition_addr + CONFIG::A_PARTITION_SIZE;
          const uint32_t b2_partition_addr = b1_partition_addr + CONFIG::B_PARTITION_SIZE;
          asm volatile("cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint [%0], [%1, {%2, %3, %4}], [%5], %6;\n"
                      :: "r"(a_partition_addr), "l"((const void*)&g.a_tmap), "r"(0), "r"(offset_m), "r"(iter_k), "r"(tma_mbar_addr), "l"(cache_policy) : "memory");
          asm volatile("cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint [%0], [%1, {%2, %3, %4}], [%5], %6;\n"
                      :: "r"(b1_partition_addr), "l"((const void*)&g.b_tmap), "r"(0), "r"(offset_n1), "r"(iter_k), "r"(tma_mbar_addr), "l"(cache_policy) : "memory");
          asm volatile("cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint [%0], [%1, {%2, %3, %4}], [%5], %6;\n"
                      :: "r"(b2_partition_addr), "l"((const void*)&g.b_tmap), "r"(0), "r"(offset_n2), "r"(iter_k), "r"(tma_mbar_addr), "l"(cache_policy) : "memory");

          // flip mma phase when cycle through buffers
          buf_idx = (buf_idx + 1) % CONFIG::LOAD_PIPE_DEPTH;
          if (buf_idx == 0) {
            bitfield ^= (0x1 << 16);
          }
        }
      }
    } else if (cta_rank == 0 && (warp_id == 1 || warp_id == 2) && elect_thread()) {
      // instruction descriptor for .kind::f16
      const uint32_t i_desc = (1U << 4U)                       // D = f32
                            | (1U << 7U)                       // A = bf16
                            | (1U << 10U)                      // B = bf16
                            | (CONFIG::BN >> 3U << 17U)        // N dim
                            | ((CONFIG::BM * 2) >> 4U << 24U); // M dim

      const uint32_t compute_warp_id = warp_id - 1;
      const uint32_t tmem_base_addr = __tmem_base_addr + (compute_warp_id * CONFIG::BN);

      for (int task_id = cluster_id; task_id < num_tasks; task_id += NUM_CLUSTERS) {
        // wait on store mbarrier
        const uint32_t store_mbar_addr = compute_pipe_mbar_addr + (compute_warp_id * 16) + 8;
        mbarrier_try_wait(store_mbar_addr, (bitfield >> 16) & 0x1);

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
              :: "r"(tmem_base_addr), "l"(a_desc), "l"(b_desc), "r"(i_desc), "r"(iter_k | iter_mma)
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
        const uint32_t compute_mbar_addr = compute_pipe_mbar_addr + (compute_warp_id * 16);
        constexpr uint16_t cta_mask = 0x0003;
        asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;\n"
                    :: "r"(compute_mbar_addr), "h"(cta_mask) : "memory");

        // flip store phase
        bitfield ^= (0x1 << 16);
      }
    }
  } else {
    // request registers
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(224));

    uint32_t cluster_id;
    asm volatile("mov.u32 %0, %%clusterid.x;\n" : "=r"(cluster_id));

    uint32_t cta_rank;
    asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(cta_rank));

    const uint32_t lane_id = threadIdx.x % WARP_SIZE;
    const uint32_t store_warpgroup_id = warpgroup_id - 1;
    const uint32_t store_warp_id = warp_id % 4;

    const uint32_t grid_m = g.M / CONFIG::BM;
    const uint32_t grid_n = g.N / CONFIG::BN;

    const uint32_t problem_size = g.M * g.N;
    const uint32_t num_tasks = problem_size / CONFIG::TASK_SIZE;

    const uint32_t tmem_base_addr = __tmem_base_addr + (((cta_rank * 128) + (store_warp_id * 32)) << 16) + (store_warpgroup_id * CONFIG::BN);

    uint32_t bitfield = 0xFFFF0000;
    uint32_t buf_idx = 0;

    // create cache policy
    uint64_t cache_policy;
    constexpr float fraction = 1.0f;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, %1;\n" : "=l"(cache_policy) : "f"(fraction));

    for (int task_id = cluster_id; task_id < num_tasks; task_id += NUM_CLUSTERS) {
      const auto [task_m, task_n] = compute_task_coords<CONFIG>(task_id, grid_m >> 1, grid_n >> 1);
      const uint32_t offset_m = (task_m * 2 * CONFIG::BM) + (cta_rank * CONFIG::BM);

      // wait on compute mbarrier
      const uint32_t compute_mbar_addr = compute_pipe_mbar_addr + (store_warpgroup_id * 16);
      mbarrier_try_wait(compute_mbar_addr, bitfield & 0x1);

      // there is another task
      // if (task_id + NUM_CLUSTERS < num_tasks) {
      const uint32_t store_pipe_addr = __store_pipe_addr + (store_warpgroup_id * CONFIG::STORE_PIPE_DEPTH * CONFIG::STORE_PIPE_BUFFER_SIZE);
      const uint32_t task_offset_col = (task_n * 2 * CONFIG::STORE_STAGES) + (store_warpgroup_id * CONFIG::STORE_STAGES);

      // tmem -> rmem
      uint32_t mma_bf16[CONFIG::BN >> 1];
      for (int n = 0; n < CONFIG::BN >> 7; n++) {
        float mma[CONFIG::BN >> 1];
        const uint32_t col = n * 128;

        const uint32_t tmem_addr = tmem_base_addr + col;
        asm volatile("tcgen05.ld.sync.aligned.32x32b.x128.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111, %112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127}, [%128];\n"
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
                      "=f"(mma[60]),  "=f"(mma[61]),  "=f"(mma[62]),  "=f"(mma[63]),
                      "=f"(mma[64]),  "=f"(mma[65]),  "=f"(mma[66]),  "=f"(mma[67]),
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
                    : "r"(tmem_addr));
        asm volatile("tcgen05.wait::ld.sync.aligned;\n");

        // f32 -> bf16
        const uint32_t idx = n * (CONFIG::BN >> 2);
        #pragma unroll
        for (int iter_pack = 0; iter_pack < CONFIG::BN >> 2; iter_pack++) {
          nv_bfloat162 packed = __float22bfloat162_rn({mma[iter_pack * 2], mma[iter_pack * 2 + 1]});
          mma_bf16[idx + iter_pack] = *reinterpret_cast<uint32_t*>(&packed);
        }
      }

      // guarantee tmem is completely drained before signaling that it is safe to accumulate into tmem
      asm volatile("bar.sync %0, %1;\n" :: "r"(store_warpgroup_id + 1), "n"(WARPGROUP_SIZE) : "memory");

      // cta 0 and cta 1 execute mbarrier arrive operation on cta 0 store mbarrier
      if (store_warp_id == 0 && elect_thread()) {
        const uint32_t store_mbar_addr = (compute_mbar_addr + 8) & 0xFEFFFFFF;
        asm volatile("mbarrier.arrive.relaxed.cta.shared::cluster.b64 _, [%0];\n" :: "r"(store_mbar_addr) : "memory");
      }

      for (int iter_stage = 0; iter_stage < CONFIG::STORE_STAGES; iter_stage++) {
        const uint32_t stage_offset_idx = iter_stage * (CONFIG::STORE_TMA_K >> 1);

        const uint32_t store_buf_base_addr = store_pipe_addr + (buf_idx * CONFIG::STORE_PIPE_BUFFER_SIZE);
        const uint32_t warp_base_addr = store_buf_base_addr + (store_warp_id * 32 * CONFIG::STORE_PIPE_BUFFER_WIDTH);
        const uint32_t swizzle_base_addr = warp_base_addr + ((lane_id >> 3) * 8 * CONFIG::STORE_PIPE_BUFFER_WIDTH);

        // wait until there is at least one open store pipe buffer
        asm volatile("cp.async.bulk.wait_group.read %0;\n" :: "n"(CONFIG::STORE_PIPE_DEPTH - 1) : "memory");
        asm volatile("bar.sync %0, %1;\n" :: "r"(store_warpgroup_id + 1), "n"(WARPGROUP_SIZE) : "memory");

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
        asm volatile("bar.sync %0, %1;\n" :: "r"(store_warpgroup_id + 1), "n"(WARPGROUP_SIZE) : "memory");

        // smem -> gmem
        if (store_warp_id == 0 && elect_thread()) {
          // guarantee all st.shared::cta operations are visible to async proxy
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");

          // issue tma store
          const uint32_t offset_col = task_offset_col + iter_stage;
          asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.tile.bulk_group.L2::cache_hint [%0, {%1, %2, %3}], [%4], %5;\n"
                      :: "l"((const void*)&g.d_tmap), "r"(0), "r"(offset_m), "r"(offset_col), "r"(store_buf_base_addr), "l"(cache_policy) : "memory");

          // commit tma
          asm volatile("cp.async.bulk.commit_group;\n");
        }

        // cycle through store pipe buffers
        buf_idx = (buf_idx + 1) % CONFIG::STORE_PIPE_DEPTH;
      }

      // flip compute phase
      bitfield ^= 0x1;
      // } else {
      //   const uint32_t store_pipe_addr = __store_pipe_addr + (store_warpgroup_id * CONFIG::TAIL_STORE_PIPE_DEPTH * CONFIG::TAIL_STORE_PIPE_BUFFER_SIZE);
      //   const uint32_t task_offset_col = (task_n * 2 * CONFIG::TAIL_STORE_STAGES) + (store_warpgroup_id * CONFIG::TAIL_STORE_STAGES);

      //   for (int buf_idx = 0; buf_idx < CONFIG::TAIL_STORE_PIPE_DEPTH; buf_idx++) {
      //     uint32_t reg[CONFIG::TAIL_STORE_TMA_K >> 1];
      //     float tmp[CONFIG::TAIL_STORE_TMA_K];

      //     // tmem -> rmem
      //     #pragma unroll
      //     for (int m = 0; m < 2; m++) {
      //       const uint32_t row = (cta_rank * 128) + (store_warp_id * 32) + (m * 16);

      //       #pragma unroll
      //       for (int n = 0; n < CONFIG::TAIL_STORE_TMA_K >> 6; n++) {
      //         const uint32_t col = (buf_idx * CONFIG::TAIL_STORE_TMA_K) + (n * 64);
      //         const uint32_t addr = tmem_addr + (row << 16) + col;

      //         const uint32_t offset = m * (CONFIG::TAIL_STORE_TMA_K >> 1) + n * 32;
      //         asm volatile("tcgen05.ld.sync.aligned.16x256b.x8.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];\n"
      //                   : "=f"(tmp[offset]), "=f"(tmp[offset + 1]), "=f"(tmp[offset + 2]), "=f"(tmp[offset + 3]),
      //                     "=f"(tmp[offset + 4]), "=f"(tmp[offset + 5]), "=f"(tmp[offset + 6]), "=f"(tmp[offset + 7]),
      //                     "=f"(tmp[offset + 8]), "=f"(tmp[offset + 9]), "=f"(tmp[offset + 10]), "=f"(tmp[offset + 11]),
      //                     "=f"(tmp[offset + 12]), "=f"(tmp[offset + 13]), "=f"(tmp[offset + 14]), "=f"(tmp[offset + 15]),
      //                     "=f"(tmp[offset + 16]), "=f"(tmp[offset + 17]), "=f"(tmp[offset + 18]), "=f"(tmp[offset + 19]),
      //                     "=f"(tmp[offset + 20]), "=f"(tmp[offset + 21]), "=f"(tmp[offset + 22]), "=f"(tmp[offset + 23]),
      //                     "=f"(tmp[offset + 24]), "=f"(tmp[offset + 25]), "=f"(tmp[offset + 26]), "=f"(tmp[offset + 27]),
      //                     "=f"(tmp[offset + 28]), "=f"(tmp[offset + 29]), "=f"(tmp[offset + 30]), "=f"(tmp[offset + 31])
      //                   : "r"(addr));
      //       }
      //     }
      //     asm volatile("tcgen05.wait::ld.sync.aligned;\n");

      //     // fp32 -> bf16
      //     #pragma unroll
      //     for (int iter_pack = 0; iter_pack < CONFIG::TAIL_STORE_TMA_K >> 1; iter_pack++) {
      //       nv_bfloat162 packed = __float22bfloat162_rn({tmp[iter_pack * 2], tmp[iter_pack * 2 + 1]});
      //       reg[iter_pack] = *reinterpret_cast<uint32_t*>(&packed);
      //     }

      //     const uint32_t store_buf_base_addr = store_pipe_addr + (store_warpgroup_id * CONFIG::TAIL_STORE_PIPE_DEPTH * CONFIG::TAIL_STORE_PIPE_BUFFER_SIZE) + (buf_idx * CONFIG::TAIL_STORE_PIPE_BUFFER_SIZE);
      //     const uint32_t warp_base_addr = store_buf_base_addr + (store_warp_id * 32 * CONFIG::TAIL_STORE_PIPE_BUFFER_WIDTH);

      //     // rmem -> smem
      //     #pragma unroll
      //     for (int m = 0; m < 2; m++) {
      //       const uint32_t swizzle_base_addr = warp_base_addr + (m * 16 * CONFIG::TAIL_STORE_PIPE_BUFFER_WIDTH) + (((lane_id % 16) >> 3) * 8 * CONFIG::TAIL_STORE_PIPE_BUFFER_WIDTH);
      //       const uint32_t row = lane_id & 0x7;
            
      //       #pragma unroll
      //       for (int n = 0; n < CONFIG::TAIL_STORE_TMA_K >> 4; n++) {
      //         const uint32_t col = (n * 2) + (lane_id >> 4);
      //         const uint32_t swizzle_col = col ^ row;
      //         const uint32_t offset = (row * CONFIG::TAIL_STORE_PIPE_BUFFER_WIDTH) + (swizzle_col * 16);

      //         const uint32_t reg_idx = (m * (CONFIG::TAIL_STORE_TMA_K >> 2)) + (n * 4);
      //         asm volatile("stmatrix.sync.aligned.m8n8.x4.shared::cta.b16 [%0], {%1, %2, %3, %4};\n"
      //                     :: "r"(swizzle_base_addr + offset), "r"(reg[reg_idx]), "r"(reg[reg_idx + 1]), "r"(reg[reg_idx + 2]), "r"(reg[reg_idx + 3]) : "memory");
      //       }
      //     }

      //     // guarantee all stmatrix operations have been executed and are visible to every other thread in warpgroup
      //     asm volatile("bar.sync %0, %1;\n" :: "r"(warpgroup_id), "n"(WARPGROUP_SIZE) : "memory");

      //     // smem -> gmem
      //     if (store_warp_id == 0 && elect_thread()) {
      //       // guarantee all stmatrix operations are visible to async proxy
      //       asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");

      //       // issue tma
      //       const uint32_t tile_col = (task_n * 2 + store_warpgroup_id) * CONFIG::TAIL_STORE_PIPE_DEPTH + buf_idx;
      //       asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.tile.bulk_group.L2::cache_hint [%0, {%1, %2, %3}], [%4], %5;\n"
      //                   :: "l"((const void*)&g.d_tail_tmap), "r"(0), "r"(offset_m), "r"(tile_col), "r"(store_buf_base_addr), "l"(cache_policy) : "memory");

      //       // commit tma
      //       asm volatile("cp.async.bulk.commit_group;\n");
      //     }
      //   }

      //   // guarantee both store warpgroups have completely drained tmem
      //   asm volatile("bar.sync %0, %1;\n" :: "r"(3), "n"(2 * WARPGROUP_SIZE) : "memory");

      //   // deallocate tmem
      //   if (warp_id == 4) {
      //     asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, %1;\n" :: "r"(tmem_base_addr), "r"(CONFIG::BN * 2));
      //   }

      //   // wait for all committed tma groups to complete
      //   asm volatile("cp.async.bulk.wait_group %0;\n" :: "n"(0) : "memory");
      //   asm volatile("bar.sync %0, %1;\n" :: "r"(warpgroup_id), "n"(WARPGROUP_SIZE) : "memory");

      //   break;
      // }
    }

    // guarantee store warpgroup 0 and store warpgroup 1 are finished with tmem
    asm volatile("bar.sync %0, %1;\n" :: "r"(3), "n"(2 * WARPGROUP_SIZE) : "memory");

    if (store_warpgroup_id == 0 && store_warp_id == 0) {
      // cta 0 and cta 1 execute mbarrier arrive operation on peer tmem dealloc mbarrier
      if (elect_thread()) {
        asm volatile("mbarrier.arrive.relaxed.cta.shared::cluster.b64 _, [%0];\n" :: "r"(tmem_dealloc_mbar_addr ^ (1 << 24)) : "memory");
      }

      // deallocate tmem
      mbarrier_try_wait(tmem_dealloc_mbar_addr, 0);
      asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, %1;\n" :: "r"(__tmem_base_addr), "r"(CONFIG::BN * 2));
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

template<typename CONFIG>
__host__ void benchmark(uint32_t M, uint32_t N, uint32_t K) {
  std::cout << "Shape: " << M << " * " << N << " * " << K << std::endl;

  // cooldown between benchmarks
  std::this_thread::sleep_for(std::chrono::milliseconds(500));

  // l2 cache eviction - multiple buffer groups
  int l2_cache_size;
  CHECK_CUDA(cudaDeviceGetAttribute(&l2_cache_size, cudaDevAttrL2CacheSize, 0));
  const uint32_t cache_footprint = ((M + N) * K * sizeof(__nv_bfloat16)) + (M * N * sizeof(__nv_bfloat16));
  const uint32_t min_cache_footprint = uint32_t(l2_cache_size) * 3;
  const uint32_t buf_count = (cache_footprint > min_cache_footprint) ? 1 : (min_cache_footprint / cache_footprint) + 1;

  // allocate device memory
  std::vector<__nv_bfloat16*> a_ptrs(buf_count);
  std::vector<__nv_bfloat16*> b_ptrs(buf_count);
  std::vector<__nv_bfloat16*> d_ptrs(buf_count);
  __nv_bfloat16* ref_ptr;

  const size_t size_a = size_t(M) * K;
  const size_t size_b = size_t(N) * K;
  const size_t size_d = size_t(M) * N;
  for (int i = 0; i < buf_count; i++) {
    CHECK_CUDA(cudaMalloc(&a_ptrs[i], size_a * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&b_ptrs[i], size_b * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_ptrs[i], size_d * sizeof(__nv_bfloat16)));
  }
  CHECK_CUDA(cudaMalloc(&ref_ptr, size_d * sizeof(__nv_bfloat16)));
  std::cout << "Allocated device memory" << std::endl;

  // initialize device memory with random values
  constexpr uint64_t seed = 2024;
  for (int i = 0; i < buf_count; i++) {
    util::fill<__nv_bfloat16, util::FillMode::UNIFORM>(a_ptrs[i], size_a, seed + i * 100, -1.0f, 1.0f);
    util::fill<__nv_bfloat16, util::FillMode::UNIFORM>(b_ptrs[i], size_b, seed + i * 100 + 1, -1.0f, 1.0f);
    util::fill<__nv_bfloat16, util::FillMode::CONSTANT>(d_ptrs[i], size_d, 0.0f);
  }
  util::fill<__nv_bfloat16, util::FillMode::CONSTANT>(ref_ptr, size_d, 0.0f);
  CHECK_CUDA(cudaDeviceSynchronize());
  std::cout << "Initialized device memory" << std::endl;

  // compute reference GEMM on device
  linalg::matmul<__nv_bfloat16, __nv_bfloat16>(a_ptrs[0], b_ptrs[0], ref_ptr, M, N, K);
  CHECK_CUDA(cudaDeviceSynchronize());
  std::cout << "Computed reference GEMM on device" << std::endl;

  // prepare kernel inputs
  std::vector<CUtensorMap> a_tmaps;
  std::vector<CUtensorMap> b_tmaps;
  std::vector<CUtensorMap> d_tmaps;
  std::vector<CUtensorMap> d_tail_tmaps;
  for (int i = 0; i < buf_count; i++) {
    CUtensorMap a_tmap;
    init_3d_tensor_map<CONFIG::BM, CONFIG::LOAD_TMA_K, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B>(&a_tmap, a_ptrs[i], M, K);
    a_tmaps.push_back(a_tmap);

    CUtensorMap b_tmap;
    init_3d_tensor_map<(CONFIG::BN >> 1), CONFIG::LOAD_TMA_K, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B>(&b_tmap, b_ptrs[i], N, K);
    b_tmaps.push_back(b_tmap);

    CUtensorMap d_tmap;
    init_3d_tensor_map<CONFIG::BM, CONFIG::STORE_TMA_K, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_64B>(&d_tmap, d_ptrs[i], M, N);
    d_tmaps.push_back(d_tmap);

    CUtensorMap d_tail_tmap;
    init_3d_tensor_map<CONFIG::BM, CONFIG::TAIL_STORE_TMA_K, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B>(&d_tail_tmap, d_ptrs[i], M, N);
    d_tail_tmaps.push_back(d_tail_tmap);
  }

  std::vector<globals> g;
  for (int i = 0; i < buf_count; i++) {
    g.push_back(globals{a_tmaps[i], b_tmaps[i], d_tmaps[i], d_tail_tmaps[i], M, N, K});
  }

  // set kernel attributes
  constexpr int smem_size = CONFIG::LOAD_PIPE_DEPTH * CONFIG::LOAD_PIPE_BUFFER_SIZE + CONFIG::STORE_WARPGROUPS * CONFIG::STORE_PIPE_DEPTH * CONFIG::STORE_PIPE_BUFFER_SIZE;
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
  const uint32_t num_tasks = uint32_t(size_d) / CONFIG::TASK_SIZE;
  const uint32_t num_clusters = std::min(num_tasks, NUM_CLUSTERS);
  dim3 grid(num_clusters * CLUSTER_SIZE);
  dim3 block(CTA_SIZE);
  util::LaunchConfig launch_config(grid, block, smem_size, stream, CLUSTER_SIZE, CLUSTER_SIZE);

  // iters
  constexpr uint32_t warmup_iters = 10;
  constexpr uint32_t benchmark_iters = 100;

  // capture warmup graph
  CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
  for (int i = 0; i < warmup_iters; i++) {
    int idx = i % buf_count;
    CHECK_CUDA(cudaLaunchKernelEx(launch_config, kernel<CONFIG>, g[idx]));
  }
  CHECK_CUDA(cudaStreamEndCapture(stream, &warmup_graph));
  CHECK_CUDA(cudaGraphInstantiate(&warmup_exec, warmup_graph, 0));

  // capture benchmark graph
  CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
  for (int i = 0; i < benchmark_iters; i++) {
    int idx = i % buf_count;
    CHECK_CUDA(cudaLaunchKernelEx(launch_config, kernel<CONFIG>, g[idx]));
  }
  CHECK_CUDA(cudaStreamEndCapture(stream, &benchmark_graph));
  CHECK_CUDA(cudaGraphInstantiate(&benchmark_exec, benchmark_graph, 0));

  // upload graphs
  CHECK_CUDA(cudaGraphUpload(warmup_exec, stream));
  CHECK_CUDA(cudaGraphUpload(benchmark_exec, stream));

  // sample warmup and benchmark windows
  Sampler sampler(0, std::chrono::microseconds(500));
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

  const double runtime_ms = double(ms) / benchmark_iters;
  const double runtime_us = runtime_ms * 1000.0;
  const double runtime_s = runtime_ms / 1000.0;
  const uint64_t flops = uint64_t(2) * M * N * K;
  const double tflops = (double(flops) / 1e12) / runtime_s;

  std::cout << "Average Runtime: " << runtime_us << " us" << std::endl;
  std::cout << "Average Throughput: " << tflops << " TFLOP/s" << std::endl;

  // verify results
  util::check_correctness<__nv_bfloat16>(d_ptrs[0], ref_ptr, size_d);
  std::cout << std::endl;
  
  // clean up
  CHECK_CUDA(cudaEventDestroy(start));
  CHECK_CUDA(cudaEventDestroy(stop));
  CHECK_CUDA(cudaGraphExecDestroy(warmup_exec));
  CHECK_CUDA(cudaGraphExecDestroy(benchmark_exec));
  CHECK_CUDA(cudaGraphDestroy(warmup_graph));
  CHECK_CUDA(cudaGraphDestroy(benchmark_graph));
  CHECK_CUDA(cudaStreamDestroy(stream));
  CHECK_CUDA(cudaFree(ref_ptr));
  for (int i = 0; i < buf_count; i++) {
    CHECK_CUDA(cudaFree(a_ptrs[i]));
    CHECK_CUDA(cudaFree(b_ptrs[i]));
    CHECK_CUDA(cudaFree(d_ptrs[i]));
  }
}

__host__
int main() {
  // BM, BN, BK, LOAD_TMA_K, STORE_TMA_K, TAIL_STORE_TMA_K, MMA_K, LOAD_PIPE_DEPTH, STORE_PIPE_DEPTH, TASK_MODE, GROUP_SIZE
  benchmark<config<128, 256, 64, 64, 32, 64, 16, 4, 2, 0, 0>>(1024, 1024, 1024);
  benchmark<config<128, 256, 64, 64, 32, 64, 16, 4, 2, 0, 0>>(2048, 2048, 2048);
  benchmark<config<128, 256, 64, 64, 32, 64, 16, 4, 2, 0, 0>>(4096, 4096, 4096);
  benchmark<config<128, 256, 64, 64, 32, 64, 16, 4, 2, 1, 4>>(8192, 8192, 8192);
  benchmark<config<128, 256, 64, 64, 32, 64, 16, 4, 2, 1, 8>>(16384, 16384, 16384);
}
