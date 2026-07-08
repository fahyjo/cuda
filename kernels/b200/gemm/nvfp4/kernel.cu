#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <chrono>
#include <iostream>
#include <thread>
#include "linalg.cuh"
#include "macros.cuh"
#include "sampler.cuh"
#include "quantize.cuh"
#include "util.cuh"

namespace linalg = bench::linalg;
namespace quantize = bench::quantize;
namespace util = bench::util;

static constexpr int WARP_SIZE = 32;
static constexpr int WARPGROUP_SIZE = WARP_SIZE * 4;
static constexpr int CTA_SIZE = WARP_SIZE * 8;
static constexpr int CLUSTER_SIZE = 2;
static constexpr int NUM_CLUSTERS = 74;


template<uint32_t _BM, uint32_t _BN, uint32_t _BK, uint32_t _LOAD_TMA_K, uint32_t _STORE_TMA_K, uint32_t _MMA_K, int _LOAD_PIPE_DEPTH, int _STORE_PIPE_DEPTH, uint32_t _TASK_MODE, uint32_t _GROUP_SIZE>
struct config {
  // output D tile dims
  static constexpr uint32_t BM = _BM;
  static constexpr uint32_t BN = _BN;
  static constexpr uint32_t BK = _BK;

  // tma swizzle dims
  static constexpr uint32_t LOAD_TMA_K = _LOAD_TMA_K;
  static constexpr uint32_t STORE_TMA_K = _STORE_TMA_K;

  // mma shared dim
  static constexpr uint32_t MMA_K = _MMA_K;

  // load pipe
  static constexpr int LOAD_PIPE_DEPTH = _LOAD_PIPE_DEPTH;
  static constexpr int LOAD_PIPE_MBARRIERS = _LOAD_PIPE_DEPTH * 3;

  static constexpr uint32_t A_PARTITION_SIZE = _BM * (_LOAD_TMA_K / 2);
  static constexpr uint32_t B_PARTITION_SIZE = (_BN / 2) * (_LOAD_TMA_K / 2);

  static constexpr uint32_t SFA_PARTITION_SIZE = _BM * (_LOAD_TMA_K / 16) * sizeof(__nv_fp8_e4m3);
  static constexpr uint32_t SFB_PARTITION_SIZE = (_BN / 2) * (_LOAD_TMA_K / 16) * sizeof(__nv_fp8_e4m3);
  static constexpr uint32_t SF_ATOM_SIZE = 32 * 16;

  static constexpr uint32_t LOAD_PIPE_BUFFER_SIZE = A_PARTITION_SIZE + B_PARTITION_SIZE + SFA_PARTITION_SIZE + 2 * SFB_PARTITION_SIZE;

  // compute pipe
  static constexpr int COMPUTE_PIPE_DEPTH = 1;
  static constexpr int COMPUTE_PIPE_MBARRIERS = COMPUTE_PIPE_DEPTH * 2;

  // store pipe
  static constexpr int STORE_PIPE_DEPTH = _STORE_PIPE_DEPTH;

  static constexpr uint32_t STORE_PIPE_BUFFER_SIZE = _BM * _STORE_TMA_K * sizeof(__nv_bfloat16);
  static constexpr uint32_t STORE_PIPE_BUFFER_WIDTH = _STORE_TMA_K * sizeof(__nv_bfloat16);

  // task id -> tile coordinate mapping
  static constexpr uint32_t TASK_MODE = _TASK_MODE;
  static constexpr uint32_t GROUP_SIZE = _GROUP_SIZE;
};

struct globals {
  CUtensorMap a_tmap;
  CUtensorMap b_tmap;
  CUtensorMap sfa_tmap;
  CUtensorMap sfb_tmap;
  CUtensorMap d_tmap;

  float gs_a;
  float gs_b;

  int M;
  int N;
  int K;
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
  uint32_t ticks = 0x989680;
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
std::pair<uint32_t, uint32_t> compute_task_coords_raster_order(uint32_t task_id, uint32_t grid_n) {
  // grid_n must be a power of 2
  const uint32_t shift  = __ffs(grid_n) - 1;
  const uint32_t task_m = task_id >> shift;
  const uint32_t task_n = task_id & (grid_n - 1);
  return {task_m, task_n};
}

template<uint32_t GROUP_SIZE>
__device__ __forceinline__
std::pair<uint32_t, uint32_t> compute_task_coords_cta_swizzle(uint32_t task_id, uint32_t grid_m) {
  const uint32_t tasks_per_group = grid_m * GROUP_SIZE;
  const uint32_t group_idx = task_id / tasks_per_group;
  const uint32_t local_group_idx = task_id % tasks_per_group;
  const uint32_t local_group_size = std::min(GROUP_SIZE, grid_m - (group_idx * GROUP_SIZE));
  const uint32_t task_row = local_group_idx / local_group_size;
  const uint32_t task_col = (group_idx * GROUP_SIZE) + (local_group_idx % local_group_size);
  const uint32_t task_m = group_idx % 2 == 0 ? task_row : grid_m - 1 - task_row;
  return {task_m, task_col};
}

__device__ __forceinline__
std::pair<uint32_t, uint32_t> compute_task_coords_z_order(uint32_t task_id) {
  uint32_t m = task_id;
  m &= 0x55555555;
  m = (m | (m >> 1)) & 0x33333333;
  m = (m | (m >> 2)) & 0x0f0f0f0f;
  m = (m | (m >> 4)) & 0x00ff00ff;
  m = (m | (m >> 8)) & 0x0000ffff;

  uint32_t n = task_id >> 1;
  n &= 0x55555555;
  n = (n | (n >> 1)) & 0x33333333;
  n = (n | (n >> 2)) & 0x0f0f0f0f;
  n = (n | (n >> 4)) & 0x00ff00ff;
  n = (n | (n >> 8)) & 0x0000ffff;

  return {m, n};
}

template<typename CONFIG>
__device__ __forceinline__
std::pair<uint32_t, uint32_t> compute_task_coords(uint32_t task_id, uint32_t grid_n) {
  if constexpr (CONFIG::TASK_MODE == 0) {
    return compute_task_coords_raster_order(task_id, grid_n);
  } else if constexpr (CONFIG::TASK_MODE == 1) {
    return compute_task_coords_cta_swizzle<CONFIG::GROUP_SIZE>(task_id, grid_n);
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
  constexpr uint64_t SBO = 8 * (TMA_K / 2);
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
__launch_bounds__(CTA_SIZE, 1)
__global__ void kernel(const __grid_constant__ globals g) {
  const int warpgroup_id = threadIdx.x / WARPGROUP_SIZE;
  const int warp_id = threadIdx.x / WARP_SIZE;
  const int lane_id = threadIdx.x % WARP_SIZE;

  const int problem_size = g.M * g.N;
  const int task_size = 2 * CONFIG::BM * CONFIG::BN;
  const int num_tasks = problem_size / task_size;

  const int grid_k = g.K / CONFIG::BK;

  uint32_t cluster_id;
  asm volatile("mov.u32 %0, %%clusterid.x;\n" : "=r"(cluster_id));

  uint32_t cta_rank;
  asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(cta_rank));

  // set up smem
  extern __shared__ __align__(1024) char __smem[];
  const uint32_t store_pipe_addr = static_cast<uint32_t>(__cvta_generic_to_shared(__smem));
  const uint32_t load_pipe_addr = store_pipe_addr + (CONFIG::STORE_PIPE_DEPTH * CONFIG::STORE_PIPE_BUFFER_SIZE);

  // set up mbarriers
  __shared__ __align__(8) uint64_t __mbars[CONFIG::LOAD_PIPE_MBARRIERS + CONFIG::COMPUTE_PIPE_MBARRIERS];
  const uint32_t load_pipe_mbar_addr = static_cast<uint32_t>(__cvta_generic_to_shared(__mbars));
  const uint32_t compute_pipe_mbar_addr = load_pipe_mbar_addr + (CONFIG::LOAD_PIPE_MBARRIERS * 8);

  // holds tmem addr
  __shared__ uint32_t tmem_addr[1];

  if (warp_id == 0 && elect_thread()) {
    // initialize load pipe mbarriers
    #pragma unroll
    for (int i = 0; i < CONFIG::LOAD_PIPE_DEPTH; i++) {
      // cta 0 and cta 1 scale load warps send tma completion signal to cta 0
      const uint32_t scale_tma_mbar_addr = load_pipe_mbar_addr + (i * 24);
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(scale_tma_mbar_addr), "r"(2));

      // cta 0 and cta 1 tile load warps send tma completion signal to cta 0
      const uint32_t tile_tma_mbar_addr = scale_tma_mbar_addr + 8;
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(tile_tma_mbar_addr), "r"(2));

      // cta 0 compute warp sends mma completion signal to both cta 0 and cta 1
      const uint32_t mma_mbar_addr = tile_tma_mbar_addr + 8;
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(mma_mbar_addr), "r"(1));
    }

    // initialize compute pipe mbarriers
    #pragma unroll
    for (int i = 0; i < CONFIG::COMPUTE_PIPE_DEPTH; i++) {
      // cta 0 compute warp sends compute completion signal to both cta 0 and cta 1
      const uint32_t compute_mbar_addr = compute_pipe_mbar_addr + (i * 16);
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(compute_mbar_addr), "r"(1));

      // cta 0 and cta 1 store warpgroups send store completion signal to cta 0
      const uint32_t store_mbar_addr = compute_mbar_addr + 8;
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(store_mbar_addr), "r"(2));
    }

    // guarantee mbarrier init visible to rest of threads in cluster via generic proxy
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");

    // guarantee mbarrier init visible to async proxy in cluster
    asm volatile("fence.proxy.async.shared::cluster;\n" ::: "memory");
  } else if (warp_id == 4) {
    // allocate tmem
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(tmem_addr));
    asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], %1;\n" :: "r"(addr), "r"(CONFIG::BN * 2));
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;\n");
  }

  // cluster sync
  asm volatile("barrier.cluster.arrive.relaxed.aligned;\n");
  asm volatile("barrier.cluster.wait.acquire.aligned;\n");

  // read tmem address
  const uint32_t t_addr = tmem_addr[0];

  if (warpgroup_id == 0) {
    // relinquish registers
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(96));

    if (warp_id == 0 && elect_thread()) {
      uint32_t bitfield = 0xFFFF0000;
      uint32_t buf_idx = 0;

      // create cache policy
      uint64_t cache_policy;
      constexpr float fraction = 1.0f;
      asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, %1;\n" : "=l"(cache_policy) : "f"(fraction));

      for (int task_id = cluster_id; task_id < num_tasks; task_id += NUM_CLUSTERS) {
        const auto [task_m, task_n] = compute_task_coords<CONFIG>(task_id, grid_k);
        const uint32_t offset_m = (task_m * 2 * CONFIG::BM) + (cta_rank * CONFIG::BM);
        const uint32_t offset_n = (task_n * CONFIG::BN) + (cta_rank * (CONFIG::BN / 2));

        for (int iter_k = 0; iter_k < grid_k; iter_k++) {
          // wait on mma mbarrier
          const uint32_t mma_mbar_addr = load_pipe_mbar_addr + (buf_idx * 24) + 16;
          mbarrier_try_wait(mma_mbar_addr, (bitfield >> 16) & 0x1);

          // cta 0 and cta 1 execute arrive / expect-tx operation on cta 0 tma mbarrier
          const uint32_t tma_mbar_addr = (load_pipe_mbar_addr + (buf_idx * 24) + 8) & 0xFEFFFFFF;
          asm volatile("mbarrier.arrive.expect_tx.relaxed.cta.shared::cluster.b64 _, [%0], %1;\n"
                      :: "r"(tma_mbar_addr), "r"(CONFIG::A_PARTITION_SIZE + CONFIG::B_PARTITION_SIZE) : "memory");

          // issue tmas
          // cta 0 and cta 1 execute complete-tx operation on cta 0 tma mbarrier
          const uint32_t a_partition_addr = load_pipe_addr + (buf_idx * CONFIG::LOAD_PIPE_BUFFER_SIZE);
          const uint32_t b_partition_addr = a_partition_addr + CONFIG::A_PARTITION_SIZE;
          asm volatile("cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint [%0], [%1, {%2, %3, %4}], [%5], %6;\n"
                      :: "r"(a_partition_addr), "l"((const void*)&g.a_tmap), "r"(0), "r"(offset_m), "r"(iter_k), "r"(tma_mbar_addr), "l"(cache_policy) : "memory");
          asm volatile("cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint [%0], [%1, {%2, %3, %4}], [%5], %6;\n"
                      :: "r"(b_partition_addr), "l"((const void*)&g.b_tmap), "r"(0), "r"(offset_n), "r"(iter_k), "r"(tma_mbar_addr), "l"(cache_policy) : "memory");

          // flip mma phase when cycle through buffers
          buf_idx = (buf_idx + 1) % CONFIG::LOAD_PIPE_DEPTH;
          if (buf_idx == 0) {
            bitfield ^= (0x1 << 16);
          }
        }
      }
    } else if (warp_id == 1 && elect_thread()) {
      uint32_t bitfield = 0xFFFF0000;
      uint32_t buf_idx = 0;

      // create cache policy
      uint64_t cache_policy;
      constexpr float fraction = 1.0f;
      asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, %1;\n" : "=l"(cache_policy) : "f"(fraction));

      for (int task_id = cluster_id; task_id < num_tasks; task_id += NUM_CLUSTERS) {
        const auto [task_m, task_n] = compute_task_coords<CONFIG>(task_id, grid_k);

        for (int iter_k = 0; iter_k < grid_k; iter_k++) {
          // wait on mma mbarrier
          const uint32_t mma_mbar_addr = load_pipe_mbar_addr + (buf_idx * 24) + 16;
          mbarrier_try_wait(mma_mbar_addr, (bitfield >> 16) & 0x1);

          // cta 0 and cta 1 execute arrive / expect-tx operation on cta 0 tma mbarrier
          const uint32_t tma_mbar_addr = (load_pipe_mbar_addr + (buf_idx * 24)) & 0xFEFFFFFF;
          asm volatile("mbarrier.arrive.expect_tx.relaxed.cta.shared::cluster.b64 _, [%0], %1;\n"
                      :: "r"(tma_mbar_addr), "r"(CONFIG::SFA_PARTITION_SIZE + 2 * CONFIG::SFB_PARTITION_SIZE) : "memory");

          // issue tmas
          // cta 0 and cta 1 execute complete-tx operation on cta 0 tma mbarrier
          constexpr uint16_t cta_mask = 0x0003;
          const uint32_t sfa_partition_addr = load_pipe_addr + (buf_idx * CONFIG::LOAD_PIPE_BUFFER_SIZE) + CONFIG::A_PARTITION_SIZE + CONFIG::B_PARTITION_SIZE;
          const uint32_t sfb_partition_addr = sfa_partition_addr + CONFIG::SFA_PARTITION_SIZE + cta_rank * (CONFIG::SFB_PARTITION_SIZE / 2);
          const uint32_t sfb2_partition_addr = sfb_partition_addr + CONFIG::SFB_PARTITION_SIZE;
          asm volatile("cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint [%0], [%1, {%2, %3, %4}], [%5], %6;\n"
                      :: "r"(sfa_partition_addr), "l"((const void*)&g.sfa_tmap), "r"(0), "r"(iter_k * 4), "r"(task_m * 2 + cta_rank), "r"(tma_mbar_addr), "l"(cache_policy) : "memory");
          asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster.cta_group::2.L2::cache_hint [%0], [%1, {%2, %3, %4}], [%5], %6, %7;\n"
                      :: "r"(sfb_partition_addr), "l"((const void*)&g.sfb_tmap), "r"(0), "r"((iter_k * 4) + (cta_rank * 2)), "r"(task_n * 2), "r"(tma_mbar_addr), "h"(cta_mask), "l"(cache_policy) : "memory");
          asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster.cta_group::2.L2::cache_hint [%0], [%1, {%2, %3, %4}], [%5], %6, %7;\n"
                      :: "r"(sfb2_partition_addr), "l"((const void*)&g.sfb_tmap), "r"(0), "r"((iter_k * 4) + (cta_rank * 2)), "r"(task_n * 2 + 1), "r"(tma_mbar_addr), "h"(cta_mask), "l"(cache_policy) : "memory");

          // flip mma phase when cycle through buffers
          buf_idx = (buf_idx + 1) % CONFIG::LOAD_PIPE_DEPTH;
          if (buf_idx == 0) {
            bitfield ^= (0x1 << 16);
          }
        }
      }
    } else if (cta_rank == 0 && warp_id == 2 && elect_thread()) {
      // instruction descriptor for .kind::mxf4nvf4
      const uint32_t i_desc = (1U << 7U)                         // A = NVFP4
                            | (1U << 10U)                        // B = NVFP4
                            | (CONFIG::BN >> 3U << 17U)          // N dim
                            | ((CONFIG::BM * 2) >> 7U << 27U);   // M dim
      uint32_t bitfield = 0xFFFF0000;
      uint32_t buf_idx = 0;

      for (int task_id = cluster_id; task_id < num_tasks; task_id += NUM_CLUSTERS) {
        // wait on store mbarrier
        const uint32_t store_mbar_addr = compute_pipe_mbar_addr + 8;
        mbarrier_try_wait(store_mbar_addr, (bitfield >> 16) & 0x1);
        bitfield ^= (0x1 << 16);

        for (int iter_k = 0; iter_k < grid_k; iter_k++) {
          // wait on scale tma mbarrier
          const uint32_t scale_tma_mbar_addr = load_pipe_mbar_addr + (buf_idx * 24);
          mbarrier_try_wait(scale_tma_mbar_addr, bitfield & 0x1);

          // issue mma
          const uint32_t a_partition_addr = load_pipe_addr + (buf_idx * CONFIG::LOAD_PIPE_BUFFER_SIZE);
          const uint32_t b_partition_addr = a_partition_addr + CONFIG::A_PARTITION_SIZE;
          const uint32_t sfa_partition_addr = b_partition_addr + CONFIG::B_PARTITION_SIZE;
          const uint32_t sfb_partition_addr = sfa_partition_addr + CONFIG::SFA_PARTITION_SIZE;
          const uint32_t sfb2_partition_addr = sfb_partition_addr + CONFIG::SFB_PARTITION_SIZE;

          #pragma unroll
          for (int iter_cp = 0; iter_cp < 4; iter_cp++) {
            uint64_t sfa_desc = make_sf_desc(sfa_partition_addr + (iter_cp * CONFIG::SF_ATOM_SIZE));
            uint32_t sfa_taddr = t_addr + CONFIG::BN + (iter_cp * 4);
            uint64_t sfb_desc = make_sf_desc(sfb_partition_addr + (iter_cp * CONFIG::SF_ATOM_SIZE));
            uint32_t sfb_taddr = t_addr + CONFIG::BN + 16 + iter_cp * 8;
            uint64_t sfb2_desc = make_sf_desc(sfb2_partition_addr + (iter_cp * CONFIG::SF_ATOM_SIZE));
            uint32_t sfb2_taddr = sfb_taddr + 4;
            asm volatile("tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;\n\t"
                        :: "r"(sfa_taddr), "l"(sfa_desc));
            asm volatile("tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;\n\t"
                        :: "r"(sfb_taddr), "l"(sfb_desc));
            asm volatile("tcgen05.cp.cta_group::2.32x128b.warpx4 [%0], %1;\n\t"
                        :: "r"(sfb2_taddr), "l"(sfb2_desc));
          }

          // wait on tile tma mbarrier
          const uint32_t tile_tma_mbar_addr = scale_tma_mbar_addr + 8;
          mbarrier_try_wait(tile_tma_mbar_addr, bitfield & 0x1);

          #pragma unroll
          for (int iter_mma = 0; iter_mma < 4; iter_mma++) {
            uint64_t a_desc = make_tile_desc<CONFIG::LOAD_TMA_K>(a_partition_addr + (iter_mma * CONFIG::MMA_K / 2));
            uint64_t b_desc = make_tile_desc<CONFIG::LOAD_TMA_K>(b_partition_addr + (iter_mma * CONFIG::MMA_K / 2));
            uint32_t sfa_taddr = t_addr + CONFIG::BN + iter_mma * 4;
            uint32_t sfb_taddr = t_addr + CONFIG::BN + 16 + iter_mma * 8;
            asm volatile(
              "{\n\t"
              ".reg .pred p;\n\t"
              "setp.ne.b32 p, %6, 0;\n\t"
              "tcgen05.mma.cta_group::2.kind::mxf4nvf4.block_scale.scale_vec::4X [%0], %1, %2, %3, [%4], [%5], p;\n\t"
              "}\n\t"
              :: "r"(t_addr), "l"(a_desc), "l"(b_desc), "r"(i_desc), "r"(sfa_taddr), "r"(sfb_taddr), "r"(iter_k | iter_mma)
            );
          }

          // commit mma
          // cta 0 executes mbarrier arrive operation on cta 0 and cta 1 mma mbarrier
          const uint32_t mma_mbar_addr = tile_tma_mbar_addr + 8;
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
      }
    }
  } else {
    // request registers
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(256));

    // create cache policy
    uint64_t cache_policy;
    constexpr float fraction = 1.0f;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, %1;\n" : "=l"(cache_policy) : "f"(fraction));

    const int store_warp_id = warp_id % 4;
    uint32_t bitfield = 0xFFFF0000;

    for (int task_id = cluster_id; task_id < num_tasks; task_id += NUM_CLUSTERS) {
      const auto [task_m, task_n] = compute_task_coords<CONFIG>(task_id, g.K / 256);
      const uint32_t offset_m = (task_m * 2 * CONFIG::BM) + (cta_rank * CONFIG::BM);
      const uint32_t offset_n = task_n * CONFIG::BN;

      // wait on compute mbarrier
      const uint32_t compute_mbar_addr = compute_pipe_mbar_addr;
      mbarrier_try_wait(compute_mbar_addr, bitfield & 0x1);
      bitfield ^= 0x1;

      // there is another task
      if (task_id + NUM_CLUSTERS < num_tasks) {
        uint32_t reg[128];

        // tmem -> rmem
        #pragma unroll
        for (int m = 0; m < 2; m++) {
          const uint32_t row = (cta_rank * 128) + (store_warp_id * 32) + (m * 16);

          #pragma unroll
          for (int n = 0; n < 2; n++) {
            const uint32_t col = n * 128;
            const uint32_t addr = t_addr + (row << 16) + col;

            float tmp[64];
            asm volatile("tcgen05.ld.sync.aligned.16x256b.x16.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, [%64];\n"
                        : "=f"(tmp[0]), "=f"(tmp[1]), "=f"(tmp[2]), "=f"(tmp[3]),
                          "=f"(tmp[4]), "=f"(tmp[5]), "=f"(tmp[6]), "=f"(tmp[7]),
                          "=f"(tmp[8]), "=f"(tmp[9]), "=f"(tmp[10]), "=f"(tmp[11]),
                          "=f"(tmp[12]), "=f"(tmp[13]), "=f"(tmp[14]), "=f"(tmp[15]),
                          "=f"(tmp[16]), "=f"(tmp[17]), "=f"(tmp[18]), "=f"(tmp[19]),
                          "=f"(tmp[20]), "=f"(tmp[21]), "=f"(tmp[22]), "=f"(tmp[23]),
                          "=f"(tmp[24]), "=f"(tmp[25]), "=f"(tmp[26]), "=f"(tmp[27]),
                          "=f"(tmp[28]), "=f"(tmp[29]), "=f"(tmp[30]), "=f"(tmp[31]),
                          "=f"(tmp[32]), "=f"(tmp[33]), "=f"(tmp[34]), "=f"(tmp[35]),
                          "=f"(tmp[36]), "=f"(tmp[37]), "=f"(tmp[38]), "=f"(tmp[39]),
                          "=f"(tmp[40]), "=f"(tmp[41]), "=f"(tmp[42]), "=f"(tmp[43]),
                          "=f"(tmp[44]), "=f"(tmp[45]), "=f"(tmp[46]), "=f"(tmp[47]),
                          "=f"(tmp[48]), "=f"(tmp[49]), "=f"(tmp[50]), "=f"(tmp[51]),
                          "=f"(tmp[52]), "=f"(tmp[53]), "=f"(tmp[54]), "=f"(tmp[55]),
                          "=f"(tmp[56]), "=f"(tmp[57]), "=f"(tmp[58]), "=f"(tmp[59]),
                          "=f"(tmp[60]), "=f"(tmp[61]), "=f"(tmp[62]), "=f"(tmp[63])
                        : "r"(addr));
            asm volatile("tcgen05.wait::ld.sync.aligned;\n");

            // fp32 -> bf16 + apply global scales
            #pragma unroll
            for (int i = 0; i < 32; i++) {
              float a = tmp[i * 2] * g.gs_a * g.gs_b;
              float b = tmp[i * 2 + 1] * g.gs_a * g.gs_b;
              nv_bfloat162 packed = __float22bfloat162_rn({a, b});
              reg[(m * 64) + (n * 32) + i] = *reinterpret_cast<uint32_t*>(&packed);
            }
          }
        }

        // guarantee tmem is completely drained before signaling that it is safe to accumulate into tmem
        asm volatile("bar.sync %0, %1;\n" :: "r"(1), "n"(WARPGROUP_SIZE) : "memory");

        // cta 0 and cta 1 execute mbarrier arrive operation on cta 0 store mbarrier
        if (store_warp_id == 0 && elect_thread()) {
          const uint32_t store_mbar_addr = (compute_mbar_addr + 8) & 0xFEFFFFFF;
          asm volatile("mbarrier.arrive.relaxed.cta.shared::cluster.b64 _, [%0];\n" :: "r"(store_mbar_addr) : "memory");
        }

        // rmem -> smem -> gmem
        uint32_t buf_idx = 0;
        for (int i = 0; i < CONFIG::BN / CONFIG::STORE_TMA_K; i++) {
          // wait until there is only one open, committed tma group
          asm volatile("cp.async.bulk.wait_group %0;\n" :: "n"(CONFIG::STORE_PIPE_DEPTH - 1) : "memory");
          asm volatile("bar.sync %0, %1;\n" :: "r"(1), "n"(WARPGROUP_SIZE) : "memory");

          const uint32_t store_buf_base_addr = store_pipe_addr + (buf_idx * CONFIG::STORE_PIPE_BUFFER_SIZE);
          const uint32_t warp_base_addr = store_buf_base_addr + (store_warp_id * 32 * CONFIG::STORE_PIPE_BUFFER_WIDTH);

          // rmem -> smem
          #pragma unroll
          for (int m = 0; m < 2; m++) {
            const uint32_t swizzle_base_addr = warp_base_addr + (m * 16 * CONFIG::STORE_PIPE_BUFFER_WIDTH) + (((lane_id % 16) / 8) * 8 * CONFIG::STORE_PIPE_BUFFER_WIDTH);
            const uint32_t row = lane_id % 8;
            
            #pragma unroll
            for (int n = 0; n < 4; n++) {
              const uint32_t col = (n * 2) + (lane_id / 16);
              const uint32_t swizzle_col = col ^ row;
              const uint32_t offset = row * CONFIG::STORE_PIPE_BUFFER_WIDTH + swizzle_col * 16;

              const uint32_t reg_idx = i * 16 + m * 64 + n * 4;
              asm volatile("stmatrix.sync.aligned.m8n8.x4.shared::cta.b16 [%0], {%1, %2, %3, %4};\n"
                          :: "r"(swizzle_base_addr + offset), "r"(reg[reg_idx]), "r"(reg[reg_idx + 1]), "r"(reg[reg_idx + 2]), "r"(reg[reg_idx + 3]) : "memory");
            }
          }

          // guarantee all stmatrix operations have been executed and are visible to every other thread in warpgroup
          asm volatile("bar.sync %0, %1;\n" :: "r"(1), "n"(WARPGROUP_SIZE) : "memory");

          // smem -> gmem
          if (store_warp_id == 0 && elect_thread()) {
            // guarantee all stmatrix operations are visible to async proxy
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");

            // issue tma
            asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group.L2::cache_hint [%0, {%1, %2}], [%3], %4;\n"
                        :: "l"((const void*)&g.d_tmap), "r"(offset_n + i * CONFIG::STORE_TMA_K), "r"(offset_m), "r"(store_buf_base_addr), "l"(cache_policy) : "memory");
            
            // commit tma
            asm volatile("cp.async.bulk.commit_group;\n");
          }

          // cycle through store pipe buffers
          buf_idx = (buf_idx + 1) % CONFIG::STORE_PIPE_DEPTH;
        }

        // wait for all committed tma groups to complete
        asm volatile("cp.async.bulk.wait_group %0;\n" :: "n"(0) : "memory");
        asm volatile("bar.sync %0, %1;\n" :: "r"(1), "n"(WARPGROUP_SIZE) : "memory");
      } else {
        uint32_t buf_idx = 0;
        for (int i = 0; i < CONFIG::BN / CONFIG::STORE_TMA_K; i++) {
          uint32_t reg[32];
          float tmp[64];

          // tmem -> rmem
          #pragma unroll
          for (int m = 0; m < 2; m++) {
            const uint32_t row = (cta_rank * 128) + (store_warp_id * 32) + (m * 16);
            const uint32_t col = i * CONFIG::STORE_TMA_K;
            const uint32_t addr = t_addr + (row << 16) + col;

            const uint32_t tmp_offset = m * (CONFIG::STORE_TMA_K / 2);
            asm volatile("tcgen05.ld.sync.aligned.16x256b.x8.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];\n"
                        : "=f"(tmp[tmp_offset + 0]), "=f"(tmp[tmp_offset + 1]), "=f"(tmp[tmp_offset + 2]), "=f"(tmp[tmp_offset + 3]),
                          "=f"(tmp[tmp_offset + 4]), "=f"(tmp[tmp_offset + 5]), "=f"(tmp[tmp_offset + 6]), "=f"(tmp[tmp_offset + 7]),
                          "=f"(tmp[tmp_offset + 8]), "=f"(tmp[tmp_offset + 9]), "=f"(tmp[tmp_offset + 10]), "=f"(tmp[tmp_offset + 11]),
                          "=f"(tmp[tmp_offset + 12]), "=f"(tmp[tmp_offset + 13]), "=f"(tmp[tmp_offset + 14]), "=f"(tmp[tmp_offset + 15]),
                          "=f"(tmp[tmp_offset + 16]), "=f"(tmp[tmp_offset + 17]), "=f"(tmp[tmp_offset + 18]), "=f"(tmp[tmp_offset + 19]),
                          "=f"(tmp[tmp_offset + 20]), "=f"(tmp[tmp_offset + 21]), "=f"(tmp[tmp_offset + 22]), "=f"(tmp[tmp_offset + 23]),
                          "=f"(tmp[tmp_offset + 24]), "=f"(tmp[tmp_offset + 25]), "=f"(tmp[tmp_offset + 26]), "=f"(tmp[tmp_offset + 27]),
                          "=f"(tmp[tmp_offset + 28]), "=f"(tmp[tmp_offset + 29]), "=f"(tmp[tmp_offset + 30]), "=f"(tmp[tmp_offset + 31])
                        : "r"(addr));
          }
          asm volatile("tcgen05.wait::ld.sync.aligned;\n");

          // f32 -> bf16 + apply global scale factors
          #pragma unroll
          for (int m = 0; m < 32; m++) {
            float a = tmp[m * 2] * g.gs_a * g.gs_b;
            float b = tmp[m * 2 + 1] * g.gs_a * g.gs_b;
            nv_bfloat162 packed = __float22bfloat162_rn({a, b});
            reg[m] = *reinterpret_cast<uint32_t*>(&packed);
          }

          const uint32_t store_buf_base_addr = store_pipe_addr + (buf_idx * CONFIG::STORE_PIPE_BUFFER_SIZE);
          const uint32_t warp_base_addr = store_buf_base_addr + (store_warp_id * 32 * CONFIG::STORE_PIPE_BUFFER_WIDTH);

          // rmem -> smem
          #pragma unroll
          for (int m = 0; m < 2; m++) {
            const uint32_t swizzle_base_addr = warp_base_addr + (m * 16 * CONFIG::STORE_PIPE_BUFFER_WIDTH) + (((lane_id % 16) / 8) * 8 * CONFIG::STORE_PIPE_BUFFER_WIDTH);
            const uint32_t row = lane_id % 8;

            #pragma unroll
            for (int n = 0; n < 4; n++) {
              const uint32_t col = (n * 2) + (lane_id / 16);
              const uint32_t swizzle_col = col ^ row;
              const uint32_t offset = row * CONFIG::STORE_PIPE_BUFFER_WIDTH + swizzle_col * 16;

              const uint32_t reg_idx = m * 16 + n * 4;
              asm volatile("stmatrix.sync.aligned.m8n8.x4.shared::cta.b16 [%0], {%1, %2, %3, %4};\n"
                          :: "r"(swizzle_base_addr + offset), "r"(reg[reg_idx]), "r"(reg[reg_idx + 1]), "r"(reg[reg_idx + 2]), "r"(reg[reg_idx + 3]) : "memory");
            }
          }

          // guarantee all stmatrix operations have been executed and are visible to every other thread in warpgroup
          asm volatile("bar.sync %0, %1;\n" :: "r"(1), "n"(WARPGROUP_SIZE) : "memory");

          // smem -> gmem
          if (store_warp_id == 0 && elect_thread()) {
            // guarantee all stmatrix operations are visible to async proxy
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");

            // issue tma
            asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group.L2::cache_hint [%0, {%1, %2}], [%3], %4;\n"
                        :: "l"((const void*)&g.d_tmap), "r"(offset_n + i * CONFIG::STORE_TMA_K), "r"(offset_m), "r"(store_buf_base_addr), "l"(cache_policy) : "memory");

            // commit tma
            asm volatile("cp.async.bulk.commit_group;\n");
          }

          // cycle through store pipe buffers
          buf_idx += 1;
        }

        // deallocate tmem
        if (warp_id == 4) {
          asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, %1;\n" :: "r"(t_addr), "r"(CONFIG::BN * 2));
        }

        // wait for all committed tma groups to complete
        asm volatile("cp.async.bulk.wait_group %0;\n" :: "n"(0) : "memory");
        asm volatile("bar.sync %0, %1;\n" :: "r"(1), "n"(WARPGROUP_SIZE) : "memory");

        break;
      }
    }
  }
}

template<typename CONFIG>
__host__ void init_3d_tensor_map(CUtensorMap* tmap, __nv_fp4x2_e2m1* ptr, uint64_t global_height, uint64_t global_width, uint32_t box_height) {
  constexpr uint32_t tensor_rank = 3;

  const uint64_t global_dim[tensor_rank] = {CONFIG::LOAD_TMA_K / 2, global_height, global_width / CONFIG::LOAD_TMA_K};
  const uint64_t global_strides[tensor_rank-1] = {global_width / 2, CONFIG::LOAD_TMA_K / 2};

  const uint32_t box_dim[tensor_rank] = {CONFIG::LOAD_TMA_K / 2, box_height, 1};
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
    CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B,
    CUtensorMapL2promotion_enum::CU_TENSOR_MAP_L2_PROMOTION_NONE,
    CUtensorMapFloatOOBfill_enum::CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE
  ));
}

template<uint32_t TMA_K>
__host__ void init_2d_tensor_map(CUtensorMap* tmap, __nv_bfloat16* ptr, uint64_t global_height, uint64_t global_width, uint32_t box_height) {
  constexpr uint32_t tensor_rank = 2;

  const uint64_t global_dim[tensor_rank] = {global_width, global_height};
  const uint64_t global_strides[tensor_rank-1] = {global_width * sizeof(__nv_bfloat16)};

  const uint32_t box_dim[tensor_rank] = {TMA_K, box_height};
  const uint32_t element_strides[tensor_rank] = {1, 1};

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
    CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B,
    CUtensorMapL2promotion_enum::CU_TENSOR_MAP_L2_PROMOTION_NONE,
    CUtensorMapFloatOOBfill_enum::CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE
  ));
}

__host__ void init_sf_tensor_map(CUtensorMap* tmap, __nv_fp8_e4m3* ptr, uint64_t M, uint64_t K, uint32_t num_atoms) {
  constexpr uint32_t tensor_rank = 3;

  const uint64_t global_dim[tensor_rank] = {256, K/64, M/128};
  const uint64_t global_strides[tensor_rank-1] = {512, (K/64)*512};

  const uint32_t box_dim[tensor_rank] = {256, num_atoms, 1};
  const uint32_t element_strides[tensor_rank] = {1, 1, 1};

  CHECK_CU(cuTensorMapEncodeTiled(
    tmap,
    CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_FLOAT16,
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

template<typename CONFIG, bool NCU>
__host__ void benchmark(int M, int N, int K) {
  std::cout << "Shape: " << M << " * " << N << " * " << K << std::endl;

  // cooldown between benchmarks
  std::this_thread::sleep_for(std::chrono::milliseconds(500));

  // l2 cache eviction - multiple buffer groups
  int l2_cache_size;
  CHECK_CUDA(cudaDeviceGetAttribute(&l2_cache_size, cudaDevAttrL2CacheSize, 0));
  const size_t cache_footprint = (((size_t(M) + size_t(N)) * K) >> 1)
                               + ((size_t(M) + size_t(N)) * (K / quantize::nvfp4::BLOCK) * sizeof(__nv_fp8_e4m3))
                               + (size_t(M) * N * sizeof(__nv_bfloat16));
  const size_t min_cache_footprint = size_t(l2_cache_size) * 3;
  const int buf_count = (cache_footprint > min_cache_footprint) ? 1 : int(min_cache_footprint / cache_footprint) + 1;

  // allocate device memory
  std::vector<float*> a_f32_ptrs(buf_count);
  std::vector<float*> b_f32_ptrs(buf_count);
  std::vector<__nv_fp4x2_e2m1*> a_nvfp4_ptrs(buf_count);
  std::vector<__nv_fp4x2_e2m1*> b_nvfp4_ptrs(buf_count);
  std::vector<__nv_fp8_e4m3*> sfa_ptrs(buf_count);
  std::vector<__nv_fp8_e4m3*> sfb_ptrs(buf_count);
  std::vector<__nv_bfloat16*> d_ptrs(buf_count);
  __nv_bfloat16* ref_ptr;

  size_t size_a = size_t(M) * K;
  size_t size_b = size_t(N) * K;
  size_t size_d = size_t(M) * N;
  size_t size_sfa = size_t(M) * (K / quantize::nvfp4::BLOCK);
  size_t size_sfb = size_t(N) * (K / quantize::nvfp4::BLOCK);
  for (int i = 0; i < buf_count; i++) {
    CHECK_CUDA(cudaMalloc(&a_f32_ptrs[i], size_a * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&b_f32_ptrs[i], size_b * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&a_nvfp4_ptrs[i], size_a >> 1));
    CHECK_CUDA(cudaMalloc(&b_nvfp4_ptrs[i], size_b >> 1));
    CHECK_CUDA(cudaMalloc(&sfa_ptrs[i], size_sfa * sizeof(__nv_fp8_e4m3)));
    CHECK_CUDA(cudaMalloc(&sfb_ptrs[i], size_sfb * sizeof(__nv_fp8_e4m3)));
    CHECK_CUDA(cudaMalloc(&d_ptrs[i], size_d * sizeof(__nv_bfloat16)));
  }
  CHECK_CUDA(cudaMalloc(&ref_ptr, size_d * sizeof(__nv_bfloat16)));
  std::cout << "Allocated device memory" << std::endl;

  // initialize device memory with random values
  uint64_t seed = 2024;
  for (int i = 0; i < buf_count; i++) {
    util::fill<float, util::FillMode::UNIFORM>(a_f32_ptrs[i], size_a, seed + i * 100, -1.0f, 1.0f);
    util::fill<float, util::FillMode::UNIFORM>(b_f32_ptrs[i], size_b, seed + i * 100 + 1, -1.0f, 1.0f);
    util::fill<__nv_fp4x2_e2m1, util::FillMode::CONSTANT>(a_nvfp4_ptrs[i], size_a >> 1, 0.0f);
    util::fill<__nv_fp4x2_e2m1, util::FillMode::CONSTANT>(b_nvfp4_ptrs[i], size_b >> 1, 0.0f);
    util::fill<__nv_fp8_e4m3, util::FillMode::CONSTANT>(sfa_ptrs[i], size_sfa, 0.0f);
    util::fill<__nv_fp8_e4m3, util::FillMode::CONSTANT>(sfb_ptrs[i], size_sfb, 0.0f);
    util::fill<__nv_bfloat16, util::FillMode::CONSTANT>(d_ptrs[i], size_d, 0.0f);
  }
  util::fill<__nv_bfloat16, util::FillMode::CONSTANT>(ref_ptr, size_d, 0.0f);
  CHECK_CUDA(cudaDeviceSynchronize());
  std::cout << "Initialized device memory" << std::endl;

  // quantize inputs
  std::vector<float> gs_a(buf_count);
  std::vector<float> gs_b(buf_count);
  for (int i = 0; i < buf_count; i++) {
    gs_a[i] = quantize::nvfp4::quantize(a_f32_ptrs[i], M, K, a_nvfp4_ptrs[i], sfa_ptrs[i]);
    gs_b[i] = quantize::nvfp4::quantize(b_f32_ptrs[i], N, K, b_nvfp4_ptrs[i], sfb_ptrs[i]);
  }
  CHECK_CUDA(cudaDeviceSynchronize());
  std::cout << "Quantized inputs" << std::endl;

  // compute reference GEMM on device
  linalg::nvfp4::reference_gemm(a_nvfp4_ptrs[0], b_nvfp4_ptrs[0], sfa_ptrs[0], sfb_ptrs[0], ref_ptr, M, N, K, gs_a[0], gs_b[0]);
  CHECK_CUDA(cudaDeviceSynchronize());
  std::cout << "Computed reference GEMM on device" << std::endl;

  // prepare kernel inputs
  std::vector<CUtensorMap> a_tmaps;
  std::vector<CUtensorMap> b_tmaps;
  std::vector<CUtensorMap> sfa_tmaps;
  std::vector<CUtensorMap> sfb_tmaps;
  std::vector<CUtensorMap> d_tmaps;
  for (int i = 0; i < buf_count; i++) {
    CUtensorMap a_tmap;
    init_3d_tensor_map<CONFIG>(&a_tmap, a_nvfp4_ptrs[i], M, K, CONFIG::BM);
    a_tmaps.push_back(a_tmap);

    CUtensorMap b_tmap;
    init_3d_tensor_map<CONFIG>(&b_tmap, b_nvfp4_ptrs[i], N, K, CONFIG::BN / 2);
    b_tmaps.push_back(b_tmap);

    CUtensorMap sfa_tmap;
    init_sf_tensor_map(&sfa_tmap, sfa_ptrs[i], M, K, 4);
    sfa_tmaps.push_back(sfa_tmap);

    CUtensorMap sfb_tmap;
    init_sf_tensor_map(&sfb_tmap, sfb_ptrs[i], N, K, 2);
    sfb_tmaps.push_back(sfb_tmap);

    CUtensorMap d_tmap;
    init_2d_tensor_map<CONFIG::STORE_TMA_K>(&d_tmap, d_ptrs[i], M, N, CONFIG::BM);
    d_tmaps.push_back(d_tmap);
  }

  std::vector<globals> g;
  for (int i = 0; i < buf_count; i++) {
      g.push_back(globals{a_tmaps[i], b_tmaps[i], sfa_tmaps[i], sfb_tmaps[i], d_tmaps[i], gs_a[i], gs_b[i], M, N, K });
  }

  // set kernel attributes
  constexpr size_t smem_size = CONFIG::LOAD_PIPE_DEPTH * CONFIG::LOAD_PIPE_BUFFER_SIZE + CONFIG::STORE_PIPE_DEPTH * CONFIG::STORE_PIPE_BUFFER_SIZE;
  CHECK_CUDA(cudaFuncSetAttribute(kernel<CONFIG>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size));

  // create cuda stream
  cudaStream_t stream;
  CHECK_CUDA(cudaStreamCreate(&stream));

  // prepare kernel launch config
  const int problem_size = M * N;
  const int task_size = 2 * CONFIG::BM * CONFIG::BN;
  const int num_tasks = problem_size / task_size;
  const int num_clusters = std::min(num_tasks, NUM_CLUSTERS);
  dim3 grid(num_clusters * CLUSTER_SIZE);
  dim3 block(CTA_SIZE);
  util::LaunchConfig launch_config(grid, block, smem_size, stream, CLUSTER_SIZE, CLUSTER_SIZE);

  // iters
  constexpr int warmup_iters = NCU ? 0 : 10;
  constexpr int benchmark_iters = NCU ? 1 : 100;

  // sample warmup and benchmark windows
  Sampler sampler(0, std::chrono::microseconds(500));

  // warmup
  if constexpr (!NCU) sampler.start();
  for (int i = 0; i < warmup_iters; i++) {
    int idx = i % buf_count;
    cudaLaunchKernelEx(launch_config, kernel<CONFIG>, g[idx]);
  }
  if constexpr (!NCU) {
    sampler.stop();
    sampler.report("[warmup]");
  }

  // benchmark
  cudaEvent_t start, stop;
  CHECK_CUDA(cudaEventCreate(&start));
  CHECK_CUDA(cudaEventCreate(&stop));

  if constexpr (!NCU) sampler.start();
  CHECK_CUDA(cudaEventRecord(start, stream));
  for (int i = 0; i < benchmark_iters; i++) {
    int idx = i % buf_count;
    cudaLaunchKernelEx(launch_config, kernel<CONFIG>, g[idx]);
  }
  CHECK_CUDA(cudaEventRecord(stop, stream));
  CHECK_CUDA(cudaStreamSynchronize(stream));
  if constexpr (!NCU) {
    sampler.stop();
    sampler.report("[benchmark]");
  }

  // calculate runtime and throughput
  float ms = 0;
  CHECK_CUDA(cudaEventElapsedTime(&ms, start, stop));

  double runtime_ms = static_cast<double>(ms) / benchmark_iters;
  double runtime_us = runtime_ms * 1000.0;
  double runtime_s = runtime_ms / 1000.0;
  int64_t flops = int64_t(2) * M * N * K;
  double tflops = (double(flops) / 1e12) / runtime_s;

  std::cout << "Average Runtime: " << runtime_us << " us" << std::endl;
  std::cout << "Average Throughput: " << tflops << " TFLOPs" << std::endl;

  // verify results
  util::check_correctness(d_ptrs[0], ref_ptr, size_d);

  // clean up
  CHECK_CUDA(cudaEventDestroy(start));
  CHECK_CUDA(cudaEventDestroy(stop));
  CHECK_CUDA(cudaStreamDestroy(stream));
  CHECK_CUDA(cudaFree(ref_ptr));
  for (int i = 0; i < buf_count; i++) {
    CHECK_CUDA(cudaFree(a_f32_ptrs[i]));
    CHECK_CUDA(cudaFree(b_f32_ptrs[i]));
    CHECK_CUDA(cudaFree(a_nvfp4_ptrs[i]));
    CHECK_CUDA(cudaFree(b_nvfp4_ptrs[i]));
    CHECK_CUDA(cudaFree(sfa_ptrs[i]));
    CHECK_CUDA(cudaFree(sfb_ptrs[i]));
    CHECK_CUDA(cudaFree(d_ptrs[i]));
  }
}

__host__
int main() {
  constexpr bool ncu = false;

  // BM, BN, BK, LOAD_TMA_K, STORE_TMA_K, MMA_K, LOAD_PIPE_DEPTH, STORE_PIPE_DEPTH, 
  benchmark<config<128, 256, 256, 256, 64, 64, 5, 2, 0, 0>, ncu>(1024, 1024, 1024);
  benchmark<config<128, 256, 256, 256, 64, 64, 5, 2, 0, 0>, ncu>(2048, 2048, 2048);
  benchmark<config<128, 256, 256, 256, 64, 64, 5, 2, 1, 8>, ncu>(4096, 4096, 4096);
  benchmark<config<128, 256, 256, 256, 64, 64, 5, 2, 1, 16>, ncu>(8192, 8192, 8192);
  benchmark<config<128, 256, 256, 256, 64, 64, 5, 2, 1, 16>, ncu>(16384, 16384, 16384);
}
