#include <cuda.h>
#include <cuda_bf16.h>
#include "../common.cuh"
#include "macros.cuh"
#include "util.cuh"

namespace util = bench::util;

namespace tasks::gate_up_scale_swiglu {

template<uint32_t _LOAD_PIPE_MBAR_OFFSET, uint32_t _MBAR_OFFSET, uint32_t _TASK_MODE, uint32_t _GROUP_SIZE>
struct config {
  // rms norm config
  static constexpr float NORM_EPS = 1e-6f;

  // column tile width of the tile-local, row-wise squared sums (out output tile width)
  static constexpr uint32_t SS_BN = 256;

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
  static constexpr uint32_t LOAD_PIPE_MBAR_OFFSET = _LOAD_PIPE_MBAR_OFFSET;

  static constexpr uint32_t A_PARTITION_SIZE = BM * LOAD_TMA_K * sizeof(__nv_bfloat16);
  static constexpr uint32_t B_PARTITION_SIZE = (BN >> 1) * LOAD_TMA_K * sizeof(__nv_bfloat16);
  static constexpr uint32_t LOAD_PIPE_BUFFER_SIZE = A_PARTITION_SIZE + 2 * B_PARTITION_SIZE;

  // compute pipe
  static constexpr uint32_t COMPUTE_PIPE_DEPTH = 1;
  static constexpr uint32_t GATE_BUF_OFFSET = 0;
  static constexpr uint32_t VALUE_BUF_OFFSET = 256;

  static constexpr uint32_t COMPUTE_PIPE_MBARS = COMPUTE_PIPE_DEPTH * 2;
  static constexpr uint32_t COMPUTE_PIPE_MBAR_OFFSET = _MBAR_OFFSET;

  // store pipe
  static constexpr uint32_t STORE_PIPE_DEPTH = 2;
  static constexpr uint32_t STORE_PIPE_OFFSET = LOAD_PIPE_OFFSET + (LOAD_PIPE_DEPTH * LOAD_PIPE_BUFFER_SIZE);

  static constexpr uint32_t STORE_STAGES = (BN >> 1) / STORE_TMA_K;
  static constexpr uint32_t STORE_PIPE_BUFFER_SIZE = BM * STORE_TMA_K * sizeof(__nv_bfloat16);
  static constexpr uint32_t STORE_PIPE_BUFFER_WIDTH = STORE_TMA_K * sizeof(__nv_bfloat16);

  static constexpr uint32_t STORE_WARPGROUPS = 2;

  // store warpgroup 0 / 1 barriers
  static constexpr uint32_t STORE_BARRIER_0 = 1;
  static constexpr uint32_t STORE_BARRIER_1 = 2;

  // task id -> tile coordinate mapping
  static constexpr uint32_t TASK_SIZE = 2 * BM * BN;
  static constexpr uint32_t TASK_MODE = _TASK_MODE;
  static constexpr uint32_t GROUP_SIZE = _GROUP_SIZE;

  // local totals
  static constexpr uint32_t MBARS = COMPUTE_PIPE_MBARS;
};

struct globals {
  const CUtensorMap x_tmap;
  const CUtensorMap wg_tmap;
  const CUtensorMap wu_tmap;
  const CUtensorMap z_tmap;

  const uint32_t T;
  const uint32_t d_model;
  const uint32_t d_mlp;

  float const* ss_ptr;
  float* row_scale_ptr;
  uint32_t* row_scale_flag_ptr;
};

template<typename CONFIG>
__device__ __forceinline__
void mbarrier_init(const uint32_t __mbar_base_addr) {
  const uint32_t compute_pipe_mbar_addr = __mbar_base_addr + CONFIG::COMPUTE_PIPE_MBAR_OFFSET;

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
}

template<typename CONFIG>
__device__ __forceinline__
void load_warp(const globals &g,
               const uint32_t __smem_base_addr, const uint32_t __mbar_base_addr,
               const uint32_t cluster_id, const uint32_t cta_rank,
               uint32_t &global_bitfield, uint32_t &global_buf_idx) {
  const uint32_t grid_m = g.T / CONFIG::BM;
  const uint32_t grid_n = g.d_mlp / CONFIG::BN;
  const uint32_t grid_k = g.d_model / CONFIG::BK;

  const uint32_t problem_size = g.T * g.d_mlp;
  const uint32_t num_tasks = problem_size / CONFIG::TASK_SIZE;

  const uint32_t load_pipe_addr = __smem_base_addr + CONFIG::LOAD_PIPE_OFFSET;
  const uint32_t load_pipe_mbar_addr = __mbar_base_addr + CONFIG::LOAD_PIPE_MBAR_OFFSET;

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
      const uint32_t mma_mbar_addr = load_pipe_mbar_addr + (global_buf_idx * 16) + 8;
      mbarrier_try_wait(mma_mbar_addr, (global_bitfield >> 16) & 0x1);

      // cta 0 and cta 1 execute arrive / expect-tx operation on cta 0 tma mbarrier
      const uint32_t tma_mbar_addr = (load_pipe_mbar_addr + (global_buf_idx * 16)) & 0xFEFFFFFF;
      asm volatile("mbarrier.arrive.expect_tx.relaxed.cta.shared::cluster.b64 _, [%0], %1;\n"
                  :: "r"(tma_mbar_addr), "n"(CONFIG::LOAD_PIPE_BUFFER_SIZE) : "memory");

      // issue tmas
      // cta 0 and cta 1 execute complete-tx operation on cta 0 tma mbarrier
      const uint32_t a_partition_addr = load_pipe_addr + (global_buf_idx * CONFIG::LOAD_PIPE_BUFFER_SIZE);
      const uint32_t b1_partition_addr = a_partition_addr + CONFIG::A_PARTITION_SIZE;
      const uint32_t b2_partition_addr = b1_partition_addr + CONFIG::B_PARTITION_SIZE;
      asm volatile("cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint [%0], [%1, {%2, %3, %4}], [%5], %6;\n"
                  :: "r"(a_partition_addr), "l"((const void*)&g.x_tmap), "n"(0), "r"(offset_m), "r"(iter_k), "r"(tma_mbar_addr), "l"(cache_policy) : "memory");
      asm volatile("cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint [%0], [%1, {%2, %3, %4}], [%5], %6;\n"
                  :: "r"(b1_partition_addr), "l"((const void*)&g.wg_tmap), "n"(0), "r"(offset_n), "r"(iter_k), "r"(tma_mbar_addr), "l"(cache_policy) : "memory");
      asm volatile("cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint [%0], [%1, {%2, %3, %4}], [%5], %6;\n"
                  :: "r"(b2_partition_addr), "l"((const void*)&g.wu_tmap), "n"(0), "r"(offset_n), "r"(iter_k), "r"(tma_mbar_addr), "l"(cache_policy) : "memory");

      // flip mma phase when cycle through buffers
      global_buf_idx = (global_buf_idx + 1) % CONFIG::LOAD_PIPE_DEPTH;
      if (global_buf_idx == 0) {
        global_bitfield ^= (0x1 << 16);
      }
    }
  }
}

template<typename CONFIG>
__device__ __forceinline__
void compute_warp(const globals &g,
                  const uint32_t warp_id,
                  const uint32_t __smem_base_addr, const uint32_t __mbar_base_addr, const uint32_t __tmem_base_addr,
                  const uint32_t cluster_id,
                  uint32_t &global_bitfield, uint32_t &global_buf_idx) {
  const uint32_t grid_k = g.d_model / CONFIG::BK;

  const uint32_t problem_size = g.T * g.d_mlp;
  const uint32_t num_tasks = problem_size / CONFIG::TASK_SIZE;

  const uint32_t load_pipe_addr = __smem_base_addr + CONFIG::LOAD_PIPE_OFFSET;
  const uint32_t load_pipe_mbar_addr = __mbar_base_addr + CONFIG::LOAD_PIPE_MBAR_OFFSET;

  const uint32_t compute_warp_id = warp_id - 2;
  const uint32_t compute_pipe_addr = __tmem_base_addr + (compute_warp_id * CONFIG::BN);
  const uint32_t compute_pipe_mbar_addr = __mbar_base_addr + CONFIG::COMPUTE_PIPE_MBAR_OFFSET;

  uint32_t bitfield = 0xFFFF0000;

  for (int task_id = cluster_id; task_id < num_tasks; task_id += NUM_CLUSTERS) {
    // wait on store mbarrier
    const uint32_t store_mbar_addr = compute_pipe_mbar_addr + 8;
    mbarrier_try_wait(store_mbar_addr, (bitfield >> 16) & 0x1);

    // guarantee all subsequent tcgen05.mma operations are ordered after all prior tcgen05.ld operations
    asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

    for (int iter_k = 0; iter_k < grid_k; iter_k++) {
      // wait on tma mbarrier
      const uint32_t tma_mbar_addr = load_pipe_mbar_addr + (global_buf_idx * 16);
      mbarrier_try_wait(tma_mbar_addr, global_bitfield & 0x1);

      // issue mma
      const uint32_t a_partition_addr = load_pipe_addr + (global_buf_idx * CONFIG::LOAD_PIPE_BUFFER_SIZE);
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
      global_buf_idx = (global_buf_idx + 1) % CONFIG::LOAD_PIPE_DEPTH;
      if (global_buf_idx == 0) {
        global_bitfield ^= 0x1;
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

template<typename CONFIG>
__device__ __forceinline__
void row_scale_warp(const globals &g,
                    const uint32_t warp_id,
                    const uint32_t cluster_id,
                    const uint32_t epoch) {
  uint32_t lane_id;
  asm volatile("mov.u32 %0, %%laneid;\n" : "=r"(lane_id));

  const uint32_t row_scale_warp_id = warp_id - 2;

  const uint32_t grid_m = g.T / CONFIG::BM;
  const uint32_t grid_n = g.d_model / CONFIG::SS_BN;

  const uint64_t ss_base_addr = static_cast<uint64_t>(__cvta_generic_to_global(g.ss_ptr));
  const uint64_t row_scale_base_addr = static_cast<uint64_t>(__cvta_generic_to_global(g.row_scale_ptr));
  const uint64_t row_scale_flag_base_addr = static_cast<uint64_t>(__cvta_generic_to_global(g.row_scale_flag_ptr));

  const float inv_d_model = __frcp_rn(static_cast<float>(g.d_model));

  for (int task_id = cluster_id; task_id < (grid_m >> 1); task_id += NUM_CLUSTERS) {
    const uint32_t offset_m = (task_id * 2 * CONFIG::BM) + (row_scale_warp_id * CONFIG::BM);
    const uint64_t ss_addr = ss_base_addr + (((offset_m * grid_n) + (lane_id * 4)) * sizeof(float));

    // reduce tile-local, row-wise squared sums (gmem -> rmem)
    float ss[4] = {0};
    #pragma unroll 1
    for (int iter_n = 0; iter_n < grid_n; iter_n++) {
      float partial[4];
      asm volatile("ld.global.v4.f32 {%0, %1, %2, %3}, [%4];\n"
                  : "=f"(partial[0]), "=f"(partial[1]), "=f"(partial[2]), "=f"(partial[3])
                  : "l"(ss_addr + (iter_n * CONFIG::BM * sizeof(float))) : "memory");
      add2(ss[0], ss[1], ss[0], ss[1], partial[0], partial[1]);
      add2(ss[2], ss[3], ss[2], ss[3], partial[2], partial[3]);
    }

    // compute row scale
    float row_scale[4];
    #pragma unroll
    for (int i = 0; i < 4; i++) {
      row_scale[i] = rsqrtf(fmaf(ss[i], inv_d_model, CONFIG::NORM_EPS));
    }

    // store row scale (rmem -> gmem)
    const uint64_t row_scale_addr = row_scale_base_addr + ((offset_m + (lane_id * 4)) * sizeof(float));
    asm volatile("st.global.v4.f32 [%0], {%1, %2, %3, %4};\n"
                :: "l"(row_scale_addr), "f"(row_scale[0]), "f"(row_scale[1]), "f"(row_scale[2]), "f"(row_scale[3]) : "memory");

    // order all prior generic proxy writes before all subsequent generic proxy writes
    asm volatile("bar.warp.sync %0;\n" :: "n"(0xFFFFFFFF) : "memory");

    // cta 1 warp 2 and warp 3 increment the cluster task's row scale flag
    if (elect_thread()) {
      const uint64_t row_scale_flag_addr = row_scale_flag_base_addr + (task_id * sizeof(uint32_t));
      asm volatile("red.release.gpu.global.add.u32 [%0], %1;\n" :: "l"(row_scale_flag_addr), "n"(1u) : "memory");
    }
  }
}

template<typename CONFIG>
__device__ __forceinline__
void store_warpgroup(const globals &g,
                     const uint32_t warpgroup_id, const uint32_t warp_id,
                     const uint32_t __smem_base_addr, const uint32_t __mbar_base_addr, const uint32_t __tmem_base_addr,
                     const uint32_t cluster_id, const uint32_t cta_rank, const uint32_t lane_id,
                     const uint32_t epoch) {
  const uint32_t store_warpgroup_id = warpgroup_id - 1;
  const uint32_t store_warp_id = warp_id % 4;
  const uint32_t store_lane_id = (store_warp_id * WARP_SIZE) + lane_id;
  const uint32_t store_barrier = (store_warpgroup_id == 0) ? CONFIG::STORE_BARRIER_0 : CONFIG::STORE_BARRIER_1;

  const uint32_t grid_m = g.T / CONFIG::BM;
  const uint32_t grid_n = g.d_mlp / CONFIG::BN;

  const uint32_t problem_size = g.T * g.d_mlp;
  const uint32_t num_tasks = problem_size / CONFIG::TASK_SIZE;

  const uint64_t row_scale_base_addr = static_cast<uint64_t>(__cvta_generic_to_global(g.row_scale_ptr));
  const uint64_t row_scale_flag_base_addr = static_cast<uint64_t>(__cvta_generic_to_global(g.row_scale_flag_ptr));

  const uint32_t gate_buf_addr = __tmem_base_addr + CONFIG::GATE_BUF_OFFSET + (((cta_rank * 128) + (store_warp_id * 32)) << 16) + (store_warpgroup_id * (CONFIG::BN >> 1));
  const uint32_t value_buf_addr = __tmem_base_addr + CONFIG::VALUE_BUF_OFFSET + (((cta_rank * 128) + (store_warp_id * 32)) << 16) + (store_warpgroup_id * (CONFIG::BN >> 1));
  const uint32_t store_pipe_addr = __smem_base_addr + CONFIG::STORE_PIPE_OFFSET + (store_warpgroup_id * CONFIG::STORE_PIPE_DEPTH * CONFIG::STORE_PIPE_BUFFER_SIZE);

  const uint32_t compute_pipe_mbar_addr = __mbar_base_addr + CONFIG::COMPUTE_PIPE_MBAR_OFFSET;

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

    // wait on row scale flag
    if (elect_thread()) {
      const uint64_t row_scale_flag_addr = row_scale_flag_base_addr + (task_m * sizeof(uint32_t));
      uint32_t count;
      do {
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\n" : "=r"(count) : "l"(row_scale_flag_addr) : "memory");
        if (count < 2 * epoch) __nanosleep(64);
      } while (count < 2 * epoch);
    }

    // order all prior generic proxy reads before all subsequent generic proxy reads
    asm volatile("bar.warp.sync %0;\n" :: "n"(0xFFFFFFFF) : "memory");

    // load row scale
    const uint64_t row_scale_addr = row_scale_base_addr + ((offset_m + store_lane_id) * sizeof(float));
    float row_scale;
    asm volatile("ld.global.L1::evict_last.L2::cache_hint.b32 %0, [%1], %2;\n" : "=f"(row_scale) : "l"(row_scale_addr), "l"(row_scale_cache_policy) : "memory");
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

      // basic block boundary: keep ptxas from sinking the cols 0-64 packs below the cols 64-128 loads
      // bitfield is 0xFFFF0000 with bit 0 toggled per task, so it never equals 0xFFFFFFFF
      block_break(bitfield);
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
      asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(store_barrier), "n"(WARPGROUP_SIZE) : "memory");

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
      asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(store_barrier), "n"(WARPGROUP_SIZE) : "memory");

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

  // wait for all open, committed tma groups to complete
  asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
}

template<typename CONFIG, bool SOLO>
struct benchmark {
  size_t size_x;
  size_t size_ss;
  size_t size_wg;
  size_t size_wu;
  size_t size_row_scale;
  size_t size_row_scale_flag;
  size_t size_z;

  std::vector<__nv_bfloat16*> x_ptrs;
  std::vector<float*> ss_ptrs;
  std::vector<__nv_bfloat16*> wg_ptrs;
  std::vector<__nv_bfloat16*> wu_ptrs;
  std::vector<float*> row_scale_ptrs;
  std::vector<uint32_t*> row_scale_flag_ptrs;
  std::vector<__nv_bfloat16*> z_ptrs;

  __host__
  size_t cache_footprint(uint32_t B, uint32_t T, uint32_t d_model, uint32_t d_mlp) {
    size_x = size_t(B) * T * d_model;
    size_ss = (size_t(B) * T * d_model) / CONFIG::SS_BN;
    size_wg = size_t(d_model) * d_mlp;
    size_wu = size_t(d_model) * d_mlp;
    size_row_scale = size_t(B) * T;
    size_row_scale_flag = (size_t(B) * T) / (2 * CONFIG::BM);
    size_z = size_t(B) * T * d_mlp;

    return ((size_x + size_wg + size_wu + size_z) * sizeof(__nv_bfloat16)) + ((size_ss + size_row_scale) * sizeof(float)) + (size_row_scale_flag * sizeof(uint32_t));
  }

  __host__
  void allocate_device_memory(size_t buf_count) {
    if constexpr (SOLO) {
      x_ptrs.resize(buf_count);
      ss_ptrs.resize(buf_count);
    }
    wg_ptrs.resize(buf_count);
    wu_ptrs.resize(buf_count);
    row_scale_ptrs.resize(buf_count);
    row_scale_flag_ptrs.resize(buf_count);
    z_ptrs.resize(buf_count);

    for (size_t i = 0; i < buf_count; i++) {
      if constexpr (SOLO) {
        CHECK_CUDA(cudaMalloc(&x_ptrs[i], size_x * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&ss_ptrs[i], size_ss * sizeof(float)));
      }
      CHECK_CUDA(cudaMalloc(&wg_ptrs[i], size_wg * sizeof(__nv_bfloat16)));
      CHECK_CUDA(cudaMalloc(&wu_ptrs[i], size_wu * sizeof(__nv_bfloat16)));
      CHECK_CUDA(cudaMalloc(&row_scale_ptrs[i], size_row_scale * sizeof(float)));
      CHECK_CUDA(cudaMalloc(&row_scale_flag_ptrs[i], size_row_scale_flag * sizeof(uint32_t)));
      CHECK_CUDA(cudaMalloc(&z_ptrs[i], size_z * sizeof(__nv_bfloat16)));
    }
  }

  __host__
  void initialize_device_memory(size_t buf_count, uint64_t seed) {
    for (size_t i = 0; i < buf_count; i++) {
      if constexpr (SOLO) {
        util::fill<__nv_bfloat16, util::FillMode::UNIFORM>(x_ptrs[i], size_x, seed + i * 100, -1.0f, 1.0f);
        util::fill<float, util::FillMode::UNIFORM>(ss_ptrs[i], size_ss, seed + i * 100 + 3, 0.0f, 1.0f);
      }
      util::fill<__nv_bfloat16, util::FillMode::UNIFORM>(wg_ptrs[i], size_wg, seed + i * 100 + 1, -1.0f, 1.0f);
      util::fill<__nv_bfloat16, util::FillMode::UNIFORM>(wu_ptrs[i], size_wu, seed + i * 100 + 2, -1.0f, 1.0f);
      util::fill<float, util::FillMode::CONSTANT>(row_scale_ptrs[i], size_row_scale, 0.0f);
      util::fill<uint32_t, util::FillMode::CONSTANT>(row_scale_flag_ptrs[i], size_row_scale_flag, 0.0f);
      util::fill<__nv_bfloat16, util::FillMode::CONSTANT>(z_ptrs[i], size_z, 0.0f);
    }
  }

  __host__
  std::vector<globals> prepare_kernel_inputs(size_t buf_count, uint32_t B, uint32_t T, uint32_t d_model, uint32_t d_mlp,
                                             const std::vector<__nv_bfloat16*> &_x_ptrs = {},
                                             const std::vector<float*> &_ss_ptrs = {}) {
    if constexpr (!SOLO) {
      if (_x_ptrs.size() != buf_count) {
        throw std::runtime_error("gate benchmark: expected " + std::to_string(buf_count) + " x input buffers, got " + std::to_string(_x_ptrs.size()));
      }
      if (_ss_ptrs.size() != buf_count) {
        throw std::runtime_error("gate benchmark: expected " + std::to_string(buf_count) + " ss input buffers, got " + std::to_string(_ss_ptrs.size()));
      }
      x_ptrs = _x_ptrs;
      ss_ptrs = _ss_ptrs;
    }

    constexpr uint32_t W_BOX_HEIGHT = CONFIG::BN >> 1;
    std::vector<CUtensorMap> x_tmaps(buf_count);
    std::vector<CUtensorMap> wg_tmaps(buf_count);
    std::vector<CUtensorMap> wu_tmaps(buf_count);
    std::vector<CUtensorMap> z_tmaps(buf_count);

    for (size_t i = 0; i < buf_count; i++) {
      init_3d_tensor_map2<__nv_bfloat16, CONFIG::BM, CONFIG::LOAD_TMA_K, CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B>(&x_tmaps[i], x_ptrs[i], B * T, d_model);
      init_3d_tensor_map2<__nv_bfloat16, W_BOX_HEIGHT, CONFIG::LOAD_TMA_K, CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B>(&wg_tmaps[i], wg_ptrs[i], d_mlp, d_model);
      init_3d_tensor_map2<__nv_bfloat16, W_BOX_HEIGHT, CONFIG::LOAD_TMA_K, CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B>(&wu_tmaps[i], wu_ptrs[i], d_mlp, d_model);
      init_3d_tensor_map2<__nv_bfloat16, CONFIG::BM, CONFIG::STORE_TMA_K, CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_64B>(&z_tmaps[i], z_ptrs[i], B * T, d_mlp);
    }

    std::vector<globals> g;
    for (size_t i = 0; i < buf_count; i++) {
      g.push_back(globals{x_tmaps[i], wg_tmaps[i], wu_tmaps[i], z_tmaps[i], B * T, d_model, d_mlp, ss_ptrs[i], row_scale_ptrs[i], row_scale_flag_ptrs[i]});
    }

    return g;
  }

  __host__
  uint64_t flops(uint32_t B, uint32_t T, uint32_t d_model, uint32_t d_mlp) {
    return uint64_t(4) * B * T * d_mlp * d_model;
  }

  __host__
  void clean_up(size_t buf_count) {
    for (size_t i = 0; i < buf_count; i++) {
      if constexpr (SOLO) {
        CHECK_CUDA(cudaFree(x_ptrs[i]));
        CHECK_CUDA(cudaFree(ss_ptrs[i]));
      }
      CHECK_CUDA(cudaFree(wg_ptrs[i]));
      CHECK_CUDA(cudaFree(wu_ptrs[i]));
      CHECK_CUDA(cudaFree(row_scale_ptrs[i]));
      CHECK_CUDA(cudaFree(row_scale_flag_ptrs[i]));
      CHECK_CUDA(cudaFree(z_ptrs[i]));
    }
  }
};

struct test_params {
  uint32_t B;
  uint32_t T;
  uint32_t d_model;
  uint32_t d_mlp;

  __nv_bfloat16* x_ptr;
  float* ss_ptr;
  __nv_bfloat16* wg_ptr;
  __nv_bfloat16* wu_ptr;
  float* row_scale_ptr;
  __nv_bfloat16* z_ptr;

  uint32_t* row_scale_flag_ptr;
};

template<typename CONFIG>
struct test {
  __host__ globals prepare_kernel_inputs(test_params &params) {
    const uint32_t rows = params.B * params.T;

    // prepare kernel inputs
    constexpr uint32_t W_BOX_HEIGHT = CONFIG::BN >> 1;
    CUtensorMap x_tmap;
    init_3d_tensor_map2<__nv_bfloat16, CONFIG::BM, CONFIG::LOAD_TMA_K, CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B>(&x_tmap, params.x_ptr, rows, params.d_model);

    CUtensorMap wg_tmap;
    init_3d_tensor_map2<__nv_bfloat16, W_BOX_HEIGHT, CONFIG::LOAD_TMA_K, CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B>(&wg_tmap, params.wg_ptr, params.d_mlp, params.d_model);

    CUtensorMap wu_tmap;
    init_3d_tensor_map2<__nv_bfloat16, W_BOX_HEIGHT, CONFIG::LOAD_TMA_K, CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B>(&wu_tmap, params.wu_ptr, params.d_mlp, params.d_model);

    CUtensorMap z_tmap;
    init_3d_tensor_map2<__nv_bfloat16, CONFIG::BM, CONFIG::STORE_TMA_K, CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_64B>(&z_tmap, params.z_ptr, rows, params.d_mlp);

    globals g{x_tmap, wg_tmap, wu_tmap, z_tmap, rows, params.d_model, params.d_mlp, params.ss_ptr, params.row_scale_ptr, params.row_scale_flag_ptr};
    return g;
  }
};

}
