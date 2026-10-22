#include <cuda.h>
#include <cuda_bf16.h>
#include <iostream>
#include "common.cuh"
#include "macros.cuh"
#include "tasks/down_residual_norm.cuh"
#include "tasks/gate_up_scale_swiglu.cuh"
#include "tasks/multi_head_attention.cuh"
#include "tasks/out_residual_norm.cuh"
#include "tasks/qkv_scale_norm_rope.cuh"
#include "util.cuh"

namespace qkv = tasks::qkv_scale_norm_rope;
namespace mha = tasks::multi_head_attention;
namespace out = tasks::out_residual_norm;
namespace gate = tasks::gate_up_scale_swiglu;
namespace down = tasks::down_residual_norm;
namespace util = bench::util;

template<uint32_t _QKV_TASK_MODE, uint32_t _QKV_GROUP_SIZE,
         float _MHA_RESCALE_THRESHOLD, uint32_t _MHA_APPROX_PERCENT, uint32_t _MHA_HEADS_PER_GROUP,
         uint32_t _OUT_TASK_MODE, uint32_t _OUT_GROUP_SIZE,
         uint32_t _GATE_TASK_MODE, uint32_t _GATE_GROUP_SIZE,
         uint32_t _DOWN_TASK_MODE, uint32_t _DOWN_GROUP_SIZE>
struct config {
  // load pipe
  static constexpr uint32_t LOAD_PIPE_DEPTH = 4;
  static constexpr uint32_t LOAD_PIPE_OFFSET = 0;
  static constexpr uint32_t LOAD_PIPE_SIZE = 196608;

  static constexpr uint32_t LOAD_PIPE_MBARS = LOAD_PIPE_DEPTH * 2;
  static constexpr uint32_t LOAD_PIPE_MBAR_OFFSET = 0;

  // store pipe
  static constexpr uint32_t STORE_PIPE_DEPTH = 2;
  static constexpr uint32_t STORE_PIPE_OFFSET = LOAD_PIPE_OFFSET + LOAD_PIPE_SIZE;
  static constexpr uint32_t STORE_PIPE_SIZE = 32768;

  // gamma pipe
  static constexpr uint32_t GAMMA_PIPE_DEPTH = 2;
  static constexpr uint32_t GAMMA_PIPE_OFFSET = STORE_PIPE_OFFSET + STORE_PIPE_SIZE;
  static constexpr uint32_t GAMMA_PIPE_SIZE = 1024;

  static constexpr uint32_t GAMMA_PIPE_MBARS = GAMMA_PIPE_DEPTH;
  static constexpr uint32_t GAMMA_PIPE_MBAR_OFFSET = LOAD_PIPE_MBAR_OFFSET + (LOAD_PIPE_MBARS * 8);

  // compute pipe
  static constexpr uint32_t COMPUTE_PIPE_DEPTH = 2;

  static constexpr uint32_t COMPUTE_PIPE_MBARS = COMPUTE_PIPE_DEPTH * 2;
  static constexpr uint32_t COMPUTE_PIPE_MBAR_OFFSET = GAMMA_PIPE_MBAR_OFFSET + (GAMMA_PIPE_MBARS * 8);

  // tmem config
  static constexpr uint32_t TMEM_DEALLOC_MBARS = 1;
  static constexpr uint32_t TMEM_DEALLOC_MBAR_OFFSET = COMPUTE_PIPE_MBAR_OFFSET + (COMPUTE_PIPE_MBARS * 8);
  static constexpr uint32_t TMEM_COLS = 512;

  // qkv config
  using QKV = qkv::config<LOAD_PIPE_MBAR_OFFSET, COMPUTE_PIPE_MBAR_OFFSET, _QKV_TASK_MODE, _QKV_GROUP_SIZE>;

  // mha config
  static constexpr uint32_t MHA_MBAR_OFFSET = TMEM_DEALLOC_MBAR_OFFSET + (TMEM_DEALLOC_MBARS * 8);
  using MHA = mha::config<MHA_MBAR_OFFSET, _MHA_RESCALE_THRESHOLD, _MHA_APPROX_PERCENT, _MHA_HEADS_PER_GROUP>;

  // out config
  static constexpr uint32_t OUT_MBAR_OFFSET = MHA_MBAR_OFFSET + (MHA::MBARS * 8);
  using OUT = out::config<GAMMA_PIPE_MBAR_OFFSET, COMPUTE_PIPE_MBAR_OFFSET, OUT_MBAR_OFFSET, _OUT_TASK_MODE, _OUT_GROUP_SIZE>;

  // gate config
  static constexpr uint32_t GATE_MBAR_OFFSET = OUT_MBAR_OFFSET + (OUT::MBARS * 8);
  using GATE = gate::config<LOAD_PIPE_MBAR_OFFSET, GATE_MBAR_OFFSET, _GATE_TASK_MODE, _GATE_GROUP_SIZE>;

  // down config
  static constexpr uint32_t DOWN_MBAR_OFFSET = GATE_MBAR_OFFSET + (GATE::MBARS * 8);
  using DOWN = down::config<LOAD_PIPE_MBAR_OFFSET, GAMMA_PIPE_MBAR_OFFSET, COMPUTE_PIPE_MBAR_OFFSET, DOWN_MBAR_OFFSET, _DOWN_TASK_MODE, _DOWN_GROUP_SIZE>;

  // global barrier table
  struct BARRIERS {
    struct GLOBAL {
      static constexpr uint32_t A = 12;
    };

    struct QKV {
      static constexpr uint32_t STORE_0 = 1;
      static constexpr uint32_t STORE_1 = 2;
    };

    struct MHA {
      static constexpr uint32_t SOFTMAX_PAYLOAD_A = 2;
      static constexpr uint32_t SOFTMAX_PAYLOAD_B = 3;
      static constexpr uint32_t CORRECTION_PAYLOAD_EMPTY = 4; // left with unconsumed arrivals
      static constexpr uint32_t CORRECTION_PAYLOAD_FULL = 5;
      static constexpr uint32_t STORE_PAYLOAD_EMPTY_0 = 6;    // left with unconsumed arrivals
      static constexpr uint32_t STORE_PAYLOAD_EMPTY_1 = 7;    // left with unconsumed arrivals
      static constexpr uint32_t STORE_PAYLOAD_FULL_0 = 8;
      static constexpr uint32_t STORE_PAYLOAD_FULL_1 = 9;
      static constexpr uint32_t STORE = 10;
    };

    struct OUT {
      static constexpr uint32_t STORE = 1;
      static constexpr uint32_t RESIDUAL_PIPE_BUFFER_EMPTY_0 = 11;
      static constexpr uint32_t RESIDUAL_PIPE_BUFFER_EMPTY_1 = 15;
    };

    struct GATE {
      static constexpr uint32_t STORE_0 = 1;
      static constexpr uint32_t STORE_1 = 2;
    };

    struct DOWN {
      static constexpr uint32_t STORE_0 = 1;
      static constexpr uint32_t STORE_1 = 2;
      static constexpr uint32_t RESIDUAL_PIPE_BUFFER_EMPTY_0 = 13;
      static constexpr uint32_t RESIDUAL_PIPE_BUFFER_EMPTY_1 = 14;
    };
  };

  // totals
  static constexpr uint32_t MBARS = LOAD_PIPE_MBARS + COMPUTE_PIPE_MBARS + GAMMA_PIPE_MBARS + TMEM_DEALLOC_MBARS
                                  + MHA::MBARS + OUT::MBARS + GATE::MBARS + DOWN::MBARS;
  static constexpr uint32_t SMEM_SIZE = LOAD_PIPE_SIZE + STORE_PIPE_SIZE + GAMMA_PIPE_SIZE + MHA::SMEM_SIZE;

  // check qkv load pipe alignment
  static_assert(QKV::LOAD_PIPE_OFFSET == LOAD_PIPE_OFFSET);
  static_assert(QKV::LOAD_PIPE_DEPTH == LOAD_PIPE_DEPTH);
  static_assert(QKV::LOAD_PIPE_DEPTH * QKV::LOAD_PIPE_BUFFER_SIZE == LOAD_PIPE_SIZE);
  static_assert(QKV::LOAD_PIPE_MBAR_OFFSET == LOAD_PIPE_MBAR_OFFSET);

  // check qkv compute pipe
  static_assert(QKV::COMPUTE_PIPE_DEPTH == COMPUTE_PIPE_DEPTH);
  static_assert(QKV::COMPUTE_PIPE_MBAR_OFFSET == COMPUTE_PIPE_MBAR_OFFSET);

  // check qkv store pipe alignment
  static_assert(QKV::STORE_PIPE_OFFSET == STORE_PIPE_OFFSET);
  static_assert(QKV::STORE_WARPGROUPS * QKV::STORE_PIPE_DEPTH * QKV::STORE_PIPE_BUFFER_SIZE == STORE_PIPE_SIZE);

  // check qkv barriers
  static_assert(QKV::STORE_BARRIER_0 == BARRIERS::QKV::STORE_0);
  static_assert(QKV::STORE_BARRIER_1 == BARRIERS::QKV::STORE_1);

  // check mha load pipe alignment
  static_assert(MHA::S::Q_PIPE_OFFSET == LOAD_PIPE_OFFSET);
  static_assert((MHA::S::Q_PIPE_DEPTH * MHA::S::Q_PIPE_BUFFER_SIZE) + (MHA::S::K_PIPE_DEPTH * MHA::S::K_PIPE_BUFFER_SIZE) + (MHA::O::V_PIPE_DEPTH * MHA::O::V_PIPE_BUFFER_SIZE) == LOAD_PIPE_SIZE);

  // check mha store pipe alignment
  static_assert(MHA::O::STORE_PIPE_OFFSET == STORE_PIPE_OFFSET);
  static_assert(MHA::O::STORE_PIPE_DEPTH * MHA::O::STORE_PIPE_BUFFER_SIZE == STORE_PIPE_SIZE);

  // check mha payload pipe alignments
  static_assert(MHA::SOFTMAX::SOFTMAX_PAYLOAD_PIPE_OFFSET == GAMMA_PIPE_OFFSET);
  static_assert(MHA::SOFTMAX::CORRECTION_PAYLOAD_PIPE_OFFSET == GAMMA_PIPE_OFFSET + (GAMMA_PIPE_SIZE >> 1));
  static_assert(MHA::SOFTMAX::STORE_PAYLOAD_PIPE_OFFSET == GAMMA_PIPE_OFFSET + GAMMA_PIPE_SIZE);

  // check mha mbarrier section alignment
  static_assert(MHA::S::Q_PIPE_MBAR_OFFSET == MHA_MBAR_OFFSET);

  // check mha barriers
  static_assert(MHA::SOFTMAX::SOFTMAX_PAYLOAD_A_BARRIER == BARRIERS::MHA::SOFTMAX_PAYLOAD_A);
  static_assert(MHA::SOFTMAX::SOFTMAX_PAYLOAD_B_BARRIER == BARRIERS::MHA::SOFTMAX_PAYLOAD_B);
  static_assert(MHA::SOFTMAX::CORRECTION_PAYLOAD_EMPTY_BARRIER == BARRIERS::MHA::CORRECTION_PAYLOAD_EMPTY);
  static_assert(MHA::SOFTMAX::CORRECTION_PAYLOAD_FULL_BARRIER == BARRIERS::MHA::CORRECTION_PAYLOAD_FULL);
  static_assert(MHA::SOFTMAX::STORE_PAYLOAD_EMPTY_BARRIER == BARRIERS::MHA::STORE_PAYLOAD_EMPTY_0);
  static_assert(MHA::SOFTMAX::STORE_PAYLOAD_EMPTY_BARRIER + 1 == BARRIERS::MHA::STORE_PAYLOAD_EMPTY_1);
  static_assert(MHA::SOFTMAX::STORE_PAYLOAD_FULL_BARRIER == BARRIERS::MHA::STORE_PAYLOAD_FULL_0);
  static_assert(MHA::SOFTMAX::STORE_PAYLOAD_FULL_BARRIER + 1 == BARRIERS::MHA::STORE_PAYLOAD_FULL_1);
  static_assert(MHA::O::STORE_BARRIER == BARRIERS::MHA::STORE);

  // check out load pipe alignment
  static_assert(OUT::LOAD_PIPE_OFFSET == LOAD_PIPE_OFFSET);
  static_assert(OUT::LOAD_PIPE_DEPTH * OUT::LOAD_PIPE_BUFFER_SIZE == LOAD_PIPE_SIZE);

  // check out residual pipe alignment
  static_assert(OUT::RESIDUAL_PIPE_OFFSET == STORE_PIPE_OFFSET);
  static_assert(OUT::RESIDUAL_PIPE_DEPTH * OUT::RESIDUAL_PIPE_BUFFER_SIZE == STORE_PIPE_SIZE);

  // check out gamma pipe aligment
  static_assert(OUT::GAMMA_PIPE_OFFSET == GAMMA_PIPE_OFFSET);
  static_assert(OUT::GAMMA_PIPE_DEPTH * OUT::GAMMA_PIPE_BUFFER_SIZE == (GAMMA_PIPE_SIZE >> 1));
  static_assert(OUT::GAMMA_PIPE_MBAR_OFFSET == GAMMA_PIPE_MBAR_OFFSET);

  // check out compute pipe
  static_assert(OUT::COMPUTE_PIPE_DEPTH == COMPUTE_PIPE_DEPTH);
  static_assert(OUT::COMPUTE_PIPE_MBAR_OFFSET == COMPUTE_PIPE_MBAR_OFFSET);

  // check out mbarrier section alignment
  static_assert(OUT::LOAD_PIPE_MBAR_OFFSET == OUT_MBAR_OFFSET);

  // check out barriers
  static_assert(OUT::STORE_BARRIER == BARRIERS::OUT::STORE);
  static_assert(OUT::RESIDUAL_PIPE_BUFFER_EMPTY_BARRIER_0 == BARRIERS::OUT::RESIDUAL_PIPE_BUFFER_EMPTY_0);
  static_assert(OUT::RESIDUAL_PIPE_BUFFER_EMPTY_BARRIER_1 == BARRIERS::OUT::RESIDUAL_PIPE_BUFFER_EMPTY_1);

  // check gate load pipe alignment
  static_assert(GATE::LOAD_PIPE_OFFSET == LOAD_PIPE_OFFSET);
  static_assert(GATE::LOAD_PIPE_DEPTH == LOAD_PIPE_DEPTH);
  static_assert(GATE::LOAD_PIPE_DEPTH * GATE::LOAD_PIPE_BUFFER_SIZE == LOAD_PIPE_SIZE);
  static_assert(GATE::LOAD_PIPE_MBAR_OFFSET == LOAD_PIPE_MBAR_OFFSET);

  // check gate store pipe alignment
  static_assert(GATE::STORE_PIPE_OFFSET == STORE_PIPE_OFFSET);
  static_assert(GATE::STORE_WARPGROUPS * GATE::STORE_PIPE_DEPTH * GATE::STORE_PIPE_BUFFER_SIZE == STORE_PIPE_SIZE);

  // check gate mbarrier section alignment
  static_assert(GATE::COMPUTE_PIPE_MBAR_OFFSET == GATE_MBAR_OFFSET);

  // check gate barriers
  static_assert(GATE::STORE_BARRIER_0 == BARRIERS::GATE::STORE_0);
  static_assert(GATE::STORE_BARRIER_1 == BARRIERS::GATE::STORE_1);

  // check down load pipe alignment
  static_assert(DOWN::LOAD_PIPE_OFFSET == LOAD_PIPE_OFFSET);
  static_assert(DOWN::LOAD_PIPE_DEPTH == LOAD_PIPE_DEPTH);
  static_assert(DOWN::LOAD_PIPE_DEPTH * DOWN::LOAD_PIPE_BUFFER_SIZE == LOAD_PIPE_SIZE);
  static_assert(DOWN::LOAD_PIPE_MBAR_OFFSET == LOAD_PIPE_MBAR_OFFSET);

  // check down residual pipe alignment
  static_assert(DOWN::RESIDUAL_PIPE_OFFSET == STORE_PIPE_OFFSET);
  static_assert(DOWN::RESIDUAL_PIPE_DEPTH * DOWN::RESIDUAL_PIPE_BUFFER_SIZE == STORE_PIPE_SIZE);

  // check down gamma pipe alignment
  static_assert(DOWN::GAMMA_PIPE_OFFSET == GAMMA_PIPE_OFFSET);
  static_assert(DOWN::GAMMA_PIPE_DEPTH == GAMMA_PIPE_DEPTH);
  static_assert(DOWN::GAMMA_PIPE_DEPTH * DOWN::GAMMA_PIPE_BUFFER_SIZE == GAMMA_PIPE_SIZE);
  static_assert(DOWN::GAMMA_PIPE_MBAR_OFFSET == GAMMA_PIPE_MBAR_OFFSET);

  // check down compute pipe
  static_assert(DOWN::COMPUTE_PIPE_DEPTH == COMPUTE_PIPE_DEPTH);
  static_assert(DOWN::COMPUTE_PIPE_MBAR_OFFSET == COMPUTE_PIPE_MBAR_OFFSET);

  // check down mbarrier section alignment
  static_assert(DOWN::RESIDUAL_PIPE_MBAR_OFFSET == DOWN_MBAR_OFFSET);
  static_assert(DOWN_MBAR_OFFSET + DOWN::MBARS * 8 == MBARS * 8);

  // check down barriers
  static_assert(DOWN::STORE_BARRIER_0 == BARRIERS::DOWN::STORE_0);
  static_assert(DOWN::STORE_BARRIER_1 == BARRIERS::DOWN::STORE_1);
  static_assert(DOWN::RESIDUAL_PIPE_BUFFER_EMPTY_BARRIER_0 == BARRIERS::DOWN::RESIDUAL_PIPE_BUFFER_EMPTY_0);
  static_assert(DOWN::RESIDUAL_PIPE_BUFFER_EMPTY_BARRIER_1 == BARRIERS::DOWN::RESIDUAL_PIPE_BUFFER_EMPTY_1);

  // check total smem size
  static_assert(SMEM_SIZE + MBARS * 8 + 4 <= 232448);
};

struct globals {
  const qkv::globals qkv_globals;
  const mha::globals mha_globals;
  const out::globals out_globals;
  const gate::globals gate_globals;
  const down::globals down_globals;

  uint32_t* qkv_mha_ptr;
  uint32_t* mha_out_ptr;
  uint32_t* out_gate_ptr;
  uint32_t* gate_down_ptr;

  uint32_t epoch;
};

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
    const uint32_t gamma_pipe_mbar_addr = __mbar_base_addr + CONFIG::GAMMA_PIPE_MBAR_OFFSET;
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

    // initialize gamma pipe mbarriers
    #pragma unroll
    for (int i = 0; i < CONFIG::GAMMA_PIPE_DEPTH; i++) {
      // cta 0 / cta 1 warpgroups send cp.async completion signal to cta 0 / cta 1
      const uint32_t load_mbar_addr = gamma_pipe_mbar_addr + (i * 8);
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(load_mbar_addr), "n"(1));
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

    // initialize mha mbarriers
    mha::mbarrier_init<typename CONFIG::MHA>(__mbar_base_addr);

    // initialize out mbarriers
    out::mbarrier_init<typename CONFIG::OUT>(__mbar_base_addr);

    // initialize gate mbarriers
    gate::mbarrier_init<typename CONFIG::GATE>(__mbar_base_addr);

    // initialize down mbarriers
    down::mbarrier_init<typename CONFIG::DOWN>(__mbar_base_addr);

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

    uint32_t bitfield = 0xFFFF0000;
    uint32_t buf_idx = 0;

    if (warp_id == 0 && elect_thread()) {
      qkv::load_warp<typename CONFIG::QKV>(g.qkv_globals, __smem_base_addr, __mbar_base_addr, cluster_id, cta_rank, bitfield, buf_idx);
      grid_sync_thread(g.qkv_mha_ptr, NUM_CLUSTERS * g.epoch, warp_id, cta_rank);

      mha::qk_load_warp<typename CONFIG::MHA>(g.mha_globals, __smem_base_addr, __mbar_base_addr, cluster_id, cta_rank);
      grid_sync_thread(g.mha_out_ptr, NUM_CLUSTERS * g.epoch, warp_id, cta_rank);

      out::load_warp<typename CONFIG::OUT>(g.out_globals, __smem_base_addr, __mbar_base_addr, cluster_id, cta_rank);
      grid_sync_thread(g.out_gate_ptr, NUM_CLUSTERS * g.epoch, warp_id, cta_rank);

      gate::load_warp<typename CONFIG::GATE>(g.gate_globals, __smem_base_addr, __mbar_base_addr, cluster_id, cta_rank, bitfield, buf_idx);
      grid_sync_thread(g.gate_down_ptr, NUM_CLUSTERS * g.epoch, warp_id, cta_rank);

      down::load_warp<typename CONFIG::DOWN>(g.down_globals, __smem_base_addr, __mbar_base_addr, cluster_id, cta_rank, bitfield, buf_idx);
    } else if (warp_id == 1 && elect_thread()) {
      grid_sync_thread(g.qkv_mha_ptr, NUM_CLUSTERS * g.epoch, warp_id, cta_rank);

      mha::v_load_warp<typename CONFIG::MHA>(g.mha_globals, __smem_base_addr, __mbar_base_addr, cluster_id, cta_rank);
      grid_sync_thread(g.mha_out_ptr, NUM_CLUSTERS * g.epoch, warp_id, cta_rank);

      out::residual_warp<typename CONFIG::OUT>(g.out_globals, __smem_base_addr, __mbar_base_addr, cluster_id, cta_rank);
      grid_sync_thread(g.out_gate_ptr, NUM_CLUSTERS * g.epoch, warp_id, cta_rank);

      grid_sync_thread(g.gate_down_ptr, NUM_CLUSTERS * g.epoch, warp_id, cta_rank);

      down::residual_warp<typename CONFIG::DOWN>(g.down_globals, __smem_base_addr, __mbar_base_addr, cluster_id, cta_rank);
    } else if (cta_rank == 0 && (warp_id == 2 || warp_id == 3) && elect_thread()) {
      qkv::compute_warp<typename CONFIG::QKV>(g.qkv_globals, warp_id, __smem_base_addr, __mbar_base_addr, __tmem_base_addr, cluster_id, bitfield, buf_idx);
      grid_sync_thread(g.qkv_mha_ptr, NUM_CLUSTERS * g.epoch, warp_id, cta_rank);

      if (warp_id == 2) {
        mha::s_compute_warp<typename CONFIG::MHA>(g.mha_globals, __smem_base_addr, __mbar_base_addr, __tmem_base_addr, cluster_id);
        grid_sync_thread(g.mha_out_ptr, NUM_CLUSTERS * g.epoch, warp_id, cta_rank);

        out::compute_warp<typename CONFIG::OUT>(g.out_globals, __smem_base_addr, __mbar_base_addr, __tmem_base_addr, cluster_id, bitfield);
      } else {
        mha::o_compute_warp<typename CONFIG::MHA>(g.mha_globals, __smem_base_addr, __mbar_base_addr, __tmem_base_addr, cluster_id);
        grid_sync_thread(g.mha_out_ptr, NUM_CLUSTERS * g.epoch, warp_id, cta_rank);

        out::compute_warp_dead<typename CONFIG::OUT>(g.out_globals, cluster_id, bitfield);
      }
      grid_sync_thread(g.out_gate_ptr, NUM_CLUSTERS * g.epoch, warp_id, cta_rank);

      gate::compute_warp<typename CONFIG::GATE>(g.gate_globals, warp_id, __smem_base_addr, __mbar_base_addr, __tmem_base_addr, cluster_id, bitfield, buf_idx);
      grid_sync_thread(g.gate_down_ptr, NUM_CLUSTERS * g.epoch, warp_id, cta_rank);

      down::compute_warp<typename CONFIG::DOWN>(g.down_globals, warp_id, __smem_base_addr, __mbar_base_addr, __tmem_base_addr, cluster_id, bitfield, buf_idx);
    }
  } else if (warpgroup_id == 1 || warpgroup_id == 2) {
    // request registers
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(224));

    uint32_t cluster_id;
    asm volatile("mov.u32 %0, %%clusterid.x;\n" : "=r"(cluster_id));

    uint32_t cta_rank;
    asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(cta_rank));

    uint32_t lane_id;
    asm volatile("mov.u32 %0, %%laneid;\n" : "=r"(lane_id));

    uint32_t bitfield = 0xFFFF0000;

    qkv::store_warpgroup<typename CONFIG::QKV>(g.qkv_globals, warpgroup_id, warp_id, __smem_base_addr, __mbar_base_addr, __tmem_base_addr, cluster_id, cta_rank, lane_id, bitfield);
    grid_sync(g.qkv_mha_ptr, NUM_CLUSTERS * g.epoch, warp_id, cta_rank);

    // relinquish registers
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(192));

    asm volatile("mov.u32 %0, %%clusterid.x;\n" : "=r"(cluster_id));

    asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(cta_rank));

    asm volatile("mov.u32 %0, %%laneid;\n" : "=r"(lane_id));

    mha::softmax_warpgroup<typename CONFIG::MHA>(g.mha_globals, warpgroup_id, warp_id, __smem_base_addr, __mbar_base_addr, __tmem_base_addr, cluster_id, cta_rank, lane_id);
    grid_sync(g.mha_out_ptr, NUM_CLUSTERS * g.epoch, warp_id, cta_rank);

    // request registers
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(224));

    asm volatile("mov.u32 %0, %%clusterid.x;\n" : "=r"(cluster_id));

    asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(cta_rank));

    asm volatile("mov.u32 %0, %%laneid;\n" : "=r"(lane_id));

    if (warpgroup_id == 1) {
      out::store_warpgroup<typename CONFIG::OUT>(g.out_globals, warp_id, __smem_base_addr, __mbar_base_addr, __tmem_base_addr, cluster_id, cta_rank, lane_id, bitfield);
    } else {
      out::store_warpgroup_dead<typename CONFIG::OUT>(g.out_globals, cluster_id, bitfield);
    }
    grid_sync(g.out_gate_ptr, NUM_CLUSTERS * g.epoch, warp_id, cta_rank);

    gate::store_warpgroup<typename CONFIG::GATE>(g.gate_globals, warpgroup_id, warp_id, __smem_base_addr, __mbar_base_addr, __tmem_base_addr, cluster_id, cta_rank, lane_id);
    grid_sync(g.gate_down_ptr, NUM_CLUSTERS * g.epoch, warp_id, cta_rank);

    down::store_warpgroup<typename CONFIG::DOWN>(g.down_globals, warpgroup_id, warp_id, __smem_base_addr, __mbar_base_addr, __tmem_base_addr, cluster_id, cta_rank, lane_id, bitfield);

    asm volatile("barrier.cta.sync %0, %1;\n" :: "n"(CONFIG::BARRIERS::GLOBAL::A), "n"(2 * WARPGROUP_SIZE) : "memory");

    // deallocate tmem
    if (warp_id == 4) {
      // cta 0 and cta 1 execute mbarrier arrive operation on peer tmem dealloc mbarrier
      const uint32_t tmem_dealloc_mbar_addr = __mbar_base_addr + CONFIG::TMEM_DEALLOC_MBAR_OFFSET;
      if (elect_thread()) {
        asm volatile("mbarrier.arrive.relaxed.cta.shared::cluster.b64 _, [%0];\n" :: "r"(tmem_dealloc_mbar_addr ^ (1 << 24)) : "memory");
      }

      // deallocate tmem
      mbarrier_try_wait(tmem_dealloc_mbar_addr, 0);
      asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, %1;\n" :: "r"(__tmem_base_addr), "n"(CONFIG::TMEM_COLS));
    }
  } else {
    // relinquish registers
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(24));

    uint32_t cta_rank;
    asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(cta_rank));

    grid_sync(g.qkv_mha_ptr, NUM_CLUSTERS * g.epoch, warp_id, cta_rank);

    // request registers
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(88));

    uint32_t cluster_id;
    asm volatile("mov.u32 %0, %%clusterid.x;\n" : "=r"(cluster_id));

    asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(cta_rank));

    uint32_t lane_id;
    asm volatile("mov.u32 %0, %%laneid;\n" : "=r"(lane_id));

    mha::correction_warpgroup<typename CONFIG::MHA>(g.mha_globals, warp_id, __smem_base_addr, __mbar_base_addr, __tmem_base_addr, cluster_id, cta_rank, lane_id);

    // relinquish registers
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(24));

    grid_sync(g.mha_out_ptr, NUM_CLUSTERS * g.epoch, warp_id, cta_rank);
    grid_sync(g.out_gate_ptr, NUM_CLUSTERS * g.epoch, warp_id, cta_rank);
    grid_sync(g.gate_down_ptr, NUM_CLUSTERS * g.epoch, warp_id, cta_rank);
  }
}

#ifndef TEST_COMPILE

#include <chrono>
#include <thread>
#include "sampler.cuh"

template<typename CONFIG, uint32_t WARMUP_ITERS, uint32_t BENCHMARK_ITERS>
__host__ void benchmark(uint32_t B, uint32_t T, uint32_t d_model, uint32_t d_kv, uint32_t d_mlp) {
  std::cout << "Batch Size: " << B << ", Sequence Length: " << T << ", Model Dimension: " << d_model << ", MLP Dimension: " << d_mlp << std::endl;

  qkv::benchmark<typename CONFIG::QKV, false> qkv_bench;
  mha::benchmark<typename CONFIG::MHA, false> mha_bench;
  out::benchmark<typename CONFIG::OUT, false> out_bench;
  gate::benchmark<typename CONFIG::GATE, false> gate_bench;
  down::benchmark<typename CONFIG::DOWN, false> down_bench;

  // cooldown between benchmarks
  std::this_thread::sleep_for(std::chrono::milliseconds(1000));

  // l2 cache eviction - multiple buffer groups
  int l2_cache_size;
  CHECK_CUDA(cudaDeviceGetAttribute(&l2_cache_size, cudaDevAttrL2CacheSize, 0));
  const size_t cache_footprint = qkv_bench.cache_footprint(B, T, d_model, d_kv)
                               + mha_bench.cache_footprint(B, T, d_model, d_kv)
                               + out_bench.cache_footprint(B, T, d_model)
                               + gate_bench.cache_footprint(B, T, d_model, d_mlp)
                               + down_bench.cache_footprint(B, T, d_model, d_mlp);
  const size_t min_cache_footprint = size_t(l2_cache_size) * 3;
  const size_t buf_count = (cache_footprint > min_cache_footprint) ? 2 : (min_cache_footprint / cache_footprint) + 1;

  // allocate device memory
  const size_t size_x = size_t(B) * T * d_model;
  std::vector<float*> x_f32_ptrs(buf_count);
  std::vector<__nv_bfloat16*> x_ptrs(buf_count);

  std::vector<uint32_t*> qkv_mha_ptrs(buf_count);
  std::vector<uint32_t*> mha_out_ptrs(buf_count);
  std::vector<uint32_t*> out_gate_ptrs(buf_count);
  std::vector<uint32_t*> gate_down_ptrs(buf_count);
  for (size_t i = 0; i < buf_count; i++) {
    CHECK_CUDA(cudaMalloc(&x_f32_ptrs[i], size_x * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&x_ptrs[i], size_x * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&qkv_mha_ptrs[i], sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&mha_out_ptrs[i], sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&out_gate_ptrs[i], sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&gate_down_ptrs[i], sizeof(uint32_t)));
  }

  qkv_bench.allocate_device_memory(buf_count);
  mha_bench.allocate_device_memory(buf_count);
  out_bench.allocate_device_memory(buf_count);
  gate_bench.allocate_device_memory(buf_count);
  down_bench.allocate_device_memory(buf_count);
  std::cout << "Allocated device memory" << std::endl;

  // initialize device memory with random values
  constexpr uint64_t seed = 2024;
  for (size_t i = 0; i < buf_count; i++) {
    util::fill<float, util::FillMode::UNIFORM>(x_f32_ptrs[i], size_x, seed + i * 100, -1.0f, 1.0f);
    util::cast(x_f32_ptrs[i], x_ptrs[i], size_x);
    util::fill<uint32_t, util::FillMode::CONSTANT>(qkv_mha_ptrs[i], 1, 0.0f);
    util::fill<uint32_t, util::FillMode::CONSTANT>(mha_out_ptrs[i], 1, 0.0f);
    util::fill<uint32_t, util::FillMode::CONSTANT>(out_gate_ptrs[i], 1, 0.0f);
    util::fill<uint32_t, util::FillMode::CONSTANT>(gate_down_ptrs[i], 1, 0.0f);
  }

  qkv_bench.initialize_device_memory(buf_count, B, T, seed + 10);
  mha_bench.initialize_device_memory(buf_count, seed + 20);
  out_bench.initialize_device_memory(buf_count, seed + 30);
  gate_bench.initialize_device_memory(buf_count, seed + 40);
  down_bench.initialize_device_memory(buf_count, seed + 50);
  CHECK_CUDA(cudaDeviceSynchronize());
  std::cout << "Initialized device memory" << std::endl;

  // prepare kernel inputs
  std::vector<qkv::globals> qkv_globals = qkv_bench.prepare_kernel_inputs(buf_count, B, T, d_model, d_kv, x_ptrs);
  std::vector<mha::globals> mha_globals = mha_bench.prepare_kernel_inputs(buf_count, B, T, d_model, d_kv, qkv_bench.z_ptrs);
  std::vector<out::globals> out_globals = out_bench.prepare_kernel_inputs(buf_count, B, T, d_model, mha_bench.o_ptrs, x_f32_ptrs);
  std::vector<gate::globals> gate_globals = gate_bench.prepare_kernel_inputs(buf_count, B, T, d_model, d_mlp, out_bench.z_ptrs);
  std::vector<down::globals> down_globals = down_bench.prepare_kernel_inputs(buf_count, B, T, d_model, d_mlp, gate_bench.z_ptrs, out_bench.rs_ptrs);

  std::vector<globals> g;
  for (size_t i = 0; i < buf_count; i++) {
    g.push_back(globals{qkv_globals[i], mha_globals[i], out_globals[i], gate_globals[i], down_globals[i], qkv_mha_ptrs[i], mha_out_ptrs[i], out_gate_ptrs[i], gate_down_ptrs[i], 0});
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
  dim3 grid(NUM_CLUSTERS);
  dim3 block(CTA_SIZE);
  util::LaunchConfig launch_config(grid, block, smem_size, stream, CLUSTER_SIZE, CLUSTER_SIZE);

  // capture warmup graph
  CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
  for (size_t i = 0; i < WARMUP_ITERS; i++) {
    globals launch_g = g[i % buf_count];
    launch_g.epoch = (i / buf_count) + 1;
    CHECK_CUDA(cudaLaunchKernelEx(launch_config, kernel<CONFIG>, launch_g));
  }
  CHECK_CUDA(cudaStreamEndCapture(stream, &warmup_graph));
  CHECK_CUDA(cudaGraphInstantiate(&warmup_exec, warmup_graph, 0));

  // capture benchmark graph
  CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
  for (size_t i = 0; i < BENCHMARK_ITERS; i++) {
    const size_t launch = WARMUP_ITERS + i;
    globals launch_g = g[launch % buf_count];
    launch_g.epoch = (launch / buf_count) + 1;
    CHECK_CUDA(cudaLaunchKernelEx(launch_config, kernel<CONFIG>, launch_g));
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
  const uint64_t flops = qkv_bench.flops(B, T, d_model, d_kv)
                       + mha_bench.flops(B, T, d_model)
                       + out_bench.flops(B, T, d_model)
                       + gate_bench.flops(B, T, d_model, d_mlp)
                       + down_bench.flops(B, T, d_model, d_mlp);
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
    CHECK_CUDA(cudaFree(x_f32_ptrs[i]));
    CHECK_CUDA(cudaFree(x_ptrs[i]));
    CHECK_CUDA(cudaFree(qkv_mha_ptrs[i]));
    CHECK_CUDA(cudaFree(mha_out_ptrs[i]));
    CHECK_CUDA(cudaFree(out_gate_ptrs[i]));
    CHECK_CUDA(cudaFree(gate_down_ptrs[i]));
  }
  qkv_bench.clean_up(buf_count);
  mha_bench.clean_up(buf_count);
  out_bench.clean_up(buf_count);
  gate_bench.clean_up(buf_count);
  down_bench.clean_up(buf_count);
}

__host__
int main() {
  benchmark<config<1, 8, 8.0f, 10, 32, 0, 0, 1, 8, 0, 0>, 396, 198>(2, 8192, 4096, 1024, 16384);
}

#else

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

template<typename CONFIG>
__host__ void qkv_test(qkv::test_params &qkv_test_params, cudaStream_t stream) {
  qkv::test<typename CONFIG::QKV> qkv_test;

  // prepare kernel inputs
  qkv::globals qkv_globals = qkv_test.prepare_kernel_inputs(qkv_test_params);

  globals g{qkv_globals, mha::globals{}, out::globals{}, gate::globals{}, down::globals{}, nullptr, nullptr, nullptr, nullptr, 1};

  // set kernel attributes
  constexpr int smem_size = CONFIG::SMEM_SIZE;
  CHECK_CUDA(cudaFuncSetAttribute(kernel<CONFIG>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size));

  // prepare kernel launch config
  dim3 grid(NUM_CLUSTERS);
  dim3 block(CTA_SIZE);
  util::LaunchConfig launch_config(grid, block, smem_size, stream, CLUSTER_SIZE, CLUSTER_SIZE);

  // launch kernel
  CHECK_CUDA(cudaLaunchKernelEx(launch_config, kernel<CONFIG>, g));
  CHECK_CUDA(cudaGetLastError());
  CHECK_CUDA(cudaStreamSynchronize(stream));
}

__host__
void qkv_test_entrypoint(const at::Tensor& X, const at::Tensor& W, const at::Tensor& ROW_SCALE, const at::Tensor& ROPE,
                         const at::Tensor& GAMMA_Q, const at::Tensor& GAMMA_K, at::Tensor& Z,
                         uint32_t B, uint32_t T, uint32_t d_model, uint32_t d_kv) {
  qkv::test_params qkv_test_params{
    reinterpret_cast<__nv_bfloat16*>(X.data_ptr<at::BFloat16>()),
    reinterpret_cast<__nv_bfloat16*>(W.data_ptr<at::BFloat16>()),
    ROW_SCALE.data_ptr<float>(),
    ROPE.data_ptr<float>(),
    GAMMA_Q.data_ptr<float>(),
    GAMMA_K.data_ptr<float>(),
    reinterpret_cast<__nv_bfloat16*>(Z.data_ptr<at::BFloat16>()),
    B, T, d_model, d_kv,
  };

  qkv_test<config<1, 8, 8.0f, 10, 32, 0, 0, 1, 8, 0, 0>>(qkv_test_params, at::cuda::getCurrentCUDAStream());
}

template<typename CONFIG>
__host__ void mha_test(mha::test_params &mha_test_params, cudaStream_t stream) {
  mha::test<typename CONFIG::MHA> mha_test;

  // prepare kernel inputs
  mha::globals mha_globals = mha_test.prepare_kernel_inputs(mha_test_params);

  globals g{qkv::globals{}, mha_globals, out::globals{}, gate::globals{}, down::globals{}, nullptr, nullptr, nullptr, nullptr, 1};

  // set kernel attributes
  constexpr int smem_size = CONFIG::SMEM_SIZE;
  CHECK_CUDA(cudaFuncSetAttribute(kernel<CONFIG>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size));

  // prepare kernel launch config
  dim3 grid(NUM_CLUSTERS);
  dim3 block(CTA_SIZE);
  util::LaunchConfig launch_config(grid, block, smem_size, stream, CLUSTER_SIZE, CLUSTER_SIZE);

  // launch kernel
  CHECK_CUDA(cudaLaunchKernelEx(launch_config, kernel<CONFIG>, g));
  CHECK_CUDA(cudaGetLastError());
  CHECK_CUDA(cudaStreamSynchronize(stream));
}

__host__
void mha_test_entrypoint(const at::Tensor& Q, const at::Tensor& K, const at::Tensor& V, at::Tensor& O,
                         uint32_t B, uint32_t T, uint32_t d_model, uint32_t d_kv) {
  mha::test_params mha_test_params{
    reinterpret_cast<__nv_bfloat16*>(Q.data_ptr<at::BFloat16>()),
    reinterpret_cast<__nv_bfloat16*>(K.data_ptr<at::BFloat16>()),
    reinterpret_cast<__nv_bfloat16*>(V.data_ptr<at::BFloat16>()),
    reinterpret_cast<__nv_bfloat16*>(O.data_ptr<at::BFloat16>()),
    B, T, d_model, d_kv, d_model, d_kv,
  };

  mha_test<config<1, 8, 8.0f, 10, 32, 0, 0, 1, 8, 0, 0>>(mha_test_params, at::cuda::getCurrentCUDAStream());
}

template<typename CONFIG>
__host__ void out_test(out::test_params &out_test_params, cudaStream_t stream) {
  out::test<typename CONFIG::OUT> out_test;

  // prepare kernel inputs
  out::globals out_globals = out_test.prepare_kernel_inputs(out_test_params);

  globals g{qkv::globals{}, mha::globals{}, out_globals, gate::globals{}, down::globals{}, nullptr, nullptr, nullptr, nullptr, 1};

  // set kernel attributes
  constexpr int smem_size = CONFIG::SMEM_SIZE;
  CHECK_CUDA(cudaFuncSetAttribute(kernel<CONFIG>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size));

  // prepare kernel launch config
  dim3 grid(NUM_CLUSTERS);
  dim3 block(CTA_SIZE);
  util::LaunchConfig launch_config(grid, block, smem_size, stream, CLUSTER_SIZE, CLUSTER_SIZE);

  // launch kernel
  CHECK_CUDA(cudaLaunchKernelEx(launch_config, kernel<CONFIG>, g));
  CHECK_CUDA(cudaGetLastError());
  CHECK_CUDA(cudaStreamSynchronize(stream));
}

__host__
void out_test_entrypoint(const at::Tensor& X, const at::Tensor& W, const at::Tensor& R, const at::Tensor& GAMMA,
                         at::Tensor& RS, at::Tensor& SS, at::Tensor& Z,
                         uint32_t B, uint32_t T, uint32_t d_model) {
  out::test_params out_test_params{
    reinterpret_cast<__nv_bfloat16*>(X.data_ptr<at::BFloat16>()),
    reinterpret_cast<__nv_bfloat16*>(W.data_ptr<at::BFloat16>()),
    R.data_ptr<float>(),
    reinterpret_cast<__nv_bfloat16*>(GAMMA.data_ptr<at::BFloat16>()),
    RS.data_ptr<float>(),
    SS.data_ptr<float>(),
    reinterpret_cast<__nv_bfloat16*>(Z.data_ptr<at::BFloat16>()),
    B, T, d_model,
  };

  out_test<config<1, 8, 8.0f, 10, 32, 0, 0, 1, 8, 0, 0>>(out_test_params, at::cuda::getCurrentCUDAStream());
}

template<typename CONFIG>
__host__ void gate_test(gate::test_params &gate_test_params, cudaStream_t stream) {
  gate::test<typename CONFIG::GATE> gate_test;

  // prepare kernel inputs
  gate::globals gate_globals = gate_test.prepare_kernel_inputs(gate_test_params);

  globals g{qkv::globals{}, mha::globals{}, out::globals{}, gate_globals, down::globals{}, nullptr, nullptr, nullptr, nullptr, 1};

  // set kernel attributes
  constexpr int smem_size = CONFIG::SMEM_SIZE;
  CHECK_CUDA(cudaFuncSetAttribute(kernel<CONFIG>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size));

  // prepare kernel launch config
  dim3 grid(NUM_CLUSTERS);
  dim3 block(CTA_SIZE);
  util::LaunchConfig launch_config(grid, block, smem_size, stream, CLUSTER_SIZE, CLUSTER_SIZE);

  // launch kernel
  CHECK_CUDA(cudaLaunchKernelEx(launch_config, kernel<CONFIG>, g));
  CHECK_CUDA(cudaGetLastError());
  CHECK_CUDA(cudaStreamSynchronize(stream));
}

__host__
void gate_test_entrypoint(const at::Tensor& X, const at::Tensor& WG, const at::Tensor& WU, const at::Tensor& ROW_SCALE,
                          at::Tensor& Z,
                          uint32_t B, uint32_t T, uint32_t d_model, uint32_t d_mlp) {
  gate::test_params gate_test_params{
    reinterpret_cast<__nv_bfloat16*>(X.data_ptr<at::BFloat16>()),
    reinterpret_cast<__nv_bfloat16*>(WG.data_ptr<at::BFloat16>()),
    reinterpret_cast<__nv_bfloat16*>(WU.data_ptr<at::BFloat16>()),
    ROW_SCALE.data_ptr<float>(),
    reinterpret_cast<__nv_bfloat16*>(Z.data_ptr<at::BFloat16>()),
    B, T, d_model, d_mlp,
  };

  gate_test<config<1, 8, 8.0f, 10, 32, 0, 0, 1, 8, 0, 0>>(gate_test_params, at::cuda::getCurrentCUDAStream());
}

template<typename CONFIG>
__host__ void down_test(down::test_params &down_test_params, cudaStream_t stream) {
  down::test<typename CONFIG::DOWN> down_test;

  // prepare kernel inputs
  down::globals down_globals = down_test.prepare_kernel_inputs(down_test_params);

  globals g{qkv::globals{}, mha::globals{}, out::globals{}, gate::globals{}, down_globals, nullptr, nullptr, nullptr, nullptr, 1};

  // set kernel attributes
  constexpr int smem_size = CONFIG::SMEM_SIZE;
  CHECK_CUDA(cudaFuncSetAttribute(kernel<CONFIG>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size));

  // prepare kernel launch config
  dim3 grid(NUM_CLUSTERS);
  dim3 block(CTA_SIZE);
  util::LaunchConfig launch_config(grid, block, smem_size, stream, CLUSTER_SIZE, CLUSTER_SIZE);

  // launch kernel
  CHECK_CUDA(cudaLaunchKernelEx(launch_config, kernel<CONFIG>, g));
  CHECK_CUDA(cudaGetLastError());
  CHECK_CUDA(cudaStreamSynchronize(stream));
}

__host__
void down_test_entrypoint(const at::Tensor& X, const at::Tensor& W, const at::Tensor& R, const at::Tensor& GAMMA,
                          at::Tensor& RS, at::Tensor& SS, at::Tensor& Z,
                          uint32_t B, uint32_t T, uint32_t d_model, uint32_t d_mlp) {
  down::test_params down_test_params{
    reinterpret_cast<__nv_bfloat16*>(X.data_ptr<at::BFloat16>()),
    reinterpret_cast<__nv_bfloat16*>(W.data_ptr<at::BFloat16>()),
    R.data_ptr<float>(),
    reinterpret_cast<__nv_bfloat16*>(GAMMA.data_ptr<at::BFloat16>()),
    RS.data_ptr<float>(),
    SS.data_ptr<float>(),
    reinterpret_cast<__nv_bfloat16*>(Z.data_ptr<at::BFloat16>()),
    B, T, d_model, d_mlp,
  };

  down_test<config<1, 8, 8.0f, 10, 32, 0, 0, 1, 8, 0, 0>>(down_test_params, at::cuda::getCurrentCUDAStream());
}

template<typename CONFIG>
__host__ void test(qkv::test_params &qkv_test_params,
                   mha::test_params &mha_test_params,
                   out::test_params &out_test_params,
                   gate::test_params &gate_test_params,
                   down::test_params &down_test_params,
                   cudaStream_t stream) {
  qkv::test<typename CONFIG::QKV> qkv_test;
  mha::test<typename CONFIG::MHA> mha_test;
  out::test<typename CONFIG::OUT> out_test;
  gate::test<typename CONFIG::GATE> gate_test;
  down::test<typename CONFIG::DOWN> down_test;

  // prepare kernel inputs
  qkv::globals qkv_globals = qkv_test.prepare_kernel_inputs(qkv_test_params);
  mha::globals mha_globals = mha_test.prepare_kernel_inputs(mha_test_params);
  out::globals out_globals = out_test.prepare_kernel_inputs(out_test_params);
  gate::globals gate_globals = gate_test.prepare_kernel_inputs(gate_test_params);
  down::globals down_globals = down_test.prepare_kernel_inputs(down_test_params);

  uint32_t* qkv_mha_ptr;
  CHECK_CUDA(cudaMalloc(&qkv_mha_ptr, sizeof(uint32_t)));
  CHECK_CUDA(cudaMemsetAsync(qkv_mha_ptr, 0, sizeof(uint32_t), stream));

  uint32_t* mha_out_ptr;
  CHECK_CUDA(cudaMalloc(&mha_out_ptr, sizeof(uint32_t)));
  CHECK_CUDA(cudaMemsetAsync(mha_out_ptr, 0, sizeof(uint32_t), stream));

  uint32_t* out_gate_ptr;
  CHECK_CUDA(cudaMalloc(&out_gate_ptr, sizeof(uint32_t)));
  CHECK_CUDA(cudaMemsetAsync(out_gate_ptr, 0, sizeof(uint32_t), stream));

  uint32_t* gate_down_ptr;
  CHECK_CUDA(cudaMalloc(&gate_down_ptr, sizeof(uint32_t)));
  CHECK_CUDA(cudaMemsetAsync(gate_down_ptr, 0, sizeof(uint32_t), stream));

  globals g{qkv_globals, mha_globals, out_globals, gate_globals, down_globals, qkv_mha_ptr, mha_out_ptr, out_gate_ptr, gate_down_ptr, 1};

  // set kernel attributes
  constexpr int smem_size = CONFIG::SMEM_SIZE;
  CHECK_CUDA(cudaFuncSetAttribute(kernel<CONFIG>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size));

  // prepare kernel launch config
  dim3 grid(NUM_CLUSTERS);
  dim3 block(CTA_SIZE);
  util::LaunchConfig launch_config(grid, block, smem_size, stream, CLUSTER_SIZE, CLUSTER_SIZE);

  // launch kernel
  CHECK_CUDA(cudaLaunchKernelEx(launch_config, kernel<CONFIG>, g));
  CHECK_CUDA(cudaGetLastError());
  CHECK_CUDA(cudaStreamSynchronize(stream));

  // check every cluster arrived once on the qkv -> mha grid sync
  uint32_t qkv_mha;
  CHECK_CUDA(cudaMemcpy(&qkv_mha, qkv_mha_ptr, sizeof(uint32_t), cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaFree(qkv_mha_ptr));
  if (qkv_mha != NUM_CLUSTERS) {
    throw std::runtime_error("qkv -> mha grid sync count " + std::to_string(qkv_mha) + " != " + std::to_string(NUM_CLUSTERS));
  }

  // check every cluster arrived once on the mha -> out grid sync
  uint32_t mha_out;
  CHECK_CUDA(cudaMemcpy(&mha_out, mha_out_ptr, sizeof(uint32_t), cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaFree(mha_out_ptr));
  if (mha_out != NUM_CLUSTERS) {
    throw std::runtime_error("mha -> out grid sync count " + std::to_string(mha_out) + " != " + std::to_string(NUM_CLUSTERS));
  }

  // check every cluster arrived once on the out -> gate grid sync
  uint32_t out_gate;
  CHECK_CUDA(cudaMemcpy(&out_gate, out_gate_ptr, sizeof(uint32_t), cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaFree(out_gate_ptr));
  if (out_gate != NUM_CLUSTERS) {
    throw std::runtime_error("out -> gate grid sync count " + std::to_string(out_gate) + " != " + std::to_string(NUM_CLUSTERS));
  }

  // check every cluster arrived once on the gate -> down grid sync
  uint32_t gate_down;
  CHECK_CUDA(cudaMemcpy(&gate_down, gate_down_ptr, sizeof(uint32_t), cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaFree(gate_down_ptr));
  if (gate_down != NUM_CLUSTERS) {
    throw std::runtime_error("gate -> down grid sync count " + std::to_string(gate_down) + " != " + std::to_string(NUM_CLUSTERS));
  }
}

__host__
void test_entrypoint(const at::Tensor& X, const at::Tensor& WQKV, const at::Tensor& QKV_ROW_SCALE, const at::Tensor& ROPE,
                     const at::Tensor& GAMMA_Q, const at::Tensor& GAMMA_K, at::Tensor& QKV,
                     at::Tensor& O,
                     const at::Tensor& WO, const at::Tensor& R, const at::Tensor& GAMMA1,
                     at::Tensor& RS1, at::Tensor& SS1, at::Tensor& Z1,
                     const at::Tensor& WG, const at::Tensor& WU, const at::Tensor& ROW_SCALE,
                     at::Tensor& Z2,
                     const at::Tensor& WD, const at::Tensor& GAMMA2,
                     at::Tensor& RS2, at::Tensor& SS2, at::Tensor& Z3,
                     uint32_t B, uint32_t T, uint32_t d_model, uint32_t d_kv, uint32_t d_mlp) {
  qkv::test_params qkv_test_params{
    reinterpret_cast<__nv_bfloat16*>(X.data_ptr<at::BFloat16>()),
    reinterpret_cast<__nv_bfloat16*>(WQKV.data_ptr<at::BFloat16>()),
    QKV_ROW_SCALE.data_ptr<float>(),
    ROPE.data_ptr<float>(),
    GAMMA_Q.data_ptr<float>(),
    GAMMA_K.data_ptr<float>(),
    reinterpret_cast<__nv_bfloat16*>(QKV.data_ptr<at::BFloat16>()),
    B, T, d_model, d_kv,
  };

  __nv_bfloat16* qkv_ptr = reinterpret_cast<__nv_bfloat16*>(QKV.data_ptr<at::BFloat16>());
  const uint32_t qkv_row_stride = d_model + d_kv + d_kv;
  mha::test_params mha_test_params{
    qkv_ptr,
    qkv_ptr + d_model,
    qkv_ptr + d_model + d_kv,
    reinterpret_cast<__nv_bfloat16*>(O.data_ptr<at::BFloat16>()),
    B, T, d_model, d_kv, qkv_row_stride, qkv_row_stride,
  };

  out::test_params out_test_params{
    reinterpret_cast<__nv_bfloat16*>(O.data_ptr<at::BFloat16>()),
    reinterpret_cast<__nv_bfloat16*>(WO.data_ptr<at::BFloat16>()),
    R.data_ptr<float>(),
    reinterpret_cast<__nv_bfloat16*>(GAMMA1.data_ptr<at::BFloat16>()),
    RS1.data_ptr<float>(),
    SS1.data_ptr<float>(),
    reinterpret_cast<__nv_bfloat16*>(Z1.data_ptr<at::BFloat16>()),
    B, T, d_model,
  };

  gate::test_params gate_test_params{
    reinterpret_cast<__nv_bfloat16*>(Z1.data_ptr<at::BFloat16>()),
    reinterpret_cast<__nv_bfloat16*>(WG.data_ptr<at::BFloat16>()),
    reinterpret_cast<__nv_bfloat16*>(WU.data_ptr<at::BFloat16>()),
    ROW_SCALE.data_ptr<float>(),
    reinterpret_cast<__nv_bfloat16*>(Z2.data_ptr<at::BFloat16>()),
    B, T, d_model, d_mlp,
  };

  down::test_params down_test_params{
    reinterpret_cast<__nv_bfloat16*>(Z2.data_ptr<at::BFloat16>()),
    reinterpret_cast<__nv_bfloat16*>(WD.data_ptr<at::BFloat16>()),
    RS1.data_ptr<float>(),
    reinterpret_cast<__nv_bfloat16*>(GAMMA2.data_ptr<at::BFloat16>()),
    RS2.data_ptr<float>(),
    SS2.data_ptr<float>(),
    reinterpret_cast<__nv_bfloat16*>(Z3.data_ptr<at::BFloat16>()),
    B, T, d_model, d_mlp,
  };

  test<config<1, 8, 8.0f, 10, 32, 0, 0, 1, 8, 0, 0>>(qkv_test_params, mha_test_params, out_test_params, gate_test_params, down_test_params, at::cuda::getCurrentCUDAStream());
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("qkv_test_entrypoint", &qkv_test_entrypoint,
        pybind11::arg("X"), pybind11::arg("W"), pybind11::arg("ROW_SCALE"), pybind11::arg("ROPE"),
        pybind11::arg("GAMMA_Q"), pybind11::arg("GAMMA_K"), pybind11::arg("Z"),
        pybind11::arg("B"), pybind11::arg("T"), pybind11::arg("d_model"), pybind11::arg("d_kv"));

  m.def("mha_test_entrypoint", &mha_test_entrypoint,
        pybind11::arg("Q"), pybind11::arg("K"), pybind11::arg("V"), pybind11::arg("O"),
        pybind11::arg("B"), pybind11::arg("T"), pybind11::arg("d_model"), pybind11::arg("d_kv"));

  m.def("out_test_entrypoint", &out_test_entrypoint,
        pybind11::arg("X"), pybind11::arg("W"), pybind11::arg("R"), pybind11::arg("GAMMA"),
        pybind11::arg("RS"), pybind11::arg("SS"), pybind11::arg("Z"),
        pybind11::arg("B"), pybind11::arg("T"), pybind11::arg("d_model"));

  m.def("gate_test_entrypoint", &gate_test_entrypoint,
        pybind11::arg("X"), pybind11::arg("WG"), pybind11::arg("WU"), pybind11::arg("ROW_SCALE"),
        pybind11::arg("Z"),
        pybind11::arg("B"), pybind11::arg("T"), pybind11::arg("d_model"), pybind11::arg("d_mlp"));

  m.def("down_test_entrypoint", &down_test_entrypoint,
        pybind11::arg("X"), pybind11::arg("W"), pybind11::arg("R"), pybind11::arg("GAMMA"),
        pybind11::arg("RS"), pybind11::arg("SS"), pybind11::arg("Z"),
        pybind11::arg("B"), pybind11::arg("T"), pybind11::arg("d_model"), pybind11::arg("d_mlp"));

  m.def("test_entrypoint", &test_entrypoint,
        // qkv test params
        pybind11::arg("X"), pybind11::arg("WQKV"), pybind11::arg("QKV_ROW_SCALE"), pybind11::arg("ROPE"),
        pybind11::arg("GAMMA_Q"), pybind11::arg("GAMMA_K"), pybind11::arg("QKV"),
        // mha test params
        pybind11::arg("O"),
        // out test params
        pybind11::arg("WO"), pybind11::arg("R"), pybind11::arg("GAMMA1"),
        pybind11::arg("RS1"), pybind11::arg("SS1"), pybind11::arg("Z1"),
        // gate test params
        pybind11::arg("WG"), pybind11::arg("WU"), pybind11::arg("ROW_SCALE"),
        pybind11::arg("Z2"),
        // down test params
        pybind11::arg("WD"), pybind11::arg("GAMMA2"),
        pybind11::arg("RS2"), pybind11::arg("SS2"), pybind11::arg("Z3"),
        pybind11::arg("B"), pybind11::arg("T"), pybind11::arg("d_model"), pybind11::arg("d_kv"), pybind11::arg("d_mlp"));
}

#endif
