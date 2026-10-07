#include <cuda.h>
#include <cuda_bf16.h>
#include "../common.cuh"
#include "macros.cuh"
#include "util.cuh"

namespace util = bench::util;

namespace tasks::mha {

template<uint32_t _LOAD_PIPE_FREE_MBAR_OFFSET, uint32_t _COMPUTE_PIPE_FREE_MBAR_OFFSET, uint32_t _STORE_PIPE_FREE_MBAR_OFFSET,
         uint32_t _MBAR_OFFSET, float _RESCALE_THRESHOLD, uint32_t _APPROX_PERCENT, uint32_t _HEADS_PER_GROUP>
struct config {
  // head dim
  static constexpr uint32_t D = 128;

  // gqa config
  static constexpr uint32_t GQA_RATIO = 4;
  static constexpr uint32_t HEADS_PER_GROUP = _HEADS_PER_GROUP;

  // tma swizzle dims
  static constexpr uint32_t LOAD_TMA_K = 64;
  static constexpr uint32_t STORE_TMA_K = 64;

  // mma contraction dim
  static constexpr uint32_t MMA_K = 16;

  struct S {
    // output s tile dims
    static constexpr uint32_t BM = 128;
    static constexpr uint32_t BN = 128;
    static constexpr uint32_t BK = 64;

    // q load pipe
    static constexpr uint32_t Q_PIPE_DEPTH = 4;
    static constexpr uint32_t Q_MMA_PIPE_DEPTH = 2;
    static constexpr uint32_t Q_PIPE_BUFFER_SIZE = BM * BK * sizeof(__nv_bfloat16);
    static constexpr uint32_t Q_PIPE_OFFSET = 0;

    static constexpr uint32_t Q_PIPE_MBARS = Q_PIPE_DEPTH * 2;
    static constexpr uint32_t Q_PIPE_MBAR_OFFSET = _MBAR_OFFSET;

    // k load pipe
    static constexpr uint32_t K_PIPE_DEPTH = 8;
    static constexpr uint32_t K_PIPE_BUFFER_SIZE = (BN >> 1) * BK * sizeof(__nv_bfloat16);
    static constexpr uint32_t K_PIPE_OFFSET = Q_PIPE_OFFSET + (Q_PIPE_DEPTH * Q_PIPE_BUFFER_SIZE);

    static constexpr uint32_t K_PIPE_MBARS = K_PIPE_DEPTH * 2;
    static constexpr uint32_t K_PIPE_MBAR_OFFSET = Q_PIPE_MBAR_OFFSET + (Q_PIPE_MBARS * 8);

    // s compute pipe
    static constexpr uint32_t S_PIPE_DEPTH = 2;
    static constexpr uint32_t S_PIPE_BUFFER_WIDTH = BN;
    static constexpr uint32_t S_PIPE_OFFSET = 0;

    static constexpr uint32_t S_PIPE_MBARS = S_PIPE_DEPTH * 2;
    static constexpr uint32_t S_PIPE_MBAR_OFFSET = K_PIPE_MBAR_OFFSET + (K_PIPE_MBARS * 8);

    // mma instruction descriptor
    static constexpr uint32_t I_DESC = (1U << 4U)               // D = f32
                                     | (1U << 7U)               // A = bf16
                                     | (1U << 10U)              // B = bf16
                                     | (BN >> 3U << 17U)        // N dim
                                     | ((BM * 2) >> 4U << 24U); // M dim

    // contraction axis chunk degree
    static constexpr uint32_t GRID_K = D / BK;

    // totals
    static constexpr uint32_t MBARS = Q_PIPE_MBARS + K_PIPE_MBARS + S_PIPE_MBARS;
  };

  struct O {
    // output o tile dims
    static constexpr uint32_t BM = 128;
    static constexpr uint32_t BN = D;
    static constexpr uint32_t BK = 128;

    // p softmax pipe
    static constexpr uint32_t P_PIPE_DEPTH = 2;
    static constexpr uint32_t P_PIPE_BUFFER_WIDTH = BK >> 1;
    static constexpr uint32_t P_PIPE_OFFSET = S::S_PIPE_OFFSET + (S::S_PIPE_DEPTH * S::BN);

    static constexpr uint32_t P_PIPE_MBARS = P_PIPE_DEPTH * 2;
    static constexpr uint32_t P_PIPE_MBAR_OFFSET = S::S_PIPE_MBAR_OFFSET + (S::S_PIPE_MBARS * 8);

    // v load pipe
    static constexpr uint32_t V_PIPE_DEPTH = 4;
    static constexpr uint32_t V_PIPE_BUFFER_SIZE = BK * (BN >> 1) * sizeof(__nv_bfloat16);
    static constexpr uint32_t V_PIPE_OFFSET = S::K_PIPE_OFFSET + (S::K_PIPE_DEPTH * S::K_PIPE_BUFFER_SIZE);

    static constexpr uint32_t V_PIPE_MBARS = V_PIPE_DEPTH * 2;
    static constexpr uint32_t V_PIPE_MBAR_OFFSET = P_PIPE_MBAR_OFFSET + (P_PIPE_MBARS * 8);

    // o compute pipe
    static constexpr uint32_t O_PIPE_DEPTH = 1;
    static constexpr uint32_t O_PIPE_OFFSET = P_PIPE_OFFSET + (P_PIPE_DEPTH * P_PIPE_BUFFER_WIDTH);

    static constexpr uint32_t O_PIPE_MBARS = O_PIPE_DEPTH * 2;
    static constexpr uint32_t O_PIPE_MBAR_OFFSET = V_PIPE_MBAR_OFFSET + (V_PIPE_MBARS * 8);

    // internal store warpgroup barrier
    static constexpr uint32_t STORE_BARRIER = 10;

    // o store pipe
    static constexpr uint32_t STORE_PIPE_DEPTH = 2;
    static constexpr uint32_t STORE_PIPE_BUFFER_SIZE = BM * STORE_TMA_K * sizeof(__nv_bfloat16);
    static constexpr uint32_t STORE_PIPE_OFFSET = V_PIPE_OFFSET + (V_PIPE_DEPTH * V_PIPE_BUFFER_SIZE);

    static constexpr uint32_t STORE_STAGES = BN / STORE_TMA_K;
    static constexpr uint32_t STORE_PIPE_BUFFER_WIDTH = STORE_TMA_K * sizeof(__nv_bfloat16);

    // mma stages
    static constexpr uint32_t MMA_STAGES = BK / MMA_K / 4;

    // mma instruction descriptor
    static constexpr uint32_t I_DESC = (1U << 4U)               // D = f32
                                     | (1U << 7U)               // A = bf16
                                     | (1U << 10U)              // B = bf16
                                     | (1U << 16U)              // B = mn-major
                                     | (BN >> 3U << 17U)        // N dim
                                     | ((BM * 2) >> 4U << 24U); // M dim

    // task height
    static constexpr uint32_t TASK_HEIGHT = 2 * BM;

    // totals
    static constexpr uint32_t MBARS = P_PIPE_MBARS + V_PIPE_MBARS + O_PIPE_MBARS;
  };

  struct SOFTMAX {
    static constexpr float LAMBDA = 1.4426950408889634f / 11.313708498984761f;
    static constexpr float RESCALE_THRESHOLD = _RESCALE_THRESHOLD;
    static constexpr uint32_t APPROX_PERCENT = _APPROX_PERCENT;

    struct COUNTS {
      struct FULL {
        static constexpr uint32_t POLYNOMIAL = S::BN * APPROX_PERCENT / 100;
        static constexpr uint32_t MUFU = S::BN - POLYNOMIAL;
      };
      struct HALF {
        static constexpr uint32_t POLYNOMIAL = (S::BN >> 1) * APPROX_PERCENT / 100;
        static constexpr uint32_t MUFU = (S::BN >> 1) - POLYNOMIAL;
      };
      struct QUARTER {
        static constexpr uint32_t POLYNOMIAL = (S::BN >> 2) * APPROX_PERCENT / 100;
        static constexpr uint32_t MUFU = (S::BN >> 2) - POLYNOMIAL;
      };
    };

    // softmax payload pipe (payload = [max])
    static constexpr uint32_t SOFTMAX_PAYLOAD_PIPE_DEPTH = O::BM;
    static constexpr uint32_t SOFTMAX_PAYLOAD_PIPE_BUFFER_SIZE = sizeof(float);
    static constexpr uint32_t SOFTMAX_PAYLOAD_PIPE_OFFSET = O::STORE_PIPE_OFFSET + (O::STORE_PIPE_DEPTH * O::STORE_PIPE_BUFFER_SIZE);

    // softmax - softmax warpgroup barrier
    static constexpr uint32_t SOFTMAX_PAYLOAD_A_BARRIER = 2;
    static constexpr uint32_t SOFTMAX_PAYLOAD_B_BARRIER = 3;

    // correction payload pipe (payload = [rescale_factor])
    static constexpr uint32_t CORRECTION_PAYLOAD_PIPE_DEPTH = O::BM;
    static constexpr uint32_t CORRECTION_PAYLOAD_PIPE_BUFFER_SIZE = sizeof(float);
    static constexpr uint32_t CORRECTION_PAYLOAD_PIPE_OFFSET = SOFTMAX_PAYLOAD_PIPE_OFFSET + (SOFTMAX_PAYLOAD_PIPE_DEPTH * SOFTMAX_PAYLOAD_PIPE_BUFFER_SIZE);

    // softmax - correction warpgroup barriers
    static constexpr uint32_t CORRECTION_PAYLOAD_EMPTY_BARRIER = 4;
    static constexpr uint32_t CORRECTION_PAYLOAD_FULL_BARRIER = 5;

    // store payload pipe (payload = [normalizer])
    static constexpr uint32_t STORE_PAYLOAD_PIPE_DEPTH = 2 * O::BM;
    static constexpr uint32_t STORE_PAYLOAD_PIPE_BUFFER_SIZE = sizeof(float);
    static constexpr uint32_t STORE_PAYLOAD_PIPE_OFFSET = CORRECTION_PAYLOAD_PIPE_OFFSET + (CORRECTION_PAYLOAD_PIPE_DEPTH * CORRECTION_PAYLOAD_PIPE_BUFFER_SIZE);

    // softmax - store warpgroup barriers
    static constexpr uint32_t STORE_PAYLOAD_EMPTY_BARRIER = 6;
    static constexpr uint32_t STORE_PAYLOAD_FULL_BARRIER = 8;

    // totals
    static constexpr uint32_t SMEM_SIZE = STORE_PAYLOAD_PIPE_DEPTH * STORE_PAYLOAD_PIPE_BUFFER_SIZE;
  };

  // global pipe free mbarriers
  static constexpr uint32_t LOAD_PIPE_FREE_MBAR_OFFSET = _LOAD_PIPE_FREE_MBAR_OFFSET;
  static constexpr uint32_t COMPUTE_PIPE_FREE_MBAR_OFFSET = _COMPUTE_PIPE_FREE_MBAR_OFFSET;
  static constexpr uint32_t STORE_PIPE_FREE_MBAR_OFFSET = _STORE_PIPE_FREE_MBAR_OFFSET;

  // local totals
  static constexpr uint32_t MBARS = S::MBARS + O::MBARS;
  static constexpr uint32_t SMEM_SIZE = SOFTMAX::SMEM_SIZE;

  static_assert(O::TASK_HEIGHT == S::BM * 2);
  static_assert(O::BK == S::BN);
};

struct globals {
  const CUtensorMap q_tmap;
  const CUtensorMap k_tmap;
  const CUtensorMap v_tmap;
  const CUtensorMap o_tmap;

  const uint32_t B;
  const uint32_t T;
  const uint32_t d_model;
};

struct task {
  uint32_t m_blk;
  uint32_t row;
  uint32_t q_head;
  uint32_t kv_head;
};

template<typename CONFIG>
__device__ __forceinline__
task decode_task(uint32_t task_id, uint32_t B, uint32_t T, uint32_t d_model) {
  const uint32_t heads_per_sequence = d_model / CONFIG::D;
  const uint32_t heads_per_batch = B * heads_per_sequence;

  const uint32_t tasks_per_head = T / CONFIG::O::TASK_HEIGHT;
  const uint32_t tasks_per_group = tasks_per_head * CONFIG::HEADS_PER_GROUP;
  const uint32_t group = task_id / tasks_per_group;
  const uint32_t group_start_head = group * CONFIG::HEADS_PER_GROUP;
  const uint32_t group_heads = min(CONFIG::HEADS_PER_GROUP, heads_per_batch - group_start_head);
  const uint32_t local_id = task_id - (group * tasks_per_group);

  const uint32_t head_id = group_start_head + (local_id % group_heads);
  const uint32_t sequence = head_id / heads_per_sequence;

  task t;
  t.m_blk = tasks_per_head - 1 - (local_id / group_heads);
  t.row = sequence * T;
  t.q_head = head_id % heads_per_sequence;
  t.kv_head = t.q_head / CONFIG::GQA_RATIO;
  return t;
}

template<typename CONFIG>
__device__ __forceinline__
void mbarrier_init(const uint32_t __mbar_base_addr) {
  const uint32_t q_pipe_mbar_addr = __mbar_base_addr + CONFIG::S::Q_PIPE_MBAR_OFFSET;
  const uint32_t k_pipe_mbar_addr = __mbar_base_addr + CONFIG::S::K_PIPE_MBAR_OFFSET;
  const uint32_t s_pipe_mbar_addr = __mbar_base_addr + CONFIG::S::S_PIPE_MBAR_OFFSET;
  const uint32_t p_pipe_mbar_addr = __mbar_base_addr + CONFIG::O::P_PIPE_MBAR_OFFSET;
  const uint32_t v_pipe_mbar_addr = __mbar_base_addr + CONFIG::O::V_PIPE_MBAR_OFFSET;
  const uint32_t o_pipe_mbar_addr = __mbar_base_addr + CONFIG::O::O_PIPE_MBAR_OFFSET;

  // initialize q load pipe mbarriers
  #pragma unroll
  for (int i = 0; i < CONFIG::S::Q_PIPE_DEPTH; i++) {
    // cta 0 and cta 1 load warps send tma completion signal to cta 0
    const uint32_t tma_mbar_addr = q_pipe_mbar_addr + (i * 16);
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(tma_mbar_addr), "n"(2));

    // cta 0 compute warp sends mma completion signal to both cta 0 and cta 1
    const uint32_t mma_mbar_addr = tma_mbar_addr + 8;
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(mma_mbar_addr), "n"(1));
  }

  // initialize k load pipe mbarriers
  #pragma unroll
  for (int i = 0; i < CONFIG::S::K_PIPE_DEPTH; i++) {
    // cta 0 and cta 1 load warps send tma completion signal to cta 0
    const uint32_t tma_mbar_addr = k_pipe_mbar_addr + (i * 16);
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(tma_mbar_addr), "n"(2));

    // cta 0 compute warp sends mma completion signal to both cta 0 and cta 1
    const uint32_t mma_mbar_addr = tma_mbar_addr + 8;
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(mma_mbar_addr), "n"(1));
  }

  // initialize s compute pipe mbarriers
  #pragma unroll
  for (int i = 0; i < CONFIG::S::S_PIPE_DEPTH; i++) {
    // cta 0 compute warp sends compute completion signal to both cta 0 and cta 1
    const uint32_t compute_mbar_addr = s_pipe_mbar_addr + (i * 16);
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(compute_mbar_addr), "n"(1));

    // cta 0 and cta 1 softmax warpgroups send drain completion signal to cta 0
    const uint32_t drain_mbar_addr = compute_mbar_addr + 8;
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(drain_mbar_addr), "n"(8));
  }

  // initialize p softmax pipe mbarriers
  #pragma unroll
  for (int i = 0; i < CONFIG::O::P_PIPE_DEPTH; i++) {
    // cta 0 and cta 1 softmax warpgroups send softmax completion signal to cta 0
    // cta 0 and cta 1 correction warpgroups send correction completion signal to cta 0
    const uint32_t softmax_mbar_addr = p_pipe_mbar_addr + (i * 16);
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(softmax_mbar_addr), "n"(16));

    // cta 0 compute warp sends mma completion signal to both cta 0 and cta 1
    const uint32_t mma_mbar_addr = softmax_mbar_addr + 8;
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(mma_mbar_addr), "n"(1));
  }

  // initialize v load pipe mbarriers
  #pragma unroll
  for (int i = 0; i < CONFIG::O::V_PIPE_DEPTH; i++) {
    // cta 0 and cta 1 load warps send tma completion signal to cta 0
    const uint32_t tma_mbar_addr = v_pipe_mbar_addr + (i * 16);
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(tma_mbar_addr), "n"(2));

    // cta 0 compute warp sends mma completion signal to both cta 0 and cta 1
    const uint32_t mma_mbar_addr = tma_mbar_addr + 8;
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(mma_mbar_addr), "n"(1));
  }

  // initialize o compute pipe mbarriers
  #pragma unroll
  for (int i = 0; i < CONFIG::O::O_PIPE_DEPTH; i++) {
    // cta 0 compute warp sends compute completion signal to both cta 0 and cta 1
    const uint32_t compute_mbar_addr = o_pipe_mbar_addr + (i * 16);
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(compute_mbar_addr), "n"(1));

    // cta 0 and cta 1 store warpgroups send drain completion signal to cta 0
    const uint32_t drain_mbar_addr = compute_mbar_addr + 8;
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(drain_mbar_addr), "n"(8));
  }
}

template<typename CONFIG>
__device__ __forceinline__
void producer_warpgroup(const globals &g,
                        const uint32_t warp_id,
                        const uint32_t __smem_base_addr, const uint32_t __mbar_base_addr, const uint32_t __tmem_base_addr,
                        const uint32_t cluster_id, const uint32_t cta_rank) {
  const uint32_t num_tasks = g.B * (g.d_model / CONFIG::D) * (g.T / CONFIG::O::TASK_HEIGHT);

  uint32_t bitfield = 0xFFFF0000;

  if (warp_id == 0 && elect_thread()) {
    // create q cache policy
    uint64_t q_cache_policy;
    constexpr float q_fraction = 1.0f;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, %1;\n" : "=l"(q_cache_policy) : "f"(q_fraction));

    // create k cache policy
    uint64_t k_cache_policy;
    constexpr float k_fraction = 1.0f;
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, %1;\n" : "=l"(k_cache_policy) : "f"(k_fraction));

    uint32_t q_buf_idx = 0;
    uint32_t k_buf_idx = 0;

    const uint32_t q_pipe_addr = __smem_base_addr + CONFIG::S::Q_PIPE_OFFSET;
    const uint32_t k_pipe_addr = __smem_base_addr + CONFIG::S::K_PIPE_OFFSET;

    const uint32_t q_pipe_mbar_addr = __mbar_base_addr + CONFIG::S::Q_PIPE_MBAR_OFFSET;
    const uint32_t k_pipe_mbar_addr = __mbar_base_addr + CONFIG::S::K_PIPE_MBAR_OFFSET;

    for (int task_id = cluster_id; task_id < num_tasks; task_id += NUM_CLUSTERS) {
      const task t = decode_task<CONFIG>(task_id, g.B, g.T, g.d_model);
      const uint32_t task_start_m = t.m_blk * CONFIG::O::TASK_HEIGHT;
      const uint32_t task_finish_m = task_start_m + CONFIG::O::TASK_HEIGHT;
      const uint32_t num_s_tiles = (task_finish_m + (CONFIG::S::BN - 1)) / CONFIG::S::BN;
      const uint32_t offset_m = t.row + task_start_m + (cta_rank * CONFIG::O::BM);

      // unroll first s tile
      {
        const uint32_t offset_n = t.row + (cta_rank * (CONFIG::S::BN >> 1));

        #pragma unroll
        for (int iter_k = 0; iter_k < CONFIG::S::GRID_K; iter_k++) {
          // wait on q mma mbarrier
          const uint32_t q_mma_mbar_addr = q_pipe_mbar_addr + (q_buf_idx * 16) + 8;
          mbarrier_try_wait(q_mma_mbar_addr, (bitfield >> 16) & 0x1);

          // cta 0 and cta 1 execute arrive / expect-tx operation on cta 0 q tma mbarrier
          const uint32_t q_tma_mbar_addr = (q_pipe_mbar_addr + (q_buf_idx * 16)) & 0xFEFFFFFF;
          asm volatile("mbarrier.arrive.expect_tx.relaxed.cta.shared::cluster.b64 _, [%0], %1;\n"
                      :: "r"(q_tma_mbar_addr), "r"(CONFIG::S::Q_PIPE_BUFFER_SIZE) : "memory");

          // issue q tma
          // cta 0 and cta 1 execute complete-tx operation on cta 0 q tma mbarrier
          const uint32_t q_buf_addr = q_pipe_addr + (q_buf_idx * CONFIG::S::Q_PIPE_BUFFER_SIZE);
          asm volatile("cp.async.bulk.tensor.4d.shared::cta.global.mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint [%0], [%1, {%2, %3, %4, %5}], [%6], %7;\n"
                      :: "r"(q_buf_addr), "l"((const void*)&g.q_tmap), "r"(0), "r"(iter_k), "r"(t.q_head), "r"(offset_m), "r"(q_tma_mbar_addr), "l"(q_cache_policy) : "memory");

          // flip q mma phase when cycle through q pipe buffers
          q_buf_idx = (q_buf_idx + 1) % CONFIG::S::Q_PIPE_DEPTH;
          if (q_buf_idx == 0) {
            bitfield ^= (0x1 << 16);
          }
        }

        #pragma unroll
        for (int iter_k = 0; iter_k < CONFIG::S::GRID_K; iter_k++) {
          // wait on k mma mbarrier
          const uint32_t k_mma_mbar_addr = k_pipe_mbar_addr + (k_buf_idx * 16) + 8;
          mbarrier_try_wait(k_mma_mbar_addr, (bitfield >> 17) & 0x1);

          // cta 0 and cta 1 execute arrive / expect-tx operation on cta 0 k tma mbarrier
          const uint32_t k_tma_mbar_addr = (k_pipe_mbar_addr + (k_buf_idx * 16)) & 0xFEFFFFFF;
          asm volatile("mbarrier.arrive.expect_tx.relaxed.cta.shared::cluster.b64 _, [%0], %1;\n"
                      :: "r"(k_tma_mbar_addr), "r"(CONFIG::S::K_PIPE_BUFFER_SIZE) : "memory");

          // issue k tma
          // cta 0 and cta 1 execute complete-tx operation on cta 0 k tma mbarrier
          const uint32_t k_buf_addr = k_pipe_addr + (k_buf_idx * CONFIG::S::K_PIPE_BUFFER_SIZE);
          asm volatile("cp.async.bulk.tensor.4d.shared::cta.global.mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint [%0], [%1, {%2, %3, %4, %5}], [%6], %7;\n"
                      :: "r"(k_buf_addr), "l"((const void*)&g.k_tmap), "r"(0), "r"(iter_k), "r"(t.kv_head), "r"(offset_n), "r"(k_tma_mbar_addr), "l"(k_cache_policy) : "memory");

          // flip k mma phase when cycle through k pipe buffers
          k_buf_idx = (k_buf_idx + 1) % CONFIG::S::K_PIPE_DEPTH;
          if (k_buf_idx == 0) {
            bitfield ^= (0x1 << 17);
          }
        }
      }

      for (int iter_s = 1; iter_s < num_s_tiles; iter_s++) {
        const uint32_t offset_n = t.row + (iter_s * CONFIG::S::BN) + (cta_rank * (CONFIG::S::BN >> 1));

        #pragma unroll
        for (int iter_k = 0; iter_k < CONFIG::S::GRID_K; iter_k++) {
          // wait on k mma mbarrier
          const uint32_t k_mma_mbar_addr = k_pipe_mbar_addr + (k_buf_idx * 16) + 8;
          mbarrier_try_wait(k_mma_mbar_addr, (bitfield >> 17) & 0x1);

          // cta 0 and cta 1 execute arrive / expect-tx operation on cta 0 k tma mbarrier
          const uint32_t k_tma_mbar_addr = (k_pipe_mbar_addr + (k_buf_idx * 16)) & 0xFEFFFFFF;
          asm volatile("mbarrier.arrive.expect_tx.relaxed.cta.shared::cluster.b64 _, [%0], %1;\n"
                      :: "r"(k_tma_mbar_addr), "r"(CONFIG::S::K_PIPE_BUFFER_SIZE) : "memory");

          // issue k tma
          // cta 0 and cta 1 execute complete-tx operation on cta 0 k tma mbarrier
          const uint32_t k_buf_addr = k_pipe_addr + (k_buf_idx * CONFIG::S::K_PIPE_BUFFER_SIZE);
          asm volatile("cp.async.bulk.tensor.4d.shared::cta.global.mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint [%0], [%1, {%2, %3, %4, %5}], [%6], %7;\n"
                      :: "r"(k_buf_addr), "l"((const void*)&g.k_tmap), "r"(0), "r"(iter_k), "r"(t.kv_head), "r"(offset_n), "r"(k_tma_mbar_addr), "l"(k_cache_policy) : "memory");

          // flip k mma phase when cycle through k pipe buffers
          k_buf_idx = (k_buf_idx + 1) % CONFIG::S::K_PIPE_DEPTH;
          if (k_buf_idx == 0) {
            bitfield ^= (0x1 << 17);
          }
        }
      }
    }
  } else if (warp_id == 1 && elect_thread()) {
    // create v cache policy
    uint64_t v_cache_policy;
    constexpr float v_fraction = 1.0f;
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, %1;\n" : "=l"(v_cache_policy) : "f"(v_fraction));

    uint32_t v_buf_idx = 0;
    const uint32_t v_pipe_addr = __smem_base_addr + CONFIG::O::V_PIPE_OFFSET;
    const uint32_t v_pipe_mbar_addr = __mbar_base_addr + CONFIG::O::V_PIPE_MBAR_OFFSET;

    for (int task_id = cluster_id; task_id < num_tasks; task_id += NUM_CLUSTERS) {
      const task t = decode_task<CONFIG>(task_id, g.B, g.T, g.d_model);
      const uint32_t task_start_m = t.m_blk * CONFIG::O::TASK_HEIGHT;
      const uint32_t task_finish_m = task_start_m + CONFIG::O::TASK_HEIGHT;
      const uint32_t grid_k = (task_finish_m + (CONFIG::O::BK - 1)) / CONFIG::O::BK;

      for (int iter_k = 0; iter_k < grid_k; iter_k++) {
        // wait on v mma mbarrier
        const uint32_t v_mma_mbar_addr = v_pipe_mbar_addr + (v_buf_idx * 16) + 8;
        mbarrier_try_wait(v_mma_mbar_addr, (bitfield >> 16) & 0x1);

        // cta 0 and cta 1 execute arrive / expect-tx operation on cta 0 v tma mbarrier
        const uint32_t v_tma_mbar_addr = (v_pipe_mbar_addr + (v_buf_idx * 16)) & 0xFEFFFFFF;
        asm volatile("mbarrier.arrive.expect_tx.relaxed.cta.shared::cluster.b64 _, [%0], %1;\n"
                    :: "r"(v_tma_mbar_addr), "r"(CONFIG::O::V_PIPE_BUFFER_SIZE) : "memory");

        // issue v tma
        // cta 0 and cta 1 execute complete-tx operation on cta 0 v tma mbarrier
        const uint32_t v_buf_addr = v_pipe_addr + (v_buf_idx * CONFIG::O::V_PIPE_BUFFER_SIZE);
        const uint32_t offset_k = t.row + (iter_k * CONFIG::O::BK);
        asm volatile("cp.async.bulk.tensor.4d.shared::cta.global.mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint [%0], [%1, {%2, %3, %4, %5}], [%6], %7;\n"
                    :: "r"(v_buf_addr), "l"((const void*)&g.v_tmap), "r"(0), "r"(cta_rank), "r"(t.kv_head), "r"(offset_k), "r"(v_tma_mbar_addr), "l"(v_cache_policy) : "memory");

        // flip v mma phase when cycle through v pipe buffers
        v_buf_idx = (v_buf_idx + 1) % CONFIG::O::V_PIPE_DEPTH;
        if (v_buf_idx == 0) {
          bitfield ^= (0x1 << 16);
        }
      }
    }
  } else if (cta_rank == 0 && warp_id == 2 && elect_thread()) {
    uint32_t q_buf_idx = 0;
    uint32_t k_buf_idx = 0;
    uint32_t s_buf_idx = 0;

    const uint32_t q_pipe_addr = __smem_base_addr + CONFIG::S::Q_PIPE_OFFSET;
    const uint32_t k_pipe_addr = __smem_base_addr + CONFIG::S::K_PIPE_OFFSET;
    const uint32_t s_pipe_addr = __tmem_base_addr + CONFIG::S::S_PIPE_OFFSET;

    const uint32_t q_pipe_mbar_addr = __mbar_base_addr + CONFIG::S::Q_PIPE_MBAR_OFFSET;
    const uint32_t k_pipe_mbar_addr = __mbar_base_addr + CONFIG::S::K_PIPE_MBAR_OFFSET;
    const uint32_t s_pipe_mbar_addr = __mbar_base_addr + CONFIG::S::S_PIPE_MBAR_OFFSET;

    for (int task_id = cluster_id; task_id < num_tasks; task_id += NUM_CLUSTERS) {
      const uint32_t task_start_m = decode_task<CONFIG>(task_id, g.B, g.T, g.d_model).m_blk * CONFIG::O::TASK_HEIGHT;
      const uint32_t task_finish_m = task_start_m + CONFIG::O::TASK_HEIGHT;
      const uint32_t num_s_tiles = (task_finish_m + (CONFIG::S::BN - 1)) / CONFIG::S::BN;
      const uint32_t q_pipe_mbar_offset = ((bitfield >> 2) & 0x1) * CONFIG::S::Q_MMA_PIPE_DEPTH * 16;
      const uint32_t q_pipe_offset = ((bitfield >> 2) & 0x1) * CONFIG::S::Q_MMA_PIPE_DEPTH * CONFIG::S::Q_PIPE_BUFFER_SIZE;

      // unroll first s tile
      {
        // wait on s drain mbarrier
        const uint32_t drain_mbar_addr = s_pipe_mbar_addr + (s_buf_idx * 16) + 8;
        mbarrier_try_wait(drain_mbar_addr, (bitfield >> 16) & 0x1);

        // guarantee all subsequent tcgen05.mma operations are ordered after all prior tcgen05.ld operations
        asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

        #pragma unroll
        for (int iter_k = 0; iter_k < CONFIG::S::GRID_K; iter_k++) {
          // wait on q tma mbarrier
          const uint32_t q_tma_mbar_addr = q_pipe_mbar_addr + q_pipe_mbar_offset + (q_buf_idx * 16);
          mbarrier_try_wait(q_tma_mbar_addr, bitfield & 0x1);

          // wait on k tma mbarrier
          const uint32_t k_tma_mbar_addr = k_pipe_mbar_addr + (k_buf_idx * 16);
          mbarrier_try_wait(k_tma_mbar_addr, (bitfield >> 1) & 0x1);

          // issue s mma
          const uint32_t q_buf_addr = q_pipe_addr + (q_buf_idx * CONFIG::S::Q_PIPE_BUFFER_SIZE) + q_pipe_offset;
          const uint32_t k_buf_addr = k_pipe_addr + (k_buf_idx * CONFIG::S::K_PIPE_BUFFER_SIZE);

          #pragma unroll
          for (int iter_mma = 0; iter_mma < 4; iter_mma++) {
            const uint64_t q_desc = make_tile_desc<CONFIG::LOAD_TMA_K>(q_buf_addr + (iter_mma * CONFIG::MMA_K * sizeof(__nv_bfloat16)));
            const uint64_t k_desc = make_tile_desc<CONFIG::LOAD_TMA_K>(k_buf_addr + (iter_mma * CONFIG::MMA_K * sizeof(__nv_bfloat16)));
            asm volatile(
              "{\n\t"
              ".reg .pred p;\n\t"
              "setp.ne.b32 p, %4, 0;\n\t"
              "tcgen05.mma.cta_group::2.kind::f16 [%0], %1, %2, %3, p;\n\t"
              "}\n\t"
              :: "r"(s_pipe_addr + (s_buf_idx * CONFIG::S::BN)), "l"(q_desc), "l"(k_desc), "r"(CONFIG::S::I_DESC), "r"(iter_k | iter_mma)
            );
          }

          // commit s mma
          // cta 0 executes mbarrier arrive operation on cta 0 and cta 1 k mma mbarrier
          const uint32_t k_mma_mbar_addr = k_tma_mbar_addr + 8;
          constexpr uint16_t k_cta_mask = 0x0003;
          asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;\n"
                      :: "r"(k_mma_mbar_addr), "h"(k_cta_mask) : "memory");

          // flip k tma phase when cycle through k pipe buffers
          k_buf_idx = (k_buf_idx + 1) % CONFIG::S::K_PIPE_DEPTH;
          if (k_buf_idx == 0) {
            bitfield ^= (0x1 << 1);
          }

          // cycle through q pipe buffers
          q_buf_idx = (q_buf_idx + 1) % CONFIG::S::Q_MMA_PIPE_DEPTH;
        }

        // cta 0 executes final mbarrier arrive operation on cta 0 and cta 1 s compute mbarrier
        const uint32_t compute_mbar_addr = s_pipe_mbar_addr + (s_buf_idx * 16);
        constexpr uint16_t cta_mask = 0x0003;
        asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;\n"
                    :: "r"(compute_mbar_addr), "h"(cta_mask) : "memory");

        // flip s drain phase when cycle through s pipe buffers
        s_buf_idx = (s_buf_idx + 1) % CONFIG::S::S_PIPE_DEPTH;
        if (s_buf_idx == 0) {
          bitfield ^= (0x1 << 16);
        }
      }

      for (int iter_s = 1; iter_s < num_s_tiles; iter_s++) {
        // wait on s drain mbarrier
        const uint32_t drain_mbar_addr = s_pipe_mbar_addr + (s_buf_idx * 16) + 8;
        mbarrier_try_wait(drain_mbar_addr, (bitfield >> 16) & 0x1);

        // guarantee all subsequent tcgen05.mma operations are ordered after all prior tcgen05.ld operations
        asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

        #pragma unroll
        for (int iter_k = 0; iter_k < CONFIG::S::GRID_K; iter_k++) {
          // wait on k tma mbarrier
          const uint32_t k_tma_mbar_addr = k_pipe_mbar_addr + (k_buf_idx * 16);
          mbarrier_try_wait(k_tma_mbar_addr, (bitfield >> 1) & 0x1);

          // issue s mma
          const uint32_t q_buf_addr = q_pipe_addr + (q_buf_idx * CONFIG::S::Q_PIPE_BUFFER_SIZE) + q_pipe_offset;
          const uint32_t k_buf_addr = k_pipe_addr + (k_buf_idx * CONFIG::S::K_PIPE_BUFFER_SIZE);

          #pragma unroll
          for (int iter_mma = 0; iter_mma < 4; iter_mma++) {
            const uint64_t q_desc = make_tile_desc<CONFIG::LOAD_TMA_K>(q_buf_addr + (iter_mma * CONFIG::MMA_K * sizeof(__nv_bfloat16)));
            const uint64_t k_desc = make_tile_desc<CONFIG::LOAD_TMA_K>(k_buf_addr + (iter_mma * CONFIG::MMA_K * sizeof(__nv_bfloat16)));
            asm volatile(
              "{\n\t"
              ".reg .pred p;\n\t"
              "setp.ne.b32 p, %4, 0;\n\t"
              "tcgen05.mma.cta_group::2.kind::f16 [%0], %1, %2, %3, p;\n\t"
              "}\n\t"
              :: "r"(s_pipe_addr + (s_buf_idx * CONFIG::S::BN)), "l"(q_desc), "l"(k_desc), "r"(CONFIG::S::I_DESC), "r"(iter_k | iter_mma)
            );
          }

          // commit s mma
          // cta 0 executes mbarrier arrive operation on cta 0 and cta 1 k mma mbarrier
          const uint32_t k_mma_mbar_addr = k_tma_mbar_addr + 8;
          constexpr uint16_t cta_mask = 0x0003;
          asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;\n"
                      :: "r"(k_mma_mbar_addr), "h"(cta_mask) : "memory");

          // flip k tma phase when cycle through k pipe buffers
          k_buf_idx = (k_buf_idx + 1) % CONFIG::S::K_PIPE_DEPTH;
          if (k_buf_idx == 0) {
            bitfield ^= (0x1 << 1);
          }

          // cycle through q pipe buffers
          q_buf_idx = (q_buf_idx + 1) % CONFIG::S::Q_MMA_PIPE_DEPTH;
        }

        // cta 0 executes final mbarrier arrive operation on cta 0 and cta 1 s compute mbarrier
        const uint32_t compute_mbar_addr = s_pipe_mbar_addr + (s_buf_idx * 16);
        constexpr uint16_t cta_mask = 0x0003;
        asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;\n"
                    :: "r"(compute_mbar_addr), "h"(cta_mask) : "memory");

        // flip s drain phase when cycle through s pipe buffers
        s_buf_idx = (s_buf_idx + 1) % CONFIG::S::S_PIPE_DEPTH;
        if (s_buf_idx == 0) {
          bitfield ^= (0x1 << 16);
        }
      }

      // commit s mma
      // cta 0 executes mbarrier arrive operation on cta 0 and cta 1 q mma mbarriers once every s tile of the task is issued
      #pragma unroll
      for (int iter_q = 0; iter_q < CONFIG::S::Q_MMA_PIPE_DEPTH; iter_q++) {
        const uint32_t q_mma_mbar_addr = q_pipe_mbar_addr + q_pipe_mbar_offset + (iter_q * 16) + 8;
        constexpr uint16_t q_cta_mask = 0x0003;
        asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;\n"
                    :: "r"(q_mma_mbar_addr), "h"(q_cta_mask) : "memory");
      }

      // flip task parity
      bitfield ^= (0x1 << 2);

      // flip q tma phase after every odd task
      bitfield ^= !((bitfield >> 2) & 0x1);
    }
  } else if (cta_rank == 0 && warp_id == 3 && elect_thread()) {
    uint32_t p_buf_idx = 0;
    uint32_t v_buf_idx = 0;

    const uint32_t p_pipe_addr = __tmem_base_addr + CONFIG::O::P_PIPE_OFFSET;
    const uint32_t v_pipe_addr = __smem_base_addr + CONFIG::O::V_PIPE_OFFSET;
    const uint32_t o_pipe_addr = __tmem_base_addr + CONFIG::O::O_PIPE_OFFSET;

    const uint32_t p_pipe_mbar_addr = __mbar_base_addr + CONFIG::O::P_PIPE_MBAR_OFFSET;
    const uint32_t v_pipe_mbar_addr = __mbar_base_addr + CONFIG::O::V_PIPE_MBAR_OFFSET;
    const uint32_t o_pipe_mbar_addr = __mbar_base_addr + CONFIG::O::O_PIPE_MBAR_OFFSET;

    for (int task_id = cluster_id; task_id < num_tasks; task_id += NUM_CLUSTERS) {
      const uint32_t task_start_m = decode_task<CONFIG>(task_id, g.B, g.T, g.d_model).m_blk * CONFIG::O::TASK_HEIGHT;
      const uint32_t task_finish_m = task_start_m + CONFIG::O::TASK_HEIGHT;
      const uint32_t grid_k = (task_finish_m + (CONFIG::O::BK - 1)) / CONFIG::O::BK;

      // wait on o drain mbarrier
      const uint32_t drain_mbar_addr = o_pipe_mbar_addr + 8;
      mbarrier_try_wait(drain_mbar_addr, (bitfield >> 16) & 0x1);

      for (int iter_k = 0; iter_k < grid_k; iter_k++) {
        // wait on p softmax mbarrier
        const uint32_t p_softmax_mbar_addr = p_pipe_mbar_addr + (p_buf_idx * 16);
        mbarrier_try_wait(p_softmax_mbar_addr, bitfield & 0x1);

        // guarantee all subsequent tcgen05.mma operations are ordered after all prior tcgen05.ld/tcgen05.st operations
        asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

        // wait on v tma mbarrier
        const uint32_t v_tma_mbar_addr = v_pipe_mbar_addr + (v_buf_idx * 16);
        mbarrier_try_wait(v_tma_mbar_addr, (bitfield >> 1) & 0x1);

        // issue o mma
        const uint32_t p_buf_addr = p_pipe_addr + (p_buf_idx * CONFIG::O::P_PIPE_BUFFER_WIDTH);
        const uint32_t v_buf_addr = v_pipe_addr + (v_buf_idx * CONFIG::O::V_PIPE_BUFFER_SIZE);

        #pragma unroll
        for (int iter_stage = 0; iter_stage < CONFIG::O::MMA_STAGES; iter_stage++) {
          const uint32_t p_stage_offset = iter_stage * (CONFIG::O::P_PIPE_BUFFER_WIDTH / CONFIG::O::MMA_STAGES);
          const uint32_t v_stage_offset = iter_stage * (CONFIG::O::V_PIPE_BUFFER_SIZE / CONFIG::O::MMA_STAGES);
          const uint32_t stage_pred = iter_k | iter_stage;

          #pragma unroll
          for (int iter_mma = 0; iter_mma < 4; iter_mma++) {
            const uint32_t p_atom_addr = p_buf_addr + p_stage_offset + (iter_mma * (CONFIG::MMA_K >> 1));
            const uint64_t v_desc = make_tile_desc<CONFIG::LOAD_TMA_K>(v_buf_addr + v_stage_offset + (iter_mma * CONFIG::MMA_K * CONFIG::LOAD_TMA_K * sizeof(__nv_bfloat16)));
            asm volatile(
              "{\n\t"
              ".reg .pred p;\n\t"
              "setp.ne.b32 p, %4, 0;\n\t"
              "tcgen05.mma.cta_group::2.kind::f16 [%0], [%1], %2, %3, p;\n\t"
              "}\n\t"
              :: "r"(o_pipe_addr), "r"(p_atom_addr), "l"(v_desc), "r"(CONFIG::O::I_DESC), "r"(stage_pred | iter_mma)
            );
          }
        }

        // commit o mma
        // cta 0 executes mbarrier arrive operation on cta 0 and cta 1 v mma mbarrier
        const uint32_t v_mma_mbar_addr = v_tma_mbar_addr + 8;
        constexpr uint16_t v_cta_mask = 0x0003;
        asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;\n"
                    :: "r"(v_mma_mbar_addr), "h"(v_cta_mask) : "memory");

        // commit o mma
        // cta 0 executes mbarrier arrive operation on cta 0 and cta 1 p mma mbarrier
        const uint32_t p_mma_mbar_addr = p_softmax_mbar_addr + 8;
        constexpr uint16_t p_cta_mask = 0x0003;
        asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;\n"
                    :: "r"(p_mma_mbar_addr), "h"(p_cta_mask) : "memory");

        // flip v tma phase when cycle through v pipe buffers
        v_buf_idx = (v_buf_idx + 1) % CONFIG::O::V_PIPE_DEPTH;
        if (v_buf_idx == 0) {
          bitfield ^= (0x1 << 1);
        }

        // flip p softmax phase when cycle through p pipe buffers
        p_buf_idx = (p_buf_idx + 1) % CONFIG::O::P_PIPE_DEPTH;
        if (p_buf_idx == 0) {
          bitfield ^= 0x1;
        }
      }

      // cta 0 executes final mbarrier arrive operation on cta 0 and cta 1 o compute mbarrier
      const uint32_t compute_mbar_addr = o_pipe_mbar_addr;
      constexpr uint16_t cta_mask = 0x0003;
      asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;\n"
                  :: "r"(compute_mbar_addr), "h"(cta_mask) : "memory");

      // flip o drain phase
      bitfield ^= (0x1 << 16);
    }

    // cta 0 executes mbarrier arrive operation on cta 0 and cta 1 load pipe free mbarrier
    const uint32_t load_pipe_free_mbar_addr = __mbar_base_addr + CONFIG::LOAD_PIPE_FREE_MBAR_OFFSET;
    constexpr uint16_t cta_mask = 0x0003;
    asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;\n"
                :: "r"(load_pipe_free_mbar_addr), "h"(cta_mask) : "memory");
  }
}

template<typename CONFIG>
__device__ __forceinline__
void softmax_warpgroup(const globals &g,
                       const uint32_t warpgroup_id, const uint32_t warp_id,
                       const uint32_t __smem_base_addr, const uint32_t __mbar_base_addr, const uint32_t __tmem_base_addr,
                       const uint32_t cluster_id, const uint32_t cta_rank, const uint32_t lane_id) {
  const uint32_t softmax_warpgroup_id = warpgroup_id - 1;
  const uint32_t softmax_warp_id = warp_id % 4;
  const uint32_t softmax_lane_id = (softmax_warp_id * WARP_SIZE) + lane_id;

  const uint32_t num_tasks = g.B * (g.d_model / CONFIG::D) * (g.T / CONFIG::O::TASK_HEIGHT);

  const uint32_t s_pipe_addr = __tmem_base_addr + CONFIG::S::S_PIPE_OFFSET + (softmax_warpgroup_id * CONFIG::S::S_PIPE_BUFFER_WIDTH) + (((cta_rank * 128) + (softmax_warp_id * 32)) << 16);
  const uint32_t p_pipe_addr = __tmem_base_addr + CONFIG::O::P_PIPE_OFFSET + (softmax_warpgroup_id * CONFIG::O::P_PIPE_BUFFER_WIDTH) + (((cta_rank * 128) + (softmax_warp_id * 32)) << 16);

  const uint32_t s_pipe_mbar_addr = __mbar_base_addr + CONFIG::S::S_PIPE_MBAR_OFFSET + (softmax_warpgroup_id * 16);
  const uint32_t p_pipe_mbar_addr = __mbar_base_addr + CONFIG::O::P_PIPE_MBAR_OFFSET + (softmax_warpgroup_id * 16);

  const uint32_t softmax_payload_addr = __smem_base_addr + CONFIG::SOFTMAX::SOFTMAX_PAYLOAD_PIPE_OFFSET + (softmax_lane_id * CONFIG::SOFTMAX::SOFTMAX_PAYLOAD_PIPE_BUFFER_SIZE);
  const uint32_t correction_payload_addr = __smem_base_addr + CONFIG::SOFTMAX::CORRECTION_PAYLOAD_PIPE_OFFSET + (softmax_lane_id * CONFIG::SOFTMAX::CORRECTION_PAYLOAD_PIPE_BUFFER_SIZE);
  const uint32_t store_payload_addr = __smem_base_addr + CONFIG::SOFTMAX::STORE_PAYLOAD_PIPE_OFFSET + (softmax_warpgroup_id * CONFIG::O::BM * CONFIG::SOFTMAX::STORE_PAYLOAD_PIPE_BUFFER_SIZE) + (softmax_lane_id * CONFIG::SOFTMAX::STORE_PAYLOAD_PIPE_BUFFER_SIZE);

  const uint32_t softmax_payload_acquire_barrier = softmax_warpgroup_id == 0 ? CONFIG::SOFTMAX::SOFTMAX_PAYLOAD_A_BARRIER : CONFIG::SOFTMAX::SOFTMAX_PAYLOAD_B_BARRIER;
  const uint32_t softmax_payload_release_barrier = softmax_warpgroup_id == 0 ? CONFIG::SOFTMAX::SOFTMAX_PAYLOAD_B_BARRIER : CONFIG::SOFTMAX::SOFTMAX_PAYLOAD_A_BARRIER;

  uint32_t bitfield = 0xFFFF0000;

  if (softmax_warpgroup_id == 1) {
    // store dummy running max
    asm volatile("st.shared::cta.b32 [%0], %1;\n" :: "r"(softmax_payload_addr), "f"(-INFINITY) : "memory");

    // arrive on softmax-softmax payload release barrier to start cycle
    asm volatile("barrier.cta.arrive %0, %1;\n" :: "r"(softmax_payload_release_barrier), "n"(2 * WARPGROUP_SIZE) : "memory");
  }

  #pragma unroll 1
  for (int task_id = cluster_id; task_id < num_tasks; task_id += NUM_CLUSTERS) {
    const uint32_t task_start_m = decode_task<CONFIG>(task_id, g.B, g.T, g.d_model).m_blk * CONFIG::O::TASK_HEIGHT;
    const uint32_t task_finish_m = task_start_m + CONFIG::O::TASK_HEIGHT;
    const uint32_t num_s_tiles = (task_finish_m + (CONFIG::S::BN - 1)) / CONFIG::S::BN;
    const uint32_t diagonal = task_start_m + (cta_rank * CONFIG::S::BM) + softmax_lane_id;

    // running max
    float max = -INFINITY;

    // running normalizer
    float l = 0.0f;

    // running max the running normalizer is scaled to
    float l_max = -INFINITY;

    #pragma unroll 1
    for (int iter_s = softmax_warpgroup_id; iter_s < num_s_tiles - 2; iter_s += 2) {
      // wait on s compute mbarrier
      const uint32_t compute_mbar_addr = s_pipe_mbar_addr;
      mbarrier_try_wait(compute_mbar_addr, bitfield & 0x1);

      // guarantee all subsequent tcgen05.ld operations are ordered after all prior tcgen05.mma operations
      asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

      // wait on softmax-softmax payload acquire barrier
      asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(softmax_payload_acquire_barrier), "n"(2 * WARPGROUP_SIZE) : "memory");

      // load running max
      asm volatile("ld.shared::cta.b32 %0, [%1];\n" : "=f"(max) : "r"(softmax_payload_addr) : "memory");

      // tmem -> rmem
      float s[CONFIG::S::BN];
      asm volatile("tcgen05.ld.sync.aligned.32x32b.x64.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, [%64];\n"
                  : "=f"(s[0]),    "=f"(s[1]),    "=f"(s[2]),    "=f"(s[3]),
                    "=f"(s[4]),    "=f"(s[5]),    "=f"(s[6]),    "=f"(s[7]),
                    "=f"(s[8]),    "=f"(s[9]),    "=f"(s[10]),   "=f"(s[11]),
                    "=f"(s[12]),   "=f"(s[13]),   "=f"(s[14]),   "=f"(s[15]),
                    "=f"(s[16]),   "=f"(s[17]),   "=f"(s[18]),   "=f"(s[19]),
                    "=f"(s[20]),   "=f"(s[21]),   "=f"(s[22]),   "=f"(s[23]),
                    "=f"(s[24]),   "=f"(s[25]),   "=f"(s[26]),   "=f"(s[27]),
                    "=f"(s[28]),   "=f"(s[29]),   "=f"(s[30]),   "=f"(s[31]),
                    "=f"(s[32]),   "=f"(s[33]),   "=f"(s[34]),   "=f"(s[35]),
                    "=f"(s[36]),   "=f"(s[37]),   "=f"(s[38]),   "=f"(s[39]),
                    "=f"(s[40]),   "=f"(s[41]),   "=f"(s[42]),   "=f"(s[43]),
                    "=f"(s[44]),   "=f"(s[45]),   "=f"(s[46]),   "=f"(s[47]),
                    "=f"(s[48]),   "=f"(s[49]),   "=f"(s[50]),   "=f"(s[51]),
                    "=f"(s[52]),   "=f"(s[53]),   "=f"(s[54]),   "=f"(s[55]),
                    "=f"(s[56]),   "=f"(s[57]),   "=f"(s[58]),   "=f"(s[59]),
                    "=f"(s[60]),   "=f"(s[61]),   "=f"(s[62]),   "=f"(s[63])
                  : "r"(s_pipe_addr));
      asm volatile("tcgen05.ld.sync.aligned.32x32b.x64.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, [%64];\n"
                  : "=f"(s[64]),   "=f"(s[65]),   "=f"(s[66]),   "=f"(s[67]),
                    "=f"(s[68]),   "=f"(s[69]),   "=f"(s[70]),   "=f"(s[71]),
                    "=f"(s[72]),   "=f"(s[73]),   "=f"(s[74]),   "=f"(s[75]),
                    "=f"(s[76]),   "=f"(s[77]),   "=f"(s[78]),   "=f"(s[79]),
                    "=f"(s[80]),   "=f"(s[81]),   "=f"(s[82]),   "=f"(s[83]),
                    "=f"(s[84]),   "=f"(s[85]),   "=f"(s[86]),   "=f"(s[87]),
                    "=f"(s[88]),   "=f"(s[89]),   "=f"(s[90]),   "=f"(s[91]),
                    "=f"(s[92]),   "=f"(s[93]),   "=f"(s[94]),   "=f"(s[95]),
                    "=f"(s[96]),   "=f"(s[97]),   "=f"(s[98]),   "=f"(s[99]),
                    "=f"(s[100]),  "=f"(s[101]),  "=f"(s[102]),  "=f"(s[103]),
                    "=f"(s[104]),  "=f"(s[105]),  "=f"(s[106]),  "=f"(s[107]),
                    "=f"(s[108]),  "=f"(s[109]),  "=f"(s[110]),  "=f"(s[111]),
                    "=f"(s[112]),  "=f"(s[113]),  "=f"(s[114]),  "=f"(s[115]),
                    "=f"(s[116]),  "=f"(s[117]),  "=f"(s[118]),  "=f"(s[119]),
                    "=f"(s[120]),  "=f"(s[121]),  "=f"(s[122]),  "=f"(s[123]),
                    "=f"(s[124]),  "=f"(s[125]),  "=f"(s[126]),  "=f"(s[127])
                  : "r"(s_pipe_addr + 64));

      // guarantee tcgen05.ld operations have been executed
      asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");

      // guarantee all prior tcgen05.ld operations are ordered before all subsequent tcgen05.mma operations
      asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");

      // cta 0 and cta 1 execute mbarrier arrive operation on cta 0 s drain mbarrier
      if (elect_thread()) {
        const uint32_t drain_mbar_addr = (compute_mbar_addr + 8) & 0xFEFFFFFF;
        asm volatile("mbarrier.arrive.relaxed.cta.shared::cluster.b64 _, [%0];\n" :: "r"(drain_mbar_addr) : "memory");
      }

      // compute row max
      float m0 = max3(s[0], s[4], -INFINITY);
      float m1 = max3(s[1], s[5], -INFINITY);
      float m2 = max3(s[2], s[6], -INFINITY);
      float m3 = max3(s[3], s[7], -INFINITY);
      #pragma unroll
      for (int i = 8; i < CONFIG::S::BN; i += 8) {
        m0 = max3(m0, s[i],   s[i+4]);
        m1 = max3(m1, s[i+1], s[i+5]);
        m2 = max3(m2, s[i+2], s[i+6]);
        m3 = max3(m3, s[i+3], s[i+7]);
      }
      float new_max = max3(m2, m3, max2(m0, m1));

      // conditional rescale
      new_max *= CONFIG::SOFTMAX::LAMBDA;
      const bool rescale = new_max - max > CONFIG::SOFTMAX::RESCALE_THRESHOLD;

      // update active max
      const float old_max = max;
      max = rescale ? new_max : max;

      // compute rescale factor
      const float rescale_factor = ex2_mufu(old_max - max);

      // wait on warpgroup softmax-correction payload empty barrier
      asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(CONFIG::SOFTMAX::CORRECTION_PAYLOAD_EMPTY_BARRIER), "n"(2 * WARPGROUP_SIZE) : "memory");

      // store rescale factor
      asm volatile("st.shared::cta.b32 [%0], %1;\n" :: "r"(correction_payload_addr), "f"(rescale_factor) : "memory");

      // arrive on warpgroup softmax-correction payload full barrier
      asm volatile("barrier.cta.arrive %0, %1;\n" :: "r"(CONFIG::SOFTMAX::CORRECTION_PAYLOAD_FULL_BARRIER), "n"(2 * WARPGROUP_SIZE) : "memory");

      // store running max
      asm volatile("st.shared::cta.b32 [%0], %1;\n" :: "r"(softmax_payload_addr), "f"(max) : "memory");

      // arrive on softmax-softmax payload release barrier
      asm volatile("barrier.cta.arrive %0, %1;\n" :: "r"(softmax_payload_release_barrier), "n"(2 * WARPGROUP_SIZE) : "memory");

      // scale and shift exponents
      #pragma unroll
      for (int i = 0; i < CONFIG::S::BN; i += 2) {
        fma2(s[i], s[i+1], s[i], s[i+1], CONFIG::SOFTMAX::LAMBDA, CONFIG::SOFTMAX::LAMBDA, -max, -max);
      }

      // exponentiate via mufu
      #pragma unroll
      for (int i = 0; i < CONFIG::SOFTMAX::COUNTS::FULL::MUFU; i++) {
        s[i] = ex2_mufu(s[i]);
      }

      // exponentiate via polynomial approximation, two at a time (odd count finishes with one scalar)
      #pragma unroll
      for (int i = 0; i + 1 < CONFIG::SOFTMAX::COUNTS::FULL::POLYNOMIAL; i += 2) {
        ex2_polynomial2(s[CONFIG::SOFTMAX::COUNTS::FULL::MUFU + i], s[CONFIG::SOFTMAX::COUNTS::FULL::MUFU + i + 1],
                        s[CONFIG::SOFTMAX::COUNTS::FULL::MUFU + i], s[CONFIG::SOFTMAX::COUNTS::FULL::MUFU + i + 1]);
      }
      if constexpr (CONFIG::SOFTMAX::COUNTS::FULL::POLYNOMIAL & 1) {
        s[CONFIG::SOFTMAX::COUNTS::FULL::MUFU + CONFIG::SOFTMAX::COUNTS::FULL::POLYNOMIAL - 1] =
          ex2_polynomial(s[CONFIG::SOFTMAX::COUNTS::FULL::MUFU + CONFIG::SOFTMAX::COUNTS::FULL::POLYNOMIAL - 1]);
      }

      // compute row sum
      float l0, l1, l2, l3, l4, l5, l6, l7;
      add2(l0, l1, s[0], s[1], s[8],  s[9]);
      add2(l2, l3, s[2], s[3], s[10], s[11]);
      add2(l4, l5, s[4], s[5], s[12], s[13]);
      add2(l6, l7, s[6], s[7], s[14], s[15]);
      #pragma unroll
      for (int i = 16; i < CONFIG::S::BN; i += 8) {
        add2(l0, l1, l0, l1, s[i],   s[i+1]);
        add2(l2, l3, l2, l3, s[i+2], s[i+3]);
        add2(l4, l5, l4, l5, s[i+4], s[i+5]);
        add2(l6, l7, l6, l7, s[i+6], s[i+7]);
      }
      add2(l0, l1, l0, l1, l4, l5);
      add2(l2, l3, l2, l3, l6, l7);
      add2(l0, l1, l0, l1, l2, l3);
      const float new_l = l0 + l1;

      // update l
      l = __fmaf_rn(l, ex2_mufu(l_max - max), new_l);
      l_max = max;

      // f32 -> bf16
      uint32_t s_bf16[CONFIG::S::BN >> 1];
      #pragma unroll
      for (int i = 0; i < CONFIG::S::BN >> 1; i++) {
        nv_bfloat162 packed = __float22bfloat162_rn({s[i*2], s[i*2+1]});
        s_bf16[i] = *reinterpret_cast<uint32_t*>(&packed);
      }

      // wait on p mma mbarrier
      const uint32_t p_mma_mbar_addr = p_pipe_mbar_addr + 8;
      mbarrier_try_wait(p_mma_mbar_addr, (bitfield >> 16) & 0x1);

      // guarantee all subsequent tcgen05.st operations are ordered after all prior tcgen05.mma operations
      asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

      // rmem -> tmem
      asm volatile("tcgen05.st.sync.aligned.32x32b.x32.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32};\n"
                  :: "r"(p_pipe_addr),
                      "r"(s_bf16[0]),  "r"(s_bf16[1]),  "r"(s_bf16[2]),  "r"(s_bf16[3]),
                      "r"(s_bf16[4]),  "r"(s_bf16[5]),  "r"(s_bf16[6]),  "r"(s_bf16[7]),
                      "r"(s_bf16[8]),  "r"(s_bf16[9]),  "r"(s_bf16[10]), "r"(s_bf16[11]),
                      "r"(s_bf16[12]), "r"(s_bf16[13]), "r"(s_bf16[14]), "r"(s_bf16[15]),
                      "r"(s_bf16[16]), "r"(s_bf16[17]), "r"(s_bf16[18]), "r"(s_bf16[19]),
                      "r"(s_bf16[20]), "r"(s_bf16[21]), "r"(s_bf16[22]), "r"(s_bf16[23]),
                      "r"(s_bf16[24]), "r"(s_bf16[25]), "r"(s_bf16[26]), "r"(s_bf16[27]),
                      "r"(s_bf16[28]), "r"(s_bf16[29]), "r"(s_bf16[30]), "r"(s_bf16[31]));
      asm volatile("tcgen05.st.sync.aligned.32x32b.x32.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32};\n"
                  :: "r"(p_pipe_addr + 32),
                      "r"(s_bf16[32]), "r"(s_bf16[33]), "r"(s_bf16[34]), "r"(s_bf16[35]),
                      "r"(s_bf16[36]), "r"(s_bf16[37]), "r"(s_bf16[38]), "r"(s_bf16[39]),
                      "r"(s_bf16[40]), "r"(s_bf16[41]), "r"(s_bf16[42]), "r"(s_bf16[43]),
                      "r"(s_bf16[44]), "r"(s_bf16[45]), "r"(s_bf16[46]), "r"(s_bf16[47]),
                      "r"(s_bf16[48]), "r"(s_bf16[49]), "r"(s_bf16[50]), "r"(s_bf16[51]),
                      "r"(s_bf16[52]), "r"(s_bf16[53]), "r"(s_bf16[54]), "r"(s_bf16[55]),
                      "r"(s_bf16[56]), "r"(s_bf16[57]), "r"(s_bf16[58]), "r"(s_bf16[59]),
                      "r"(s_bf16[60]), "r"(s_bf16[61]), "r"(s_bf16[62]), "r"(s_bf16[63]));

      // guarantee tcgen05.st operations have been executed
      asm volatile("tcgen05.wait::st.sync.aligned;\n" ::: "memory");

      // guarantee all prior tcgen05.st operations are ordered before all subsequent tcgen05.mma operations
      asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");

      // cta 0 and cta 1 execute mbarrier arrive operation on cta 0 p softmax mbarrier
      if (elect_thread()) {
        const uint32_t p_softmax_mbar_addr = p_pipe_mbar_addr & 0xFEFFFFFF;
        asm volatile("mbarrier.arrive.relaxed.cta.shared::cluster.b64 _, [%0];\n" :: "r"(p_softmax_mbar_addr) : "memory");
      }

      // flip p mma phase
      bitfield ^= (0x1 << 16);

      // flip s compute phase
      bitfield ^= 0x1;
    }

    // unroll final two s tiles
    {
      // wait on s compute mbarrier
      const uint32_t compute_mbar_addr = s_pipe_mbar_addr;
      mbarrier_try_wait(compute_mbar_addr, bitfield & 0x1);

      // guarantee all subsequent tcgen05.ld operations are ordered after all prior tcgen05.mma operations
      asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

      // wait on softmax-softmax payload acquire barrier
      asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(softmax_payload_acquire_barrier), "n"(2 * WARPGROUP_SIZE) : "memory");

      // load running max
      asm volatile("ld.shared::cta.b32 %0, [%1];\n" : "=f"(max) : "r"(softmax_payload_addr) : "memory");

      if (softmax_warpgroup_id == 0) {
        const uint32_t offset_n = (num_s_tiles - 2) * CONFIG::S::BN;
        if (cta_rank == 0) {
          // second to last s tile (diagonal)
          uint32_t s_bf16[CONFIG::S::BN >> 1] = {0};

          if (softmax_warp_id == 0) {
            // tmem -> rmem
            float s[CONFIG::S::BN >> 2];
            asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];\n"
                        : "=f"(s[0]),   "=f"(s[1]),   "=f"(s[2]),   "=f"(s[3]),
                          "=f"(s[4]),   "=f"(s[5]),   "=f"(s[6]),   "=f"(s[7]),
                          "=f"(s[8]),   "=f"(s[9]),   "=f"(s[10]),  "=f"(s[11]),
                          "=f"(s[12]),  "=f"(s[13]),  "=f"(s[14]),  "=f"(s[15]),
                          "=f"(s[16]),  "=f"(s[17]),  "=f"(s[18]),  "=f"(s[19]),
                          "=f"(s[20]),  "=f"(s[21]),  "=f"(s[22]),  "=f"(s[23]),
                          "=f"(s[24]),  "=f"(s[25]),  "=f"(s[26]),  "=f"(s[27]),
                          "=f"(s[28]),  "=f"(s[29]),  "=f"(s[30]),  "=f"(s[31])
                        : "r"(s_pipe_addr));

            // guarantee tcgen05.ld operation has been executed
            asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");

            // guarantee all prior tcgen05.ld operations are ordered before all subsequent tcgen05.mma operations
            asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");

            // cta 0 and cta 1 execute mbarrier arrive operation on cta 0 s drain mbarrier
            if (elect_thread()) {
              const uint32_t drain_mbar_addr = (compute_mbar_addr + 8) & 0xFEFFFFFF;
              asm volatile("mbarrier.arrive.relaxed.cta.shared::cluster.b64 _, [%0];\n" :: "r"(drain_mbar_addr) : "memory");
            }

            // apply causal mask
            constexpr uint32_t mask_start = (sizeof(s) / sizeof(s[0])) - (CONFIG::S::BN >> 2);
            #pragma unroll
            for (int i = 0; i < CONFIG::S::BN >> 2; i++) {
              if (offset_n + mask_start + i > diagonal) {
                s[mask_start + i] = -INFINITY;
              }
            }

            // compute row max
            float m0 = max3(s[0], s[4], -INFINITY);
            float m1 = max3(s[1], s[5], -INFINITY);
            float m2 = max3(s[2], s[6], -INFINITY);
            float m3 = max3(s[3], s[7], -INFINITY);
            #pragma unroll
            for (int i = 8; i < CONFIG::S::BN >> 2; i += 8) {
              m0 = max3(m0, s[i],   s[i+4]);
              m1 = max3(m1, s[i+1], s[i+5]);
              m2 = max3(m2, s[i+2], s[i+6]);
              m3 = max3(m3, s[i+3], s[i+7]);
            }
            float new_max = max3(m2, m3, max2(m0, m1));

            // conditional rescale
            new_max *= CONFIG::SOFTMAX::LAMBDA;
            const bool rescale = new_max - max > CONFIG::SOFTMAX::RESCALE_THRESHOLD;

            // update active max
            const float old_max = max;
            max = rescale ? new_max : max;

            // compute rescale factor
            const float rescale_factor = ex2_mufu(old_max - max);

            // wait on warpgroup softmax-correction payload empty barrier
            asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(CONFIG::SOFTMAX::CORRECTION_PAYLOAD_EMPTY_BARRIER), "n"(2 * WARPGROUP_SIZE) : "memory");

            // store rescale factor
            asm volatile("st.shared::cta.b32 [%0], %1;\n" :: "r"(correction_payload_addr), "f"(rescale_factor) : "memory");

            // arrive on warpgroup softmax-correction payload full barrier
            asm volatile("barrier.cta.arrive %0, %1;\n" :: "r"(CONFIG::SOFTMAX::CORRECTION_PAYLOAD_FULL_BARRIER), "n"(2 * WARPGROUP_SIZE) : "memory");

            // store running max
            asm volatile("st.shared::cta.b32 [%0], %1;\n" :: "r"(softmax_payload_addr), "f"(max) : "memory");

            // arrive on softmax-softmax payload release barrier
            asm volatile("barrier.cta.arrive %0, %1;\n" :: "r"(softmax_payload_release_barrier), "n"(2 * WARPGROUP_SIZE) : "memory");

            // scale and shift exponents
            #pragma unroll
            for (int i = 0; i < CONFIG::S::BN >> 2; i += 2) {
              fma2(s[i], s[i+1], s[i], s[i+1], CONFIG::SOFTMAX::LAMBDA, CONFIG::SOFTMAX::LAMBDA, -max, -max);
            }

            // exponentiate via mufu
            #pragma unroll
            for (int i = 0; i < CONFIG::SOFTMAX::COUNTS::QUARTER::MUFU; i++) {
              s[i] = ex2_mufu(s[i]);
            }

            // exponentiate via polynomial approximation, two at a time (odd count finishes with one scalar)
            #pragma unroll
            for (int i = 0; i + 1 < CONFIG::SOFTMAX::COUNTS::QUARTER::POLYNOMIAL; i += 2) {
              ex2_polynomial2(s[CONFIG::SOFTMAX::COUNTS::QUARTER::MUFU + i], s[CONFIG::SOFTMAX::COUNTS::QUARTER::MUFU + i + 1],
                              s[CONFIG::SOFTMAX::COUNTS::QUARTER::MUFU + i], s[CONFIG::SOFTMAX::COUNTS::QUARTER::MUFU + i + 1]);
            }
            if constexpr (CONFIG::SOFTMAX::COUNTS::QUARTER::POLYNOMIAL & 1) {
              s[CONFIG::SOFTMAX::COUNTS::QUARTER::MUFU + CONFIG::SOFTMAX::COUNTS::QUARTER::POLYNOMIAL - 1] =
                ex2_polynomial(s[CONFIG::SOFTMAX::COUNTS::QUARTER::MUFU + CONFIG::SOFTMAX::COUNTS::QUARTER::POLYNOMIAL - 1]);
            }

            // re-apply causal mask after the exps: the polynomial path floors -inf to -100 and returns exactly 2^-100, not 0
            #pragma unroll
            for (int i = 0; i < CONFIG::S::BN >> 2; i++) {
              if (i >= CONFIG::SOFTMAX::COUNTS::QUARTER::MUFU && s[i] == 0x1p-100f) {
                s[i] = 0.0f;
              }
            }

            // compute row sum
            float l0, l1, l2, l3;
            add2(l0, l1, s[0], s[1], s[4], s[5]);
            add2(l2, l3, s[2], s[3], s[6], s[7]);
            #pragma unroll
            for (int i = 8; i < CONFIG::S::BN >> 2; i += 4) {
              add2(l0, l1, l0, l1, s[i],   s[i+1]);
              add2(l2, l3, l2, l3, s[i+2], s[i+3]);
            }
            add2(l0, l1, l0, l1, l2, l3);
            const float new_l = l0 + l1;

            // update l
            l = __fmaf_rn(l, ex2_mufu(l_max - max), new_l);
            l_max = max;

            // f32 -> bf16
            #pragma unroll
            for (int i = 0; i < CONFIG::S::BN >> 3; i++) {
              nv_bfloat162 packed = __float22bfloat162_rn({s[i*2], s[i*2+1]});
              s_bf16[i] = *reinterpret_cast<uint32_t*>(&packed);
            }
          } else if (softmax_warp_id == 1) {
            // tmem -> rmem
            float s[CONFIG::S::BN >> 1];
            asm volatile("tcgen05.ld.sync.aligned.32x32b.x64.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, [%64];\n"
                        : "=f"(s[0]),    "=f"(s[1]),    "=f"(s[2]),    "=f"(s[3]),
                          "=f"(s[4]),    "=f"(s[5]),    "=f"(s[6]),    "=f"(s[7]),
                          "=f"(s[8]),    "=f"(s[9]),    "=f"(s[10]),   "=f"(s[11]),
                          "=f"(s[12]),   "=f"(s[13]),   "=f"(s[14]),   "=f"(s[15]),
                          "=f"(s[16]),   "=f"(s[17]),   "=f"(s[18]),   "=f"(s[19]),
                          "=f"(s[20]),   "=f"(s[21]),   "=f"(s[22]),   "=f"(s[23]),
                          "=f"(s[24]),   "=f"(s[25]),   "=f"(s[26]),   "=f"(s[27]),
                          "=f"(s[28]),   "=f"(s[29]),   "=f"(s[30]),   "=f"(s[31]),
                          "=f"(s[32]),   "=f"(s[33]),   "=f"(s[34]),   "=f"(s[35]),
                          "=f"(s[36]),   "=f"(s[37]),   "=f"(s[38]),   "=f"(s[39]),
                          "=f"(s[40]),   "=f"(s[41]),   "=f"(s[42]),   "=f"(s[43]),
                          "=f"(s[44]),   "=f"(s[45]),   "=f"(s[46]),   "=f"(s[47]),
                          "=f"(s[48]),   "=f"(s[49]),   "=f"(s[50]),   "=f"(s[51]),
                          "=f"(s[52]),   "=f"(s[53]),   "=f"(s[54]),   "=f"(s[55]),
                          "=f"(s[56]),   "=f"(s[57]),   "=f"(s[58]),   "=f"(s[59]),
                          "=f"(s[60]),   "=f"(s[61]),   "=f"(s[62]),   "=f"(s[63])
                        : "r"(s_pipe_addr));

            // guarantee tcgen05.ld operations have been executed
            asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");

            // guarantee all prior tcgen05.ld operations are ordered before all subsequent tcgen05.mma operations
            asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");

            // cta 0 and cta 1 execute mbarrier arrive operation on cta 0 s drain mbarrier
            if (elect_thread()) {
              const uint32_t drain_mbar_addr = (compute_mbar_addr + 8) & 0xFEFFFFFF;
              asm volatile("mbarrier.arrive.relaxed.cta.shared::cluster.b64 _, [%0];\n" :: "r"(drain_mbar_addr) : "memory");
            }

            // apply causal mask
            constexpr uint32_t mask_start = (sizeof(s) / sizeof(s[0])) - (CONFIG::S::BN >> 2);
            #pragma unroll
            for (int i = 0; i < CONFIG::S::BN >> 2; i++) {
              if (offset_n + mask_start + i > diagonal) {
                s[mask_start + i] = -INFINITY;
              }
            }

            // compute row max
            float m0 = max3(s[0], s[4], -INFINITY);
            float m1 = max3(s[1], s[5], -INFINITY);
            float m2 = max3(s[2], s[6], -INFINITY);
            float m3 = max3(s[3], s[7], -INFINITY);
            #pragma unroll
            for (int i = 8; i < CONFIG::S::BN >> 1; i += 8) {
              m0 = max3(m0, s[i],   s[i+4]);
              m1 = max3(m1, s[i+1], s[i+5]);
              m2 = max3(m2, s[i+2], s[i+6]);
              m3 = max3(m3, s[i+3], s[i+7]);
            }
            float new_max = max3(m2, m3, max2(m0, m1));

            // conditional rescale
            new_max *= CONFIG::SOFTMAX::LAMBDA;
            const bool rescale = new_max - max > CONFIG::SOFTMAX::RESCALE_THRESHOLD;

            // update active max
            const float old_max = max;
            max = rescale ? new_max : max;

            // compute rescale factor
            const float rescale_factor = ex2_mufu(old_max - max);

            // wait on warpgroup softmax-correction payload empty barrier
            asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(CONFIG::SOFTMAX::CORRECTION_PAYLOAD_EMPTY_BARRIER), "n"(2 * WARPGROUP_SIZE) : "memory");

            // store rescale factor
            asm volatile("st.shared::cta.b32 [%0], %1;\n" :: "r"(correction_payload_addr), "f"(rescale_factor) : "memory");

            // arrive on warpgroup softmax-correction payload full barrier
            asm volatile("barrier.cta.arrive %0, %1;\n" :: "r"(CONFIG::SOFTMAX::CORRECTION_PAYLOAD_FULL_BARRIER), "n"(2 * WARPGROUP_SIZE) : "memory");

            // store running max
            asm volatile("st.shared::cta.b32 [%0], %1;\n" :: "r"(softmax_payload_addr), "f"(max) : "memory");

            // arrive on softmax-softmax payload release barrier
            asm volatile("barrier.cta.arrive %0, %1;\n" :: "r"(softmax_payload_release_barrier), "n"(2 * WARPGROUP_SIZE) : "memory");

            // scale and shift exponents
            #pragma unroll
            for (int i = 0; i < CONFIG::S::BN >> 1; i += 2) {
              fma2(s[i], s[i+1], s[i], s[i+1], CONFIG::SOFTMAX::LAMBDA, CONFIG::SOFTMAX::LAMBDA, -max, -max);
            }

            // exponentiate via mufu
            #pragma unroll
            for (int i = 0; i < CONFIG::SOFTMAX::COUNTS::HALF::MUFU; i++) {
              s[i] = ex2_mufu(s[i]);
            }

            // exponentiate via polynomial approximation, two at a time (odd count finishes with one scalar)
            #pragma unroll
            for (int i = 0; i + 1 < CONFIG::SOFTMAX::COUNTS::HALF::POLYNOMIAL; i += 2) {
              ex2_polynomial2(s[CONFIG::SOFTMAX::COUNTS::HALF::MUFU + i], s[CONFIG::SOFTMAX::COUNTS::HALF::MUFU + i + 1],
                              s[CONFIG::SOFTMAX::COUNTS::HALF::MUFU + i], s[CONFIG::SOFTMAX::COUNTS::HALF::MUFU + i + 1]);
            }
            if constexpr (CONFIG::SOFTMAX::COUNTS::HALF::POLYNOMIAL & 1) {
              s[CONFIG::SOFTMAX::COUNTS::HALF::MUFU + CONFIG::SOFTMAX::COUNTS::HALF::POLYNOMIAL - 1] =
                ex2_polynomial(s[CONFIG::SOFTMAX::COUNTS::HALF::MUFU + CONFIG::SOFTMAX::COUNTS::HALF::POLYNOMIAL - 1]);
            }

            // re-apply causal mask after the exps: the polynomial path floors -inf to -100 and returns exactly 2^-100, not 0
            #pragma unroll
            for (int i = 0; i < CONFIG::S::BN >> 2; i++) {
              if ((CONFIG::S::BN >> 2) + i >= CONFIG::SOFTMAX::COUNTS::HALF::MUFU && s[(CONFIG::S::BN >> 2) + i] == 0x1p-100f) {
                s[(CONFIG::S::BN >> 2) + i] = 0.0f;
              }
            }

            // compute row sum
            float l0, l1, l2, l3, l4, l5, l6, l7;
            add2(l0, l1, s[0], s[1], s[8],  s[9]);
            add2(l2, l3, s[2], s[3], s[10], s[11]);
            add2(l4, l5, s[4], s[5], s[12], s[13]);
            add2(l6, l7, s[6], s[7], s[14], s[15]);
            #pragma unroll
            for (int i = 16; i < CONFIG::S::BN >> 1; i += 8) {
              add2(l0, l1, l0, l1, s[i],   s[i+1]);
              add2(l2, l3, l2, l3, s[i+2], s[i+3]);
              add2(l4, l5, l4, l5, s[i+4], s[i+5]);
              add2(l6, l7, l6, l7, s[i+6], s[i+7]);
            }
            add2(l0, l1, l0, l1, l4, l5);
            add2(l2, l3, l2, l3, l6, l7);
            add2(l0, l1, l0, l1, l2, l3);
            const float new_l = l0 + l1;

            // update l
            l = __fmaf_rn(l, ex2_mufu(l_max - max), new_l);
            l_max = max;

            // f32 -> bf16
            #pragma unroll
            for (int i = 0; i < CONFIG::S::BN >> 2; i++) {
              nv_bfloat162 packed = __float22bfloat162_rn({s[i*2], s[i*2+1]});
              s_bf16[i] = *reinterpret_cast<uint32_t*>(&packed);
            }
          } else if (softmax_warp_id == 2) {
            // tmem -> rmem
            float s[(CONFIG::S::BN >> 1) + (CONFIG::S::BN >> 2)];
            asm volatile("tcgen05.ld.sync.aligned.32x32b.x64.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, [%64];\n"
                        : "=f"(s[0]),    "=f"(s[1]),    "=f"(s[2]),    "=f"(s[3]),
                          "=f"(s[4]),    "=f"(s[5]),    "=f"(s[6]),    "=f"(s[7]),
                          "=f"(s[8]),    "=f"(s[9]),    "=f"(s[10]),   "=f"(s[11]),
                          "=f"(s[12]),   "=f"(s[13]),   "=f"(s[14]),   "=f"(s[15]),
                          "=f"(s[16]),   "=f"(s[17]),   "=f"(s[18]),   "=f"(s[19]),
                          "=f"(s[20]),   "=f"(s[21]),   "=f"(s[22]),   "=f"(s[23]),
                          "=f"(s[24]),   "=f"(s[25]),   "=f"(s[26]),   "=f"(s[27]),
                          "=f"(s[28]),   "=f"(s[29]),   "=f"(s[30]),   "=f"(s[31]),
                          "=f"(s[32]),   "=f"(s[33]),   "=f"(s[34]),   "=f"(s[35]),
                          "=f"(s[36]),   "=f"(s[37]),   "=f"(s[38]),   "=f"(s[39]),
                          "=f"(s[40]),   "=f"(s[41]),   "=f"(s[42]),   "=f"(s[43]),
                          "=f"(s[44]),   "=f"(s[45]),   "=f"(s[46]),   "=f"(s[47]),
                          "=f"(s[48]),   "=f"(s[49]),   "=f"(s[50]),   "=f"(s[51]),
                          "=f"(s[52]),   "=f"(s[53]),   "=f"(s[54]),   "=f"(s[55]),
                          "=f"(s[56]),   "=f"(s[57]),   "=f"(s[58]),   "=f"(s[59]),
                          "=f"(s[60]),   "=f"(s[61]),   "=f"(s[62]),   "=f"(s[63])
                        : "r"(s_pipe_addr));
            asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];\n"
                        : "=f"(s[64]),  "=f"(s[65]),  "=f"(s[66]),  "=f"(s[67]),
                          "=f"(s[68]),  "=f"(s[69]),  "=f"(s[70]),  "=f"(s[71]),
                          "=f"(s[72]),  "=f"(s[73]),  "=f"(s[74]),  "=f"(s[75]),
                          "=f"(s[76]),  "=f"(s[77]),  "=f"(s[78]),  "=f"(s[79]),
                          "=f"(s[80]),  "=f"(s[81]),  "=f"(s[82]),  "=f"(s[83]),
                          "=f"(s[84]),  "=f"(s[85]),  "=f"(s[86]),  "=f"(s[87]),
                          "=f"(s[88]),  "=f"(s[89]),  "=f"(s[90]),  "=f"(s[91]),
                          "=f"(s[92]),  "=f"(s[93]),  "=f"(s[94]),  "=f"(s[95])
                        : "r"(s_pipe_addr + 64));

            // guarantee tcgen05.ld operations have been executed
            asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");

            // guarantee all prior tcgen05.ld operations are ordered before all subsequent tcgen05.mma operations
            asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");

            // cta 0 and cta 1 execute mbarrier arrive operation on cta 0 s drain mbarrier
            if (elect_thread()) {
              const uint32_t drain_mbar_addr = (compute_mbar_addr + 8) & 0xFEFFFFFF;
              asm volatile("mbarrier.arrive.relaxed.cta.shared::cluster.b64 _, [%0];\n" :: "r"(drain_mbar_addr) : "memory");
            }

            // apply causal mask
            constexpr uint32_t mask_start = (sizeof(s) / sizeof(s[0])) - (CONFIG::S::BN >> 2);
            #pragma unroll
            for (int i = 0; i < CONFIG::S::BN >> 2; i++) {
              if (offset_n + mask_start + i > diagonal) {
                s[mask_start + i] = -INFINITY;
              }
            }

            // compute row max
            float m0 = max3(s[0], s[4], -INFINITY);
            float m1 = max3(s[1], s[5], -INFINITY);
            float m2 = max3(s[2], s[6], -INFINITY);
            float m3 = max3(s[3], s[7], -INFINITY);
            #pragma unroll
            for (int i = 8; i < ((CONFIG::S::BN >> 1) + (CONFIG::S::BN >> 2)); i += 8) {
              m0 = max3(m0, s[i],   s[i+4]);
              m1 = max3(m1, s[i+1], s[i+5]);
              m2 = max3(m2, s[i+2], s[i+6]);
              m3 = max3(m3, s[i+3], s[i+7]);
            }
            float new_max = max3(m2, m3, max2(m0, m1));

            // conditional rescale
            new_max *= CONFIG::SOFTMAX::LAMBDA;
            const bool rescale = new_max - max > CONFIG::SOFTMAX::RESCALE_THRESHOLD;

            // update active max
            const float old_max = max;
            max = rescale ? new_max : max;

            // compute rescale factor
            const float rescale_factor = ex2_mufu(old_max - max);

            // wait on warpgroup softmax-correction payload empty barrier
            asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(CONFIG::SOFTMAX::CORRECTION_PAYLOAD_EMPTY_BARRIER), "n"(2 * WARPGROUP_SIZE) : "memory");

            // store rescale factor
            asm volatile("st.shared::cta.b32 [%0], %1;\n" :: "r"(correction_payload_addr), "f"(rescale_factor) : "memory");

            // arrive on warpgroup softmax-correction payload full barrier
            asm volatile("barrier.cta.arrive %0, %1;\n" :: "r"(CONFIG::SOFTMAX::CORRECTION_PAYLOAD_FULL_BARRIER), "n"(2 * WARPGROUP_SIZE) : "memory");

            // store running max
            asm volatile("st.shared::cta.b32 [%0], %1;\n" :: "r"(softmax_payload_addr), "f"(max) : "memory");

            // arrive on softmax-softmax payload release barrier
            asm volatile("barrier.cta.arrive %0, %1;\n" :: "r"(softmax_payload_release_barrier), "n"(2 * WARPGROUP_SIZE) : "memory");

            // scale and shift exponents
            #pragma unroll
            for (int i = 0; i < (CONFIG::S::BN >> 1) + (CONFIG::S::BN >> 2); i += 2) {
              fma2(s[i], s[i+1], s[i], s[i+1], CONFIG::SOFTMAX::LAMBDA, CONFIG::SOFTMAX::LAMBDA, -max, -max);
            }

            // exponentiate via mufu
            #pragma unroll
            for (int i = 0; i < CONFIG::SOFTMAX::COUNTS::HALF::MUFU + CONFIG::SOFTMAX::COUNTS::QUARTER::MUFU; i++) {
              s[i] = ex2_mufu(s[i]);
            }

            // exponentiate via polynomial approximation, two at a time (odd count finishes with one scalar)
            #pragma unroll
            for (int i = 0; i + 1 < CONFIG::SOFTMAX::COUNTS::HALF::POLYNOMIAL + CONFIG::SOFTMAX::COUNTS::QUARTER::POLYNOMIAL; i += 2) {
              ex2_polynomial2(s[CONFIG::SOFTMAX::COUNTS::HALF::MUFU + CONFIG::SOFTMAX::COUNTS::QUARTER::MUFU + i],
                              s[CONFIG::SOFTMAX::COUNTS::HALF::MUFU + CONFIG::SOFTMAX::COUNTS::QUARTER::MUFU + i + 1],
                              s[CONFIG::SOFTMAX::COUNTS::HALF::MUFU + CONFIG::SOFTMAX::COUNTS::QUARTER::MUFU + i],
                              s[CONFIG::SOFTMAX::COUNTS::HALF::MUFU + CONFIG::SOFTMAX::COUNTS::QUARTER::MUFU + i + 1]);
            }
            if constexpr ((CONFIG::SOFTMAX::COUNTS::HALF::POLYNOMIAL + CONFIG::SOFTMAX::COUNTS::QUARTER::POLYNOMIAL) & 1) {
              s[CONFIG::SOFTMAX::COUNTS::HALF::MUFU + CONFIG::SOFTMAX::COUNTS::QUARTER::MUFU + CONFIG::SOFTMAX::COUNTS::HALF::POLYNOMIAL + CONFIG::SOFTMAX::COUNTS::QUARTER::POLYNOMIAL - 1] =
                ex2_polynomial(s[CONFIG::SOFTMAX::COUNTS::HALF::MUFU + CONFIG::SOFTMAX::COUNTS::QUARTER::MUFU + CONFIG::SOFTMAX::COUNTS::HALF::POLYNOMIAL + CONFIG::SOFTMAX::COUNTS::QUARTER::POLYNOMIAL - 1]);
            }

            // re-apply causal mask after the exps: the polynomial path floors -inf to -100 and returns exactly 2^-100, not 0
            #pragma unroll
            for (int i = 0; i < CONFIG::S::BN >> 2; i++) {
              if ((CONFIG::S::BN >> 1) + i >= CONFIG::SOFTMAX::COUNTS::HALF::MUFU + CONFIG::SOFTMAX::COUNTS::QUARTER::MUFU && s[(CONFIG::S::BN >> 1) + i] == 0x1p-100f) {
                s[(CONFIG::S::BN >> 1) + i] = 0.0f;
              }
            }

            // compute row sum
            float l0, l1, l2, l3, l4, l5, l6, l7;
            add2(l0, l1, s[0], s[1], s[8],  s[9]);
            add2(l2, l3, s[2], s[3], s[10], s[11]);
            add2(l4, l5, s[4], s[5], s[12], s[13]);
            add2(l6, l7, s[6], s[7], s[14], s[15]);
            #pragma unroll
            for (int i = 16; i < (CONFIG::S::BN >> 1) + (CONFIG::S::BN >> 2); i += 8) {
              add2(l0, l1, l0, l1, s[i],   s[i+1]);
              add2(l2, l3, l2, l3, s[i+2], s[i+3]);
              add2(l4, l5, l4, l5, s[i+4], s[i+5]);
              add2(l6, l7, l6, l7, s[i+6], s[i+7]);
            }
            add2(l0, l1, l0, l1, l4, l5);
            add2(l2, l3, l2, l3, l6, l7);
            add2(l0, l1, l0, l1, l2, l3);
            const float new_l = l0 + l1;

            // update l
            l = __fmaf_rn(l, ex2_mufu(l_max - max), new_l);
            l_max = max;

            // f32 -> bf16
            #pragma unroll
            for (int i = 0; i < (CONFIG::S::BN >> 2) + (CONFIG::S::BN >> 3); i++) {
              nv_bfloat162 packed = __float22bfloat162_rn({s[i*2], s[i*2+1]});
              s_bf16[i] = *reinterpret_cast<uint32_t*>(&packed);
            }
          } else {
            // tmem -> rmem
            float s[CONFIG::S::BN];
            asm volatile("tcgen05.ld.sync.aligned.32x32b.x64.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, [%64];\n"
                        : "=f"(s[0]),    "=f"(s[1]),    "=f"(s[2]),    "=f"(s[3]),
                          "=f"(s[4]),    "=f"(s[5]),    "=f"(s[6]),    "=f"(s[7]),
                          "=f"(s[8]),    "=f"(s[9]),    "=f"(s[10]),   "=f"(s[11]),
                          "=f"(s[12]),   "=f"(s[13]),   "=f"(s[14]),   "=f"(s[15]),
                          "=f"(s[16]),   "=f"(s[17]),   "=f"(s[18]),   "=f"(s[19]),
                          "=f"(s[20]),   "=f"(s[21]),   "=f"(s[22]),   "=f"(s[23]),
                          "=f"(s[24]),   "=f"(s[25]),   "=f"(s[26]),   "=f"(s[27]),
                          "=f"(s[28]),   "=f"(s[29]),   "=f"(s[30]),   "=f"(s[31]),
                          "=f"(s[32]),   "=f"(s[33]),   "=f"(s[34]),   "=f"(s[35]),
                          "=f"(s[36]),   "=f"(s[37]),   "=f"(s[38]),   "=f"(s[39]),
                          "=f"(s[40]),   "=f"(s[41]),   "=f"(s[42]),   "=f"(s[43]),
                          "=f"(s[44]),   "=f"(s[45]),   "=f"(s[46]),   "=f"(s[47]),
                          "=f"(s[48]),   "=f"(s[49]),   "=f"(s[50]),   "=f"(s[51]),
                          "=f"(s[52]),   "=f"(s[53]),   "=f"(s[54]),   "=f"(s[55]),
                          "=f"(s[56]),   "=f"(s[57]),   "=f"(s[58]),   "=f"(s[59]),
                          "=f"(s[60]),   "=f"(s[61]),   "=f"(s[62]),   "=f"(s[63])
                        : "r"(s_pipe_addr));
            asm volatile("tcgen05.ld.sync.aligned.32x32b.x64.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, [%64];\n"
                        : "=f"(s[64]),   "=f"(s[65]),   "=f"(s[66]),   "=f"(s[67]),
                          "=f"(s[68]),   "=f"(s[69]),   "=f"(s[70]),   "=f"(s[71]),
                          "=f"(s[72]),   "=f"(s[73]),   "=f"(s[74]),   "=f"(s[75]),
                          "=f"(s[76]),   "=f"(s[77]),   "=f"(s[78]),   "=f"(s[79]),
                          "=f"(s[80]),   "=f"(s[81]),   "=f"(s[82]),   "=f"(s[83]),
                          "=f"(s[84]),   "=f"(s[85]),   "=f"(s[86]),   "=f"(s[87]),
                          "=f"(s[88]),   "=f"(s[89]),   "=f"(s[90]),   "=f"(s[91]),
                          "=f"(s[92]),   "=f"(s[93]),   "=f"(s[94]),   "=f"(s[95]),
                          "=f"(s[96]),   "=f"(s[97]),   "=f"(s[98]),   "=f"(s[99]),
                          "=f"(s[100]),  "=f"(s[101]),  "=f"(s[102]),  "=f"(s[103]),
                          "=f"(s[104]),  "=f"(s[105]),  "=f"(s[106]),  "=f"(s[107]),
                          "=f"(s[108]),  "=f"(s[109]),  "=f"(s[110]),  "=f"(s[111]),
                          "=f"(s[112]),  "=f"(s[113]),  "=f"(s[114]),  "=f"(s[115]),
                          "=f"(s[116]),  "=f"(s[117]),  "=f"(s[118]),  "=f"(s[119]),
                          "=f"(s[120]),  "=f"(s[121]),  "=f"(s[122]),  "=f"(s[123]),
                          "=f"(s[124]),  "=f"(s[125]),  "=f"(s[126]),  "=f"(s[127])
                        : "r"(s_pipe_addr + 64));

            // guarantee tcgen05.ld operations have been executed
            asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");

            // guarantee all prior tcgen05.ld operations are ordered before all subsequent tcgen05.mma operations
            asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");

            // cta 0 and cta 1 execute mbarrier arrive operation on cta 0 s drain mbarrier
            if (elect_thread()) {
              const uint32_t drain_mbar_addr = (compute_mbar_addr + 8) & 0xFEFFFFFF;
              asm volatile("mbarrier.arrive.relaxed.cta.shared::cluster.b64 _, [%0];\n" :: "r"(drain_mbar_addr) : "memory");
            }

            // apply causal mask
            constexpr uint32_t mask_start = (sizeof(s) / sizeof(s[0])) - (CONFIG::S::BN >> 2);
            #pragma unroll
            for (int i = 0; i < CONFIG::S::BN >> 2; i++) {
              if (offset_n + mask_start + i > diagonal) {
                s[mask_start + i] = -INFINITY;
              }
            }

            // compute row max
            float m0 = max3(s[0], s[4], -INFINITY);
            float m1 = max3(s[1], s[5], -INFINITY);
            float m2 = max3(s[2], s[6], -INFINITY);
            float m3 = max3(s[3], s[7], -INFINITY);
            #pragma unroll
            for (int i = 8; i < CONFIG::S::BN; i += 8) {
              m0 = max3(m0, s[i],   s[i+4]);
              m1 = max3(m1, s[i+1], s[i+5]);
              m2 = max3(m2, s[i+2], s[i+6]);
              m3 = max3(m3, s[i+3], s[i+7]);
            }
            float new_max = max3(m2, m3, max2(m0, m1));

            // conditional rescale
            new_max *= CONFIG::SOFTMAX::LAMBDA;
            const bool rescale = new_max - max > CONFIG::SOFTMAX::RESCALE_THRESHOLD;

            // update active max
            const float old_max = max;
            max = rescale ? new_max : max;

            // compute rescale factor
            const float rescale_factor = ex2_mufu(old_max - max);

            // wait on warpgroup softmax-correction payload empty barrier
            asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(CONFIG::SOFTMAX::CORRECTION_PAYLOAD_EMPTY_BARRIER), "n"(2 * WARPGROUP_SIZE) : "memory");

            // store rescale factor
            asm volatile("st.shared::cta.b32 [%0], %1;\n" :: "r"(correction_payload_addr), "f"(rescale_factor) : "memory");

            // arrive on warpgroup softmax-correction payload full barrier
            asm volatile("barrier.cta.arrive %0, %1;\n" :: "r"(CONFIG::SOFTMAX::CORRECTION_PAYLOAD_FULL_BARRIER), "n"(2 * WARPGROUP_SIZE) : "memory");

            // store running max
            asm volatile("st.shared::cta.b32 [%0], %1;\n" :: "r"(softmax_payload_addr), "f"(max) : "memory");

            // arrive on softmax-softmax payload release barrier
            asm volatile("barrier.cta.arrive %0, %1;\n" :: "r"(softmax_payload_release_barrier), "n"(2 * WARPGROUP_SIZE) : "memory");

            // scale and shift exponents
            #pragma unroll
            for (int i = 0; i < CONFIG::S::BN; i += 2) {
              fma2(s[i], s[i+1], s[i], s[i+1], CONFIG::SOFTMAX::LAMBDA, CONFIG::SOFTMAX::LAMBDA, -max, -max);
            }

            // exponentiate via mufu
            #pragma unroll
            for (int i = 0; i < CONFIG::SOFTMAX::COUNTS::FULL::MUFU; i++) {
              s[i] = ex2_mufu(s[i]);
            }

            // exponentiate via polynomial approximation, two at a time (odd count finishes with one scalar)
            #pragma unroll
            for (int i = 0; i + 1 < CONFIG::SOFTMAX::COUNTS::FULL::POLYNOMIAL; i += 2) {
              ex2_polynomial2(s[CONFIG::SOFTMAX::COUNTS::FULL::MUFU + i], s[CONFIG::SOFTMAX::COUNTS::FULL::MUFU + i + 1],
                              s[CONFIG::SOFTMAX::COUNTS::FULL::MUFU + i], s[CONFIG::SOFTMAX::COUNTS::FULL::MUFU + i + 1]);
            }
            if constexpr (CONFIG::SOFTMAX::COUNTS::FULL::POLYNOMIAL & 1) {
              s[CONFIG::SOFTMAX::COUNTS::FULL::MUFU + CONFIG::SOFTMAX::COUNTS::FULL::POLYNOMIAL - 1] =
                ex2_polynomial(s[CONFIG::SOFTMAX::COUNTS::FULL::MUFU + CONFIG::SOFTMAX::COUNTS::FULL::POLYNOMIAL - 1]);
            }

            // re-apply causal mask after the exps: the polynomial path floors -inf to -100 and returns exactly 2^-100, not 0
            #pragma unroll
            for (int i = 0; i < CONFIG::S::BN >> 2; i++) {
              if ((CONFIG::S::BN >> 1) + (CONFIG::S::BN >> 2) + i >= CONFIG::SOFTMAX::COUNTS::FULL::MUFU && s[(CONFIG::S::BN >> 1) + (CONFIG::S::BN >> 2) + i] == 0x1p-100f) {
                s[(CONFIG::S::BN >> 1) + (CONFIG::S::BN >> 2) + i] = 0.0f;
              }
            }
            
            // compute row sum
            float l0, l1, l2, l3, l4, l5, l6, l7;
            add2(l0, l1, s[0], s[1], s[8],  s[9]);
            add2(l2, l3, s[2], s[3], s[10], s[11]);
            add2(l4, l5, s[4], s[5], s[12], s[13]);
            add2(l6, l7, s[6], s[7], s[14], s[15]);
            #pragma unroll
            for (int i = 16; i < CONFIG::S::BN; i += 8) {
              add2(l0, l1, l0, l1, s[i],   s[i+1]);
              add2(l2, l3, l2, l3, s[i+2], s[i+3]);
              add2(l4, l5, l4, l5, s[i+4], s[i+5]);
              add2(l6, l7, l6, l7, s[i+6], s[i+7]);
            }
            add2(l0, l1, l0, l1, l4, l5);
            add2(l2, l3, l2, l3, l6, l7);
            add2(l0, l1, l0, l1, l2, l3);
            const float new_l = l0 + l1;

            // update l
            l = __fmaf_rn(l, ex2_mufu(l_max - max), new_l);
            l_max = max;

            // f32 -> bf16
            #pragma unroll
            for (int i = 0; i < CONFIG::S::BN >> 1; i++) {
              nv_bfloat162 packed = __float22bfloat162_rn({s[i*2], s[i*2+1]});
              s_bf16[i] = *reinterpret_cast<uint32_t*>(&packed);
            }
          }

          // wait on p mma mbarrier
          const uint32_t p_mma_mbar_addr = p_pipe_mbar_addr + 8;
          mbarrier_try_wait(p_mma_mbar_addr, (bitfield >> 16) & 0x1);

          // guarantee all subsequent tcgen05.st operations are ordered after all prior tcgen05.mma operations
          asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

          // rmem -> tmem
          asm volatile("tcgen05.st.sync.aligned.32x32b.x64.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64};\n"
                      :: "r"(p_pipe_addr),
                          "r"(s_bf16[0]),  "r"(s_bf16[1]),  "r"(s_bf16[2]),  "r"(s_bf16[3]),
                          "r"(s_bf16[4]),  "r"(s_bf16[5]),  "r"(s_bf16[6]),  "r"(s_bf16[7]),
                          "r"(s_bf16[8]),  "r"(s_bf16[9]),  "r"(s_bf16[10]), "r"(s_bf16[11]),
                          "r"(s_bf16[12]), "r"(s_bf16[13]), "r"(s_bf16[14]), "r"(s_bf16[15]),
                          "r"(s_bf16[16]), "r"(s_bf16[17]), "r"(s_bf16[18]), "r"(s_bf16[19]),
                          "r"(s_bf16[20]), "r"(s_bf16[21]), "r"(s_bf16[22]), "r"(s_bf16[23]),
                          "r"(s_bf16[24]), "r"(s_bf16[25]), "r"(s_bf16[26]), "r"(s_bf16[27]),
                          "r"(s_bf16[28]), "r"(s_bf16[29]), "r"(s_bf16[30]), "r"(s_bf16[31]),
                          "r"(s_bf16[32]), "r"(s_bf16[33]), "r"(s_bf16[34]), "r"(s_bf16[35]),
                          "r"(s_bf16[36]), "r"(s_bf16[37]), "r"(s_bf16[38]), "r"(s_bf16[39]),
                          "r"(s_bf16[40]), "r"(s_bf16[41]), "r"(s_bf16[42]), "r"(s_bf16[43]),
                          "r"(s_bf16[44]), "r"(s_bf16[45]), "r"(s_bf16[46]), "r"(s_bf16[47]),
                          "r"(s_bf16[48]), "r"(s_bf16[49]), "r"(s_bf16[50]), "r"(s_bf16[51]),
                          "r"(s_bf16[52]), "r"(s_bf16[53]), "r"(s_bf16[54]), "r"(s_bf16[55]),
                          "r"(s_bf16[56]), "r"(s_bf16[57]), "r"(s_bf16[58]), "r"(s_bf16[59]),
                          "r"(s_bf16[60]), "r"(s_bf16[61]), "r"(s_bf16[62]), "r"(s_bf16[63]));

          // guarantee tcgen05.st operation has been executed
          asm volatile("tcgen05.wait::st.sync.aligned;\n" ::: "memory");

          // guarantee all prior tcgen05.st operations are ordered before all subsequent tcgen05.mma operations
          asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");

          // cta 0 and cta 1 execute mbarrier arrive operation on cta 0 p softmax mbarrier
          if (elect_thread()) {
            const uint32_t p_softmax_mbar_addr = p_pipe_mbar_addr & 0xFEFFFFFF;
            asm volatile("mbarrier.arrive.relaxed.cta.shared::cluster.b64 _, [%0];\n" :: "r"(p_softmax_mbar_addr) : "memory");
          }
        } else {
          // second to last s tile (alive)
          // tmem -> rmem
          float s[CONFIG::S::BN];
          asm volatile("tcgen05.ld.sync.aligned.32x32b.x64.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, [%64];\n"
                      : "=f"(s[0]),    "=f"(s[1]),    "=f"(s[2]),    "=f"(s[3]),
                        "=f"(s[4]),    "=f"(s[5]),    "=f"(s[6]),    "=f"(s[7]),
                        "=f"(s[8]),    "=f"(s[9]),    "=f"(s[10]),   "=f"(s[11]),
                        "=f"(s[12]),   "=f"(s[13]),   "=f"(s[14]),   "=f"(s[15]),
                        "=f"(s[16]),   "=f"(s[17]),   "=f"(s[18]),   "=f"(s[19]),
                        "=f"(s[20]),   "=f"(s[21]),   "=f"(s[22]),   "=f"(s[23]),
                        "=f"(s[24]),   "=f"(s[25]),   "=f"(s[26]),   "=f"(s[27]),
                        "=f"(s[28]),   "=f"(s[29]),   "=f"(s[30]),   "=f"(s[31]),
                        "=f"(s[32]),   "=f"(s[33]),   "=f"(s[34]),   "=f"(s[35]),
                        "=f"(s[36]),   "=f"(s[37]),   "=f"(s[38]),   "=f"(s[39]),
                        "=f"(s[40]),   "=f"(s[41]),   "=f"(s[42]),   "=f"(s[43]),
                        "=f"(s[44]),   "=f"(s[45]),   "=f"(s[46]),   "=f"(s[47]),
                        "=f"(s[48]),   "=f"(s[49]),   "=f"(s[50]),   "=f"(s[51]),
                        "=f"(s[52]),   "=f"(s[53]),   "=f"(s[54]),   "=f"(s[55]),
                        "=f"(s[56]),   "=f"(s[57]),   "=f"(s[58]),   "=f"(s[59]),
                        "=f"(s[60]),   "=f"(s[61]),   "=f"(s[62]),   "=f"(s[63])
                      : "r"(s_pipe_addr));
          asm volatile("tcgen05.ld.sync.aligned.32x32b.x64.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, [%64];\n"
                      : "=f"(s[64]),   "=f"(s[65]),   "=f"(s[66]),   "=f"(s[67]),
                        "=f"(s[68]),   "=f"(s[69]),   "=f"(s[70]),   "=f"(s[71]),
                        "=f"(s[72]),   "=f"(s[73]),   "=f"(s[74]),   "=f"(s[75]),
                        "=f"(s[76]),   "=f"(s[77]),   "=f"(s[78]),   "=f"(s[79]),
                        "=f"(s[80]),   "=f"(s[81]),   "=f"(s[82]),   "=f"(s[83]),
                        "=f"(s[84]),   "=f"(s[85]),   "=f"(s[86]),   "=f"(s[87]),
                        "=f"(s[88]),   "=f"(s[89]),   "=f"(s[90]),   "=f"(s[91]),
                        "=f"(s[92]),   "=f"(s[93]),   "=f"(s[94]),   "=f"(s[95]),
                        "=f"(s[96]),   "=f"(s[97]),   "=f"(s[98]),   "=f"(s[99]),
                        "=f"(s[100]),  "=f"(s[101]),  "=f"(s[102]),  "=f"(s[103]),
                        "=f"(s[104]),  "=f"(s[105]),  "=f"(s[106]),  "=f"(s[107]),
                        "=f"(s[108]),  "=f"(s[109]),  "=f"(s[110]),  "=f"(s[111]),
                        "=f"(s[112]),  "=f"(s[113]),  "=f"(s[114]),  "=f"(s[115]),
                        "=f"(s[116]),  "=f"(s[117]),  "=f"(s[118]),  "=f"(s[119]),
                        "=f"(s[120]),  "=f"(s[121]),  "=f"(s[122]),  "=f"(s[123]),
                        "=f"(s[124]),  "=f"(s[125]),  "=f"(s[126]),  "=f"(s[127])
                      : "r"(s_pipe_addr + 64));

          // guarantee tcgen05.ld operation has been executed
          asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");

          // guarantee all prior tcgen05.ld operations are ordered before all subsequent tcgen05.mma operations
          asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");

          // cta 0 and cta 1 execute mbarrier arrive operation on cta 0 s drain mbarrier
          if (elect_thread()) {
            const uint32_t drain_mbar_addr = (compute_mbar_addr + 8) & 0xFEFFFFFF;
            asm volatile("mbarrier.arrive.relaxed.cta.shared::cluster.b64 _, [%0];\n" :: "r"(drain_mbar_addr) : "memory");
          }

          // compute row max
          float m0 = max3(s[0], s[4], -INFINITY);
          float m1 = max3(s[1], s[5], -INFINITY);
          float m2 = max3(s[2], s[6], -INFINITY);
          float m3 = max3(s[3], s[7], -INFINITY);
          #pragma unroll
          for (int i = 8; i < CONFIG::S::BN; i += 8) {
            m0 = max3(m0, s[i],   s[i+4]);
            m1 = max3(m1, s[i+1], s[i+5]);
            m2 = max3(m2, s[i+2], s[i+6]);
            m3 = max3(m3, s[i+3], s[i+7]);
          }
          float new_max = max3(m2, m3, max2(m0, m1));

          // conditional rescale
          new_max *= CONFIG::SOFTMAX::LAMBDA;
          const bool rescale = new_max - max > CONFIG::SOFTMAX::RESCALE_THRESHOLD;

          // update active max
          const float old_max = max;
          max = rescale ? new_max : max;

          // compute rescale factor
          const float rescale_factor = ex2_mufu(old_max - max);

          // wait on warpgroup softmax-correction payload empty barrier
          asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(CONFIG::SOFTMAX::CORRECTION_PAYLOAD_EMPTY_BARRIER), "n"(2 * WARPGROUP_SIZE) : "memory");

          // store rescale factor
          asm volatile("st.shared::cta.b32 [%0], %1;\n" :: "r"(correction_payload_addr), "f"(rescale_factor) : "memory");

          // arrive on warpgroup softmax-correction payload full barrier
          asm volatile("barrier.cta.arrive %0, %1;\n" :: "r"(CONFIG::SOFTMAX::CORRECTION_PAYLOAD_FULL_BARRIER), "n"(2 * WARPGROUP_SIZE) : "memory");

          // store running max
          asm volatile("st.shared::cta.b32 [%0], %1;\n" :: "r"(softmax_payload_addr), "f"(max) : "memory");

          // arrive on softmax-softmax payload release barrier
          asm volatile("barrier.cta.arrive %0, %1;\n" :: "r"(softmax_payload_release_barrier), "n"(2 * WARPGROUP_SIZE) : "memory");

          // scale and shift exponents
          #pragma unroll
          for (int i = 0; i < CONFIG::S::BN; i += 2) {
            fma2(s[i], s[i+1], s[i], s[i+1], CONFIG::SOFTMAX::LAMBDA, CONFIG::SOFTMAX::LAMBDA, -max, -max);
          }

          // exponentiate via mufu
          #pragma unroll
          for (int i = 0; i < CONFIG::SOFTMAX::COUNTS::FULL::MUFU; i++) {
            s[i] = ex2_mufu(s[i]);
          }

          // exponentiate via polynomial approximation, two at a time (odd count finishes with one scalar)
          #pragma unroll
          for (int i = 0; i + 1 < CONFIG::SOFTMAX::COUNTS::FULL::POLYNOMIAL; i += 2) {
            ex2_polynomial2(s[CONFIG::SOFTMAX::COUNTS::FULL::MUFU + i], s[CONFIG::SOFTMAX::COUNTS::FULL::MUFU + i + 1],
                            s[CONFIG::SOFTMAX::COUNTS::FULL::MUFU + i], s[CONFIG::SOFTMAX::COUNTS::FULL::MUFU + i + 1]);
          }
          if constexpr (CONFIG::SOFTMAX::COUNTS::FULL::POLYNOMIAL & 1) {
            s[CONFIG::SOFTMAX::COUNTS::FULL::MUFU + CONFIG::SOFTMAX::COUNTS::FULL::POLYNOMIAL - 1] =
              ex2_polynomial(s[CONFIG::SOFTMAX::COUNTS::FULL::MUFU + CONFIG::SOFTMAX::COUNTS::FULL::POLYNOMIAL - 1]);
          }

          // compute row sum
          float l0, l1, l2, l3, l4, l5, l6, l7;
          add2(l0, l1, s[0], s[1], s[8],  s[9]);
          add2(l2, l3, s[2], s[3], s[10], s[11]);
          add2(l4, l5, s[4], s[5], s[12], s[13]);
          add2(l6, l7, s[6], s[7], s[14], s[15]);
          #pragma unroll
          for (int i = 16; i < CONFIG::S::BN; i += 8) {
            add2(l0, l1, l0, l1, s[i],   s[i+1]);
            add2(l2, l3, l2, l3, s[i+2], s[i+3]);
            add2(l4, l5, l4, l5, s[i+4], s[i+5]);
            add2(l6, l7, l6, l7, s[i+6], s[i+7]);
          }
          add2(l0, l1, l0, l1, l4, l5);
          add2(l2, l3, l2, l3, l6, l7);
          add2(l0, l1, l0, l1, l2, l3);
          const float new_l = l0 + l1;

          // update l
          l = __fmaf_rn(l, ex2_mufu(l_max - max), new_l);
          l_max = max;

          // f32 -> bf16
          uint32_t s_bf16[CONFIG::S::BN >> 1];
          #pragma unroll
          for (int i = 0; i < CONFIG::S::BN >> 1; i++) {
            nv_bfloat162 packed = __float22bfloat162_rn({s[i*2], s[i*2+1]});
            s_bf16[i] = *reinterpret_cast<uint32_t*>(&packed);
          }

          // wait on p mma mbarrier
          const uint32_t p_mma_mbar_addr = p_pipe_mbar_addr + 8;
          mbarrier_try_wait(p_mma_mbar_addr, (bitfield >> 16) & 0x1);

          // guarantee all subsequent tcgen05.st operations are ordered after all prior tcgen05.mma operations
          asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

          asm volatile("tcgen05.st.sync.aligned.32x32b.x64.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64};\n"
                      :: "r"(p_pipe_addr),
                          "r"(s_bf16[0]),  "r"(s_bf16[1]),  "r"(s_bf16[2]),  "r"(s_bf16[3]),
                          "r"(s_bf16[4]),  "r"(s_bf16[5]),  "r"(s_bf16[6]),  "r"(s_bf16[7]),
                          "r"(s_bf16[8]),  "r"(s_bf16[9]),  "r"(s_bf16[10]), "r"(s_bf16[11]),
                          "r"(s_bf16[12]), "r"(s_bf16[13]), "r"(s_bf16[14]), "r"(s_bf16[15]),
                          "r"(s_bf16[16]), "r"(s_bf16[17]), "r"(s_bf16[18]), "r"(s_bf16[19]),
                          "r"(s_bf16[20]), "r"(s_bf16[21]), "r"(s_bf16[22]), "r"(s_bf16[23]),
                          "r"(s_bf16[24]), "r"(s_bf16[25]), "r"(s_bf16[26]), "r"(s_bf16[27]),
                          "r"(s_bf16[28]), "r"(s_bf16[29]), "r"(s_bf16[30]), "r"(s_bf16[31]),
                          "r"(s_bf16[32]), "r"(s_bf16[33]), "r"(s_bf16[34]), "r"(s_bf16[35]),
                          "r"(s_bf16[36]), "r"(s_bf16[37]), "r"(s_bf16[38]), "r"(s_bf16[39]),
                          "r"(s_bf16[40]), "r"(s_bf16[41]), "r"(s_bf16[42]), "r"(s_bf16[43]),
                          "r"(s_bf16[44]), "r"(s_bf16[45]), "r"(s_bf16[46]), "r"(s_bf16[47]),
                          "r"(s_bf16[48]), "r"(s_bf16[49]), "r"(s_bf16[50]), "r"(s_bf16[51]),
                          "r"(s_bf16[52]), "r"(s_bf16[53]), "r"(s_bf16[54]), "r"(s_bf16[55]),
                          "r"(s_bf16[56]), "r"(s_bf16[57]), "r"(s_bf16[58]), "r"(s_bf16[59]),
                          "r"(s_bf16[60]), "r"(s_bf16[61]), "r"(s_bf16[62]), "r"(s_bf16[63]));

          // guarantee tcgen05.st operation has been executed
          asm volatile("tcgen05.wait::st.sync.aligned;\n" ::: "memory");

          // guarantee all prior tcgen05.st operations are ordered before all subsequent tcgen05.mma operations
          asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");

          // cta 0 and cta 1 execute mbarrier arrive operation on cta 0 p softmax mbarrier
          if (elect_thread()) {
            const uint32_t p_softmax_mbar_addr = p_pipe_mbar_addr & 0xFEFFFFFF;
            asm volatile("mbarrier.arrive.relaxed.cta.shared::cluster.b64 _, [%0];\n" :: "r"(p_softmax_mbar_addr) : "memory");
          }
        }
      } else {
        const uint32_t offset_n = (num_s_tiles - 1) * CONFIG::S::BN;
        if (cta_rank == 0) {
          // last s tile (dead)
          // cta 0 and cta 1 execute mbarrier arrive operation on cta 0 s drain mbarrier
          if (elect_thread()) {
            const uint32_t drain_mbar_addr = (compute_mbar_addr + 8) & 0xFEFFFFFF;
            asm volatile("mbarrier.arrive.relaxed.cta.shared::cluster.b64 _, [%0];\n" :: "r"(drain_mbar_addr) : "memory");
          }

          // compute rescale factor
          const float rescale_factor = 1.0f;

          // rescale l to the final running max
          l *= ex2_mufu(l_max - max);
          l_max = max;

          // wait on warpgroup softmax-correction payload empty barrier
          asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(CONFIG::SOFTMAX::CORRECTION_PAYLOAD_EMPTY_BARRIER), "n"(2 * WARPGROUP_SIZE) : "memory");

          // store rescale factor
          asm volatile("st.shared::cta.b32 [%0], %1;\n" :: "r"(correction_payload_addr), "f"(rescale_factor) : "memory");

          // arrive on warpgroup softmax-correction payload full barrier
          asm volatile("barrier.cta.arrive %0, %1;\n" :: "r"(CONFIG::SOFTMAX::CORRECTION_PAYLOAD_FULL_BARRIER), "n"(2 * WARPGROUP_SIZE) : "memory");

          // store dummy running max for next task
          asm volatile("st.shared::cta.b32 [%0], %1;\n" :: "r"(softmax_payload_addr), "f"(-INFINITY) : "memory");

          // arrive on softmax-softmax payload release barrier
          asm volatile("barrier.cta.arrive %0, %1;\n" :: "r"(softmax_payload_release_barrier), "n"(2 * WARPGROUP_SIZE) : "memory");

          // wait on p mma mbarrier
          const uint32_t p_mma_mbar_addr = p_pipe_mbar_addr + 8;
          mbarrier_try_wait(p_mma_mbar_addr, (bitfield >> 16) & 0x1);

          // guarantee all subsequent tcgen05.st operations are ordered after all prior tcgen05.mma operations
          asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

          // rmem -> smem
          uint32_t s_bf16[CONFIG::S::BN >> 1] = {0};
          asm volatile("tcgen05.st.sync.aligned.32x32b.x64.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64};\n"
                      :: "r"(p_pipe_addr),
                          "r"(s_bf16[0]),  "r"(s_bf16[1]),  "r"(s_bf16[2]),  "r"(s_bf16[3]),
                          "r"(s_bf16[4]),  "r"(s_bf16[5]),  "r"(s_bf16[6]),  "r"(s_bf16[7]),
                          "r"(s_bf16[8]),  "r"(s_bf16[9]),  "r"(s_bf16[10]), "r"(s_bf16[11]),
                          "r"(s_bf16[12]), "r"(s_bf16[13]), "r"(s_bf16[14]), "r"(s_bf16[15]),
                          "r"(s_bf16[16]), "r"(s_bf16[17]), "r"(s_bf16[18]), "r"(s_bf16[19]),
                          "r"(s_bf16[20]), "r"(s_bf16[21]), "r"(s_bf16[22]), "r"(s_bf16[23]),
                          "r"(s_bf16[24]), "r"(s_bf16[25]), "r"(s_bf16[26]), "r"(s_bf16[27]),
                          "r"(s_bf16[28]), "r"(s_bf16[29]), "r"(s_bf16[30]), "r"(s_bf16[31]),
                          "r"(s_bf16[32]), "r"(s_bf16[33]), "r"(s_bf16[34]), "r"(s_bf16[35]),
                          "r"(s_bf16[36]), "r"(s_bf16[37]), "r"(s_bf16[38]), "r"(s_bf16[39]),
                          "r"(s_bf16[40]), "r"(s_bf16[41]), "r"(s_bf16[42]), "r"(s_bf16[43]),
                          "r"(s_bf16[44]), "r"(s_bf16[45]), "r"(s_bf16[46]), "r"(s_bf16[47]),
                          "r"(s_bf16[48]), "r"(s_bf16[49]), "r"(s_bf16[50]), "r"(s_bf16[51]),
                          "r"(s_bf16[52]), "r"(s_bf16[53]), "r"(s_bf16[54]), "r"(s_bf16[55]),
                          "r"(s_bf16[56]), "r"(s_bf16[57]), "r"(s_bf16[58]), "r"(s_bf16[59]),
                          "r"(s_bf16[60]), "r"(s_bf16[61]), "r"(s_bf16[62]), "r"(s_bf16[63]));

          // guarantee tcgen05.st operation has been executed
          asm volatile("tcgen05.wait::st.sync.aligned;\n" ::: "memory");

          // guarantee all prior tcgen05.st operations are ordered before all subsequent tcgen05.mma operations
          asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");

          // cta 0 and cta 1 execute mbarrier arrive operation on cta 0 p softmax mbarrier
          if (elect_thread()) {
            const uint32_t p_softmax_mbar_addr = p_pipe_mbar_addr & 0xFEFFFFFF;
            asm volatile("mbarrier.arrive.relaxed.cta.shared::cluster.b64 _, [%0];\n" :: "r"(p_softmax_mbar_addr) : "memory");
          }
        } else {
          // last s tile (diagonal)
          uint32_t s_bf16[CONFIG::S::BN >> 1] = {0};

          if (softmax_warp_id == 0) {
            // tmem -> rmem
            float s[CONFIG::S::BN >> 2];
            asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];\n"
                        : "=f"(s[0]),   "=f"(s[1]),   "=f"(s[2]),   "=f"(s[3]),
                          "=f"(s[4]),   "=f"(s[5]),   "=f"(s[6]),   "=f"(s[7]),
                          "=f"(s[8]),   "=f"(s[9]),   "=f"(s[10]),  "=f"(s[11]),
                          "=f"(s[12]),  "=f"(s[13]),  "=f"(s[14]),  "=f"(s[15]),
                          "=f"(s[16]),  "=f"(s[17]),  "=f"(s[18]),  "=f"(s[19]),
                          "=f"(s[20]),  "=f"(s[21]),  "=f"(s[22]),  "=f"(s[23]),
                          "=f"(s[24]),  "=f"(s[25]),  "=f"(s[26]),  "=f"(s[27]),
                          "=f"(s[28]),  "=f"(s[29]),  "=f"(s[30]),  "=f"(s[31])
                        : "r"(s_pipe_addr));

            // guarantee tcgen05.ld operation has been executed
            asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");

            // guarantee all prior tcgen05.ld operations are ordered before all subsequent tcgen05.mma operations
            asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");

            // cta 0 and cta 1 execute mbarrier arrive operation on cta 0 s drain mbarrier
            if (elect_thread()) {
              const uint32_t drain_mbar_addr = (compute_mbar_addr + 8) & 0xFEFFFFFF;
              asm volatile("mbarrier.arrive.relaxed.cta.shared::cluster.b64 _, [%0];\n" :: "r"(drain_mbar_addr) : "memory");
            }

            // apply causal mask
            constexpr uint32_t mask_start = (sizeof(s) / sizeof(s[0])) - (CONFIG::S::BN >> 2);
            #pragma unroll
            for (int i = 0; i < CONFIG::S::BN >> 2; i++) {
              if (offset_n + mask_start + i > diagonal) {
                s[mask_start + i] = -INFINITY;
              }
            }

            // compute row max
            float m0 = max3(s[0], s[4], -INFINITY);
            float m1 = max3(s[1], s[5], -INFINITY);
            float m2 = max3(s[2], s[6], -INFINITY);
            float m3 = max3(s[3], s[7], -INFINITY);
            #pragma unroll
            for (int i = 8; i < CONFIG::S::BN >> 2; i += 8) {
              m0 = max3(m0, s[i],   s[i+4]);
              m1 = max3(m1, s[i+1], s[i+5]);
              m2 = max3(m2, s[i+2], s[i+6]);
              m3 = max3(m3, s[i+3], s[i+7]);
            }
            float new_max = max3(m2, m3, max2(m0, m1));

            // conditional rescale
            new_max *= CONFIG::SOFTMAX::LAMBDA;
            const bool rescale = new_max - max > CONFIG::SOFTMAX::RESCALE_THRESHOLD;

            // update active max
            const float old_max = max;
            max = rescale ? new_max : max;

            // compute rescale factor
            const float rescale_factor = ex2_mufu(old_max - max);

            // wait on warpgroup softmax-correction payload empty barrier
            asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(CONFIG::SOFTMAX::CORRECTION_PAYLOAD_EMPTY_BARRIER), "n"(2 * WARPGROUP_SIZE) : "memory");

            // store rescale factor
            asm volatile("st.shared::cta.b32 [%0], %1;\n" :: "r"(correction_payload_addr), "f"(rescale_factor) : "memory");

            // arrive on warpgroup softmax-correction payload full barrier
            asm volatile("barrier.cta.arrive %0, %1;\n" :: "r"(CONFIG::SOFTMAX::CORRECTION_PAYLOAD_FULL_BARRIER), "n"(2 * WARPGROUP_SIZE) : "memory");

            // store dummy running max for next task
            asm volatile("st.shared::cta.b32 [%0], %1;\n" :: "r"(softmax_payload_addr), "f"(-INFINITY) : "memory");

            // arrive on softmax-softmax payload release barrier
            asm volatile("barrier.cta.arrive %0, %1;\n" :: "r"(softmax_payload_release_barrier), "n"(2 * WARPGROUP_SIZE) : "memory");

            // scale and shift exponents
            #pragma unroll
            for (int i = 0; i < CONFIG::S::BN >> 2; i += 2) {
              fma2(s[i], s[i+1], s[i], s[i+1], CONFIG::SOFTMAX::LAMBDA, CONFIG::SOFTMAX::LAMBDA, -max, -max);
            }

            // exponentiate via mufu
            #pragma unroll
            for (int i = 0; i < CONFIG::SOFTMAX::COUNTS::QUARTER::MUFU; i++) {
              s[i] = ex2_mufu(s[i]);
            }

            // exponentiate via polynomial approximation, two at a time (odd count finishes with one scalar)
            #pragma unroll
            for (int i = 0; i + 1 < CONFIG::SOFTMAX::COUNTS::QUARTER::POLYNOMIAL; i += 2) {
              ex2_polynomial2(s[CONFIG::SOFTMAX::COUNTS::QUARTER::MUFU + i], s[CONFIG::SOFTMAX::COUNTS::QUARTER::MUFU + i + 1],
                              s[CONFIG::SOFTMAX::COUNTS::QUARTER::MUFU + i], s[CONFIG::SOFTMAX::COUNTS::QUARTER::MUFU + i + 1]);
            }
            if constexpr (CONFIG::SOFTMAX::COUNTS::QUARTER::POLYNOMIAL & 1) {
              s[CONFIG::SOFTMAX::COUNTS::QUARTER::MUFU + CONFIG::SOFTMAX::COUNTS::QUARTER::POLYNOMIAL - 1] =
                ex2_polynomial(s[CONFIG::SOFTMAX::COUNTS::QUARTER::MUFU + CONFIG::SOFTMAX::COUNTS::QUARTER::POLYNOMIAL - 1]);
            }

            // re-apply causal mask after the exps: the polynomial path floors -inf to -100 and returns exactly 2^-100, not 0
            #pragma unroll
            for (int i = 0; i < CONFIG::S::BN >> 2; i++) {
              if (i >= CONFIG::SOFTMAX::COUNTS::QUARTER::MUFU && s[i] == 0x1p-100f) {
                s[i] = 0.0f;
              }
            }

            // compute row sum
            float l0, l1, l2, l3;
            add2(l0, l1, s[0], s[1], s[4], s[5]);
            add2(l2, l3, s[2], s[3], s[6], s[7]);
            #pragma unroll
            for (int i = 8; i < CONFIG::S::BN >> 2; i += 4) {
              add2(l0, l1, l0, l1, s[i],   s[i+1]);
              add2(l2, l3, l2, l3, s[i+2], s[i+3]);
            }
            add2(l0, l1, l0, l1, l2, l3);
            const float new_l = l0 + l1;

            // update l
            l = __fmaf_rn(l, ex2_mufu(l_max - max), new_l);
            l_max = max;

            // f32 -> bf16
            #pragma unroll
            for (int i = 0; i < CONFIG::S::BN >> 3; i++) {
              nv_bfloat162 packed = __float22bfloat162_rn({s[i*2], s[i*2+1]});
              s_bf16[i] = *reinterpret_cast<uint32_t*>(&packed);
            }
          } else if (softmax_warp_id == 1) {
            // tmem -> rmem
            float s[CONFIG::S::BN >> 1];
            asm volatile("tcgen05.ld.sync.aligned.32x32b.x64.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, [%64];\n"
                        : "=f"(s[0]),    "=f"(s[1]),    "=f"(s[2]),    "=f"(s[3]),
                          "=f"(s[4]),    "=f"(s[5]),    "=f"(s[6]),    "=f"(s[7]),
                          "=f"(s[8]),    "=f"(s[9]),    "=f"(s[10]),   "=f"(s[11]),
                          "=f"(s[12]),   "=f"(s[13]),   "=f"(s[14]),   "=f"(s[15]),
                          "=f"(s[16]),   "=f"(s[17]),   "=f"(s[18]),   "=f"(s[19]),
                          "=f"(s[20]),   "=f"(s[21]),   "=f"(s[22]),   "=f"(s[23]),
                          "=f"(s[24]),   "=f"(s[25]),   "=f"(s[26]),   "=f"(s[27]),
                          "=f"(s[28]),   "=f"(s[29]),   "=f"(s[30]),   "=f"(s[31]),
                          "=f"(s[32]),   "=f"(s[33]),   "=f"(s[34]),   "=f"(s[35]),
                          "=f"(s[36]),   "=f"(s[37]),   "=f"(s[38]),   "=f"(s[39]),
                          "=f"(s[40]),   "=f"(s[41]),   "=f"(s[42]),   "=f"(s[43]),
                          "=f"(s[44]),   "=f"(s[45]),   "=f"(s[46]),   "=f"(s[47]),
                          "=f"(s[48]),   "=f"(s[49]),   "=f"(s[50]),   "=f"(s[51]),
                          "=f"(s[52]),   "=f"(s[53]),   "=f"(s[54]),   "=f"(s[55]),
                          "=f"(s[56]),   "=f"(s[57]),   "=f"(s[58]),   "=f"(s[59]),
                          "=f"(s[60]),   "=f"(s[61]),   "=f"(s[62]),   "=f"(s[63])
                        : "r"(s_pipe_addr));

            // guarantee tcgen05.ld operations have been executed
            asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");

            // guarantee all prior tcgen05.ld operations are ordered before all subsequent tcgen05.mma operations
            asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");

            // cta 0 and cta 1 execute mbarrier arrive operation on cta 0 s drain mbarrier
            if (elect_thread()) {
              const uint32_t drain_mbar_addr = (compute_mbar_addr + 8) & 0xFEFFFFFF;
              asm volatile("mbarrier.arrive.relaxed.cta.shared::cluster.b64 _, [%0];\n" :: "r"(drain_mbar_addr) : "memory");
            }

            // apply causal mask
            constexpr uint32_t mask_start = (sizeof(s) / sizeof(s[0])) - (CONFIG::S::BN >> 2);
            #pragma unroll
            for (int i = 0; i < CONFIG::S::BN >> 2; i++) {
              if (offset_n + mask_start + i > diagonal) {
                s[mask_start + i] = -INFINITY;
              }
            }

            // compute row max
            float m0 = max3(s[0], s[4], -INFINITY);
            float m1 = max3(s[1], s[5], -INFINITY);
            float m2 = max3(s[2], s[6], -INFINITY);
            float m3 = max3(s[3], s[7], -INFINITY);
            #pragma unroll
            for (int i = 8; i < CONFIG::S::BN >> 1; i += 8) {
              m0 = max3(m0, s[i],   s[i+4]);
              m1 = max3(m1, s[i+1], s[i+5]);
              m2 = max3(m2, s[i+2], s[i+6]);
              m3 = max3(m3, s[i+3], s[i+7]);
            }
            float new_max = max3(m2, m3, max2(m0, m1));

            // conditional rescale
            new_max *= CONFIG::SOFTMAX::LAMBDA;
            const bool rescale = new_max - max > CONFIG::SOFTMAX::RESCALE_THRESHOLD;

            // update active max
            const float old_max = max;
            max = rescale ? new_max : max;

            // compute rescale factor
            const float rescale_factor = ex2_mufu(old_max - max);

            // wait on warpgroup softmax-correction payload empty barrier
            asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(CONFIG::SOFTMAX::CORRECTION_PAYLOAD_EMPTY_BARRIER), "n"(2 * WARPGROUP_SIZE) : "memory");

            // store rescale factor
            asm volatile("st.shared::cta.b32 [%0], %1;\n" :: "r"(correction_payload_addr), "f"(rescale_factor) : "memory");

            // arrive on warpgroup softmax-correction payload full barrier
            asm volatile("barrier.cta.arrive %0, %1;\n" :: "r"(CONFIG::SOFTMAX::CORRECTION_PAYLOAD_FULL_BARRIER), "n"(2 * WARPGROUP_SIZE) : "memory");

            // store dummy running max for next task
            asm volatile("st.shared::cta.b32 [%0], %1;\n" :: "r"(softmax_payload_addr), "f"(-INFINITY) : "memory");

            // arrive on softmax-softmax payload release barrier
            asm volatile("barrier.cta.arrive %0, %1;\n" :: "r"(softmax_payload_release_barrier), "n"(2 * WARPGROUP_SIZE) : "memory");

            // scale and shift exponents
            #pragma unroll
            for (int i = 0; i < CONFIG::S::BN >> 1; i += 2) {
              fma2(s[i], s[i+1], s[i], s[i+1], CONFIG::SOFTMAX::LAMBDA, CONFIG::SOFTMAX::LAMBDA, -max, -max);
            }

            // exponentiate via mufu
            #pragma unroll
            for (int i = 0; i < CONFIG::SOFTMAX::COUNTS::HALF::MUFU; i++) {
              s[i] = ex2_mufu(s[i]);
            }

            // exponentiate via polynomial approximation, two at a time (odd count finishes with one scalar)
            #pragma unroll
            for (int i = 0; i + 1 < CONFIG::SOFTMAX::COUNTS::HALF::POLYNOMIAL; i += 2) {
              ex2_polynomial2(s[CONFIG::SOFTMAX::COUNTS::HALF::MUFU + i], s[CONFIG::SOFTMAX::COUNTS::HALF::MUFU + i + 1],
                              s[CONFIG::SOFTMAX::COUNTS::HALF::MUFU + i], s[CONFIG::SOFTMAX::COUNTS::HALF::MUFU + i + 1]);
            }
            if constexpr (CONFIG::SOFTMAX::COUNTS::HALF::POLYNOMIAL & 1) {
              s[CONFIG::SOFTMAX::COUNTS::HALF::MUFU + CONFIG::SOFTMAX::COUNTS::HALF::POLYNOMIAL - 1] =
                ex2_polynomial(s[CONFIG::SOFTMAX::COUNTS::HALF::MUFU + CONFIG::SOFTMAX::COUNTS::HALF::POLYNOMIAL - 1]);
            }

            // re-apply causal mask after the exps: the polynomial path floors -inf to -100 and returns exactly 2^-100, not 0
            #pragma unroll
            for (int i = 0; i < CONFIG::S::BN >> 2; i++) {
              if ((CONFIG::S::BN >> 2) + i >= CONFIG::SOFTMAX::COUNTS::HALF::MUFU && s[(CONFIG::S::BN >> 2) + i] == 0x1p-100f) {
                s[(CONFIG::S::BN >> 2) + i] = 0.0f;
              }
            }

            // compute row sum
            float l0, l1, l2, l3, l4, l5, l6, l7;
            add2(l0, l1, s[0], s[1], s[8],  s[9]);
            add2(l2, l3, s[2], s[3], s[10], s[11]);
            add2(l4, l5, s[4], s[5], s[12], s[13]);
            add2(l6, l7, s[6], s[7], s[14], s[15]);
            #pragma unroll
            for (int i = 16; i < CONFIG::S::BN >> 1; i += 8) {
              add2(l0, l1, l0, l1, s[i],   s[i+1]);
              add2(l2, l3, l2, l3, s[i+2], s[i+3]);
              add2(l4, l5, l4, l5, s[i+4], s[i+5]);
              add2(l6, l7, l6, l7, s[i+6], s[i+7]);
            }
            add2(l0, l1, l0, l1, l4, l5);
            add2(l2, l3, l2, l3, l6, l7);
            add2(l0, l1, l0, l1, l2, l3);
            const float new_l = l0 + l1;

            // update l
            l = __fmaf_rn(l, ex2_mufu(l_max - max), new_l);
            l_max = max;

            // f32 -> bf16
            #pragma unroll
            for (int i = 0; i < CONFIG::S::BN >> 2; i++) {
              nv_bfloat162 packed = __float22bfloat162_rn({s[i*2], s[i*2+1]});
              s_bf16[i] = *reinterpret_cast<uint32_t*>(&packed);
            }
          } else if (softmax_warp_id == 2) {
            // tmem -> rmem
            float s[(CONFIG::S::BN >> 1) + (CONFIG::S::BN >> 2)];
            asm volatile("tcgen05.ld.sync.aligned.32x32b.x64.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, [%64];\n"
                        : "=f"(s[0]),    "=f"(s[1]),    "=f"(s[2]),    "=f"(s[3]),
                          "=f"(s[4]),    "=f"(s[5]),    "=f"(s[6]),    "=f"(s[7]),
                          "=f"(s[8]),    "=f"(s[9]),    "=f"(s[10]),   "=f"(s[11]),
                          "=f"(s[12]),   "=f"(s[13]),   "=f"(s[14]),   "=f"(s[15]),
                          "=f"(s[16]),   "=f"(s[17]),   "=f"(s[18]),   "=f"(s[19]),
                          "=f"(s[20]),   "=f"(s[21]),   "=f"(s[22]),   "=f"(s[23]),
                          "=f"(s[24]),   "=f"(s[25]),   "=f"(s[26]),   "=f"(s[27]),
                          "=f"(s[28]),   "=f"(s[29]),   "=f"(s[30]),   "=f"(s[31]),
                          "=f"(s[32]),   "=f"(s[33]),   "=f"(s[34]),   "=f"(s[35]),
                          "=f"(s[36]),   "=f"(s[37]),   "=f"(s[38]),   "=f"(s[39]),
                          "=f"(s[40]),   "=f"(s[41]),   "=f"(s[42]),   "=f"(s[43]),
                          "=f"(s[44]),   "=f"(s[45]),   "=f"(s[46]),   "=f"(s[47]),
                          "=f"(s[48]),   "=f"(s[49]),   "=f"(s[50]),   "=f"(s[51]),
                          "=f"(s[52]),   "=f"(s[53]),   "=f"(s[54]),   "=f"(s[55]),
                          "=f"(s[56]),   "=f"(s[57]),   "=f"(s[58]),   "=f"(s[59]),
                          "=f"(s[60]),   "=f"(s[61]),   "=f"(s[62]),   "=f"(s[63])
                        : "r"(s_pipe_addr));
            asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];\n"
                        : "=f"(s[64]),  "=f"(s[65]),  "=f"(s[66]),  "=f"(s[67]),
                          "=f"(s[68]),  "=f"(s[69]),  "=f"(s[70]),  "=f"(s[71]),
                          "=f"(s[72]),  "=f"(s[73]),  "=f"(s[74]),  "=f"(s[75]),
                          "=f"(s[76]),  "=f"(s[77]),  "=f"(s[78]),  "=f"(s[79]),
                          "=f"(s[80]),  "=f"(s[81]),  "=f"(s[82]),  "=f"(s[83]),
                          "=f"(s[84]),  "=f"(s[85]),  "=f"(s[86]),  "=f"(s[87]),
                          "=f"(s[88]),  "=f"(s[89]),  "=f"(s[90]),  "=f"(s[91]),
                          "=f"(s[92]),  "=f"(s[93]),  "=f"(s[94]),  "=f"(s[95])
                        : "r"(s_pipe_addr + 64));

            // guarantee tcgen05.ld operations have been executed
            asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");

            // guarantee all prior tcgen05.ld operations are ordered before all subsequent tcgen05.mma operations
            asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");

            // cta 0 and cta 1 execute mbarrier arrive operation on cta 0 s drain mbarrier
            if (elect_thread()) {
              const uint32_t drain_mbar_addr = (compute_mbar_addr + 8) & 0xFEFFFFFF;
              asm volatile("mbarrier.arrive.relaxed.cta.shared::cluster.b64 _, [%0];\n" :: "r"(drain_mbar_addr) : "memory");
            }

            // apply causal mask
            constexpr uint32_t mask_start = (sizeof(s) / sizeof(s[0])) - (CONFIG::S::BN >> 2);
            #pragma unroll
            for (int i = 0; i < CONFIG::S::BN >> 2; i++) {
              if (offset_n + mask_start + i > diagonal) {
                s[mask_start + i] = -INFINITY;
              }
            }

            // compute row max
            float m0 = max3(s[0], s[4], -INFINITY);
            float m1 = max3(s[1], s[5], -INFINITY);
            float m2 = max3(s[2], s[6], -INFINITY);
            float m3 = max3(s[3], s[7], -INFINITY);
            #pragma unroll
            for (int i = 8; i < ((CONFIG::S::BN >> 1) + (CONFIG::S::BN >> 2)); i += 8) {
              m0 = max3(m0, s[i],   s[i+4]);
              m1 = max3(m1, s[i+1], s[i+5]);
              m2 = max3(m2, s[i+2], s[i+6]);
              m3 = max3(m3, s[i+3], s[i+7]);
            }
            float new_max = max3(m2, m3, max2(m0, m1));

            // conditional rescale
            new_max *= CONFIG::SOFTMAX::LAMBDA;
            const bool rescale = new_max - max > CONFIG::SOFTMAX::RESCALE_THRESHOLD;

            // update active max
            const float old_max = max;
            max = rescale ? new_max : max;

            // compute rescale factor
            const float rescale_factor = ex2_mufu(old_max - max);

            // wait on warpgroup softmax-correction payload empty barrier
            asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(CONFIG::SOFTMAX::CORRECTION_PAYLOAD_EMPTY_BARRIER), "n"(2 * WARPGROUP_SIZE) : "memory");

            // store rescale factor
            asm volatile("st.shared::cta.b32 [%0], %1;\n" :: "r"(correction_payload_addr), "f"(rescale_factor) : "memory");

            // arrive on warpgroup softmax-correction payload full barrier
            asm volatile("barrier.cta.arrive %0, %1;\n" :: "r"(CONFIG::SOFTMAX::CORRECTION_PAYLOAD_FULL_BARRIER), "n"(2 * WARPGROUP_SIZE) : "memory");

            // store dumy running max for next task
            asm volatile("st.shared::cta.b32 [%0], %1;\n" :: "r"(softmax_payload_addr), "f"(-INFINITY) : "memory");

            // arrive on softmax-softmax payload release barrier
            asm volatile("barrier.cta.arrive %0, %1;\n" :: "r"(softmax_payload_release_barrier), "n"(2 * WARPGROUP_SIZE) : "memory");

            // scale and shift exponents
            #pragma unroll
            for (int i = 0; i < (CONFIG::S::BN >> 1) + (CONFIG::S::BN >> 2); i += 2) {
              fma2(s[i], s[i+1], s[i], s[i+1], CONFIG::SOFTMAX::LAMBDA, CONFIG::SOFTMAX::LAMBDA, -max, -max);
            }

            // exponentiate via mufu
            #pragma unroll
            for (int i = 0; i < CONFIG::SOFTMAX::COUNTS::HALF::MUFU + CONFIG::SOFTMAX::COUNTS::QUARTER::MUFU; i++) {
              s[i] = ex2_mufu(s[i]);
            }

            // exponentiate via polynomial approximation, two at a time (odd count finishes with one scalar)
            #pragma unroll
            for (int i = 0; i + 1 < CONFIG::SOFTMAX::COUNTS::HALF::POLYNOMIAL + CONFIG::SOFTMAX::COUNTS::QUARTER::POLYNOMIAL; i += 2) {
              ex2_polynomial2(s[CONFIG::SOFTMAX::COUNTS::HALF::MUFU + CONFIG::SOFTMAX::COUNTS::QUARTER::MUFU + i],
                              s[CONFIG::SOFTMAX::COUNTS::HALF::MUFU + CONFIG::SOFTMAX::COUNTS::QUARTER::MUFU + i + 1],
                              s[CONFIG::SOFTMAX::COUNTS::HALF::MUFU + CONFIG::SOFTMAX::COUNTS::QUARTER::MUFU + i],
                              s[CONFIG::SOFTMAX::COUNTS::HALF::MUFU + CONFIG::SOFTMAX::COUNTS::QUARTER::MUFU + i + 1]);
            }
            if constexpr ((CONFIG::SOFTMAX::COUNTS::HALF::POLYNOMIAL + CONFIG::SOFTMAX::COUNTS::QUARTER::POLYNOMIAL) & 1) {
              s[CONFIG::SOFTMAX::COUNTS::HALF::MUFU + CONFIG::SOFTMAX::COUNTS::QUARTER::MUFU + CONFIG::SOFTMAX::COUNTS::HALF::POLYNOMIAL + CONFIG::SOFTMAX::COUNTS::QUARTER::POLYNOMIAL - 1] =
                ex2_polynomial(s[CONFIG::SOFTMAX::COUNTS::HALF::MUFU + CONFIG::SOFTMAX::COUNTS::QUARTER::MUFU + CONFIG::SOFTMAX::COUNTS::HALF::POLYNOMIAL + CONFIG::SOFTMAX::COUNTS::QUARTER::POLYNOMIAL - 1]);
            }

            // re-apply causal mask after the exps: the polynomial path floors -inf to -100 and returns exactly 2^-100, not 0
            #pragma unroll
            for (int i = 0; i < CONFIG::S::BN >> 2; i++) {
              if ((CONFIG::S::BN >> 1) + i >= CONFIG::SOFTMAX::COUNTS::HALF::MUFU + CONFIG::SOFTMAX::COUNTS::QUARTER::MUFU && s[(CONFIG::S::BN >> 1) + i] == 0x1p-100f) {
                s[(CONFIG::S::BN >> 1) + i] = 0.0f;
              }
            }

            // compute row sum
            float l0, l1, l2, l3, l4, l5, l6, l7;
            add2(l0, l1, s[0], s[1], s[8],  s[9]);
            add2(l2, l3, s[2], s[3], s[10], s[11]);
            add2(l4, l5, s[4], s[5], s[12], s[13]);
            add2(l6, l7, s[6], s[7], s[14], s[15]);
            #pragma unroll
            for (int i = 16; i < (CONFIG::S::BN >> 1) + (CONFIG::S::BN >> 2); i += 8) {
              add2(l0, l1, l0, l1, s[i],   s[i+1]);
              add2(l2, l3, l2, l3, s[i+2], s[i+3]);
              add2(l4, l5, l4, l5, s[i+4], s[i+5]);
              add2(l6, l7, l6, l7, s[i+6], s[i+7]);
            }
            add2(l0, l1, l0, l1, l4, l5);
            add2(l2, l3, l2, l3, l6, l7);
            add2(l0, l1, l0, l1, l2, l3);
            const float new_l = l0 + l1;

            // update l
            l = __fmaf_rn(l, ex2_mufu(l_max - max), new_l);
            l_max = max;

            // f32 -> bf16
            #pragma unroll
            for (int i = 0; i < (CONFIG::S::BN >> 2) + (CONFIG::S::BN >> 3); i++) {
              nv_bfloat162 packed = __float22bfloat162_rn({s[i*2], s[i*2+1]});
              s_bf16[i] = *reinterpret_cast<uint32_t*>(&packed);
            }
          } else {
            // tmem -> rmem
            float s[CONFIG::S::BN];
            asm volatile("tcgen05.ld.sync.aligned.32x32b.x64.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, [%64];\n"
                        : "=f"(s[0]),    "=f"(s[1]),    "=f"(s[2]),    "=f"(s[3]),
                          "=f"(s[4]),    "=f"(s[5]),    "=f"(s[6]),    "=f"(s[7]),
                          "=f"(s[8]),    "=f"(s[9]),    "=f"(s[10]),   "=f"(s[11]),
                          "=f"(s[12]),   "=f"(s[13]),   "=f"(s[14]),   "=f"(s[15]),
                          "=f"(s[16]),   "=f"(s[17]),   "=f"(s[18]),   "=f"(s[19]),
                          "=f"(s[20]),   "=f"(s[21]),   "=f"(s[22]),   "=f"(s[23]),
                          "=f"(s[24]),   "=f"(s[25]),   "=f"(s[26]),   "=f"(s[27]),
                          "=f"(s[28]),   "=f"(s[29]),   "=f"(s[30]),   "=f"(s[31]),
                          "=f"(s[32]),   "=f"(s[33]),   "=f"(s[34]),   "=f"(s[35]),
                          "=f"(s[36]),   "=f"(s[37]),   "=f"(s[38]),   "=f"(s[39]),
                          "=f"(s[40]),   "=f"(s[41]),   "=f"(s[42]),   "=f"(s[43]),
                          "=f"(s[44]),   "=f"(s[45]),   "=f"(s[46]),   "=f"(s[47]),
                          "=f"(s[48]),   "=f"(s[49]),   "=f"(s[50]),   "=f"(s[51]),
                          "=f"(s[52]),   "=f"(s[53]),   "=f"(s[54]),   "=f"(s[55]),
                          "=f"(s[56]),   "=f"(s[57]),   "=f"(s[58]),   "=f"(s[59]),
                          "=f"(s[60]),   "=f"(s[61]),   "=f"(s[62]),   "=f"(s[63])
                        : "r"(s_pipe_addr));
            asm volatile("tcgen05.ld.sync.aligned.32x32b.x64.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, [%64];\n"
                        : "=f"(s[64]),   "=f"(s[65]),   "=f"(s[66]),   "=f"(s[67]),
                          "=f"(s[68]),   "=f"(s[69]),   "=f"(s[70]),   "=f"(s[71]),
                          "=f"(s[72]),   "=f"(s[73]),   "=f"(s[74]),   "=f"(s[75]),
                          "=f"(s[76]),   "=f"(s[77]),   "=f"(s[78]),   "=f"(s[79]),
                          "=f"(s[80]),   "=f"(s[81]),   "=f"(s[82]),   "=f"(s[83]),
                          "=f"(s[84]),   "=f"(s[85]),   "=f"(s[86]),   "=f"(s[87]),
                          "=f"(s[88]),   "=f"(s[89]),   "=f"(s[90]),   "=f"(s[91]),
                          "=f"(s[92]),   "=f"(s[93]),   "=f"(s[94]),   "=f"(s[95]),
                          "=f"(s[96]),   "=f"(s[97]),   "=f"(s[98]),   "=f"(s[99]),
                          "=f"(s[100]),  "=f"(s[101]),  "=f"(s[102]),  "=f"(s[103]),
                          "=f"(s[104]),  "=f"(s[105]),  "=f"(s[106]),  "=f"(s[107]),
                          "=f"(s[108]),  "=f"(s[109]),  "=f"(s[110]),  "=f"(s[111]),
                          "=f"(s[112]),  "=f"(s[113]),  "=f"(s[114]),  "=f"(s[115]),
                          "=f"(s[116]),  "=f"(s[117]),  "=f"(s[118]),  "=f"(s[119]),
                          "=f"(s[120]),  "=f"(s[121]),  "=f"(s[122]),  "=f"(s[123]),
                          "=f"(s[124]),  "=f"(s[125]),  "=f"(s[126]),  "=f"(s[127])
                        : "r"(s_pipe_addr + 64));

            // guarantee tcgen05.ld operations have been executed
            asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");

            // guarantee all prior tcgen05.ld operations are ordered before all subsequent tcgen05.mma operations
            asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");

            // cta 0 and cta 1 execute mbarrier arrive operation on cta 0 s drain mbarrier
            if (elect_thread()) {
              const uint32_t drain_mbar_addr = (compute_mbar_addr + 8) & 0xFEFFFFFF;
              asm volatile("mbarrier.arrive.relaxed.cta.shared::cluster.b64 _, [%0];\n" :: "r"(drain_mbar_addr) : "memory");
            }

            // apply causal mask
            constexpr uint32_t mask_start = (sizeof(s) / sizeof(s[0])) - (CONFIG::S::BN >> 2);
            #pragma unroll
            for (int i = 0; i < CONFIG::S::BN >> 2; i++) {
              if (offset_n + mask_start + i > diagonal) {
                s[mask_start + i] = -INFINITY;
              }
            }

            // compute row max
            float m0 = max3(s[0], s[4], -INFINITY);
            float m1 = max3(s[1], s[5], -INFINITY);
            float m2 = max3(s[2], s[6], -INFINITY);
            float m3 = max3(s[3], s[7], -INFINITY);
            #pragma unroll
            for (int i = 8; i < CONFIG::S::BN; i += 8) {
              m0 = max3(m0, s[i],   s[i+4]);
              m1 = max3(m1, s[i+1], s[i+5]);
              m2 = max3(m2, s[i+2], s[i+6]);
              m3 = max3(m3, s[i+3], s[i+7]);
            }
            float new_max = max3(m2, m3, max2(m0, m1));

            // conditional rescale
            new_max *= CONFIG::SOFTMAX::LAMBDA;
            const bool rescale = new_max - max > CONFIG::SOFTMAX::RESCALE_THRESHOLD;

            // update active max
            const float old_max = max;
            max = rescale ? new_max : max;

            // compute rescale factor
            const float rescale_factor = ex2_mufu(old_max - max);

            // wait on warpgroup softmax-correction payload empty barrier
            asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(CONFIG::SOFTMAX::CORRECTION_PAYLOAD_EMPTY_BARRIER), "n"(2 * WARPGROUP_SIZE) : "memory");

            // store rescale factor
            asm volatile("st.shared::cta.b32 [%0], %1;\n" :: "r"(correction_payload_addr), "f"(rescale_factor) : "memory");

            // arrive on warpgroup softmax-correction payload full barrier
            asm volatile("barrier.cta.arrive %0, %1;\n" :: "r"(CONFIG::SOFTMAX::CORRECTION_PAYLOAD_FULL_BARRIER), "n"(2 * WARPGROUP_SIZE) : "memory");

            // store dummy running max for next task
            asm volatile("st.shared::cta.b32 [%0], %1;\n" :: "r"(softmax_payload_addr), "f"(-INFINITY) : "memory");

            // arrive on softmax-softmax payload release barrier
            asm volatile("barrier.cta.arrive %0, %1;\n" :: "r"(softmax_payload_release_barrier), "n"(2 * WARPGROUP_SIZE) : "memory");

            // scale and shift exponents
            #pragma unroll
            for (int i = 0; i < CONFIG::S::BN; i += 2) {
              fma2(s[i], s[i+1], s[i], s[i+1], CONFIG::SOFTMAX::LAMBDA, CONFIG::SOFTMAX::LAMBDA, -max, -max);
            }

            // exponentiate via mufu
            #pragma unroll
            for (int i = 0; i < CONFIG::SOFTMAX::COUNTS::FULL::MUFU; i++) {
              s[i] = ex2_mufu(s[i]);
            }

            // exponentiate via polynomial approximation, two at a time (odd count finishes with one scalar)
            #pragma unroll
            for (int i = 0; i + 1 < CONFIG::SOFTMAX::COUNTS::FULL::POLYNOMIAL; i += 2) {
              ex2_polynomial2(s[CONFIG::SOFTMAX::COUNTS::FULL::MUFU + i], s[CONFIG::SOFTMAX::COUNTS::FULL::MUFU + i + 1],
                              s[CONFIG::SOFTMAX::COUNTS::FULL::MUFU + i], s[CONFIG::SOFTMAX::COUNTS::FULL::MUFU + i + 1]);
            }
            if constexpr (CONFIG::SOFTMAX::COUNTS::FULL::POLYNOMIAL & 1) {
              s[CONFIG::SOFTMAX::COUNTS::FULL::MUFU + CONFIG::SOFTMAX::COUNTS::FULL::POLYNOMIAL - 1] =
                ex2_polynomial(s[CONFIG::SOFTMAX::COUNTS::FULL::MUFU + CONFIG::SOFTMAX::COUNTS::FULL::POLYNOMIAL - 1]);
            }

            // re-apply causal mask after the exps: the polynomial path floors -inf to -100 and returns exactly 2^-100, not 0
            #pragma unroll
            for (int i = 0; i < CONFIG::S::BN >> 2; i++) {
              if ((CONFIG::S::BN >> 1) + (CONFIG::S::BN >> 2) + i >= CONFIG::SOFTMAX::COUNTS::FULL::MUFU && s[(CONFIG::S::BN >> 1) + (CONFIG::S::BN >> 2) + i] == 0x1p-100f) {
                s[(CONFIG::S::BN >> 1) + (CONFIG::S::BN >> 2) + i] = 0.0f;
              }
            }
            
            // compute row sum
            float l0, l1, l2, l3, l4, l5, l6, l7;
            add2(l0, l1, s[0], s[1], s[8],  s[9]);
            add2(l2, l3, s[2], s[3], s[10], s[11]);
            add2(l4, l5, s[4], s[5], s[12], s[13]);
            add2(l6, l7, s[6], s[7], s[14], s[15]);
            #pragma unroll
            for (int i = 16; i < CONFIG::S::BN; i += 8) {
              add2(l0, l1, l0, l1, s[i],   s[i+1]);
              add2(l2, l3, l2, l3, s[i+2], s[i+3]);
              add2(l4, l5, l4, l5, s[i+4], s[i+5]);
              add2(l6, l7, l6, l7, s[i+6], s[i+7]);
            }
            add2(l0, l1, l0, l1, l4, l5);
            add2(l2, l3, l2, l3, l6, l7);
            add2(l0, l1, l0, l1, l2, l3);
            const float new_l = l0 + l1;

            // update l
            l = __fmaf_rn(l, ex2_mufu(l_max - max), new_l);
            l_max = max;

            // f32 -> bf16
            #pragma unroll
            for (int i = 0; i < CONFIG::S::BN >> 1; i++) {
              nv_bfloat162 packed = __float22bfloat162_rn({s[i*2], s[i*2+1]});
              s_bf16[i] = *reinterpret_cast<uint32_t*>(&packed);
            }
          }

          // wait on p mma mbarrier
          const uint32_t p_mma_mbar_addr = p_pipe_mbar_addr + 8;
          mbarrier_try_wait(p_mma_mbar_addr, (bitfield >> 16) & 0x1);

          // guarantee all subsequent tcgen05.st operations are ordered after all prior tcgen05.mma operations
          asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

          // rmem -> tmem
          asm volatile("tcgen05.st.sync.aligned.32x32b.x64.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64};\n"
                      :: "r"(p_pipe_addr),
                          "r"(s_bf16[0]),  "r"(s_bf16[1]),  "r"(s_bf16[2]),  "r"(s_bf16[3]),
                          "r"(s_bf16[4]),  "r"(s_bf16[5]),  "r"(s_bf16[6]),  "r"(s_bf16[7]),
                          "r"(s_bf16[8]),  "r"(s_bf16[9]),  "r"(s_bf16[10]), "r"(s_bf16[11]),
                          "r"(s_bf16[12]), "r"(s_bf16[13]), "r"(s_bf16[14]), "r"(s_bf16[15]),
                          "r"(s_bf16[16]), "r"(s_bf16[17]), "r"(s_bf16[18]), "r"(s_bf16[19]),
                          "r"(s_bf16[20]), "r"(s_bf16[21]), "r"(s_bf16[22]), "r"(s_bf16[23]),
                          "r"(s_bf16[24]), "r"(s_bf16[25]), "r"(s_bf16[26]), "r"(s_bf16[27]),
                          "r"(s_bf16[28]), "r"(s_bf16[29]), "r"(s_bf16[30]), "r"(s_bf16[31]),
                          "r"(s_bf16[32]), "r"(s_bf16[33]), "r"(s_bf16[34]), "r"(s_bf16[35]),
                          "r"(s_bf16[36]), "r"(s_bf16[37]), "r"(s_bf16[38]), "r"(s_bf16[39]),
                          "r"(s_bf16[40]), "r"(s_bf16[41]), "r"(s_bf16[42]), "r"(s_bf16[43]),
                          "r"(s_bf16[44]), "r"(s_bf16[45]), "r"(s_bf16[46]), "r"(s_bf16[47]),
                          "r"(s_bf16[48]), "r"(s_bf16[49]), "r"(s_bf16[50]), "r"(s_bf16[51]),
                          "r"(s_bf16[52]), "r"(s_bf16[53]), "r"(s_bf16[54]), "r"(s_bf16[55]),
                          "r"(s_bf16[56]), "r"(s_bf16[57]), "r"(s_bf16[58]), "r"(s_bf16[59]),
                          "r"(s_bf16[60]), "r"(s_bf16[61]), "r"(s_bf16[62]), "r"(s_bf16[63]));

          // guarantee tcgen05.st operation has been executed
          asm volatile("tcgen05.wait::st.sync.aligned;\n" ::: "memory");

          // guarantee all prior tcgen05.st operations are ordered before all subsequent tcgen05.mma operations
          asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");

          // cta 0 and cta 1 execute mbarrier arrive operation on cta 0 p softmax mbarrier
          if (elect_thread()) {
            const uint32_t p_softmax_mbar_addr = p_pipe_mbar_addr & 0xFEFFFFFF;
            asm volatile("mbarrier.arrive.relaxed.cta.shared::cluster.b64 _, [%0];\n" :: "r"(p_softmax_mbar_addr) : "memory");
          }
        }
      }

      // flip p mma phase
      bitfield ^= (0x1 << 16);

      // flip s compute phase
      bitfield ^= 0x1;
    }

    // wait on warpgroup softmax-store payload empty barrier
    asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(CONFIG::SOFTMAX::STORE_PAYLOAD_EMPTY_BARRIER + softmax_warpgroup_id), "n"(2 * WARPGROUP_SIZE) : "memory");

    // store normalizer
    asm volatile("st.shared::cta.b32 [%0], %1;\n" :: "r"(store_payload_addr), "f"(l) : "memory");

    // arrive on warpgroup softmax-store payload full barrier
    asm volatile("barrier.cta.arrive %0, %1;\n" :: "r"(CONFIG::SOFTMAX::STORE_PAYLOAD_FULL_BARRIER + softmax_warpgroup_id), "n"(2 * WARPGROUP_SIZE) : "memory");
  }
}

template<typename CONFIG>
__device__ __forceinline__
void correction_warpgroup(const globals &g,
                          const uint32_t warp_id,
                          const uint32_t __smem_base_addr, const uint32_t __mbar_base_addr, const uint32_t __tmem_base_addr,
                          const uint32_t cluster_id, const uint32_t cta_rank, const uint32_t lane_id,
                          uint32_t* mha_out_ptr) {
  const uint32_t correction_warp_id = warp_id % 4;
  const uint32_t correction_lane_id = (correction_warp_id * WARP_SIZE) + lane_id;
  
  const uint32_t num_tasks = g.B * (g.d_model / CONFIG::D) * (g.T / CONFIG::O::TASK_HEIGHT);

  const uint64_t mha_out_base_addr = static_cast<uint64_t>(__cvta_generic_to_global(mha_out_ptr));
  uint64_t prev_mha_out_addr = 0;

  const uint32_t o_pipe_addr = __tmem_base_addr + CONFIG::O::O_PIPE_OFFSET + (((cta_rank * 128) + (correction_warp_id * 32)) << 16);
  const uint32_t store_pipe_addr = __smem_base_addr + CONFIG::O::STORE_PIPE_OFFSET;

  const uint32_t o_pipe_mbar_addr = __mbar_base_addr + CONFIG::O::O_PIPE_MBAR_OFFSET;
  const uint32_t p_pipe_mbar_addr = __mbar_base_addr + CONFIG::O::P_PIPE_MBAR_OFFSET;

  const uint32_t correction_payload_addr = __smem_base_addr + CONFIG::SOFTMAX::CORRECTION_PAYLOAD_PIPE_OFFSET + (correction_lane_id * CONFIG::SOFTMAX::CORRECTION_PAYLOAD_PIPE_BUFFER_SIZE);
  const uint32_t store_payload_addr = __smem_base_addr + CONFIG::SOFTMAX::STORE_PAYLOAD_PIPE_OFFSET + (correction_lane_id * CONFIG::SOFTMAX::STORE_PAYLOAD_PIPE_BUFFER_SIZE);

  uint32_t bitfield = 0xFFFF0000u;
  uint32_t p_buf_idx = 0;
  uint32_t store_buf_idx = 0;

  // arrive on warpgroup softmax-correction payload empty barrier to start cycle
  asm volatile("barrier.cta.arrive %0, %1;\n" :: "r"(CONFIG::SOFTMAX::CORRECTION_PAYLOAD_EMPTY_BARRIER), "n"(2 * WARPGROUP_SIZE) : "memory");

  // arrive on warpgroup softmax-store payload empty barrier to start cycle
  asm volatile("barrier.cta.arrive %0, %1;\n" :: "n"(CONFIG::SOFTMAX::STORE_PAYLOAD_EMPTY_BARRIER), "n"(2 * WARPGROUP_SIZE) : "memory");

  // arrive on warpgroup softmax-store payload empty barrier to start cycle
  asm volatile("barrier.cta.arrive %0, %1;\n" :: "n"(CONFIG::SOFTMAX::STORE_PAYLOAD_EMPTY_BARRIER + 1), "n"(2 * WARPGROUP_SIZE) : "memory");

  // unroll first p tile for first task
  {
    // wait on warpgroup softmax-correction payload full barrier
    asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(CONFIG::SOFTMAX::CORRECTION_PAYLOAD_FULL_BARRIER), "n"(2 * WARPGROUP_SIZE) : "memory");

    // arrive on warpgroup softmax-correction payload empty barrier
    asm volatile("barrier.cta.arrive %0, %1;\n" :: "r"(CONFIG::SOFTMAX::CORRECTION_PAYLOAD_EMPTY_BARRIER), "n"(2 * WARPGROUP_SIZE) : "memory");

    // cta 0 and cta 1 arrive on cta 0 p softmax mbarrier
    if (elect_thread()) {
      const uint32_t p_softmax_mbar_addr = (p_pipe_mbar_addr + (p_buf_idx * 16)) & 0xFEFFFFFF;
      asm volatile("mbarrier.arrive.relaxed.cta.shared::cluster.b64 _, [%0];\n" :: "r"(p_softmax_mbar_addr) : "memory");
    }

    // cycle between p pipe buffers
    p_buf_idx ^= 1;
  }

  #pragma unroll 1
  for (int task_id = cluster_id; task_id < num_tasks; task_id += NUM_CLUSTERS) {
    const task t = decode_task<CONFIG>(task_id, g.B, g.T, g.d_model);
    const uint32_t task_start_m = t.m_blk * CONFIG::O::TASK_HEIGHT;
    const uint32_t task_finish_m = task_start_m + CONFIG::O::TASK_HEIGHT;
    const uint32_t num_p_tiles = (task_finish_m + (CONFIG::O::BK - 1)) / CONFIG::O::BK;
    const uint32_t offset_m = t.row + (t.m_blk * CONFIG::O::TASK_HEIGHT) + (cta_rank * CONFIG::O::BM);

    // final p tile rescale factor (needed to rescale softmax warpgroup 0's normalizer)
    float final_rescale_factor = 1.0f;

    #pragma unroll 1
    for (int iter_p = 1; iter_p < num_p_tiles; iter_p++) {
      // wait on warpgroup softmax-correction payload full barrier
      asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(CONFIG::SOFTMAX::CORRECTION_PAYLOAD_FULL_BARRIER), "n"(2 * WARPGROUP_SIZE) : "memory");

      // load rescale factor
      float rescale_factor;
      asm volatile("ld.shared::cta.b32 %0, [%1];\n" : "=f"(rescale_factor) : "r"(correction_payload_addr));
      final_rescale_factor = rescale_factor;

      // arrive on warpgroup softmax-correction payload empty barrier
      asm volatile("barrier.cta.arrive %0, %1;\n" :: "r"(CONFIG::SOFTMAX::CORRECTION_PAYLOAD_EMPTY_BARRIER), "n"(2 * WARPGROUP_SIZE) : "memory");

      // conditional rescale
      const bool lane_rescale = rescale_factor != 1.0f;
      const bool warp_rescale = __any_sync(0xffffffffu, lane_rescale);

      // wait on p mma mbarrier
      const uint32_t p_mma_mbar_addr = p_pipe_mbar_addr + ((p_buf_idx ^ 1) * 16) + 8;
      mbarrier_try_wait(p_mma_mbar_addr, bitfield & 0x1);

      // guarantee all subsequent tcgen05.ld operations are ordered after all prior tcgen05.mma operations
      asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

      if (warp_rescale) {
        #pragma unroll
        for (int iter_stage = 0; iter_stage < CONFIG::O::BN >> 5; iter_stage++) {
          // tmem -> rmem
          float o[32];
          const uint32_t o_pipe_offset = iter_stage * 32;
          asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];\n"
                      : "=f"(o[0]),   "=f"(o[1]),   "=f"(o[2]),   "=f"(o[3]),
                        "=f"(o[4]),   "=f"(o[5]),   "=f"(o[6]),   "=f"(o[7]),
                        "=f"(o[8]),   "=f"(o[9]),   "=f"(o[10]),  "=f"(o[11]),
                        "=f"(o[12]),  "=f"(o[13]),  "=f"(o[14]),  "=f"(o[15]),
                        "=f"(o[16]),  "=f"(o[17]),  "=f"(o[18]),  "=f"(o[19]),
                        "=f"(o[20]),  "=f"(o[21]),  "=f"(o[22]),  "=f"(o[23]),
                        "=f"(o[24]),  "=f"(o[25]),  "=f"(o[26]),  "=f"(o[27]),
                        "=f"(o[28]),  "=f"(o[29]),  "=f"(o[30]),  "=f"(o[31])
                      : "r"(o_pipe_addr + o_pipe_offset));

          // rescale o
          #pragma unroll
          for (int i = 0; i < 32; i += 2) {
            mul2(o[i], o[i+1], o[i], o[i+1], rescale_factor, rescale_factor);
          }

          // rmem -> tmem
          asm volatile("tcgen05.st.sync.aligned.32x32b.x32.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32};\n"
                      :: "r"(o_pipe_addr + o_pipe_offset),
                          "f"(o[0]),   "f"(o[1]),   "f"(o[2]),   "f"(o[3]),
                          "f"(o[4]),   "f"(o[5]),   "f"(o[6]),   "f"(o[7]),
                          "f"(o[8]),   "f"(o[9]),   "f"(o[10]),  "f"(o[11]),
                          "f"(o[12]),  "f"(o[13]),  "f"(o[14]),  "f"(o[15]),
                          "f"(o[16]),  "f"(o[17]),  "f"(o[18]),  "f"(o[19]),
                          "f"(o[20]),  "f"(o[21]),  "f"(o[22]),  "f"(o[23]),
                          "f"(o[24]),  "f"(o[25]),  "f"(o[26]),  "f"(o[27]),
                          "f"(o[28]),  "f"(o[29]),  "f"(o[30]),  "f"(o[31]));
        }

        // guarantee tcgen05.st operations have been executed
        asm volatile("tcgen05.wait::st.sync.aligned;\n" ::: "memory");

        // guarantee all prior tcgen05.st operations are ordered before all subsequent tcgen05.mma operations
        asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");
      }

      // cta 0 and cta 1 arrive on cta 0 p softmax mbarrier
      if (elect_thread()) {
        const uint32_t p_softmax_mbar_addr = (p_pipe_mbar_addr + (p_buf_idx * 16)) & 0xFEFFFFFF;
        asm volatile("mbarrier.arrive.relaxed.cta.shared::cluster.b64 _, [%0];\n" :: "r"(p_softmax_mbar_addr) : "memory");
      }

      // flip p mma phase when cycle between p pipe buffers
      p_buf_idx ^= 1;
      if (p_buf_idx == 1) {
        bitfield ^= 0x1;
      }
    }

    // unroll first p tile for next task (the final task has no next task)
    if (task_id + NUM_CLUSTERS < num_tasks) {
      // wait on warpgroup softmax-correction payload full barrier
      asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(CONFIG::SOFTMAX::CORRECTION_PAYLOAD_FULL_BARRIER), "n"(2 * WARPGROUP_SIZE) : "memory");

      // arrive on warpgroup softmax-correction payload empty barrier
      asm volatile("barrier.cta.arrive %0, %1;\n" :: "r"(CONFIG::SOFTMAX::CORRECTION_PAYLOAD_EMPTY_BARRIER), "n"(2 * WARPGROUP_SIZE) : "memory");

      // cta 0 and cta 1 arrive on cta 0 p softmax mbarrier
      if (elect_thread()) {
        const uint32_t p_softmax_mbar_addr = (p_pipe_mbar_addr + (p_buf_idx * 16)) & 0xFEFFFFFF;
        asm volatile("mbarrier.arrive.relaxed.cta.shared::cluster.b64 _, [%0];\n" :: "r"(p_softmax_mbar_addr) : "memory");
      }

      // cycle between p pipe buffers
      p_buf_idx ^= 1;
      if (p_buf_idx == 1) {
        bitfield ^= 0x1;
      }
    }

    if (correction_warp_id == 0 && elect_thread()) {
      // wait for the previous task's tma stores to complete
      asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");

      // increment previous task row task-completed count
      if (prev_mha_out_addr != 0) {
        asm volatile("red.release.gpu.global.add.u32 [%0], %1;\n" :: "l"(prev_mha_out_addr), "n"(1u) : "memory");
      }
    }

    // wait on warpgroup softmax-store payload full barrier
    asm volatile("barrier.cta.sync %0, %1;\n" :: "n"(CONFIG::SOFTMAX::STORE_PAYLOAD_FULL_BARRIER), "n"(2 * WARPGROUP_SIZE) : "memory");

    // load normalizer
    float normalizer1;
    asm volatile("ld.shared::cta.b32 %0, [%1];\n" : "=f"(normalizer1) : "r"(store_payload_addr));

    // arrive on warpgroup softmax-store empty barrier
    asm volatile("barrier.cta.arrive %0, %1;\n" :: "n"(CONFIG::SOFTMAX::STORE_PAYLOAD_EMPTY_BARRIER), "n"(2 * WARPGROUP_SIZE) : "memory");

    // wait on warpgroup softmax-store payload full barrier
    asm volatile("barrier.cta.sync %0, %1;\n" :: "n"(CONFIG::SOFTMAX::STORE_PAYLOAD_FULL_BARRIER + 1), "n"(2 * WARPGROUP_SIZE) : "memory");

    // load normalizer
    float normalizer2;
    asm volatile("ld.shared::cta.b32 %0, [%1];\n" : "=f"(normalizer2) : "r"(store_payload_addr + (CONFIG::O::BM * CONFIG::SOFTMAX::STORE_PAYLOAD_PIPE_BUFFER_SIZE)));

    // arrive on warpgroup softmax-store empty barrier
    asm volatile("barrier.cta.arrive %0, %1;\n" :: "n"(CONFIG::SOFTMAX::STORE_PAYLOAD_EMPTY_BARRIER + 1), "n"(2 * WARPGROUP_SIZE) : "memory");

    // compute normalizer inverse
    const float norm_inv = 1 / __fmaf_rn(normalizer1, final_rescale_factor, normalizer2);

    // wait on o compute mbarrier
    const uint32_t compute_mbar_addr = o_pipe_mbar_addr;
    mbarrier_try_wait(compute_mbar_addr, (bitfield >> 1) & 0x1);

    // guarantee all subsequent tcgen05.ld operations are ordered after all prior tcgen05.mma operations
    asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

    // create o cache policy
    uint64_t o_cache_policy;
    constexpr float o_fraction = 1.0f;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, %1;\n" : "=l"(o_cache_policy) : "f"(o_fraction));

    // tmem -> rmem -> smem -> gmem, one complete store stage at a time
    #pragma unroll
    for (int iter_stage = 0; iter_stage < CONFIG::O::STORE_STAGES; iter_stage++) {
      // tmem -> rmem
      float o[CONFIG::STORE_TMA_K];
      const uint32_t o_stage_addr = o_pipe_addr + (iter_stage * CONFIG::STORE_TMA_K);
      asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];\n"
                  : "=f"(o[0]),   "=f"(o[1]),   "=f"(o[2]),   "=f"(o[3]),
                    "=f"(o[4]),   "=f"(o[5]),   "=f"(o[6]),   "=f"(o[7]),
                    "=f"(o[8]),   "=f"(o[9]),   "=f"(o[10]),  "=f"(o[11]),
                    "=f"(o[12]),  "=f"(o[13]),  "=f"(o[14]),  "=f"(o[15]),
                    "=f"(o[16]),  "=f"(o[17]),  "=f"(o[18]),  "=f"(o[19]),
                    "=f"(o[20]),  "=f"(o[21]),  "=f"(o[22]),  "=f"(o[23]),
                    "=f"(o[24]),  "=f"(o[25]),  "=f"(o[26]),  "=f"(o[27]),
                    "=f"(o[28]),  "=f"(o[29]),  "=f"(o[30]),  "=f"(o[31])
                  : "r"(o_stage_addr));
      asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];\n"
                  : "=f"(o[32]),  "=f"(o[33]),  "=f"(o[34]),  "=f"(o[35]),
                    "=f"(o[36]),  "=f"(o[37]),  "=f"(o[38]),  "=f"(o[39]),
                    "=f"(o[40]),  "=f"(o[41]),  "=f"(o[42]),  "=f"(o[43]),
                    "=f"(o[44]),  "=f"(o[45]),  "=f"(o[46]),  "=f"(o[47]),
                    "=f"(o[48]),  "=f"(o[49]),  "=f"(o[50]),  "=f"(o[51]),
                    "=f"(o[52]),  "=f"(o[53]),  "=f"(o[54]),  "=f"(o[55]),
                    "=f"(o[56]),  "=f"(o[57]),  "=f"(o[58]),  "=f"(o[59]),
                    "=f"(o[60]),  "=f"(o[61]),  "=f"(o[62]),  "=f"(o[63])
                  : "r"(o_stage_addr + 32));

      if (iter_stage == CONFIG::O::STORE_STAGES - 1) {
        // guarantee tcgen05.ld operations have been executed
        asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");

        // guarantee all prior tcgen05.ld operations are ordered before all subsequent tcgen05.mma operations
        asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");

        // cta 0 and cta 1 execute mbarrier arrive operation on cta 0 o drain mbarrier
        if (elect_thread()) {
          const uint32_t drain_mbar_addr = (compute_mbar_addr + 8) & 0xFEFFFFFF;
          asm volatile("mbarrier.arrive.relaxed.cta.shared::cluster.b64 _, [%0];\n" :: "r"(drain_mbar_addr) : "memory");
        }
      }

      // normalize o
      #pragma unroll
      for (int i = 0; i < CONFIG::STORE_TMA_K; i += 2) {
        mul2(o[i], o[i+1], o[i], o[i+1], norm_inv, norm_inv);
      }

      // f32 -> bf16
      uint32_t o_bf16[CONFIG::STORE_TMA_K >> 1];
      #pragma unroll
      for (int i = 0; i < CONFIG::STORE_TMA_K >> 1; i++) {
        nv_bfloat162 packed = __float22bfloat162_rn({o[i*2], o[i*2+1]});
        o_bf16[i] = *reinterpret_cast<uint32_t*>(&packed);
      }

      const uint32_t store_buf_base_addr = store_pipe_addr + (store_buf_idx * CONFIG::O::STORE_PIPE_BUFFER_SIZE);
      const uint32_t warp_base_addr = store_buf_base_addr + (correction_warp_id * 32 * CONFIG::O::STORE_PIPE_BUFFER_WIDTH);
      const uint32_t swizzle_base_addr = warp_base_addr + ((lane_id >> 3) * 8 * CONFIG::O::STORE_PIPE_BUFFER_WIDTH);

      // rmem -> smem
      const uint32_t row = lane_id & 0x7;
      const uint32_t row_offset = row * CONFIG::O::STORE_PIPE_BUFFER_WIDTH;
      #pragma unroll
      for (int n = 0; n < CONFIG::STORE_TMA_K >> 3; n++) {
        const uint32_t swizzle_col = n ^ row;
        const uint32_t swizzle_offset = row_offset + (swizzle_col * 16);

        const uint32_t swizzle_addr = swizzle_base_addr + swizzle_offset;
        const uint32_t idx = n * 4;
        asm volatile("st.shared::cta.v4.b32 [%0], {%1, %2, %3, %4};\n"
                    :: "r"(swizzle_addr), "r"(o_bf16[idx]), "r"(o_bf16[idx+1]), "r"(o_bf16[idx+2]), "r"(o_bf16[idx+3]) : "memory");
      }

      // guarantee all st.shared::cta operations have been executed and are visible to every other thread in warpgroup
      asm volatile("barrier.cta.sync %0, %1;\n" :: "n"(CONFIG::O::STORE_BARRIER), "n"(WARPGROUP_SIZE) : "memory");

      // smem -> gmem
      if (correction_warp_id == 0 && elect_thread()) {
        // guarantee all st.shared::cta operations are visible to async proxy
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");

        // issue tma store
        asm volatile("cp.async.bulk.tensor.4d.global.shared::cta.tile.bulk_group.L2::cache_hint [%0, {%1, %2, %3, %4}], [%5], %6;\n"
                    :: "l"((const void*)&g.o_tmap), "n"(0), "r"(iter_stage), "r"(t.q_head), "r"(offset_m), "r"(store_buf_base_addr), "l"(o_cache_policy) : "memory");

        // commit tma
        asm volatile("cp.async.bulk.commit_group;\n");
      }

      // cycle through o store pipe buffers
      store_buf_idx = (store_buf_idx + 1) % CONFIG::O::STORE_PIPE_DEPTH;
    }

    // flip o compute phase
    bitfield ^= (0x1 << 1);

    // update mha out addr for this task
    prev_mha_out_addr = mha_out_base_addr + (((t.row / CONFIG::O::TASK_HEIGHT) + t.m_blk) * sizeof(uint32_t));
  }

  if (correction_warp_id == 0 && elect_thread()) {
    // cta 0 and cta 1 execute mbarrier arrive operation on cta 0 compute pipe free mbarrier
    const uint32_t compute_pipe_free_mbar_addr = (__mbar_base_addr + CONFIG::COMPUTE_PIPE_FREE_MBAR_OFFSET) & 0xFEFFFFFF;
    asm volatile("mbarrier.arrive.relaxed.cta.shared::cluster.b64 _, [%0];\n" :: "r"(compute_pipe_free_mbar_addr) : "memory");

    // wait for the final task's tma stores to complete
    asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");

    // cta 0 / cta 1 executes mbarrier arrive operation on cta 0 / cta 1 store pipe free mbarrier
    const uint32_t store_pipe_free_mbar_addr = __mbar_base_addr + CONFIG::STORE_PIPE_FREE_MBAR_OFFSET;
    asm volatile("mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0];\n" :: "r"(store_pipe_free_mbar_addr) : "memory");

    // increment final task row task-completed count
    if (prev_mha_out_addr != 0) {
      asm volatile("red.release.gpu.global.add.u32 [%0], %1;\n" :: "l"(prev_mha_out_addr), "n"(1u) : "memory");
    }
  }
}

template<typename CONFIG>
struct benchmark {
  size_t size_qo;
  size_t size_kv;

  std::vector<__nv_bfloat16*> q_ptrs;
  std::vector<__nv_bfloat16*> k_ptrs;
  std::vector<__nv_bfloat16*> v_ptrs;
  std::vector<__nv_bfloat16*> o_ptrs;

  __host__
  size_t cache_footprint(uint32_t B, uint32_t T, uint32_t d_model, uint32_t d_kv) {
    size_qo = size_t(B) * T * d_model;
    size_kv = size_t(B) * T * d_kv;

    return (2 * size_qo + 2 * size_kv) * sizeof(__nv_bfloat16);
  }

  __host__
  void allocate_device_memory(size_t buf_count) {
    q_ptrs.resize(buf_count);
    k_ptrs.resize(buf_count);
    v_ptrs.resize(buf_count);
    o_ptrs.resize(buf_count);

    for (size_t i = 0; i < buf_count; i++) {
      CHECK_CUDA(cudaMalloc(&q_ptrs[i], size_qo * sizeof(__nv_bfloat16)));
      CHECK_CUDA(cudaMalloc(&k_ptrs[i], size_kv * sizeof(__nv_bfloat16)));
      CHECK_CUDA(cudaMalloc(&v_ptrs[i], size_kv * sizeof(__nv_bfloat16)));
      CHECK_CUDA(cudaMalloc(&o_ptrs[i], size_qo * sizeof(__nv_bfloat16)));
    }
  }

  __host__
  void initialize_device_memory(size_t buf_count, uint64_t seed, size_t seed_offset) {
    for (size_t i = 0; i < buf_count; i++) {
      util::fill<__nv_bfloat16, util::FillMode::UNIFORM>(q_ptrs[i], size_qo, seed + i * 100 + seed_offset, -1.0f, 1.0f);
      util::fill<__nv_bfloat16, util::FillMode::UNIFORM>(k_ptrs[i], size_kv, seed + i * 100 + seed_offset + 1, -1.0f, 1.0f);
      util::fill<__nv_bfloat16, util::FillMode::UNIFORM>(v_ptrs[i], size_kv, seed + i * 100 + seed_offset + 2, -1.0f, 1.0f);
      util::fill<__nv_bfloat16, util::FillMode::CONSTANT>(o_ptrs[i], size_qo, 0.0f);
    }
  }

  __host__
  std::vector<globals> prepare_kernel_inputs(size_t buf_count, uint32_t B, uint32_t T, uint32_t d_model, uint32_t d_kv) {
    constexpr uint32_t K_BOX_HEIGHT = CONFIG::S::BN >> 1;
    constexpr uint32_t V_BOX_HEIGHT = CONFIG::O::BK;
    std::vector<CUtensorMap> q_tmaps(buf_count);
    std::vector<CUtensorMap> k_tmaps(buf_count);
    std::vector<CUtensorMap> v_tmaps(buf_count);
    std::vector<CUtensorMap> o_tmaps(buf_count);

    const uint32_t h = d_model / CONFIG::D;
    const uint32_t h_kv = d_kv / CONFIG::D;
    for (size_t i = 0; i < buf_count; i++) {
      init_mha_tensor_map<CONFIG::S::BM, CONFIG::LOAD_TMA_K, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B>(&q_tmaps[i], q_ptrs[i], size_t(B) * T, h, CONFIG::D);
      init_mha_tensor_map<K_BOX_HEIGHT, CONFIG::LOAD_TMA_K, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B>(&k_tmaps[i], k_ptrs[i], size_t(B) * T, h_kv, CONFIG::D);
      init_mha_tensor_map<V_BOX_HEIGHT, CONFIG::LOAD_TMA_K, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B>(&v_tmaps[i], v_ptrs[i], size_t(B) * T, h_kv, CONFIG::D);
      init_mha_tensor_map<CONFIG::O::BM, CONFIG::STORE_TMA_K, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B>(&o_tmaps[i], o_ptrs[i], size_t(B) * T, h, CONFIG::D);
    }

    std::vector<globals> g;
    for (size_t i = 0; i < buf_count; i++) {
      g.push_back(globals{q_tmaps[i], k_tmaps[i], v_tmaps[i], o_tmaps[i], B, T, d_model});
    }

    return g;
  }

  __host__
  uint64_t flops(uint32_t B, uint32_t T, uint32_t d_model) {
    const uint32_t h = d_model / CONFIG::D;
    return uint64_t(B) * h * ((uint64_t(4) * T * T * CONFIG::D) / 2);
  }

  __host__
  void clean_up(size_t buf_count) {
    for (size_t i = 0; i < buf_count; i++) {
      CHECK_CUDA(cudaFree(q_ptrs[i]));
      CHECK_CUDA(cudaFree(k_ptrs[i]));
      CHECK_CUDA(cudaFree(v_ptrs[i]));
      CHECK_CUDA(cudaFree(o_ptrs[i]));
    }
  }
};

struct test_params {
  __nv_bfloat16* q_ptr;
  __nv_bfloat16* k_ptr;
  __nv_bfloat16* v_ptr;
  __nv_bfloat16* o_ptr;
  uint32_t B;
  uint32_t T;
  uint32_t d_model;
  uint32_t d_kv;
};

template<typename CONFIG>
struct test {
  __host__ globals prepare_kernel_inputs(test_params &params) {
    __nv_bfloat16* q_ptr = params.q_ptr;
    __nv_bfloat16* k_ptr = params.k_ptr;
    __nv_bfloat16* v_ptr = params.v_ptr;
    __nv_bfloat16* o_ptr = params.o_ptr;
    uint32_t B = params.B;
    uint32_t T = params.T;
    uint32_t d_model = params.d_model;
    uint32_t d_kv = params.d_kv;

    const uint32_t h = d_model / CONFIG::D;
    const uint32_t h_kv = d_kv / CONFIG::D;

    // prepare kernel inputs
    CUtensorMap q_tmap;
    init_mha_tensor_map<CONFIG::S::BM, CONFIG::LOAD_TMA_K, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B>(&q_tmap, q_ptr, size_t(B) * T, h, CONFIG::D);

    CUtensorMap k_tmap;
    constexpr uint32_t K_BOX_HEIGHT = CONFIG::S::BN >> 1;
    init_mha_tensor_map<K_BOX_HEIGHT, CONFIG::LOAD_TMA_K, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B>(&k_tmap, k_ptr, size_t(B) * T, h_kv, CONFIG::D);

    CUtensorMap v_tmap;
    constexpr uint32_t V_BOX_HEIGHT = CONFIG::O::BK;
    init_mha_tensor_map<V_BOX_HEIGHT, CONFIG::LOAD_TMA_K, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B>(&v_tmap, v_ptr, size_t(B) * T, h_kv, CONFIG::D);

    CUtensorMap o_tmap;
    init_mha_tensor_map<CONFIG::O::BM, CONFIG::STORE_TMA_K, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B>(&o_tmap, o_ptr, size_t(B) * T, h, CONFIG::D);

    globals g{q_tmap, k_tmap, v_tmap, o_tmap, B, T, d_model};
    
    return g;
  }
};
}
