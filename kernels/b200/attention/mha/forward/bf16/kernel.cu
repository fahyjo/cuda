#include <cuda.h>
#include <cuda_bf16.h>
#include <chrono>
#include <iostream>
#include <thread>
#include "macros.cuh"
#include "sampler.cuh"
#include "util.cuh"

namespace util = bench::util;

static constexpr uint32_t WARP_SIZE = 32;
static constexpr uint32_t WARPGROUP_SIZE = WARP_SIZE * 4;
static constexpr uint32_t CTA_SIZE = WARPGROUP_SIZE * 4;
static constexpr uint32_t CLUSTER_SIZE = 2;
static constexpr uint32_t NUM_CLUSTERS = 74;

template<float _RESCALE_THRESHOLD, uint32_t _APPROX_PERCENT>
struct config {
  // head dim
  static constexpr uint32_t D = 128;

  // tma swizzle dims
  static constexpr uint32_t LOAD_TMA_K = 64;
  static constexpr uint32_t STORE_TMA_K = 64;

  // mma contraction dim
  static constexpr uint32_t MMA_K = 16;

  struct S {
    // output s tile dims
    static constexpr uint32_t BM = 128;
    static constexpr uint32_t BN = 256;
    static constexpr uint32_t BK = MMA_K * 4;

    // q load pipe
    static constexpr uint32_t Q_PIPE_DEPTH = 4;
    static constexpr uint32_t Q_MMA_PIPE_DEPTH = 2;
    static constexpr uint32_t Q_PIPE_BUFFER_SIZE = BM * BK * sizeof(__nv_bfloat16);
    static constexpr uint32_t Q_PIPE_OFFSET = 0;

    static constexpr uint32_t Q_PIPE_MBARS = Q_PIPE_DEPTH * 2;
    static constexpr uint32_t Q_PIPE_MBAR_OFFSET = 0;

    // k load pipe
    static constexpr uint32_t K_PIPE_DEPTH = 4;
    static constexpr uint32_t K_PIPE_BUFFER_SIZE = (BN >> 1) * BK * sizeof(__nv_bfloat16);
    static constexpr uint32_t K_PIPE_OFFSET = Q_PIPE_OFFSET + (Q_PIPE_DEPTH * Q_PIPE_BUFFER_SIZE);

    static constexpr uint32_t K_PIPE_MBARS = K_PIPE_DEPTH * 2;
    static constexpr uint32_t K_PIPE_MBAR_OFFSET = Q_PIPE_MBAR_OFFSET + (Q_PIPE_MBARS * 8);

    // s compute pipe
    static constexpr uint32_t S_PIPE_DEPTH = 1;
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
    static constexpr uint32_t SMEM_SIZE = (Q_PIPE_DEPTH * Q_PIPE_BUFFER_SIZE) + (K_PIPE_DEPTH * K_PIPE_BUFFER_SIZE);
  };

  struct O {
    // output o tile dims
    static constexpr uint32_t BM = 128;
    static constexpr uint32_t BN = D;
    static constexpr uint32_t BK = MMA_K * 8;

    // p softmax pipe
    static constexpr uint32_t P_PIPE_DEPTH = 2;
    static constexpr uint32_t P_PIPE_BUFFER_WIDTH = BK >> 1;
    static constexpr uint32_t P_PIPE_OFFSET = 256;

    static constexpr uint32_t P_PIPE_MBARS = P_PIPE_DEPTH * 2;
    static constexpr uint32_t P_PIPE_MBAR_OFFSET = S::S_PIPE_MBAR_OFFSET + (S::S_PIPE_MBARS * 8);

    // v load pipe
    static constexpr uint32_t V_PIPE_DEPTH = 4;
    static constexpr uint32_t V_PIPE_BUFFER_SIZE = (BN >> 1) * BK * sizeof(__nv_bfloat16);
    static constexpr uint32_t V_PIPE_OFFSET = S::K_PIPE_OFFSET + (S::K_PIPE_DEPTH * S::K_PIPE_BUFFER_SIZE);

    static constexpr uint32_t V_PIPE_MBARS = V_PIPE_DEPTH * 2;
    static constexpr uint32_t V_PIPE_MBAR_OFFSET = P_PIPE_MBAR_OFFSET + (P_PIPE_MBARS * 8);

    // o compute pipe
    static constexpr uint32_t O_PIPE_DEPTH = 1;
    static constexpr uint32_t O_PIPE_OFFSET = 384;

    static constexpr uint32_t O_PIPE_MBARS = O_PIPE_DEPTH * 2;
    static constexpr uint32_t O_PIPE_MBAR_OFFSET = V_PIPE_MBAR_OFFSET + (V_PIPE_MBARS * 8);

    // internal correction/store warpgroup barriers
    static constexpr uint32_t CORRECTION_BARRIER = 13;
    static constexpr uint32_t STORE_BARRIER = 14;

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
                                     | (BN >> 3U << 17U)        // N dim
                                     | ((BM * 2) >> 4U << 24U); // M dim

    // task height
    static constexpr uint32_t TASK_HEIGHT = 2 * BM;

    // totals
    static constexpr uint32_t MBARS = P_PIPE_MBARS + V_PIPE_MBARS + O_PIPE_MBARS;
    static constexpr uint32_t SMEM_SIZE = (V_PIPE_DEPTH * V_PIPE_BUFFER_SIZE) + (STORE_PIPE_DEPTH * STORE_PIPE_BUFFER_SIZE);
  };

  struct SOFTMAX {
    // TODO try higher rescale thresholds
    static constexpr float    LAMBDA = 1.4426950408889634f;
    static constexpr float    RESCALE_THRESHOLD = _RESCALE_THRESHOLD;
    static constexpr uint32_t APPROX_PERCENT = _APPROX_PERCENT;

    struct COUNTS {
      struct FULL {
        static constexpr uint32_t POLYNOMIAL = (S::BN >> 1) * APPROX_PERCENT / 100;
        static constexpr uint32_t MUFU = (S::BN >> 1) - POLYNOMIAL;
      };
      struct HALF {
        static constexpr uint32_t POLYNOMIAL = (S::BN >> 2) * APPROX_PERCENT / 100;
        static constexpr uint32_t MUFU = (S::BN >> 2) - POLYNOMIAL;
      };
      struct QUARTER {
        static constexpr uint32_t POLYNOMIAL = (S::BN >> 3) * APPROX_PERCENT / 100;
        static constexpr uint32_t MUFU = (S::BN >> 3) - POLYNOMIAL;
      };
    };

    // internal softmax warpgroup barriers
    static constexpr uint32_t EMPTY_BARRIER = 1;
    static constexpr uint32_t FULL_BARRIER = 2;

    // correction payload pipe (payload = [rescale_factor])
    static constexpr uint32_t CORRECTION_PAYLOAD_PIPE_DEPTH = O::BM;
    static constexpr uint32_t CORRECTION_PAYLOAD_PIPE_BUFFER_SIZE = sizeof(float);
    static constexpr uint32_t CORRECTION_PAYLOAD_PIPE_OFFSET = O::STORE_PIPE_OFFSET + (O::STORE_PIPE_DEPTH * O::STORE_PIPE_BUFFER_SIZE);

    // softmax - correction warp barriers
    static constexpr uint32_t CORRECTION_PAYLOAD_EMPTY_BARRIER = 3;
    static constexpr uint32_t CORRECTION_PAYLOAD_FULL_BARRIER = 7;

    // store payload pipe (payload = [normalizer])
    static constexpr uint32_t STORE_PAYLOAD_PIPE_DEPTH = O::BM;
    static constexpr uint32_t STORE_PAYLOAD_PIPE_BUFFER_SIZE = sizeof(float);
    static constexpr uint32_t STORE_PAYLOAD_PIPE_OFFSET = CORRECTION_PAYLOAD_PIPE_OFFSET + (CORRECTION_PAYLOAD_PIPE_DEPTH * CORRECTION_PAYLOAD_PIPE_BUFFER_SIZE);

    // softmax - store warpgroup barriers
    static constexpr uint32_t STORE_PAYLOAD_EMPTY_BARRIER = 11;
    static constexpr uint32_t STORE_PAYLOAD_FULL_BARRIER = 12;
  };

  // tmem deallocate mbarrier
  static constexpr uint32_t TMEM_DEALLOC_MBARS = 1;
  static constexpr uint32_t TMEM_DEALLOC_MBAR_OFFSET = O::O_PIPE_MBAR_OFFSET + (O::O_PIPE_MBARS * 8);

  static_assert(O::TASK_HEIGHT == S::BM * 2);
  static_assert(O::TASK_HEIGHT == S::BN);
};

struct globals {
  const CUtensorMap q_tmap;
  const CUtensorMap k_tmap;
  const CUtensorMap v_tmap;
  const CUtensorMap o_tmap;

  const uint32_t T;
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
float ex2_mufu(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__
float ex2_polynomial(float x) {
  constexpr float MAGIC = 12582912.0f;
  constexpr float FLOOR = -100.0f;

  x = fmaxf(x, FLOOR);

  const float t = x + MAGIC;
  const float n = t - MAGIC;
  const float f = x - n;

  float r = 0.05500893f;
  r = __fmaf_rn(r, f, 0.24221096f);
  r = __fmaf_rn(r, f, 0.69328293f);
  r = __fmaf_rn(r, f, 1.0f);

  return __uint_as_float(__float_as_uint(r) + (__float_as_uint(t) << 23));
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
  const uint32_t __smem_base_addr = static_cast<uint32_t>(__cvta_generic_to_shared(__smem));

  // set up mbarriers
  __shared__ __align__(8) uint64_t __mbar[CONFIG::S::MBARS + CONFIG::O::MBARS + CONFIG::TMEM_DEALLOC_MBARS];
  const uint32_t __mbar_base_addr = static_cast<uint32_t>(__cvta_generic_to_shared(__mbar));

  // set up tmem
  __shared__ uint32_t __tmem_base_addr;

  if (warp_id == 0 && elect_thread()) {
    const uint32_t q_pipe_mbar_addr = __mbar_base_addr + CONFIG::S::Q_PIPE_MBAR_OFFSET;
    const uint32_t k_pipe_mbar_addr = __mbar_base_addr + CONFIG::S::K_PIPE_MBAR_OFFSET;
    const uint32_t s_pipe_mbar_addr = __mbar_base_addr + CONFIG::S::S_PIPE_MBAR_OFFSET;
    const uint32_t p_pipe_mbar_addr = __mbar_base_addr + CONFIG::O::P_PIPE_MBAR_OFFSET;
    const uint32_t v_pipe_mbar_addr = __mbar_base_addr + CONFIG::O::V_PIPE_MBAR_OFFSET;
    const uint32_t o_pipe_mbar_addr = __mbar_base_addr + CONFIG::O::O_PIPE_MBAR_OFFSET;
    const uint32_t tmem_dealloc_mbar_addr = __smem_base_addr + CONFIG::TMEM_DEALLOC_MBAR_OFFSET;

    // initialize q load pipe mbarriers
    #pragma unroll
    for (int i = 0; i < CONFIG::S::Q_PIPE_DEPTH; i++) {
      // cta 0 and cta 1 load warps send tma completion signal to cta 0
      const uint32_t tma_mbar_addr = q_pipe_mbar_addr + (i * 16);
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(tma_mbar_addr), "r"(2));

      // cta 0 compute warp sends mma completion signal to both cta 0 and cta 1
      const uint32_t mma_mbar_addr = tma_mbar_addr + 8;
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(mma_mbar_addr), "r"(1));
    }

    // initialize k load pipe mbarriers
    #pragma unroll
    for (int i = 0; i < CONFIG::S::K_PIPE_DEPTH; i++) {
      // cta 0 and cta 1 load warps send tma completion signal to cta 0
      const uint32_t tma_mbar_addr = k_pipe_mbar_addr + (i * 16);
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(tma_mbar_addr), "r"(2));

      // cta 0 compute warp sends mma completion signal to both cta 0 and cta 1
      const uint32_t mma_mbar_addr = tma_mbar_addr + 8;
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(mma_mbar_addr), "r"(1));
    }

    // initialize s compute pipe mbarriers
    #pragma unroll
    for (int i = 0; i < CONFIG::S::S_PIPE_DEPTH; i++) {
      // cta 0 compute warp sends compute completion signal to both cta 0 and cta 1
      const uint32_t compute_mbar_addr = s_pipe_mbar_addr + (i * 16);
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(compute_mbar_addr), "r"(1));

      // cta 0 and cta 1 softmax warpgroups send drain completion signal to cta 0
      const uint32_t drain_mbar_addr = compute_mbar_addr + 8;
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(drain_mbar_addr), "r"(2));
    }

    // initialize p softmax pipe mbarriers
    #pragma unroll
    for (int i = 0; i < CONFIG::O::P_PIPE_DEPTH; i++) {
      // cta 0 and cta 1 softmax warpgroups send softmax completion signal to cta 0
      // cta 0 and cta 1 correction warpgroups send correction completion signal to cta 0
      const uint32_t softmax_mbar_addr = p_pipe_mbar_addr + (i * 16);
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(softmax_mbar_addr), "r"(4));

      // cta 0 compute warp sends mma completion signal to both cta 0 and cta 1
      const uint32_t mma_mbar_addr = softmax_mbar_addr + 8;
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(mma_mbar_addr), "r"(1));
    }

    // initialize v load pipe mbarriers
    #pragma unroll
    for (int i = 0; i < CONFIG::O::V_PIPE_DEPTH; i++) {
      // cta 0 and cta 1 load warps send tma completion signal to cta 0
      const uint32_t tma_mbar_addr = v_pipe_mbar_addr + (i * 16);
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(tma_mbar_addr), "r"(2));

      // cta 0 compute warp sends mma completion signal to both cta 0 and cta 1
      const uint32_t mma_mbar_addr = tma_mbar_addr + 8;
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(mma_mbar_addr), "r"(1));
    }

    // initialize o compute pipe mbarriers
    #pragma unroll
    for (int i = 0; i < CONFIG::O::O_PIPE_DEPTH; i++) {
      // cta 0 compute warp sends compute completion signal to both cta 0 and cta 1
      const uint32_t compute_mbar_addr = o_pipe_mbar_addr + (i * 16);
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(compute_mbar_addr), "r"(1));

      // cta 0 and cta 1 store warpgroups send drain completion signal to cta 0
      const uint32_t drain_mbar_addr = compute_mbar_addr + 8;
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(drain_mbar_addr), "r"(2));
    }

    // initialize tmem dealloc mbarrier
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(tmem_dealloc_mbar_addr), "r"(1));

    // guarantee mbarrier init visible to rest of threads in cluster via generic proxy
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");

    // guarantee mbarrier init visible to async proxy in cluster
    asm volatile("fence.proxy.async.shared::cluster;\n" ::: "memory");
  } else if (warp_id == 12) {
    // allocate tmem
    const uint32_t tmem_base_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&__tmem_base_addr));
    asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], %1;\n" :: "r"(tmem_base_addr), "r"(512));
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;\n");
  }

  // cluster sync
  asm volatile("barrier.cluster.arrive.relaxed.aligned;\n");
  asm volatile("barrier.cluster.wait.acquire.aligned;\n");

  if (warpgroup_id == 0) {
    // relinquish registers
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(48));

    uint32_t cluster_id;
    asm volatile("mov.u32 %0, %%clusterid.x;\n" : "=r"(cluster_id));
    
    uint32_t cta_rank;
    asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(cta_rank));

    const uint32_t num_tasks = g.T / CONFIG::O::TASK_HEIGHT;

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
        const uint32_t task_start_m = task_id * CONFIG::O::TASK_HEIGHT;
        const uint32_t task_finish_m = task_start_m + CONFIG::O::TASK_HEIGHT;
        const uint32_t num_s_tiles = (task_finish_m + (CONFIG::S::BN - 1)) / CONFIG::S::BN;
        const uint32_t offset_m = task_start_m + (cta_rank * CONFIG::O::BM);

        // unroll first s tile
        {
          const uint32_t offset_n = cta_rank * (CONFIG::S::BN >> 1);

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
            asm volatile("cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint [%0], [%1, {%2, %3, %4}], [%5], %6;\n"
                        :: "r"(q_buf_addr), "l"((const void*)&g.q_tmap), "r"(0), "r"(offset_m), "r"(iter_k), "r"(q_tma_mbar_addr), "l"(q_cache_policy) : "memory");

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
            asm volatile("cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint [%0], [%1, {%2, %3, %4}], [%5], %6;\n"
                        :: "r"(k_buf_addr), "l"((const void*)&g.k_tmap), "r"(0), "r"(offset_n), "r"(iter_k), "r"(k_tma_mbar_addr), "l"(k_cache_policy) : "memory");

            // flip k mma phase when cycle through k pipe buffers
            k_buf_idx = (k_buf_idx + 1) % CONFIG::S::K_PIPE_DEPTH;
            if (k_buf_idx == 0) {
              bitfield ^= (0x1 << 17);
            }
          }
        }

        for (int iter_s = 1; iter_s < num_s_tiles; iter_s++) {
          const uint32_t offset_n = (iter_s * CONFIG::S::BN) + (cta_rank * (CONFIG::S::BN >> 1));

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
            asm volatile("cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint [%0], [%1, {%2, %3, %4}], [%5], %6;\n"
                        :: "r"(k_buf_addr), "l"((const void*)&g.k_tmap), "r"(0), "r"(offset_n), "r"(iter_k), "r"(k_tma_mbar_addr), "l"(k_cache_policy) : "memory");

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
        const uint32_t task_start_m = task_id * CONFIG::O::TASK_HEIGHT;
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
          asm volatile("cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint [%0], [%1, {%2, %3, %4}], [%5], %6;\n"
                      :: "r"(v_buf_addr), "l"((const void*)&g.v_tmap), "r"(0), "r"(0), "r"(iter_k), "r"(v_tma_mbar_addr), "l"(v_cache_policy) : "memory");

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

      const uint32_t q_pipe_addr = __smem_base_addr + CONFIG::S::Q_PIPE_OFFSET;
      const uint32_t k_pipe_addr = __smem_base_addr + CONFIG::S::K_PIPE_OFFSET;
      const uint32_t s_pipe_addr = __tmem_base_addr + CONFIG::S::S_PIPE_OFFSET;

      const uint32_t q_pipe_mbar_addr = __mbar_base_addr + CONFIG::S::Q_PIPE_MBAR_OFFSET;
      const uint32_t k_pipe_mbar_addr = __mbar_base_addr + CONFIG::S::K_PIPE_MBAR_OFFSET;
      const uint32_t s_pipe_mbar_addr = __mbar_base_addr + CONFIG::S::S_PIPE_MBAR_OFFSET;

      for (int task_id = cluster_id; task_id < num_tasks; task_id += NUM_CLUSTERS) {
        const uint32_t task_start_m = task_id * CONFIG::O::TASK_HEIGHT;
        const uint32_t task_finish_m = task_start_m + CONFIG::O::TASK_HEIGHT;
        const uint32_t num_s_tiles = (task_finish_m + (CONFIG::S::BN - 1)) / CONFIG::S::BN;
        const uint32_t task_q_offset = ((bitfield >> 2) & 0x1) * CONFIG::S::Q_MMA_PIPE_DEPTH * CONFIG::S::Q_PIPE_BUFFER_SIZE;

        // unroll first s tile
        {
          // wait on s drain mbarrier
          const uint32_t drain_mbar_addr = s_pipe_mbar_addr + 8;
          mbarrier_try_wait(drain_mbar_addr, (bitfield >> 16) & 0x1);

          // guarantee all subsequent tcgen05.mma operations are ordered after all prior tcgen05.ld operations
          asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

          #pragma unroll
          for (int iter_k = 0; iter_k < CONFIG::S::GRID_K; iter_k++) {
            // wait on q tma mbarrier
            const uint32_t q_tma_mbar_addr = q_pipe_mbar_addr + (q_buf_idx * 16);
            mbarrier_try_wait(q_tma_mbar_addr, bitfield & 0x1);

            // wait on k tma mbarrier
            const uint32_t k_tma_mbar_addr = k_pipe_mbar_addr + (k_buf_idx * 16);
            mbarrier_try_wait(k_tma_mbar_addr, (bitfield >> 1) & 0x1);

            // issue s mma
            const uint32_t q_buf_addr = q_pipe_addr + (q_buf_idx * CONFIG::S::Q_PIPE_BUFFER_SIZE) + task_q_offset;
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
                :: "r"(s_pipe_addr), "l"(q_desc), "l"(k_desc), "r"(CONFIG::S::I_DESC), "r"(iter_k | iter_mma)
              );
            }

            // commit s mma
            // cta 0 executes mbarrier arrive operation on cta 0 and cta 1 k mma mbarrier
            const uint32_t k_mma_mbar_addr = k_tma_mbar_addr + 8;
            constexpr uint16_t k_cta_mask = 0x0003;
            asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;\n"
                        :: "r"(k_mma_mbar_addr), "h"(k_cta_mask) : "memory");

            // commit s mma
            // cta 0 executes mbarrier arrive operation on cta 0 and cta 1 q mma mbarrier
            const uint32_t q_mma_mbar_addr = q_tma_mbar_addr + 8;
            constexpr uint16_t q_cta_mask = 0x0003;
            asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;\n"
                        :: "r"(q_mma_mbar_addr), "h"(q_cta_mask) : "memory");
            
            // flip k tma phase when cycle through k pipe buffers
            k_buf_idx = (k_buf_idx + 1) % CONFIG::S::K_PIPE_DEPTH;
            if (k_buf_idx == 0) {
              bitfield ^= (0x1 << 1);
            }

            // flip q tma phase when cycle through q pipe buffers
            q_buf_idx = (q_buf_idx + 1) % CONFIG::S::Q_MMA_PIPE_DEPTH;
            if (q_buf_idx == 0) {
              bitfield ^= 0x1;
            }
          }

          // cta 0 executes final mbarrier arrive operation on cta 0 and cta 1 s compute mbarrier
          const uint32_t compute_mbar_addr = s_pipe_mbar_addr;
          constexpr uint16_t cta_mask = 0x0003;
          asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;\n"
                      :: "r"(compute_mbar_addr), "h"(cta_mask) : "memory");

          // flip s drain phase
          bitfield ^= (0x1 << 16);
        }

        for (int iter_s = 1; iter_s < num_s_tiles; iter_s++) {
          // wait on s drain mbarrier
          const uint32_t drain_mbar_addr = s_pipe_mbar_addr + 8;
          mbarrier_try_wait(drain_mbar_addr, (bitfield >> 16) & 0x1);

          // guarantee all subsequent tcgen05.mma operations are ordered after all prior tcgen05.ld operations
          asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

          #pragma unroll
          for (int iter_k = 0; iter_k < CONFIG::S::GRID_K; iter_k++) {
            // wait on k tma mbarrier
            const uint32_t k_tma_mbar_addr = k_pipe_mbar_addr + (k_buf_idx * 16);
            mbarrier_try_wait(k_tma_mbar_addr, (bitfield >> 1) & 0x1);

            // issue s mma
            const uint32_t q_buf_addr = q_pipe_addr + (q_buf_idx * CONFIG::S::Q_PIPE_BUFFER_SIZE) + task_q_offset;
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
                :: "r"(s_pipe_addr), "l"(q_desc), "l"(k_desc), "r"(CONFIG::S::I_DESC), "r"(iter_k | iter_mma)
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
          const uint32_t compute_mbar_addr = s_pipe_mbar_addr;
          constexpr uint16_t cta_mask = 0x0003;
          asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;\n"
                      :: "r"(compute_mbar_addr), "h"(cta_mask) : "memory");

          // flip s drain phase
          bitfield ^= (0x1 << 16); 
        }

        // flip task parity
        bitfield ^= (0x1 << 2);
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
        const uint32_t task_start_m = task_id * CONFIG::O::TASK_HEIGHT;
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
              const uint64_t v_desc = make_tile_desc<CONFIG::LOAD_TMA_K>(v_buf_addr + v_stage_offset + (iter_mma * CONFIG::MMA_K * sizeof(__nv_bfloat16)));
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
    }
  } else if (warpgroup_id == 1) {
    // request registers
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(224));

    uint32_t cluster_id;
    asm volatile("mov.u32 %0, %%clusterid.x;\n" : "=r"(cluster_id));

    uint32_t cta_rank;
    asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(cta_rank));

    uint32_t lane_id;
    asm volatile("mov.u32 %0, %%laneid;\n" : "=r"(lane_id));

    const uint32_t softmax_warp_id = warp_id % 4;
    const uint32_t softmax_lane_id = (softmax_warp_id * WARP_SIZE) + lane_id;

    const uint32_t num_tasks = g.T / CONFIG::O::TASK_HEIGHT;

    const uint32_t s_pipe_addr = __tmem_base_addr + CONFIG::S::S_PIPE_OFFSET + (((cta_rank * 128) + (softmax_warp_id * 32)) << 16);
    const uint32_t p_pipe_addr = __tmem_base_addr + CONFIG::O::P_PIPE_OFFSET + (((cta_rank * 128) + (softmax_warp_id * 32)) << 16);

    const uint32_t s_pipe_mbar_addr = __mbar_base_addr + CONFIG::S::S_PIPE_MBAR_OFFSET;
    const uint32_t p_pipe_mbar_addr = __mbar_base_addr + CONFIG::O::P_PIPE_MBAR_OFFSET;

    const uint32_t correction_payload_empty_barrier = CONFIG::SOFTMAX::CORRECTION_PAYLOAD_EMPTY_BARRIER + softmax_warp_id;
    const uint32_t correction_payload_full_barrier = CONFIG::SOFTMAX::CORRECTION_PAYLOAD_FULL_BARRIER + softmax_warp_id;
    const uint32_t correction_payload_addr = __smem_base_addr + CONFIG::SOFTMAX::CORRECTION_PAYLOAD_PIPE_OFFSET + (softmax_lane_id * CONFIG::SOFTMAX::CORRECTION_PAYLOAD_PIPE_BUFFER_SIZE);
    const uint32_t store_payload_addr = __smem_base_addr + CONFIG::SOFTMAX::STORE_PAYLOAD_PIPE_OFFSET + (softmax_lane_id * CONFIG::SOFTMAX::STORE_PAYLOAD_PIPE_BUFFER_SIZE);

    uint32_t bitfield = 0xFFFF0000;

    for (int task_id = cluster_id; task_id < num_tasks; task_id += NUM_CLUSTERS) {
      const uint32_t task_start_m = task_id * CONFIG::O::TASK_HEIGHT;
      const uint32_t task_finish_m = task_start_m + CONFIG::O::TASK_HEIGHT;
      const uint32_t num_s_tiles = (task_finish_m + (CONFIG::S::BN - 1)) / CONFIG::S::BN;
      const uint32_t diagonal = task_start_m + (cta_rank * CONFIG::S::BM) + softmax_lane_id;

      // running max
      float max = -INFINITY;

      // running normalizer
      float l = 0.0f;

      for (int iter_s = 0; iter_s < num_s_tiles - 1; iter_s++) {
        // wait on s compute mbarrier
        const uint32_t compute_mbar_addr = s_pipe_mbar_addr;
        mbarrier_try_wait(compute_mbar_addr, bitfield & 0x1);

        uint32_t s_bf16[2][CONFIG::S::BN >> 2];
        // first p tile (alive)
        {
          // tmem -> rmem
          float s[CONFIG::S::BN >> 1];
          asm volatile("tcgen05.ld.sync.aligned.32x32b.x64.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, [%64];\n"
                          : "=f"(s[0]),   "=f"(s[1]),   "=f"(s[2]),   "=f"(s[3]),
                            "=f"(s[4]),   "=f"(s[5]),   "=f"(s[6]),   "=f"(s[7]),
                            "=f"(s[8]),   "=f"(s[9]),   "=f"(s[10]),  "=f"(s[11]),
                            "=f"(s[12]),  "=f"(s[13]),  "=f"(s[14]),  "=f"(s[15]),
                            "=f"(s[16]),  "=f"(s[17]),  "=f"(s[18]),  "=f"(s[19]),
                            "=f"(s[20]),  "=f"(s[21]),  "=f"(s[22]),  "=f"(s[23]),
                            "=f"(s[24]),  "=f"(s[25]),  "=f"(s[26]),  "=f"(s[27]),
                            "=f"(s[28]),  "=f"(s[29]),  "=f"(s[30]),  "=f"(s[31]),
                            "=f"(s[32]),  "=f"(s[33]),  "=f"(s[34]),  "=f"(s[35]),
                            "=f"(s[36]),  "=f"(s[37]),  "=f"(s[38]),  "=f"(s[39]),
                            "=f"(s[40]),  "=f"(s[41]),  "=f"(s[42]),  "=f"(s[43]),
                            "=f"(s[44]),  "=f"(s[45]),  "=f"(s[46]),  "=f"(s[47]),
                            "=f"(s[48]),  "=f"(s[49]),  "=f"(s[50]),  "=f"(s[51]),
                            "=f"(s[52]),  "=f"(s[53]),  "=f"(s[54]),  "=f"(s[55]),
                            "=f"(s[56]),  "=f"(s[57]),  "=f"(s[58]),  "=f"(s[59]),
                            "=f"(s[60]),  "=f"(s[61]),  "=f"(s[62]),  "=f"(s[63])
                          : "r"(s_pipe_addr));
          asm volatile("tcgen05.ld.sync.aligned.32x32b.x64.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, [%64];\n"
                          : "=f"(s[64]),  "=f"(s[65]),  "=f"(s[66]),  "=f"(s[67]),
                            "=f"(s[68]),  "=f"(s[69]),  "=f"(s[70]),  "=f"(s[71]),
                            "=f"(s[72]),  "=f"(s[73]),  "=f"(s[74]),  "=f"(s[75]),
                            "=f"(s[76]),  "=f"(s[77]),  "=f"(s[78]),  "=f"(s[79]),
                            "=f"(s[80]),  "=f"(s[81]),  "=f"(s[82]),  "=f"(s[83]),
                            "=f"(s[84]),  "=f"(s[85]),  "=f"(s[86]),  "=f"(s[87]),
                            "=f"(s[88]),  "=f"(s[89]),  "=f"(s[90]),  "=f"(s[91]),
                            "=f"(s[92]),  "=f"(s[93]),  "=f"(s[94]),  "=f"(s[95]),
                            "=f"(s[96]),  "=f"(s[97]),  "=f"(s[98]),  "=f"(s[99]),
                            "=f"(s[100]), "=f"(s[101]), "=f"(s[102]), "=f"(s[103]),
                            "=f"(s[104]), "=f"(s[105]), "=f"(s[106]), "=f"(s[107]),
                            "=f"(s[108]), "=f"(s[109]), "=f"(s[110]), "=f"(s[111]),
                            "=f"(s[112]), "=f"(s[113]), "=f"(s[114]), "=f"(s[115]),
                            "=f"(s[116]), "=f"(s[117]), "=f"(s[118]), "=f"(s[119]),
                            "=f"(s[120]), "=f"(s[121]), "=f"(s[122]), "=f"(s[123]),
                            "=f"(s[124]), "=f"(s[125]), "=f"(s[126]), "=f"(s[127])
                          : "r"(s_pipe_addr + (CONFIG::S::BN >> 2)));
          // asm volatile("tcgen05.ld.sync.aligned.32x32b.x128.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111, %112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127}, [%128];\n"
          //             : "=f"(s[0]),   "=f"(s[1]),   "=f"(s[2]),   "=f"(s[3]),
          //               "=f"(s[4]),   "=f"(s[5]),   "=f"(s[6]),   "=f"(s[7]),
          //               "=f"(s[8]),   "=f"(s[9]),   "=f"(s[10]),  "=f"(s[11]),
          //               "=f"(s[12]),  "=f"(s[13]),  "=f"(s[14]),  "=f"(s[15]),
          //               "=f"(s[16]),  "=f"(s[17]),  "=f"(s[18]),  "=f"(s[19]),
          //               "=f"(s[20]),  "=f"(s[21]),  "=f"(s[22]),  "=f"(s[23]),
          //               "=f"(s[24]),  "=f"(s[25]),  "=f"(s[26]),  "=f"(s[27]),
          //               "=f"(s[28]),  "=f"(s[29]),  "=f"(s[30]),  "=f"(s[31]),
          //               "=f"(s[32]),  "=f"(s[33]),  "=f"(s[34]),  "=f"(s[35]),
          //               "=f"(s[36]),  "=f"(s[37]),  "=f"(s[38]),  "=f"(s[39]),
          //               "=f"(s[40]),  "=f"(s[41]),  "=f"(s[42]),  "=f"(s[43]),
          //               "=f"(s[44]),  "=f"(s[45]),  "=f"(s[46]),  "=f"(s[47]),
          //               "=f"(s[48]),  "=f"(s[49]),  "=f"(s[50]),  "=f"(s[51]),
          //               "=f"(s[52]),  "=f"(s[53]),  "=f"(s[54]),  "=f"(s[55]),
          //               "=f"(s[56]),  "=f"(s[57]),  "=f"(s[58]),  "=f"(s[59]),
          //               "=f"(s[60]),  "=f"(s[61]),  "=f"(s[62]),  "=f"(s[63]),
          //               "=f"(s[64]),  "=f"(s[65]),  "=f"(s[66]),  "=f"(s[67]),
          //               "=f"(s[68]),  "=f"(s[69]),  "=f"(s[70]),  "=f"(s[71]),
          //               "=f"(s[72]),  "=f"(s[73]),  "=f"(s[74]),  "=f"(s[75]),
          //               "=f"(s[76]),  "=f"(s[77]),  "=f"(s[78]),  "=f"(s[79]),
          //               "=f"(s[80]),  "=f"(s[81]),  "=f"(s[82]),  "=f"(s[83]),
          //               "=f"(s[84]),  "=f"(s[85]),  "=f"(s[86]),  "=f"(s[87]),
          //               "=f"(s[88]),  "=f"(s[89]),  "=f"(s[90]),  "=f"(s[91]),
          //               "=f"(s[92]),  "=f"(s[93]),  "=f"(s[94]),  "=f"(s[95]),
          //               "=f"(s[96]),  "=f"(s[97]),  "=f"(s[98]),  "=f"(s[99]),
          //               "=f"(s[100]), "=f"(s[101]), "=f"(s[102]), "=f"(s[103]),
          //               "=f"(s[104]), "=f"(s[105]), "=f"(s[106]), "=f"(s[107]),
          //               "=f"(s[108]), "=f"(s[109]), "=f"(s[110]), "=f"(s[111]),
          //               "=f"(s[112]), "=f"(s[113]), "=f"(s[114]), "=f"(s[115]),
          //               "=f"(s[116]), "=f"(s[117]), "=f"(s[118]), "=f"(s[119]),
          //               "=f"(s[120]), "=f"(s[121]), "=f"(s[122]), "=f"(s[123]),
          //               "=f"(s[124]), "=f"(s[125]), "=f"(s[126]), "=f"(s[127])
          //             : "r"(s_pipe_addr));

          // guarantee tcgen05.ld operation has been executed
          asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");

          // compute row max
          float new_max = -INFINITY;
          #pragma unroll
          for (int i = 0; i < CONFIG::S::BN >> 1; i++) {
            new_max = fmaxf(new_max, s[i]);
          }

          // conditional rescale
          new_max *= CONFIG::SOFTMAX::LAMBDA;
          const bool rescale = new_max - max > CONFIG::SOFTMAX::RESCALE_THRESHOLD;

          // update active max
          const float old_max = max;
          max = rescale ? new_max : max;

          // compute rescale factor
          const float rescale_factor = ex2_mufu(old_max - max);

          // wait on warp softmax-correction payload empty barrier
          asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(correction_payload_empty_barrier), "r"(2 * WARP_SIZE) : "memory");

          // store correction payload
          asm volatile("st.shared::cta.b32 [%0], %1;\n" :: "r"(correction_payload_addr), "f"(rescale_factor) : "memory");

          // arrive on warp softmax-correction payload full barrier
          asm volatile("barrier.cta.arrive %0, %1;\n" :: "r"(correction_payload_full_barrier), "r"(2 * WARP_SIZE) : "memory");

          // exponentiate via mufu
          #pragma unroll
          for (int i = 0; i < CONFIG::SOFTMAX::COUNTS::FULL::MUFU; i++) {
            s[i] = ex2_mufu(__fmaf_rn(CONFIG::SOFTMAX::LAMBDA, s[i], -max));
          }

          // exponentiate via polynomial approximation
          #pragma unroll
          for (int i = 0; i < CONFIG::SOFTMAX::COUNTS::FULL::POLYNOMIAL; i++) {
            s[CONFIG::SOFTMAX::COUNTS::FULL::MUFU + i] =
              ex2_polynomial(__fmaf_rn(CONFIG::SOFTMAX::LAMBDA, s[CONFIG::SOFTMAX::COUNTS::FULL::MUFU + i], -max));
          }

          // compute row sum
          float new_l = 0.0f;
          #pragma unroll
          for (int i = 0; i < CONFIG::S::BN >> 1; i++) {
            new_l += s[i];
          }

          // update l
          l = __fmaf_rn(l, rescale_factor, new_l);

          // f32 -> bf16
          #pragma unroll
          for (int iter_pack = 0; iter_pack < CONFIG::S::BN >> 2; iter_pack++) {
            nv_bfloat162 packed = __float22bfloat162_rn({s[iter_pack * 2], s[iter_pack * 2 + 1]});
            s_bf16[0][iter_pack] = *reinterpret_cast<uint32_t*>(&packed);
          }
        }

        // second p tile (alive)
        {
          // tmem -> rmem
          float s[CONFIG::S::BN >> 1];
          asm volatile("tcgen05.ld.sync.aligned.32x32b.x64.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, [%64];\n"
                          : "=f"(s[0]),   "=f"(s[1]),   "=f"(s[2]),   "=f"(s[3]),
                            "=f"(s[4]),   "=f"(s[5]),   "=f"(s[6]),   "=f"(s[7]),
                            "=f"(s[8]),   "=f"(s[9]),   "=f"(s[10]),  "=f"(s[11]),
                            "=f"(s[12]),  "=f"(s[13]),  "=f"(s[14]),  "=f"(s[15]),
                            "=f"(s[16]),  "=f"(s[17]),  "=f"(s[18]),  "=f"(s[19]),
                            "=f"(s[20]),  "=f"(s[21]),  "=f"(s[22]),  "=f"(s[23]),
                            "=f"(s[24]),  "=f"(s[25]),  "=f"(s[26]),  "=f"(s[27]),
                            "=f"(s[28]),  "=f"(s[29]),  "=f"(s[30]),  "=f"(s[31]),
                            "=f"(s[32]),  "=f"(s[33]),  "=f"(s[34]),  "=f"(s[35]),
                            "=f"(s[36]),  "=f"(s[37]),  "=f"(s[38]),  "=f"(s[39]),
                            "=f"(s[40]),  "=f"(s[41]),  "=f"(s[42]),  "=f"(s[43]),
                            "=f"(s[44]),  "=f"(s[45]),  "=f"(s[46]),  "=f"(s[47]),
                            "=f"(s[48]),  "=f"(s[49]),  "=f"(s[50]),  "=f"(s[51]),
                            "=f"(s[52]),  "=f"(s[53]),  "=f"(s[54]),  "=f"(s[55]),
                            "=f"(s[56]),  "=f"(s[57]),  "=f"(s[58]),  "=f"(s[59]),
                            "=f"(s[60]),  "=f"(s[61]),  "=f"(s[62]),  "=f"(s[63])
                          : "r"(s_pipe_addr + (CONFIG::S::BN >> 1)));
          asm volatile("tcgen05.ld.sync.aligned.32x32b.x64.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, [%64];\n"
                          : "=f"(s[64]),  "=f"(s[65]),  "=f"(s[66]),  "=f"(s[67]),
                            "=f"(s[68]),  "=f"(s[69]),  "=f"(s[70]),  "=f"(s[71]),
                            "=f"(s[72]),  "=f"(s[73]),  "=f"(s[74]),  "=f"(s[75]),
                            "=f"(s[76]),  "=f"(s[77]),  "=f"(s[78]),  "=f"(s[79]),
                            "=f"(s[80]),  "=f"(s[81]),  "=f"(s[82]),  "=f"(s[83]),
                            "=f"(s[84]),  "=f"(s[85]),  "=f"(s[86]),  "=f"(s[87]),
                            "=f"(s[88]),  "=f"(s[89]),  "=f"(s[90]),  "=f"(s[91]),
                            "=f"(s[92]),  "=f"(s[93]),  "=f"(s[94]),  "=f"(s[95]),
                            "=f"(s[96]),  "=f"(s[97]),  "=f"(s[98]),  "=f"(s[99]),
                            "=f"(s[100]), "=f"(s[101]), "=f"(s[102]), "=f"(s[103]),
                            "=f"(s[104]), "=f"(s[105]), "=f"(s[106]), "=f"(s[107]),
                            "=f"(s[108]), "=f"(s[109]), "=f"(s[110]), "=f"(s[111]),
                            "=f"(s[112]), "=f"(s[113]), "=f"(s[114]), "=f"(s[115]),
                            "=f"(s[116]), "=f"(s[117]), "=f"(s[118]), "=f"(s[119]),
                            "=f"(s[120]), "=f"(s[121]), "=f"(s[122]), "=f"(s[123]),
                            "=f"(s[124]), "=f"(s[125]), "=f"(s[126]), "=f"(s[127])
                          : "r"(s_pipe_addr + (CONFIG::S::BN >> 1) + (CONFIG::S::BN >> 2)));
          // asm volatile("tcgen05.ld.sync.aligned.32x32b.x128.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111, %112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127}, [%128];\n"
          //             : "=f"(s[0]),   "=f"(s[1]),   "=f"(s[2]),   "=f"(s[3]),
          //               "=f"(s[4]),   "=f"(s[5]),   "=f"(s[6]),   "=f"(s[7]),
          //               "=f"(s[8]),   "=f"(s[9]),   "=f"(s[10]),  "=f"(s[11]),
          //               "=f"(s[12]),  "=f"(s[13]),  "=f"(s[14]),  "=f"(s[15]),
          //               "=f"(s[16]),  "=f"(s[17]),  "=f"(s[18]),  "=f"(s[19]),
          //               "=f"(s[20]),  "=f"(s[21]),  "=f"(s[22]),  "=f"(s[23]),
          //               "=f"(s[24]),  "=f"(s[25]),  "=f"(s[26]),  "=f"(s[27]),
          //               "=f"(s[28]),  "=f"(s[29]),  "=f"(s[30]),  "=f"(s[31]),
          //               "=f"(s[32]),  "=f"(s[33]),  "=f"(s[34]),  "=f"(s[35]),
          //               "=f"(s[36]),  "=f"(s[37]),  "=f"(s[38]),  "=f"(s[39]),
          //               "=f"(s[40]),  "=f"(s[41]),  "=f"(s[42]),  "=f"(s[43]),
          //               "=f"(s[44]),  "=f"(s[45]),  "=f"(s[46]),  "=f"(s[47]),
          //               "=f"(s[48]),  "=f"(s[49]),  "=f"(s[50]),  "=f"(s[51]),
          //               "=f"(s[52]),  "=f"(s[53]),  "=f"(s[54]),  "=f"(s[55]),
          //               "=f"(s[56]),  "=f"(s[57]),  "=f"(s[58]),  "=f"(s[59]),
          //               "=f"(s[60]),  "=f"(s[61]),  "=f"(s[62]),  "=f"(s[63]),
          //               "=f"(s[64]),  "=f"(s[65]),  "=f"(s[66]),  "=f"(s[67]),
          //               "=f"(s[68]),  "=f"(s[69]),  "=f"(s[70]),  "=f"(s[71]),
          //               "=f"(s[72]),  "=f"(s[73]),  "=f"(s[74]),  "=f"(s[75]),
          //               "=f"(s[76]),  "=f"(s[77]),  "=f"(s[78]),  "=f"(s[79]),
          //               "=f"(s[80]),  "=f"(s[81]),  "=f"(s[82]),  "=f"(s[83]),
          //               "=f"(s[84]),  "=f"(s[85]),  "=f"(s[86]),  "=f"(s[87]),
          //               "=f"(s[88]),  "=f"(s[89]),  "=f"(s[90]),  "=f"(s[91]),
          //               "=f"(s[92]),  "=f"(s[93]),  "=f"(s[94]),  "=f"(s[95]),
          //               "=f"(s[96]),  "=f"(s[97]),  "=f"(s[98]),  "=f"(s[99]),
          //               "=f"(s[100]), "=f"(s[101]), "=f"(s[102]), "=f"(s[103]),
          //               "=f"(s[104]), "=f"(s[105]), "=f"(s[106]), "=f"(s[107]),
          //               "=f"(s[108]), "=f"(s[109]), "=f"(s[110]), "=f"(s[111]),
          //               "=f"(s[112]), "=f"(s[113]), "=f"(s[114]), "=f"(s[115]),
          //               "=f"(s[116]), "=f"(s[117]), "=f"(s[118]), "=f"(s[119]),
          //               "=f"(s[120]), "=f"(s[121]), "=f"(s[122]), "=f"(s[123]),
          //               "=f"(s[124]), "=f"(s[125]), "=f"(s[126]), "=f"(s[127])
          //             : "r"(s_pipe_addr + (CONFIG::S::BN >> 1)));
          
          // guarantee tcgen05.ld operation has been executed
          asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");

          // guarantee all (warp) prior tcgen05.ld operations are ordered before all subsequent tcgen05.mma operations
          asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");

          // guarantee all (warpgroup) prior tcgen05.ld operations have been executed and that s tmem buffer is empty
          asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(CONFIG::SOFTMAX::EMPTY_BARRIER), "n"(WARPGROUP_SIZE) : "memory");

          // cta 0 and cta 1 execute mbarrier arrive operation on cta 0 s drain mbarrier
          if (softmax_warp_id == 0 && elect_thread()) {
            const uint32_t drain_mbar_addr = (compute_mbar_addr + 8) & 0xFEFFFFFF;
            asm volatile("mbarrier.arrive.relaxed.cta.shared::cluster.b64 _, [%0];\n" :: "r"(drain_mbar_addr) : "memory");
          }

          // rmem -> tmem
          {
            // wait on p mma mbarrier
            const uint32_t p_mma_mbar_addr = p_pipe_mbar_addr + 8;
            mbarrier_try_wait(p_mma_mbar_addr, (bitfield >> 16) & 0x1);

            asm volatile("tcgen05.st.sync.aligned.32x32b.x64.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64};\n"
                        :: "r"(p_pipe_addr),
                           "r"(s_bf16[0][0]),  "r"(s_bf16[0][1]),  "r"(s_bf16[0][2]),  "r"(s_bf16[0][3]),
                           "r"(s_bf16[0][4]),  "r"(s_bf16[0][5]),  "r"(s_bf16[0][6]),  "r"(s_bf16[0][7]),
                           "r"(s_bf16[0][8]),  "r"(s_bf16[0][9]),  "r"(s_bf16[0][10]), "r"(s_bf16[0][11]),
                           "r"(s_bf16[0][12]), "r"(s_bf16[0][13]), "r"(s_bf16[0][14]), "r"(s_bf16[0][15]),
                           "r"(s_bf16[0][16]), "r"(s_bf16[0][17]), "r"(s_bf16[0][18]), "r"(s_bf16[0][19]),
                           "r"(s_bf16[0][20]), "r"(s_bf16[0][21]), "r"(s_bf16[0][22]), "r"(s_bf16[0][23]),
                           "r"(s_bf16[0][24]), "r"(s_bf16[0][25]), "r"(s_bf16[0][26]), "r"(s_bf16[0][27]),
                           "r"(s_bf16[0][28]), "r"(s_bf16[0][29]), "r"(s_bf16[0][30]), "r"(s_bf16[0][31]),
                           "r"(s_bf16[0][32]), "r"(s_bf16[0][33]), "r"(s_bf16[0][34]), "r"(s_bf16[0][35]),
                           "r"(s_bf16[0][36]), "r"(s_bf16[0][37]), "r"(s_bf16[0][38]), "r"(s_bf16[0][39]),
                           "r"(s_bf16[0][40]), "r"(s_bf16[0][41]), "r"(s_bf16[0][42]), "r"(s_bf16[0][43]),
                           "r"(s_bf16[0][44]), "r"(s_bf16[0][45]), "r"(s_bf16[0][46]), "r"(s_bf16[0][47]),
                           "r"(s_bf16[0][48]), "r"(s_bf16[0][49]), "r"(s_bf16[0][50]), "r"(s_bf16[0][51]),
                           "r"(s_bf16[0][52]), "r"(s_bf16[0][53]), "r"(s_bf16[0][54]), "r"(s_bf16[0][55]),
                           "r"(s_bf16[0][56]), "r"(s_bf16[0][57]), "r"(s_bf16[0][58]), "r"(s_bf16[0][59]),
                           "r"(s_bf16[0][60]), "r"(s_bf16[0][61]), "r"(s_bf16[0][62]), "r"(s_bf16[0][63]));

            // guarantee tcgen05.st operation has been executed
            asm volatile("tcgen05.wait::st.sync.aligned;\n" ::: "memory");

            // guarantee all (warp) prior tcgen05.st operations are ordered before all subsequent tcgen05.mma operations
            asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");

            // guarantee all (warpgroup) prior tcgen05.st operations have been executed and that p tmem buffer is full
            asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(CONFIG::SOFTMAX::FULL_BARRIER), "n"(WARPGROUP_SIZE) : "memory");

            // cta 0 and cta 1 execute mbarrier arrive operation on cta 0 p softmax mbarrier
            if (softmax_warp_id == 0 && elect_thread()) {
              const uint32_t p_softmax_mbar_addr = p_pipe_mbar_addr & 0xFEFFFFFF;
              asm volatile("mbarrier.arrive.relaxed.cta.shared::cluster.b64 _, [%0];\n" :: "r"(p_softmax_mbar_addr) : "memory");
            }
          }

          // compute row max
          float new_max = -INFINITY;
          #pragma unroll
          for (int i = 0; i < CONFIG::S::BN >> 1; i++) {
            new_max = fmaxf(new_max, s[i]);
          }

          // conditional rescale
          new_max *= CONFIG::SOFTMAX::LAMBDA;
          const bool rescale = new_max - max > CONFIG::SOFTMAX::RESCALE_THRESHOLD;

          // update active max
          const float old_max = max;
          max = rescale ? new_max : max;

          // compute rescale factor
          const float rescale_factor = ex2_mufu(old_max - max);

          // wait on warp softmax-correction payload empty barrier
          asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(correction_payload_empty_barrier), "r"(2 * WARP_SIZE) : "memory");

          // store correction payload
          asm volatile("st.shared::cta.b32 [%0], %1;\n" :: "r"(correction_payload_addr), "f"(rescale_factor) : "memory");

          // arrive on warp softmax-correction payload full barrier
          asm volatile("barrier.cta.arrive %0, %1;\n" :: "r"(correction_payload_full_barrier), "r"(2 * WARP_SIZE) : "memory");

          // exponentiate via mufu
          #pragma unroll
          for (int i = 0; i < CONFIG::SOFTMAX::COUNTS::FULL::MUFU; i++) {
            s[i] = ex2_mufu(__fmaf_rn(CONFIG::SOFTMAX::LAMBDA, s[i], -max));
          }

          // exponentiate via polynomial approximation
          #pragma unroll
          for (int i = 0; i < CONFIG::SOFTMAX::COUNTS::FULL::POLYNOMIAL; i++) {
            s[CONFIG::SOFTMAX::COUNTS::FULL::MUFU + i]
              = ex2_polynomial(__fmaf_rn(CONFIG::SOFTMAX::LAMBDA, s[CONFIG::SOFTMAX::COUNTS::FULL::MUFU + i], -max));
          }

          // compute row sum
          float new_l = 0.0f;
          #pragma unroll
          for (int i = 0; i < CONFIG::S::BN >> 1; i++) {
            new_l += s[i];
          }

          // update l
          l = __fmaf_rn(l, rescale_factor, new_l);

          // f32 -> bf16
          #pragma unroll
          for (int iter_pack = 0; iter_pack < CONFIG::S::BN >> 2; iter_pack++) {
            nv_bfloat162 packed = __float22bfloat162_rn({s[iter_pack * 2], s[iter_pack * 2 + 1]});
            s_bf16[1][iter_pack] = *reinterpret_cast<uint32_t*>(&packed);
          }

          // rmem -> tmem
          // wait on p mma mbarrier
          const uint32_t p_mma_mbar_addr = p_pipe_mbar_addr + 16 + 8;
          mbarrier_try_wait(p_mma_mbar_addr, (bitfield >> 16) & 0x1);

          asm volatile("tcgen05.st.sync.aligned.32x32b.x64.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64};\n"
                      :: "r"(p_pipe_addr + CONFIG::O::P_PIPE_BUFFER_WIDTH),
                         "r"(s_bf16[1][0]),  "r"(s_bf16[1][1]),  "r"(s_bf16[1][2]),  "r"(s_bf16[1][3]),
                         "r"(s_bf16[1][4]),  "r"(s_bf16[1][5]),  "r"(s_bf16[1][6]),  "r"(s_bf16[1][7]),
                         "r"(s_bf16[1][8]),  "r"(s_bf16[1][9]),  "r"(s_bf16[1][10]), "r"(s_bf16[1][11]),
                         "r"(s_bf16[1][12]), "r"(s_bf16[1][13]), "r"(s_bf16[1][14]), "r"(s_bf16[1][15]),
                         "r"(s_bf16[1][16]), "r"(s_bf16[1][17]), "r"(s_bf16[1][18]), "r"(s_bf16[1][19]),
                         "r"(s_bf16[1][20]), "r"(s_bf16[1][21]), "r"(s_bf16[1][22]), "r"(s_bf16[1][23]),
                         "r"(s_bf16[1][24]), "r"(s_bf16[1][25]), "r"(s_bf16[1][26]), "r"(s_bf16[1][27]),
                         "r"(s_bf16[1][28]), "r"(s_bf16[1][29]), "r"(s_bf16[1][30]), "r"(s_bf16[1][31]),
                         "r"(s_bf16[1][32]), "r"(s_bf16[1][33]), "r"(s_bf16[1][34]), "r"(s_bf16[1][35]),
                         "r"(s_bf16[1][36]), "r"(s_bf16[1][37]), "r"(s_bf16[1][38]), "r"(s_bf16[1][39]),
                         "r"(s_bf16[1][40]), "r"(s_bf16[1][41]), "r"(s_bf16[1][42]), "r"(s_bf16[1][43]),
                         "r"(s_bf16[1][44]), "r"(s_bf16[1][45]), "r"(s_bf16[1][46]), "r"(s_bf16[1][47]),
                         "r"(s_bf16[1][48]), "r"(s_bf16[1][49]), "r"(s_bf16[1][50]), "r"(s_bf16[1][51]),
                         "r"(s_bf16[1][52]), "r"(s_bf16[1][53]), "r"(s_bf16[1][54]), "r"(s_bf16[1][55]),
                         "r"(s_bf16[1][56]), "r"(s_bf16[1][57]), "r"(s_bf16[1][58]), "r"(s_bf16[1][59]),
                         "r"(s_bf16[1][60]), "r"(s_bf16[1][61]), "r"(s_bf16[1][62]), "r"(s_bf16[1][63]));

          // guarantee tcgen05.st operation has been executed
          asm volatile("tcgen05.wait::st.sync.aligned;\n" ::: "memory");

          // guarantee all (warp) prior tcgen05.st operations are ordered before all subsequent tcgen05.mma operations
          asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");

          // guarantee all (warpgroup) prior tcgen05.st operations have been executed and that p tmem buffer is full
          asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(CONFIG::SOFTMAX::FULL_BARRIER), "n"(WARPGROUP_SIZE) : "memory");

          // cta 0 and cta 1 execute mbarrier arrive operation on cta 0 p softmax mbarrier
          if (softmax_warp_id == 0 && elect_thread()) {
            const uint32_t p_softmax_mbar_addr = (p_pipe_mbar_addr + 16) & 0xFEFFFFFF;
            asm volatile("mbarrier.arrive.relaxed.cta.shared::cluster.b64 _, [%0];\n" :: "r"(p_softmax_mbar_addr) : "memory");
          }
        }

        // flip p mma phase
        bitfield ^= (0x1 << 16);

        // flip s compute phase
        bitfield ^= 0x1;
      }

      // unroll final s tile
      {
        // wait on s compute mbarrier
        const uint32_t compute_mbar_addr = s_pipe_mbar_addr;
        mbarrier_try_wait(compute_mbar_addr, bitfield & 0x1);

        if (cta_rank == 0) {
          // starting n position
          const uint32_t offset_n = (num_s_tiles - 1) * CONFIG::S::BN;

          // first p tile (diagonal)
          {
            uint32_t s_bf16[CONFIG::S::BN >> 2] = {0};

            if (softmax_warp_id == 0) {
              // tmem -> rmem
              float s[CONFIG::S::BN >> 3];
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

              // guarantee all (warp) prior tcgen05.ld operations are ordered before all subsequent tcgen05.mma operations
              asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");

              // guarantee all (warpgroup) prior tcgen05.ld operations have been executed and that s tmem buffer is empty
              asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(CONFIG::SOFTMAX::EMPTY_BARRIER), "n"(WARPGROUP_SIZE) : "memory");

              // cta 0 and cta 1 execute mbarrier arrive operation on cta 0 s drain mbarrier
              if (elect_thread()) {
                const uint32_t drain_mbar_addr = (compute_mbar_addr + 8) & 0xFEFFFFFF;
                asm volatile("mbarrier.arrive.relaxed.cta.shared::cluster.b64 _, [%0];\n" :: "r"(drain_mbar_addr) : "memory");
              }

              // compute new max
              float new_max = -INFINITY;
              #pragma unroll
              for (int i = 0; i < CONFIG::S::BN >> 3; i++) {
                if (offset_n + i <= diagonal) {
                  new_max = fmaxf(new_max, s[i]);
                }
              }

              // conditional rescale
              new_max *= CONFIG::SOFTMAX::LAMBDA;
              const bool rescale = new_max - max > CONFIG::SOFTMAX::RESCALE_THRESHOLD;

              // update active max
              const float old_max = max;
              max = rescale ? new_max : max;

              // compute rescale factor
              const float rescale_factor = ex2_mufu(old_max - max);

              // wait on warp softmax-correction payload empty barrier
              asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(correction_payload_empty_barrier), "r"(2 * WARP_SIZE) : "memory");

              // store correction payload
              asm volatile("st.shared::cta.b32 [%0], %1;\n" :: "r"(correction_payload_addr), "f"(rescale_factor) : "memory");

              // arrive on warp softmax-correction payload full barrier
              asm volatile("barrier.cta.arrive %0, %1;\n" :: "r"(correction_payload_full_barrier), "r"(2 * WARP_SIZE) : "memory");

              // exponentiate via mufu
              #pragma unroll
              for (int i = 0; i < CONFIG::SOFTMAX::COUNTS::QUARTER::MUFU; i++) {
                s[i] = ex2_mufu(__fmaf_rn(CONFIG::SOFTMAX::LAMBDA, s[i], -max));
              }

              // exponentiate via polynomial approximation
              #pragma unroll
              for (int i = 0; i < CONFIG::SOFTMAX::COUNTS::QUARTER::POLYNOMIAL; i++) {
                s[CONFIG::SOFTMAX::COUNTS::QUARTER::MUFU + i] =
                  ex2_polynomial(__fmaf_rn(CONFIG::SOFTMAX::LAMBDA, s[CONFIG::SOFTMAX::COUNTS::QUARTER::MUFU + i], -max));
              }

              // apply causal mask
              #pragma unroll
              for (int i = 0; i < CONFIG::S::BN >> 3; i++) {
                if (offset_n + i > diagonal) {
                  s[i] = 0.0f;
                }
              }

              // compute row sum
              float new_l = 0.0f;
              #pragma unroll
              for (int i = 0; i < CONFIG::S::BN >> 3; i++) {
                new_l += s[i];
              }

              // update l
              l = __fmaf_rn(l, rescale_factor, new_l);

              // f32 -> bf16
              #pragma unroll
              for (int iter_pack = 0; iter_pack < CONFIG::S::BN >> 4; iter_pack++) {
                nv_bfloat162 packed = __float22bfloat162_rn({s[iter_pack * 2], s[iter_pack * 2 + 1]});
                s_bf16[iter_pack] = *reinterpret_cast<uint32_t*>(&packed);
              }
            } else if (softmax_warp_id == 1) {
              // tmem -> rmem
              float s1[CONFIG::S::BN >> 3];
              float s2[CONFIG::S::BN >> 3];
              asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];\n"
                          : "=f"(s1[0]),   "=f"(s1[1]),   "=f"(s1[2]),   "=f"(s1[3]),
                            "=f"(s1[4]),   "=f"(s1[5]),   "=f"(s1[6]),   "=f"(s1[7]),
                            "=f"(s1[8]),   "=f"(s1[9]),   "=f"(s1[10]),  "=f"(s1[11]),
                            "=f"(s1[12]),  "=f"(s1[13]),  "=f"(s1[14]),  "=f"(s1[15]),
                            "=f"(s1[16]),  "=f"(s1[17]),  "=f"(s1[18]),  "=f"(s1[19]),
                            "=f"(s1[20]),  "=f"(s1[21]),  "=f"(s1[22]),  "=f"(s1[23]),
                            "=f"(s1[24]),  "=f"(s1[25]),  "=f"(s1[26]),  "=f"(s1[27]),
                            "=f"(s1[28]),  "=f"(s1[29]),  "=f"(s1[30]),  "=f"(s1[31])
                          : "r"(s_pipe_addr));
              asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];\n"
                          : "=f"(s2[0]),   "=f"(s2[1]),   "=f"(s2[2]),   "=f"(s2[3]),
                            "=f"(s2[4]),   "=f"(s2[5]),   "=f"(s2[6]),   "=f"(s2[7]),
                            "=f"(s2[8]),   "=f"(s2[9]),   "=f"(s2[10]),  "=f"(s2[11]),
                            "=f"(s2[12]),  "=f"(s2[13]),  "=f"(s2[14]),  "=f"(s2[15]),
                            "=f"(s2[16]),  "=f"(s2[17]),  "=f"(s2[18]),  "=f"(s2[19]),
                            "=f"(s2[20]),  "=f"(s2[21]),  "=f"(s2[22]),  "=f"(s2[23]),
                            "=f"(s2[24]),  "=f"(s2[25]),  "=f"(s2[26]),  "=f"(s2[27]),
                            "=f"(s2[28]),  "=f"(s2[29]),  "=f"(s2[30]),  "=f"(s2[31])
                          : "r"(s_pipe_addr + (CONFIG::S::BN >> 3)));

              // guarantee tcgen05.ld operations have been executed
              asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");

              // guarantee all (warp) prior tcgen05.ld operations are ordered before all subsequent tcgen05.mma operations
              asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");

              // arrive on warpgroup s tmem buffer empty barrier
              asm volatile("barrier.cta.arrive %0, %1;\n" :: "r"(CONFIG::SOFTMAX::EMPTY_BARRIER), "n"(WARPGROUP_SIZE) : "memory");

              // compute row max
              float new_max = -INFINITY;
              #pragma unroll
              for (int i = 0; i < CONFIG::S::BN >> 3; i++) {
                new_max = fmaxf(new_max, s1[i]);
              }
              #pragma unroll
              for (int i = 0; i < CONFIG::S::BN >> 3; i++) {
                if (offset_n + (CONFIG::S::BN >> 3) + i <= diagonal) {
                  new_max = fmaxf(new_max, s2[i]);
                }
              }

              // conditional rescale
              new_max *= CONFIG::SOFTMAX::LAMBDA;
              const bool rescale = new_max - max > CONFIG::SOFTMAX::RESCALE_THRESHOLD;

              // update active max
              const float old_max = max;
              max = rescale ? new_max : max;

              // compute rescale factor
              const float rescale_factor = ex2_mufu(old_max - max);

              // wait on warp softmax-correction payload empty barrier
              asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(correction_payload_empty_barrier), "r"(2 * WARP_SIZE) : "memory");

              // store correction payload
              asm volatile("st.shared::cta.b32 [%0], %1;\n" :: "r"(correction_payload_addr), "f"(rescale_factor) : "memory");

              // arrive on warp softmax-correction payload full barrier
              asm volatile("barrier.cta.arrive %0, %1;\n" :: "r"(correction_payload_full_barrier), "r"(2 * WARP_SIZE) : "memory");

              // exponentiate via mufu
              #pragma unroll
              for (int i = 0; i < CONFIG::SOFTMAX::COUNTS::QUARTER::MUFU; i++) {
                s1[i] = ex2_mufu(__fmaf_rn(CONFIG::SOFTMAX::LAMBDA, s1[i], -max));
                s2[i] = ex2_mufu(__fmaf_rn(CONFIG::SOFTMAX::LAMBDA, s2[i], -max));
              }

              // exponentiate via polynomial approximation
              #pragma unroll
              for (int i = 0; i < CONFIG::SOFTMAX::COUNTS::QUARTER::POLYNOMIAL; i++) {
                s1[CONFIG::SOFTMAX::COUNTS::QUARTER::MUFU + i] =
                  ex2_polynomial(__fmaf_rn(CONFIG::SOFTMAX::LAMBDA, s1[CONFIG::SOFTMAX::COUNTS::QUARTER::MUFU + i], -max));
                s2[CONFIG::SOFTMAX::COUNTS::QUARTER::MUFU + i] =
                  ex2_polynomial(__fmaf_rn(CONFIG::SOFTMAX::LAMBDA, s2[CONFIG::SOFTMAX::COUNTS::QUARTER::MUFU + i], -max));
              }

              // apply causal mask
              #pragma unroll
              for (int i = 0; i < CONFIG::S::BN >> 3; i++) {
                if (offset_n + (CONFIG::S::BN >> 3) + i > diagonal) {
                  s2[i] = 0.0f;
                }
              }

              // compute row sum
              float new_l = 0.0f;
              #pragma unroll
              for (int i = 0; i < CONFIG::S::BN >> 3; i++) {
                new_l += s1[i];
                new_l += s2[i];
              }

              // update l
              l = __fmaf_rn(l, rescale_factor, new_l);

              // f32 -> bf16
              #pragma unroll
              for (int iter_pack = 0; iter_pack < CONFIG::S::BN >> 4; iter_pack++) {
                nv_bfloat162 packed = __float22bfloat162_rn({s1[iter_pack * 2], s1[iter_pack * 2 + 1]});
                s_bf16[iter_pack] = *reinterpret_cast<uint32_t*>(&packed);
              }
              #pragma unroll
              for (int iter_pack = 0; iter_pack < CONFIG::S::BN >> 4; iter_pack++) {
                nv_bfloat162 packed = __float22bfloat162_rn({s2[iter_pack * 2], s2[iter_pack * 2 + 1]});
                s_bf16[iter_pack + (CONFIG::S::BN >> 4)] = *reinterpret_cast<uint32_t*>(&packed);
              }
            } else if (softmax_warp_id == 2) {
              // tmem -> rmem
              float s1[CONFIG::S::BN >> 2];
              float s2[CONFIG::S::BN >> 3];
              asm volatile("tcgen05.ld.sync.aligned.32x32b.x64.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, [%64];\n"
                          : "=f"(s1[0]),   "=f"(s1[1]),   "=f"(s1[2]),   "=f"(s1[3]),
                            "=f"(s1[4]),   "=f"(s1[5]),   "=f"(s1[6]),   "=f"(s1[7]),
                            "=f"(s1[8]),   "=f"(s1[9]),   "=f"(s1[10]),  "=f"(s1[11]),
                            "=f"(s1[12]),  "=f"(s1[13]),  "=f"(s1[14]),  "=f"(s1[15]),
                            "=f"(s1[16]),  "=f"(s1[17]),  "=f"(s1[18]),  "=f"(s1[19]),
                            "=f"(s1[20]),  "=f"(s1[21]),  "=f"(s1[22]),  "=f"(s1[23]),
                            "=f"(s1[24]),  "=f"(s1[25]),  "=f"(s1[26]),  "=f"(s1[27]),
                            "=f"(s1[28]),  "=f"(s1[29]),  "=f"(s1[30]),  "=f"(s1[31]),
                            "=f"(s1[32]),  "=f"(s1[33]),  "=f"(s1[34]),  "=f"(s1[35]),
                            "=f"(s1[36]),  "=f"(s1[37]),  "=f"(s1[38]),  "=f"(s1[39]),
                            "=f"(s1[40]),  "=f"(s1[41]),  "=f"(s1[42]),  "=f"(s1[43]),
                            "=f"(s1[44]),  "=f"(s1[45]),  "=f"(s1[46]),  "=f"(s1[47]),
                            "=f"(s1[48]),  "=f"(s1[49]),  "=f"(s1[50]),  "=f"(s1[51]),
                            "=f"(s1[52]),  "=f"(s1[53]),  "=f"(s1[54]),  "=f"(s1[55]),
                            "=f"(s1[56]),  "=f"(s1[57]),  "=f"(s1[58]),  "=f"(s1[59]),
                            "=f"(s1[60]),  "=f"(s1[61]),  "=f"(s1[62]),  "=f"(s1[63])
                          : "r"(s_pipe_addr));
              asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];\n"
                          : "=f"(s2[0]),   "=f"(s2[1]),   "=f"(s2[2]),   "=f"(s2[3]),
                            "=f"(s2[4]),   "=f"(s2[5]),   "=f"(s2[6]),   "=f"(s2[7]),
                            "=f"(s2[8]),   "=f"(s2[9]),   "=f"(s2[10]),  "=f"(s2[11]),
                            "=f"(s2[12]),  "=f"(s2[13]),  "=f"(s2[14]),  "=f"(s2[15]),
                            "=f"(s2[16]),  "=f"(s2[17]),  "=f"(s2[18]),  "=f"(s2[19]),
                            "=f"(s2[20]),  "=f"(s2[21]),  "=f"(s2[22]),  "=f"(s2[23]),
                            "=f"(s2[24]),  "=f"(s2[25]),  "=f"(s2[26]),  "=f"(s2[27]),
                            "=f"(s2[28]),  "=f"(s2[29]),  "=f"(s2[30]),  "=f"(s2[31])
                          : "r"(s_pipe_addr + (CONFIG::S::BN >> 2)));

              // guarantee tcgen05.ld operations have been executed
              asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");

              // guarantee all (warp) prior tcgen05.ld operations are ordered before all subsequent tcgen05.mma operations
              asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");

              // arrive on warpgroup s tmem buffer empty barrier
              asm volatile("barrier.cta.arrive %0, %1;\n" :: "r"(CONFIG::SOFTMAX::EMPTY_BARRIER), "n"(WARPGROUP_SIZE) : "memory");

              // compute row max
              float new_max = -INFINITY;
              #pragma unroll
              for (int i = 0; i < CONFIG::S::BN >> 2; i++) {
                new_max = fmaxf(new_max, s1[i]);
              }
              #pragma unroll
              for (int i = 0; i < CONFIG::S::BN >> 3; i++) {
                if (offset_n + (CONFIG::S::BN >> 2) + i <= diagonal) {
                  new_max = fmaxf(new_max, s2[i]);
                }
              }

              // conditional rescale
              new_max *= CONFIG::SOFTMAX::LAMBDA;
              const bool rescale = new_max - max > CONFIG::SOFTMAX::RESCALE_THRESHOLD;

              // update active max
              const float old_max = max;
              max = rescale ? new_max : max;

              // compute rescale factor
              const float rescale_factor = ex2_mufu(old_max - max);

              // wait on warp softmax-correction payload empty barrier
              asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(correction_payload_empty_barrier), "r"(2 * WARP_SIZE) : "memory");

              // store correction payload
              asm volatile("st.shared::cta.b32 [%0], %1;\n" :: "r"(correction_payload_addr), "f"(rescale_factor) : "memory");

              // arrive on warp softmax-correction payload full barrier
              asm volatile("barrier.cta.arrive %0, %1;\n" :: "r"(correction_payload_full_barrier), "r"(2 * WARP_SIZE) : "memory");

              // exponentiate via mufu
              #pragma unroll
              for (int i = 0; i < CONFIG::SOFTMAX::COUNTS::HALF::MUFU; i++) {
                s1[i] = ex2_mufu(__fmaf_rn(CONFIG::SOFTMAX::LAMBDA, s1[i], -max));
              }
              #pragma unroll
              for (int i = 0; i < CONFIG::SOFTMAX::COUNTS::QUARTER::MUFU; i++) {
                s2[i] = ex2_mufu(__fmaf_rn(CONFIG::SOFTMAX::LAMBDA, s2[i], -max));
              }

              // exponentiate via polynomial approximation
              #pragma unroll
              for (int i = 0; i < CONFIG::SOFTMAX::COUNTS::HALF::POLYNOMIAL; i++) {
                s1[CONFIG::SOFTMAX::COUNTS::HALF::MUFU + i] =
                  ex2_polynomial(__fmaf_rn(CONFIG::SOFTMAX::LAMBDA, s1[CONFIG::SOFTMAX::COUNTS::HALF::MUFU + i], -max));
              }
              #pragma unroll
              for (int i = 0; i < CONFIG::SOFTMAX::COUNTS::QUARTER::POLYNOMIAL; i++) {
                s2[CONFIG::SOFTMAX::COUNTS::QUARTER::MUFU + i] =
                  ex2_polynomial(__fmaf_rn(CONFIG::SOFTMAX::LAMBDA, s2[CONFIG::SOFTMAX::COUNTS::QUARTER::MUFU + i], -max));
              }

              // apply causal mask
              #pragma unroll
              for (int i = 0; i < CONFIG::S::BN >> 3; i++) {
                if (offset_n + (CONFIG::S::BN >> 2) + i > diagonal) {
                  s2[i] = 0.0f;
                }
              }

              // compute row sum
              float new_l = 0.0f;
              #pragma unroll
              for (int i = 0; i < CONFIG::S::BN >> 2; i++) {
                new_l += s1[i];
              }
              #pragma unroll
              for (int i = 0; i < CONFIG::S::BN >> 3; i++) {
                new_l += s2[i];
              }

              // update l
              l = __fmaf_rn(l, rescale_factor, new_l);

              // f32 -> bf16
              #pragma unroll
              for (int iter_pack = 0; iter_pack < CONFIG::S::BN >> 3; iter_pack++) {
                nv_bfloat162 packed = __float22bfloat162_rn({s1[iter_pack * 2], s1[iter_pack * 2 + 1]});
                s_bf16[iter_pack] = *reinterpret_cast<uint32_t*>(&packed);
              }
              #pragma unroll
              for (int iter_pack = 0; iter_pack < CONFIG::S::BN >> 4; iter_pack++) {
                nv_bfloat162 packed = __float22bfloat162_rn({s2[iter_pack * 2], s2[iter_pack * 2 + 1]});
                s_bf16[iter_pack + (CONFIG::S::BN >> 3)] = *reinterpret_cast<uint32_t*>(&packed);
              }
            } else {
              // tmem -> rmem
              float s1[CONFIG::S::BN >> 2];
              float s2[CONFIG::S::BN >> 3];
              float s3[CONFIG::S::BN >> 3];
              asm volatile("tcgen05.ld.sync.aligned.32x32b.x64.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, [%64];\n"
                          : "=f"(s1[0]),   "=f"(s1[1]),   "=f"(s1[2]),   "=f"(s1[3]),
                            "=f"(s1[4]),   "=f"(s1[5]),   "=f"(s1[6]),   "=f"(s1[7]),
                            "=f"(s1[8]),   "=f"(s1[9]),   "=f"(s1[10]),  "=f"(s1[11]),
                            "=f"(s1[12]),  "=f"(s1[13]),  "=f"(s1[14]),  "=f"(s1[15]),
                            "=f"(s1[16]),  "=f"(s1[17]),  "=f"(s1[18]),  "=f"(s1[19]),
                            "=f"(s1[20]),  "=f"(s1[21]),  "=f"(s1[22]),  "=f"(s1[23]),
                            "=f"(s1[24]),  "=f"(s1[25]),  "=f"(s1[26]),  "=f"(s1[27]),
                            "=f"(s1[28]),  "=f"(s1[29]),  "=f"(s1[30]),  "=f"(s1[31]),
                            "=f"(s1[32]),  "=f"(s1[33]),  "=f"(s1[34]),  "=f"(s1[35]),
                            "=f"(s1[36]),  "=f"(s1[37]),  "=f"(s1[38]),  "=f"(s1[39]),
                            "=f"(s1[40]),  "=f"(s1[41]),  "=f"(s1[42]),  "=f"(s1[43]),
                            "=f"(s1[44]),  "=f"(s1[45]),  "=f"(s1[46]),  "=f"(s1[47]),
                            "=f"(s1[48]),  "=f"(s1[49]),  "=f"(s1[50]),  "=f"(s1[51]),
                            "=f"(s1[52]),  "=f"(s1[53]),  "=f"(s1[54]),  "=f"(s1[55]),
                            "=f"(s1[56]),  "=f"(s1[57]),  "=f"(s1[58]),  "=f"(s1[59]),
                            "=f"(s1[60]),  "=f"(s1[61]),  "=f"(s1[62]),  "=f"(s1[63])
                          : "r"(s_pipe_addr));
              asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];\n"
                          : "=f"(s2[0]),   "=f"(s2[1]),   "=f"(s2[2]),   "=f"(s2[3]),
                            "=f"(s2[4]),   "=f"(s2[5]),   "=f"(s2[6]),   "=f"(s2[7]),
                            "=f"(s2[8]),   "=f"(s2[9]),   "=f"(s2[10]),  "=f"(s2[11]),
                            "=f"(s2[12]),  "=f"(s2[13]),  "=f"(s2[14]),  "=f"(s2[15]),
                            "=f"(s2[16]),  "=f"(s2[17]),  "=f"(s2[18]),  "=f"(s2[19]),
                            "=f"(s2[20]),  "=f"(s2[21]),  "=f"(s2[22]),  "=f"(s2[23]),
                            "=f"(s2[24]),  "=f"(s2[25]),  "=f"(s2[26]),  "=f"(s2[27]),
                            "=f"(s2[28]),  "=f"(s2[29]),  "=f"(s2[30]),  "=f"(s2[31])
                          : "r"(s_pipe_addr + (CONFIG::S::BN >> 2)));
              asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];\n"
                          : "=f"(s3[0]),   "=f"(s3[1]),   "=f"(s3[2]),   "=f"(s3[3]),
                            "=f"(s3[4]),   "=f"(s3[5]),   "=f"(s3[6]),   "=f"(s3[7]),
                            "=f"(s3[8]),   "=f"(s3[9]),   "=f"(s3[10]),  "=f"(s3[11]),
                            "=f"(s3[12]),  "=f"(s3[13]),  "=f"(s3[14]),  "=f"(s3[15]),
                            "=f"(s3[16]),  "=f"(s3[17]),  "=f"(s3[18]),  "=f"(s3[19]),
                            "=f"(s3[20]),  "=f"(s3[21]),  "=f"(s3[22]),  "=f"(s3[23]),
                            "=f"(s3[24]),  "=f"(s3[25]),  "=f"(s3[26]),  "=f"(s3[27]),
                            "=f"(s3[28]),  "=f"(s3[29]),  "=f"(s3[30]),  "=f"(s3[31])
                          : "r"(s_pipe_addr + (CONFIG::S::BN >> 2) + (CONFIG::S::BN >> 3)));

              // guarantee tcgen05.ld operations have been executed
              asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");

              // guarantee all (warp) prior tcgen05.ld operations are ordered before all subsequent tcgen05.mma operations
              asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");

              // arrive on warpgroup s tmem buffer empty barrier
              asm volatile("barrier.cta.arrive %0, %1;\n" :: "r"(CONFIG::SOFTMAX::EMPTY_BARRIER), "n"(WARPGROUP_SIZE) : "memory");

              // compute row max
              float new_max = -INFINITY;
              #pragma unroll
              for (int i = 0; i < CONFIG::S::BN >> 2; i++) {
                new_max = fmaxf(new_max, s1[i]);
              }
              #pragma unroll
              for (int i = 0; i < CONFIG::S::BN >> 3; i++) {
                new_max = fmaxf(new_max, s2[i]);
              }
              #pragma unroll
              for (int i = 0; i < CONFIG::S::BN >> 3; i++) {
                if (offset_n + (CONFIG::S::BN >> 2) + (CONFIG::S::BN >> 3) + i <= diagonal) {
                  new_max = fmaxf(new_max, s3[i]);
                }
              }

              // conditional rescale
              new_max *= CONFIG::SOFTMAX::LAMBDA;
              const bool rescale = new_max - max > CONFIG::SOFTMAX::RESCALE_THRESHOLD;

              // update active max
              const float old_max = max;
              max = rescale ? new_max : max;

              // compute rescale factor
              const float rescale_factor = ex2_mufu(old_max - max);

              // wait on warp softmax-correction payload empty barrier
              asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(correction_payload_empty_barrier), "r"(2 * WARP_SIZE) : "memory");

              // store correction payload
              asm volatile("st.shared::cta.b32 [%0], %1;\n" :: "r"(correction_payload_addr), "f"(rescale_factor) : "memory");

              // arrive on warp softmax-correction payload full barrier
              asm volatile("barrier.cta.arrive %0, %1;\n" :: "r"(correction_payload_full_barrier), "r"(2 * WARP_SIZE) : "memory");

              // exponentiate via mufu
              #pragma unroll
              for (int i = 0; i < CONFIG::SOFTMAX::COUNTS::HALF::MUFU; i++) {
                s1[i] = ex2_mufu(__fmaf_rn(CONFIG::SOFTMAX::LAMBDA, s1[i], -max));
              }
              #pragma unroll
              for (int i = 0; i < CONFIG::SOFTMAX::COUNTS::QUARTER::MUFU; i++) {
                s2[i] = ex2_mufu(__fmaf_rn(CONFIG::SOFTMAX::LAMBDA, s2[i], -max));
              }
              #pragma unroll
              for (int i = 0; i < CONFIG::SOFTMAX::COUNTS::QUARTER::MUFU; i++) {
                s3[i] = ex2_mufu(__fmaf_rn(CONFIG::SOFTMAX::LAMBDA, s3[i], -max));
              }

              // exponentiate via polynomial approximation
              #pragma unroll
              for (int i = 0; i < CONFIG::SOFTMAX::COUNTS::HALF::POLYNOMIAL; i++) {
                s1[CONFIG::SOFTMAX::COUNTS::HALF::MUFU + i] =
                  ex2_polynomial(__fmaf_rn(CONFIG::SOFTMAX::LAMBDA, s1[CONFIG::SOFTMAX::COUNTS::HALF::MUFU + i], -max));
              }
              #pragma unroll
              for (int i = 0; i < CONFIG::SOFTMAX::COUNTS::QUARTER::POLYNOMIAL; i++) {
                s2[CONFIG::SOFTMAX::COUNTS::QUARTER::MUFU + i] =
                  ex2_polynomial(__fmaf_rn(CONFIG::SOFTMAX::LAMBDA, s2[CONFIG::SOFTMAX::COUNTS::QUARTER::MUFU + i], -max));
              }
              #pragma unroll
              for (int i = 0; i < CONFIG::SOFTMAX::COUNTS::QUARTER::POLYNOMIAL; i++) {
                s3[CONFIG::SOFTMAX::COUNTS::QUARTER::MUFU + i] =
                  ex2_polynomial(__fmaf_rn(CONFIG::SOFTMAX::LAMBDA, s3[CONFIG::SOFTMAX::COUNTS::QUARTER::MUFU + i], -max));
              }

              // apply causal mask
              #pragma unroll
              for (int i = 0; i < CONFIG::S::BN >> 3; i++) {
                if (offset_n + (CONFIG::S::BN >> 2) + (CONFIG::S::BN >> 3) + i > diagonal) {
                  s3[i] = 0.0f;
                }
              }

              // compute row sum
              float new_l = 0.0f;
              #pragma unroll
              for (int i = 0; i < CONFIG::S::BN >> 2; i++) {
                new_l += s1[i];
              }
              #pragma unroll
              for (int i = 0; i < CONFIG::S::BN >> 3; i++) {
                new_l += s2[i];
                new_l += s3[i];
              }

              // update l
              l = __fmaf_rn(l, rescale_factor, new_l);

              // f32 -> bf16
              #pragma unroll
              for (int iter_pack = 0; iter_pack < CONFIG::S::BN >> 3; iter_pack++) {
                nv_bfloat162 packed = __float22bfloat162_rn({s1[iter_pack * 2], s1[iter_pack * 2 + 1]});
                s_bf16[iter_pack] = *reinterpret_cast<uint32_t*>(&packed);
              }
              #pragma unroll
              for (int iter_pack = 0; iter_pack < CONFIG::S::BN >> 4; iter_pack++) {
                nv_bfloat162 packed = __float22bfloat162_rn({s2[iter_pack * 2], s2[iter_pack * 2 + 1]});
                s_bf16[iter_pack + (CONFIG::S::BN >> 3)] = *reinterpret_cast<uint32_t*>(&packed);
              }
              #pragma unroll
              for (int iter_pack = 0; iter_pack < CONFIG::S::BN >> 4; iter_pack++) {
                nv_bfloat162 packed = __float22bfloat162_rn({s3[iter_pack * 2], s3[iter_pack * 2 + 1]});
                s_bf16[iter_pack + (CONFIG::S::BN >> 3) + (CONFIG::S::BN >> 4)] = *reinterpret_cast<uint32_t*>(&packed);
              }
            }

            // rmem -> tmem
            // wait on p mma mbarrier
            const uint32_t p_mma_mbar_addr = p_pipe_mbar_addr + 8;
            mbarrier_try_wait(p_mma_mbar_addr, (bitfield >> 16) & 0x1);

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

            // guarantee all (warp) prior tcgen05.st operations are ordered before all subsequent tcgen05.mma operations
            asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");

            // guarantee all (warpgroup) prior tcgen05.st operations have been executed and that p tmem buffer is full
            asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(CONFIG::SOFTMAX::FULL_BARRIER), "n"(WARPGROUP_SIZE) : "memory");

            // cta 0 and cta 1 execute mbarrier arrive operation on cta 0 p softmax mbarrier
            if (softmax_warp_id == 0 && elect_thread()) {
              const uint32_t p_softmax_mbar_addr = p_pipe_mbar_addr & 0xFEFFFFFF;
              asm volatile("mbarrier.arrive.relaxed.cta.shared::cluster.b64 _, [%0];\n" :: "r"(p_softmax_mbar_addr) : "memory");
            }
          }

          // second p tile (dead)
          {
            uint32_t s_bf16[CONFIG::S::BN >> 2] = {0};

            // compute rescale factor
            const float rescale_factor = 1.0f;

            // wait on warp softmax-correction payload empty barrier
            asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(correction_payload_empty_barrier), "r"(2 * WARP_SIZE) : "memory");

            // store correction payload
            asm volatile("st.shared::cta.b32 [%0], %1;\n" :: "r"(correction_payload_addr), "f"(rescale_factor) : "memory");

            // arrive on warp softmax-correction payload full barrier
            asm volatile("barrier.cta.arrive %0, %1;\n" :: "r"(correction_payload_full_barrier), "r"(2 * WARP_SIZE) : "memory");

            // rmem -> smem
            // wait on p mma mbarrier
            const uint32_t p_mma_mbar_addr = p_pipe_mbar_addr + 16 + 8;
            mbarrier_try_wait(p_mma_mbar_addr, (bitfield >> 16) & 0x1);

            asm volatile("tcgen05.st.sync.aligned.32x32b.x64.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64};\n"
                      :: "r"(p_pipe_addr + CONFIG::O::P_PIPE_BUFFER_WIDTH),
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

            // guarantee all (thread) prior tcgen05.st operations are ordered before all subsequent tcgen05.mma operations
            asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");

            // guarantee all (warpgroup) prior tcgen05.st operations have been executed and that p tmem buffer is full
            asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(CONFIG::SOFTMAX::FULL_BARRIER), "n"(WARPGROUP_SIZE) : "memory");

            // cta 0 and cta 1 execute mbarrier arrive operation on cta 0 p softmax mbarrier
            if (softmax_warp_id == 0 && elect_thread()) {
              const uint32_t p_softmax_mbar_addr = (p_pipe_mbar_addr + 16) & 0xFEFFFFFF;
              asm volatile("mbarrier.arrive.relaxed.cta.shared::cluster.b64 _, [%0];\n" :: "r"(p_softmax_mbar_addr) : "memory");
            }
          }
        } else {
          uint32_t s_bf16[2][CONFIG::S::BN >> 2] = {0};

          // first p tile (alive)
          {
            const uint32_t offset_n = (num_s_tiles - 1) * CONFIG::S::BN;

            // tmem -> rmem
            float s[CONFIG::S::BN >> 1];
            asm volatile("tcgen05.ld.sync.aligned.32x32b.x64.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, [%64];\n"
                          : "=f"(s[0]),   "=f"(s[1]),   "=f"(s[2]),   "=f"(s[3]),
                            "=f"(s[4]),   "=f"(s[5]),   "=f"(s[6]),   "=f"(s[7]),
                            "=f"(s[8]),   "=f"(s[9]),   "=f"(s[10]),  "=f"(s[11]),
                            "=f"(s[12]),  "=f"(s[13]),  "=f"(s[14]),  "=f"(s[15]),
                            "=f"(s[16]),  "=f"(s[17]),  "=f"(s[18]),  "=f"(s[19]),
                            "=f"(s[20]),  "=f"(s[21]),  "=f"(s[22]),  "=f"(s[23]),
                            "=f"(s[24]),  "=f"(s[25]),  "=f"(s[26]),  "=f"(s[27]),
                            "=f"(s[28]),  "=f"(s[29]),  "=f"(s[30]),  "=f"(s[31]),
                            "=f"(s[32]),  "=f"(s[33]),  "=f"(s[34]),  "=f"(s[35]),
                            "=f"(s[36]),  "=f"(s[37]),  "=f"(s[38]),  "=f"(s[39]),
                            "=f"(s[40]),  "=f"(s[41]),  "=f"(s[42]),  "=f"(s[43]),
                            "=f"(s[44]),  "=f"(s[45]),  "=f"(s[46]),  "=f"(s[47]),
                            "=f"(s[48]),  "=f"(s[49]),  "=f"(s[50]),  "=f"(s[51]),
                            "=f"(s[52]),  "=f"(s[53]),  "=f"(s[54]),  "=f"(s[55]),
                            "=f"(s[56]),  "=f"(s[57]),  "=f"(s[58]),  "=f"(s[59]),
                            "=f"(s[60]),  "=f"(s[61]),  "=f"(s[62]),  "=f"(s[63])
                          : "r"(s_pipe_addr));
            asm volatile("tcgen05.ld.sync.aligned.32x32b.x64.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, [%64];\n"
                            : "=f"(s[64]),  "=f"(s[65]),  "=f"(s[66]),  "=f"(s[67]),
                              "=f"(s[68]),  "=f"(s[69]),  "=f"(s[70]),  "=f"(s[71]),
                              "=f"(s[72]),  "=f"(s[73]),  "=f"(s[74]),  "=f"(s[75]),
                              "=f"(s[76]),  "=f"(s[77]),  "=f"(s[78]),  "=f"(s[79]),
                              "=f"(s[80]),  "=f"(s[81]),  "=f"(s[82]),  "=f"(s[83]),
                              "=f"(s[84]),  "=f"(s[85]),  "=f"(s[86]),  "=f"(s[87]),
                              "=f"(s[88]),  "=f"(s[89]),  "=f"(s[90]),  "=f"(s[91]),
                              "=f"(s[92]),  "=f"(s[93]),  "=f"(s[94]),  "=f"(s[95]),
                              "=f"(s[96]),  "=f"(s[97]),  "=f"(s[98]),  "=f"(s[99]),
                              "=f"(s[100]), "=f"(s[101]), "=f"(s[102]), "=f"(s[103]),
                              "=f"(s[104]), "=f"(s[105]), "=f"(s[106]), "=f"(s[107]),
                              "=f"(s[108]), "=f"(s[109]), "=f"(s[110]), "=f"(s[111]),
                              "=f"(s[112]), "=f"(s[113]), "=f"(s[114]), "=f"(s[115]),
                              "=f"(s[116]), "=f"(s[117]), "=f"(s[118]), "=f"(s[119]),
                              "=f"(s[120]), "=f"(s[121]), "=f"(s[122]), "=f"(s[123]),
                              "=f"(s[124]), "=f"(s[125]), "=f"(s[126]), "=f"(s[127])
                            : "r"(s_pipe_addr + (CONFIG::S::BN >> 2)));
            // asm volatile("tcgen05.ld.sync.aligned.32x32b.x128.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111, %112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127}, [%128];\n"
            //             : "=f"(s[0]),   "=f"(s[1]),   "=f"(s[2]),   "=f"(s[3]),
            //               "=f"(s[4]),   "=f"(s[5]),   "=f"(s[6]),   "=f"(s[7]),
            //               "=f"(s[8]),   "=f"(s[9]),   "=f"(s[10]),  "=f"(s[11]),
            //               "=f"(s[12]),  "=f"(s[13]),  "=f"(s[14]),  "=f"(s[15]),
            //               "=f"(s[16]),  "=f"(s[17]),  "=f"(s[18]),  "=f"(s[19]),
            //               "=f"(s[20]),  "=f"(s[21]),  "=f"(s[22]),  "=f"(s[23]),
            //               "=f"(s[24]),  "=f"(s[25]),  "=f"(s[26]),  "=f"(s[27]),
            //               "=f"(s[28]),  "=f"(s[29]),  "=f"(s[30]),  "=f"(s[31]),
            //               "=f"(s[32]),  "=f"(s[33]),  "=f"(s[34]),  "=f"(s[35]),
            //               "=f"(s[36]),  "=f"(s[37]),  "=f"(s[38]),  "=f"(s[39]),
            //               "=f"(s[40]),  "=f"(s[41]),  "=f"(s[42]),  "=f"(s[43]),
            //               "=f"(s[44]),  "=f"(s[45]),  "=f"(s[46]),  "=f"(s[47]),
            //               "=f"(s[48]),  "=f"(s[49]),  "=f"(s[50]),  "=f"(s[51]),
            //               "=f"(s[52]),  "=f"(s[53]),  "=f"(s[54]),  "=f"(s[55]),
            //               "=f"(s[56]),  "=f"(s[57]),  "=f"(s[58]),  "=f"(s[59]),
            //               "=f"(s[60]),  "=f"(s[61]),  "=f"(s[62]),  "=f"(s[63]),
            //               "=f"(s[64]),  "=f"(s[65]),  "=f"(s[66]),  "=f"(s[67]),
            //               "=f"(s[68]),  "=f"(s[69]),  "=f"(s[70]),  "=f"(s[71]),
            //               "=f"(s[72]),  "=f"(s[73]),  "=f"(s[74]),  "=f"(s[75]),
            //               "=f"(s[76]),  "=f"(s[77]),  "=f"(s[78]),  "=f"(s[79]),
            //               "=f"(s[80]),  "=f"(s[81]),  "=f"(s[82]),  "=f"(s[83]),
            //               "=f"(s[84]),  "=f"(s[85]),  "=f"(s[86]),  "=f"(s[87]),
            //               "=f"(s[88]),  "=f"(s[89]),  "=f"(s[90]),  "=f"(s[91]),
            //               "=f"(s[92]),  "=f"(s[93]),  "=f"(s[94]),  "=f"(s[95]),
            //               "=f"(s[96]),  "=f"(s[97]),  "=f"(s[98]),  "=f"(s[99]),
            //               "=f"(s[100]), "=f"(s[101]), "=f"(s[102]), "=f"(s[103]),
            //               "=f"(s[104]), "=f"(s[105]), "=f"(s[106]), "=f"(s[107]),
            //               "=f"(s[108]), "=f"(s[109]), "=f"(s[110]), "=f"(s[111]),
            //               "=f"(s[112]), "=f"(s[113]), "=f"(s[114]), "=f"(s[115]),
            //               "=f"(s[116]), "=f"(s[117]), "=f"(s[118]), "=f"(s[119]),
            //               "=f"(s[120]), "=f"(s[121]), "=f"(s[122]), "=f"(s[123]),
            //               "=f"(s[124]), "=f"(s[125]), "=f"(s[126]), "=f"(s[127])
            //             : "r"(s_pipe_addr));

            // guarantee tcgen05.ld operation has been executed
            asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");

            // compute row max
            float new_max = -INFINITY;
            #pragma unroll
            for (int i = 0; i < CONFIG::S::BN >> 1; i++) {
              new_max = fmaxf(new_max, s[i]);
            }

            // conditional rescale
            new_max *= CONFIG::SOFTMAX::LAMBDA;
            const bool rescale = new_max - max > CONFIG::SOFTMAX::RESCALE_THRESHOLD;

            // update active max
            const float old_max = max;
            max = rescale ? new_max : max;

            // compute rescale factor
            const float rescale_factor = ex2_mufu(old_max - max);

            // wait on warp softmax-correction payload empty barrier
            asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(correction_payload_empty_barrier), "r"(2 * WARP_SIZE) : "memory");

            // store correction payload
            asm volatile("st.shared::cta.b32 [%0], %1;\n" :: "r"(correction_payload_addr), "f"(rescale_factor) : "memory");

            // arrive on warp softmax-correction payload full barrier
            asm volatile("barrier.cta.arrive %0, %1;\n" :: "r"(correction_payload_full_barrier), "r"(2 * WARP_SIZE) : "memory");

            // exponentiate via mufu
            #pragma unroll
            for (int i = 0; i < CONFIG::SOFTMAX::COUNTS::FULL::MUFU; i++) {
              s[i] = ex2_mufu(__fmaf_rn(CONFIG::SOFTMAX::LAMBDA, s[i], -max));
            }

            // exponentiate via polynomial approximation
            #pragma unroll
            for (int i = 0; i < CONFIG::SOFTMAX::COUNTS::FULL::POLYNOMIAL; i++) {
              s[CONFIG::SOFTMAX::COUNTS::FULL::MUFU + i] =
                ex2_polynomial(__fmaf_rn(CONFIG::SOFTMAX::LAMBDA, s[CONFIG::SOFTMAX::COUNTS::FULL::MUFU + i], -max));
            }

            // compute row sum
            float new_l = 0.0f;
            #pragma unroll
            for (int i = 0; i < CONFIG::S::BN >> 1; i++) {
              new_l += s[i];
            }

            // update l
            l = __fmaf_rn(l, rescale_factor, new_l);

            // f32 -> bf16
            #pragma unroll
            for (int iter_pack = 0; iter_pack < CONFIG::S::BN >> 2; iter_pack++) {
              nv_bfloat162 packed = __float22bfloat162_rn({s[iter_pack * 2], s[iter_pack * 2 + 1]});
              s_bf16[0][iter_pack] = *reinterpret_cast<uint32_t*>(&packed);
            }
          }

          // second p tile (diagonal)
          {
            const uint32_t offset_n = ((num_s_tiles - 1) * CONFIG::S::BN) + (CONFIG::S::BN >> 1);

            if (softmax_warp_id == 0) {
              // tmem -> rmem
              float s[CONFIG::S::BN >> 3];
              asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];\n"
                          : "=f"(s[0]),   "=f"(s[1]),   "=f"(s[2]),   "=f"(s[3]),
                            "=f"(s[4]),   "=f"(s[5]),   "=f"(s[6]),   "=f"(s[7]),
                            "=f"(s[8]),   "=f"(s[9]),   "=f"(s[10]),  "=f"(s[11]),
                            "=f"(s[12]),  "=f"(s[13]),  "=f"(s[14]),  "=f"(s[15]),
                            "=f"(s[16]),  "=f"(s[17]),  "=f"(s[18]),  "=f"(s[19]),
                            "=f"(s[20]),  "=f"(s[21]),  "=f"(s[22]),  "=f"(s[23]),
                            "=f"(s[24]),  "=f"(s[25]),  "=f"(s[26]),  "=f"(s[27]),
                            "=f"(s[28]),  "=f"(s[29]),  "=f"(s[30]),  "=f"(s[31])
                          : "r"(s_pipe_addr + (CONFIG::S::BN >> 1)));

              // guarantee tcgen05.ld operation has been executed
              asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");

              // guarantee all (warp) prior tcgen05.ld operations are ordered before all subsequent tcgen05.mma operations
              asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");

              // guarantee all (warpgroup) prior tcgen05.ld operations have been executed and that s tmem buffer is empty
              asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(CONFIG::SOFTMAX::EMPTY_BARRIER), "n"(WARPGROUP_SIZE) : "memory");

              // cta 0 and cta 1 execute mbarrier arrive operation on cta 0 s drain mbarrier
              if (elect_thread()) {
                const uint32_t drain_mbar_addr = (compute_mbar_addr + 8) & 0xFEFFFFFF;
                asm volatile("mbarrier.arrive.relaxed.cta.shared::cluster.b64 _, [%0];\n" :: "r"(drain_mbar_addr) : "memory");
              }

              // rmem -> tmem
              {
                // wait on p mma mbarrier
                const uint32_t p_mma_mbar_addr = p_pipe_mbar_addr + 8;
                mbarrier_try_wait(p_mma_mbar_addr, (bitfield >> 16) & 0x1);

                asm volatile("tcgen05.st.sync.aligned.32x32b.x64.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64};\n"
                            :: "r"(p_pipe_addr),
                               "r"(s_bf16[0][0]),  "r"(s_bf16[0][1]),  "r"(s_bf16[0][2]),  "r"(s_bf16[0][3]),
                               "r"(s_bf16[0][4]),  "r"(s_bf16[0][5]),  "r"(s_bf16[0][6]),  "r"(s_bf16[0][7]),
                               "r"(s_bf16[0][8]),  "r"(s_bf16[0][9]),  "r"(s_bf16[0][10]), "r"(s_bf16[0][11]),
                               "r"(s_bf16[0][12]), "r"(s_bf16[0][13]), "r"(s_bf16[0][14]), "r"(s_bf16[0][15]),
                               "r"(s_bf16[0][16]), "r"(s_bf16[0][17]), "r"(s_bf16[0][18]), "r"(s_bf16[0][19]),
                               "r"(s_bf16[0][20]), "r"(s_bf16[0][21]), "r"(s_bf16[0][22]), "r"(s_bf16[0][23]),
                               "r"(s_bf16[0][24]), "r"(s_bf16[0][25]), "r"(s_bf16[0][26]), "r"(s_bf16[0][27]),
                               "r"(s_bf16[0][28]), "r"(s_bf16[0][29]), "r"(s_bf16[0][30]), "r"(s_bf16[0][31]),
                               "r"(s_bf16[0][32]), "r"(s_bf16[0][33]), "r"(s_bf16[0][34]), "r"(s_bf16[0][35]),
                               "r"(s_bf16[0][36]), "r"(s_bf16[0][37]), "r"(s_bf16[0][38]), "r"(s_bf16[0][39]),
                               "r"(s_bf16[0][40]), "r"(s_bf16[0][41]), "r"(s_bf16[0][42]), "r"(s_bf16[0][43]),
                               "r"(s_bf16[0][44]), "r"(s_bf16[0][45]), "r"(s_bf16[0][46]), "r"(s_bf16[0][47]),
                               "r"(s_bf16[0][48]), "r"(s_bf16[0][49]), "r"(s_bf16[0][50]), "r"(s_bf16[0][51]),
                               "r"(s_bf16[0][52]), "r"(s_bf16[0][53]), "r"(s_bf16[0][54]), "r"(s_bf16[0][55]),
                               "r"(s_bf16[0][56]), "r"(s_bf16[0][57]), "r"(s_bf16[0][58]), "r"(s_bf16[0][59]),
                               "r"(s_bf16[0][60]), "r"(s_bf16[0][61]), "r"(s_bf16[0][62]), "r"(s_bf16[0][63]));

                // guarantee tcgen05.st operation has been executed
                asm volatile("tcgen05.wait::st.sync.aligned;\n" ::: "memory");

                // guarantee all (warp) prior tcgen05.st operations are ordered before all subsequent tcgen05.mma operations
                asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");

                // guarantee all (warpgroup) prior tcgen05.st operations have been executed and that p tmem buffer is full
                asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(CONFIG::SOFTMAX::FULL_BARRIER), "n"(WARPGROUP_SIZE) : "memory");

                // cta 0 and cta 1 execute mbarrier arrive operation on cta 0 p softmax mbarrier
                if (elect_thread()) {
                  const uint32_t p_softmax_mbar_addr = p_pipe_mbar_addr & 0xFEFFFFFF;
                  asm volatile("mbarrier.arrive.relaxed.cta.shared::cluster.b64 _, [%0];\n" :: "r"(p_softmax_mbar_addr) : "memory");
                }
              }

              // compute row max
              float new_max = -INFINITY;
              #pragma unroll
              for (int i = 0; i < CONFIG::S::BN >> 3; i++) {
                if (offset_n + i <= diagonal) {
                  new_max = fmaxf(new_max, s[i]);
                }
              }

              // conditional rescale
              new_max *= CONFIG::SOFTMAX::LAMBDA;
              const bool rescale = new_max - max > CONFIG::SOFTMAX::RESCALE_THRESHOLD;

              // update active max
              const float old_max = max;
              max = rescale ? new_max : max;

              // compute rescale factor
              const float rescale_factor = ex2_mufu(old_max - max);

              // wait on warp softmax-correction payload empty barrier
              asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(correction_payload_empty_barrier), "r"(2 * WARP_SIZE) : "memory");

              // store correction payload
              asm volatile("st.shared::cta.b32 [%0], %1;\n" :: "r"(correction_payload_addr), "f"(rescale_factor) : "memory");

              // arrive on warp softmax-correction payload full barrier
              asm volatile("barrier.cta.arrive %0, %1;\n" :: "r"(correction_payload_full_barrier), "r"(2 * WARP_SIZE) : "memory");

              // exponentiate via mufu
              #pragma unroll
              for (int i = 0; i < CONFIG::SOFTMAX::COUNTS::QUARTER::MUFU; i++) {
                s[i] = ex2_mufu(__fmaf_rn(CONFIG::SOFTMAX::LAMBDA, s[i], -max));
              }

              // exponentiate via polynomial approximation
              #pragma unroll
              for (int i = 0; i < CONFIG::SOFTMAX::COUNTS::QUARTER::POLYNOMIAL; i++) {
                s[CONFIG::SOFTMAX::COUNTS::QUARTER::MUFU + i] =
                  ex2_polynomial(__fmaf_rn(CONFIG::SOFTMAX::LAMBDA, s[CONFIG::SOFTMAX::COUNTS::QUARTER::MUFU + i], -max));
              }

              // apply causal mask
              #pragma unroll
              for (int i = 0; i < CONFIG::S::BN >> 3; i++) {
                if (offset_n + i > diagonal) {
                  s[i] = 0.0f;
                }
              }

              // compute row sum
              float new_l = 0.0f;
              #pragma unroll
              for (int i = 0; i < CONFIG::S::BN >> 3; i++) {
                new_l += s[i];
              }

              // update l
              l = __fmaf_rn(l, rescale_factor, new_l);

              // f32 -> bf16
              #pragma unroll
              for (int iter_pack = 0; iter_pack < CONFIG::S::BN >> 4; iter_pack++) {
                nv_bfloat162 packed = __float22bfloat162_rn({s[iter_pack * 2], s[iter_pack * 2 + 1]});
                s_bf16[1][iter_pack] = *reinterpret_cast<uint32_t*>(&packed);
              }
            } else if (softmax_warp_id == 1) {
              // tmem -> rmem
              float s1[CONFIG::S::BN >> 3];
              float s2[CONFIG::S::BN >> 3];
              asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];\n"
                          : "=f"(s1[0]),   "=f"(s1[1]),   "=f"(s1[2]),   "=f"(s1[3]),
                            "=f"(s1[4]),   "=f"(s1[5]),   "=f"(s1[6]),   "=f"(s1[7]),
                            "=f"(s1[8]),   "=f"(s1[9]),   "=f"(s1[10]),  "=f"(s1[11]),
                            "=f"(s1[12]),  "=f"(s1[13]),  "=f"(s1[14]),  "=f"(s1[15]),
                            "=f"(s1[16]),  "=f"(s1[17]),  "=f"(s1[18]),  "=f"(s1[19]),
                            "=f"(s1[20]),  "=f"(s1[21]),  "=f"(s1[22]),  "=f"(s1[23]),
                            "=f"(s1[24]),  "=f"(s1[25]),  "=f"(s1[26]),  "=f"(s1[27]),
                            "=f"(s1[28]),  "=f"(s1[29]),  "=f"(s1[30]),  "=f"(s1[31])
                          : "r"(s_pipe_addr + (CONFIG::S::BN >> 1)));
              asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];\n"
                          : "=f"(s2[0]),   "=f"(s2[1]),   "=f"(s2[2]),   "=f"(s2[3]),
                            "=f"(s2[4]),   "=f"(s2[5]),   "=f"(s2[6]),   "=f"(s2[7]),
                            "=f"(s2[8]),   "=f"(s2[9]),   "=f"(s2[10]),  "=f"(s2[11]),
                            "=f"(s2[12]),  "=f"(s2[13]),  "=f"(s2[14]),  "=f"(s2[15]),
                            "=f"(s2[16]),  "=f"(s2[17]),  "=f"(s2[18]),  "=f"(s2[19]),
                            "=f"(s2[20]),  "=f"(s2[21]),  "=f"(s2[22]),  "=f"(s2[23]),
                            "=f"(s2[24]),  "=f"(s2[25]),  "=f"(s2[26]),  "=f"(s2[27]),
                            "=f"(s2[28]),  "=f"(s2[29]),  "=f"(s2[30]),  "=f"(s2[31])
                          : "r"(s_pipe_addr + (CONFIG::S::BN >> 1) + (CONFIG::S::BN >> 3)));

              // guarantee tcgen05.ld operations have been executed
              asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");

              // guarantee all (warp) prior tcgen05.ld operations are ordered before all subsequent tcgen05.mma operations
              asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");

              // arrive on warpgroup s tmem buffer empty barrier
              asm volatile("barrier.cta.arrive %0, %1;\n" :: "r"(CONFIG::SOFTMAX::EMPTY_BARRIER), "n"(WARPGROUP_SIZE) : "memory");

              // rmem -> tmem
              {
                // wait on p mma mbarrier
                const uint32_t p_mma_mbar_addr = p_pipe_mbar_addr + 8;
                mbarrier_try_wait(p_mma_mbar_addr, (bitfield >> 16) & 0x1);

                asm volatile("tcgen05.st.sync.aligned.32x32b.x64.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64};\n"
                            :: "r"(p_pipe_addr),
                               "r"(s_bf16[0][0]),  "r"(s_bf16[0][1]),  "r"(s_bf16[0][2]),  "r"(s_bf16[0][3]),
                               "r"(s_bf16[0][4]),  "r"(s_bf16[0][5]),  "r"(s_bf16[0][6]),  "r"(s_bf16[0][7]),
                               "r"(s_bf16[0][8]),  "r"(s_bf16[0][9]),  "r"(s_bf16[0][10]), "r"(s_bf16[0][11]),
                               "r"(s_bf16[0][12]), "r"(s_bf16[0][13]), "r"(s_bf16[0][14]), "r"(s_bf16[0][15]),
                               "r"(s_bf16[0][16]), "r"(s_bf16[0][17]), "r"(s_bf16[0][18]), "r"(s_bf16[0][19]),
                               "r"(s_bf16[0][20]), "r"(s_bf16[0][21]), "r"(s_bf16[0][22]), "r"(s_bf16[0][23]),
                               "r"(s_bf16[0][24]), "r"(s_bf16[0][25]), "r"(s_bf16[0][26]), "r"(s_bf16[0][27]),
                               "r"(s_bf16[0][28]), "r"(s_bf16[0][29]), "r"(s_bf16[0][30]), "r"(s_bf16[0][31]),
                               "r"(s_bf16[0][32]), "r"(s_bf16[0][33]), "r"(s_bf16[0][34]), "r"(s_bf16[0][35]),
                               "r"(s_bf16[0][36]), "r"(s_bf16[0][37]), "r"(s_bf16[0][38]), "r"(s_bf16[0][39]),
                               "r"(s_bf16[0][40]), "r"(s_bf16[0][41]), "r"(s_bf16[0][42]), "r"(s_bf16[0][43]),
                               "r"(s_bf16[0][44]), "r"(s_bf16[0][45]), "r"(s_bf16[0][46]), "r"(s_bf16[0][47]),
                               "r"(s_bf16[0][48]), "r"(s_bf16[0][49]), "r"(s_bf16[0][50]), "r"(s_bf16[0][51]),
                               "r"(s_bf16[0][52]), "r"(s_bf16[0][53]), "r"(s_bf16[0][54]), "r"(s_bf16[0][55]),
                               "r"(s_bf16[0][56]), "r"(s_bf16[0][57]), "r"(s_bf16[0][58]), "r"(s_bf16[0][59]),
                               "r"(s_bf16[0][60]), "r"(s_bf16[0][61]), "r"(s_bf16[0][62]), "r"(s_bf16[0][63]));

                // guarantee tcgen05.st operation has been executed
                asm volatile("tcgen05.wait::st.sync.aligned;\n" ::: "memory");

                // guarantee all (warp) prior tcgen05.st operations are ordered before all subsequent tcgen05.mma operations
                asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");

                // guarantee all (warpgroup) prior tcgen05.st operations have been executed and that p tmem buffer is full
                asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(CONFIG::SOFTMAX::FULL_BARRIER), "n"(WARPGROUP_SIZE) : "memory");
              }

              // compute row max
              float new_max = -INFINITY;
              #pragma unroll
              for (int i = 0; i < CONFIG::S::BN >> 3; i++) {
                new_max = fmaxf(new_max, s1[i]);
              }
              #pragma unroll
              for (int i = 0; i < CONFIG::S::BN >> 3; i++) {
                if (offset_n + i <= diagonal) {
                  new_max = fmaxf(new_max, s2[i]);
                }
              }

              // conditional rescale
              new_max *= CONFIG::SOFTMAX::LAMBDA;
              const bool rescale = new_max - max > CONFIG::SOFTMAX::RESCALE_THRESHOLD;

              // update active max
              const float old_max = max;
              max = rescale ? new_max : max;

              // compute rescale factor
              const float rescale_factor = ex2_mufu(old_max - max);

              // wait on warp softmax-correction payload empty barrier
              asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(correction_payload_empty_barrier), "r"(2 * WARP_SIZE) : "memory");

              // store correction payload
              asm volatile("st.shared::cta.b32 [%0], %1;\n" :: "r"(correction_payload_addr), "f"(rescale_factor) : "memory");

              // arrive on warp softmax-correction payload full barrier
              asm volatile("barrier.cta.arrive %0, %1;\n" :: "r"(correction_payload_full_barrier), "r"(2 * WARP_SIZE) : "memory");

              // exponentiate via mufu
              #pragma unroll
              for (int i = 0; i < CONFIG::SOFTMAX::COUNTS::QUARTER::MUFU; i++) {
                s1[i] = ex2_mufu(__fmaf_rn(CONFIG::SOFTMAX::LAMBDA, s1[i], -max));
                s2[i] = ex2_mufu(__fmaf_rn(CONFIG::SOFTMAX::LAMBDA, s2[i], -max));
              }

              // exponentiate via polynomial approximation
              #pragma unroll
              for (int i = 0; i < CONFIG::SOFTMAX::COUNTS::QUARTER::POLYNOMIAL; i++) {
                s1[CONFIG::SOFTMAX::COUNTS::QUARTER::MUFU + i] =
                  ex2_polynomial(__fmaf_rn(CONFIG::SOFTMAX::LAMBDA, s1[CONFIG::SOFTMAX::COUNTS::QUARTER::MUFU + i], -max));
                s2[CONFIG::SOFTMAX::COUNTS::QUARTER::MUFU + i] =
                  ex2_polynomial(__fmaf_rn(CONFIG::SOFTMAX::LAMBDA, s2[CONFIG::SOFTMAX::COUNTS::QUARTER::MUFU + i], -max));
              }

              // apply causal mask
              #pragma unroll
              for (int i = 0; i < CONFIG::S::BN >> 3; i++) {
                if (offset_n + (CONFIG::S::BN >> 3) + i > diagonal) {
                  s2[i] = 0.0f;
                }
              }

              // compute row sum
              float new_l = 0.0f;
              #pragma unroll
              for (int i = 0; i < (CONFIG::S::BN >> 3); i++) {
                new_l += s1[i];
                new_l += s2[i];
              }

              // update l
              l = __fmaf_rn(l, rescale_factor, new_l);

              // f32 -> bf16
              #pragma unroll
              for (int iter_pack = 0; iter_pack < CONFIG::S::BN >> 4; iter_pack++) {
                nv_bfloat162 packed = __float22bfloat162_rn({s1[iter_pack * 2], s1[iter_pack * 2 + 1]});
                s_bf16[1][iter_pack] = *reinterpret_cast<uint32_t*>(&packed);
              }
              #pragma unroll
              for (int iter_pack = 0; iter_pack < CONFIG::S::BN >> 4; iter_pack++) {
                nv_bfloat162 packed = __float22bfloat162_rn({s2[iter_pack * 2], s2[iter_pack * 2 + 1]});
                s_bf16[1][iter_pack + (CONFIG::S::BN >> 4)] = *reinterpret_cast<uint32_t*>(&packed);
              }
            } else if (softmax_warp_id == 2) {
              // tmem -> rmem
              float s1[CONFIG::S::BN >> 2];
              float s2[CONFIG::S::BN >> 3];
              asm volatile("tcgen05.ld.sync.aligned.32x32b.x64.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, [%64];\n"
                          : "=f"(s1[0]),   "=f"(s1[1]),   "=f"(s1[2]),   "=f"(s1[3]),
                            "=f"(s1[4]),   "=f"(s1[5]),   "=f"(s1[6]),   "=f"(s1[7]),
                            "=f"(s1[8]),   "=f"(s1[9]),   "=f"(s1[10]),  "=f"(s1[11]),
                            "=f"(s1[12]),  "=f"(s1[13]),  "=f"(s1[14]),  "=f"(s1[15]),
                            "=f"(s1[16]),  "=f"(s1[17]),  "=f"(s1[18]),  "=f"(s1[19]),
                            "=f"(s1[20]),  "=f"(s1[21]),  "=f"(s1[22]),  "=f"(s1[23]),
                            "=f"(s1[24]),  "=f"(s1[25]),  "=f"(s1[26]),  "=f"(s1[27]),
                            "=f"(s1[28]),  "=f"(s1[29]),  "=f"(s1[30]),  "=f"(s1[31]),
                            "=f"(s1[32]),  "=f"(s1[33]),  "=f"(s1[34]),  "=f"(s1[35]),
                            "=f"(s1[36]),  "=f"(s1[37]),  "=f"(s1[38]),  "=f"(s1[39]),
                            "=f"(s1[40]),  "=f"(s1[41]),  "=f"(s1[42]),  "=f"(s1[43]),
                            "=f"(s1[44]),  "=f"(s1[45]),  "=f"(s1[46]),  "=f"(s1[47]),
                            "=f"(s1[48]),  "=f"(s1[49]),  "=f"(s1[50]),  "=f"(s1[51]),
                            "=f"(s1[52]),  "=f"(s1[53]),  "=f"(s1[54]),  "=f"(s1[55]),
                            "=f"(s1[56]),  "=f"(s1[57]),  "=f"(s1[58]),  "=f"(s1[59]),
                            "=f"(s1[60]),  "=f"(s1[61]),  "=f"(s1[62]),  "=f"(s1[63])
                          : "r"(s_pipe_addr + (CONFIG::S::BN >> 1)));
              asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];\n"
                          : "=f"(s2[0]),   "=f"(s2[1]),   "=f"(s2[2]),   "=f"(s2[3]),
                            "=f"(s2[4]),   "=f"(s2[5]),   "=f"(s2[6]),   "=f"(s2[7]),
                            "=f"(s2[8]),   "=f"(s2[9]),   "=f"(s2[10]),  "=f"(s2[11]),
                            "=f"(s2[12]),  "=f"(s2[13]),  "=f"(s2[14]),  "=f"(s2[15]),
                            "=f"(s2[16]),  "=f"(s2[17]),  "=f"(s2[18]),  "=f"(s2[19]),
                            "=f"(s2[20]),  "=f"(s2[21]),  "=f"(s2[22]),  "=f"(s2[23]),
                            "=f"(s2[24]),  "=f"(s2[25]),  "=f"(s2[26]),  "=f"(s2[27]),
                            "=f"(s2[28]),  "=f"(s2[29]),  "=f"(s2[30]),  "=f"(s2[31])
                          : "r"(s_pipe_addr + (CONFIG::S::BN >> 1) + (CONFIG::S::BN >> 2)));

              // guarantee tcgen05.ld operations have been executed
              asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");

              // guarantee all (warp) prior tcgen05.ld operations are ordered before all subsequent tcgen05.mma operations
              asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");

              // arrive on warpgroup s tmem buffer empty barrier
              asm volatile("barrier.cta.arrive %0, %1;\n" :: "r"(CONFIG::SOFTMAX::EMPTY_BARRIER), "n"(WARPGROUP_SIZE) : "memory");

              // rmem -> tmem
              {
                // wait on p mma mbarrier
                const uint32_t p_mma_mbar_addr = p_pipe_mbar_addr + 8;
                mbarrier_try_wait(p_mma_mbar_addr, (bitfield >> 16) & 0x1);

                asm volatile("tcgen05.st.sync.aligned.32x32b.x64.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64};\n"
                            :: "r"(p_pipe_addr),
                               "r"(s_bf16[0][0]),  "r"(s_bf16[0][1]),  "r"(s_bf16[0][2]),  "r"(s_bf16[0][3]),
                               "r"(s_bf16[0][4]),  "r"(s_bf16[0][5]),  "r"(s_bf16[0][6]),  "r"(s_bf16[0][7]),
                               "r"(s_bf16[0][8]),  "r"(s_bf16[0][9]),  "r"(s_bf16[0][10]), "r"(s_bf16[0][11]),
                               "r"(s_bf16[0][12]), "r"(s_bf16[0][13]), "r"(s_bf16[0][14]), "r"(s_bf16[0][15]),
                               "r"(s_bf16[0][16]), "r"(s_bf16[0][17]), "r"(s_bf16[0][18]), "r"(s_bf16[0][19]),
                               "r"(s_bf16[0][20]), "r"(s_bf16[0][21]), "r"(s_bf16[0][22]), "r"(s_bf16[0][23]),
                               "r"(s_bf16[0][24]), "r"(s_bf16[0][25]), "r"(s_bf16[0][26]), "r"(s_bf16[0][27]),
                               "r"(s_bf16[0][28]), "r"(s_bf16[0][29]), "r"(s_bf16[0][30]), "r"(s_bf16[0][31]),
                               "r"(s_bf16[0][32]), "r"(s_bf16[0][33]), "r"(s_bf16[0][34]), "r"(s_bf16[0][35]),
                               "r"(s_bf16[0][36]), "r"(s_bf16[0][37]), "r"(s_bf16[0][38]), "r"(s_bf16[0][39]),
                               "r"(s_bf16[0][40]), "r"(s_bf16[0][41]), "r"(s_bf16[0][42]), "r"(s_bf16[0][43]),
                               "r"(s_bf16[0][44]), "r"(s_bf16[0][45]), "r"(s_bf16[0][46]), "r"(s_bf16[0][47]),
                               "r"(s_bf16[0][48]), "r"(s_bf16[0][49]), "r"(s_bf16[0][50]), "r"(s_bf16[0][51]),
                               "r"(s_bf16[0][52]), "r"(s_bf16[0][53]), "r"(s_bf16[0][54]), "r"(s_bf16[0][55]),
                               "r"(s_bf16[0][56]), "r"(s_bf16[0][57]), "r"(s_bf16[0][58]), "r"(s_bf16[0][59]),
                               "r"(s_bf16[0][60]), "r"(s_bf16[0][61]), "r"(s_bf16[0][62]), "r"(s_bf16[0][63]));

                // guarantee tcgen05.st operation has been executed
                asm volatile("tcgen05.wait::st.sync.aligned;\n" ::: "memory");

                // guarantee all (warp) prior tcgen05.st operations are ordered before all subsequent tcgen05.mma operations
                asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");

                // guarantee all (warpgroup) prior tcgen05.st operations have been executed and that p tmem buffer is full
                asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(CONFIG::SOFTMAX::FULL_BARRIER), "n"(WARPGROUP_SIZE) : "memory");
              }

              // compute row max
              float new_max = -INFINITY;
              #pragma unroll
              for (int i = 0; i < CONFIG::S::BN >> 2; i++) {
                new_max = fmaxf(new_max, s1[i]);
              }
              #pragma unroll
              for (int i = 0; i < CONFIG::S::BN >> 3; i++) {
                if (offset_n + (CONFIG::S::BN >> 2) + i <= diagonal) {
                  new_max = fmaxf(new_max, s2[i]);
                }
              }

              // conditional rescale
              new_max *= CONFIG::SOFTMAX::LAMBDA;
              const bool rescale = new_max - max > CONFIG::SOFTMAX::RESCALE_THRESHOLD;

              // update active max
              const float old_max = max;
              max = rescale ? new_max : max;

              // compute rescale factor
              const float rescale_factor = ex2_mufu(old_max - max);

              // wait on warp softmax-correction payload empty barrier
              asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(correction_payload_empty_barrier), "r"(2 * WARP_SIZE) : "memory");

              // store correction payload
              asm volatile("st.shared::cta.b32 [%0], %1;\n" :: "r"(correction_payload_addr), "f"(rescale_factor) : "memory");

              // arrive on warp softmax-correction payload full barrier
              asm volatile("barrier.cta.arrive %0, %1;\n" :: "r"(correction_payload_full_barrier), "r"(2 * WARP_SIZE) : "memory");

              // exponentiate via mufu
              #pragma unroll
              for (int i = 0; i < CONFIG::SOFTMAX::COUNTS::HALF::MUFU; i++) {
                s1[i] = ex2_mufu(__fmaf_rn(CONFIG::SOFTMAX::LAMBDA, s1[i], -max));
              }
              #pragma unroll
              for (int i = 0; i < CONFIG::SOFTMAX::COUNTS::QUARTER::MUFU; i++) {
                s2[i] = ex2_mufu(__fmaf_rn(CONFIG::SOFTMAX::LAMBDA, s2[i], -max));
              }

              // exponentiate via polynomial approximation
              #pragma unroll
              for (int i = 0; i < CONFIG::SOFTMAX::COUNTS::HALF::POLYNOMIAL; i++) {
                s1[CONFIG::SOFTMAX::COUNTS::HALF::MUFU + i] =
                  ex2_polynomial(__fmaf_rn(CONFIG::SOFTMAX::LAMBDA, s1[CONFIG::SOFTMAX::COUNTS::HALF::MUFU + i], -max));
              }
              #pragma unroll
              for (int i = 0; i < CONFIG::SOFTMAX::COUNTS::QUARTER::POLYNOMIAL; i++) {
                s2[CONFIG::SOFTMAX::COUNTS::QUARTER::MUFU + i] =
                  ex2_polynomial(__fmaf_rn(CONFIG::SOFTMAX::LAMBDA, s2[CONFIG::SOFTMAX::COUNTS::QUARTER::MUFU + i], -max));
              }

              // apply causal mask
              #pragma unroll
              for (int i = 0; i < CONFIG::S::BN >> 3; i++) {
                if (offset_n + (CONFIG::S::BN >> 2) + i > diagonal) {
                  s2[i] = 0.0f;
                }
              }

              // compute row sum
              float new_l = 0.0f;
              #pragma unroll
              for (int i = 0; i < CONFIG::S::BN >> 2; i++) {
                new_l += s1[i];
              }
              #pragma unroll
              for (int i = 0; i < CONFIG::S::BN >> 3; i++) {
                new_l += s2[i];
              }

              // update l
              l = __fmaf_rn(l, rescale_factor, new_l);

              // f32 -> bf16
              #pragma unroll
              for (int iter_pack = 0; iter_pack < CONFIG::S::BN >> 3; iter_pack++) {
                nv_bfloat162 packed = __float22bfloat162_rn({s1[iter_pack * 2], s1[iter_pack * 2 + 1]});
                s_bf16[1][iter_pack] = *reinterpret_cast<uint32_t*>(&packed);
              }
              #pragma unroll
              for (int iter_pack = 0; iter_pack < CONFIG::S::BN >> 4; iter_pack++) {
                nv_bfloat162 packed = __float22bfloat162_rn({s2[iter_pack * 2], s2[iter_pack * 2 + 1]});
                s_bf16[1][iter_pack + (CONFIG::S::BN >> 3)] = *reinterpret_cast<uint32_t*>(&packed);
              }
            } else {
              // tmem -> rmem
              float s1[CONFIG::S::BN >> 2];
              float s2[CONFIG::S::BN >> 3];
              float s3[CONFIG::S::BN >> 3];
              asm volatile("tcgen05.ld.sync.aligned.32x32b.x64.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, [%64];\n"
                          : "=f"(s1[0]),   "=f"(s1[1]),   "=f"(s1[2]),   "=f"(s1[3]),
                            "=f"(s1[4]),   "=f"(s1[5]),   "=f"(s1[6]),   "=f"(s1[7]),
                            "=f"(s1[8]),   "=f"(s1[9]),   "=f"(s1[10]),  "=f"(s1[11]),
                            "=f"(s1[12]),  "=f"(s1[13]),  "=f"(s1[14]),  "=f"(s1[15]),
                            "=f"(s1[16]),  "=f"(s1[17]),  "=f"(s1[18]),  "=f"(s1[19]),
                            "=f"(s1[20]),  "=f"(s1[21]),  "=f"(s1[22]),  "=f"(s1[23]),
                            "=f"(s1[24]),  "=f"(s1[25]),  "=f"(s1[26]),  "=f"(s1[27]),
                            "=f"(s1[28]),  "=f"(s1[29]),  "=f"(s1[30]),  "=f"(s1[31]),
                            "=f"(s1[32]),  "=f"(s1[33]),  "=f"(s1[34]),  "=f"(s1[35]),
                            "=f"(s1[36]),  "=f"(s1[37]),  "=f"(s1[38]),  "=f"(s1[39]),
                            "=f"(s1[40]),  "=f"(s1[41]),  "=f"(s1[42]),  "=f"(s1[43]),
                            "=f"(s1[44]),  "=f"(s1[45]),  "=f"(s1[46]),  "=f"(s1[47]),
                            "=f"(s1[48]),  "=f"(s1[49]),  "=f"(s1[50]),  "=f"(s1[51]),
                            "=f"(s1[52]),  "=f"(s1[53]),  "=f"(s1[54]),  "=f"(s1[55]),
                            "=f"(s1[56]),  "=f"(s1[57]),  "=f"(s1[58]),  "=f"(s1[59]),
                            "=f"(s1[60]),  "=f"(s1[61]),  "=f"(s1[62]),  "=f"(s1[63])
                          : "r"(s_pipe_addr + (CONFIG::S::BN >> 1)));
              asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];\n"
                          : "=f"(s2[0]),   "=f"(s2[1]),   "=f"(s2[2]),   "=f"(s2[3]),
                            "=f"(s2[4]),   "=f"(s2[5]),   "=f"(s2[6]),   "=f"(s2[7]),
                            "=f"(s2[8]),   "=f"(s2[9]),   "=f"(s2[10]),  "=f"(s2[11]),
                            "=f"(s2[12]),  "=f"(s2[13]),  "=f"(s2[14]),  "=f"(s2[15]),
                            "=f"(s2[16]),  "=f"(s2[17]),  "=f"(s2[18]),  "=f"(s2[19]),
                            "=f"(s2[20]),  "=f"(s2[21]),  "=f"(s2[22]),  "=f"(s2[23]),
                            "=f"(s2[24]),  "=f"(s2[25]),  "=f"(s2[26]),  "=f"(s2[27]),
                            "=f"(s2[28]),  "=f"(s2[29]),  "=f"(s2[30]),  "=f"(s2[31])
                          : "r"(s_pipe_addr + (CONFIG::S::BN >> 1) + (CONFIG::S::BN >> 2)));
              asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];\n"
                          : "=f"(s3[0]),   "=f"(s3[1]),   "=f"(s3[2]),   "=f"(s3[3]),
                            "=f"(s3[4]),   "=f"(s3[5]),   "=f"(s3[6]),   "=f"(s3[7]),
                            "=f"(s3[8]),   "=f"(s3[9]),   "=f"(s3[10]),  "=f"(s3[11]),
                            "=f"(s3[12]),  "=f"(s3[13]),  "=f"(s3[14]),  "=f"(s3[15]),
                            "=f"(s3[16]),  "=f"(s3[17]),  "=f"(s3[18]),  "=f"(s3[19]),
                            "=f"(s3[20]),  "=f"(s3[21]),  "=f"(s3[22]),  "=f"(s3[23]),
                            "=f"(s3[24]),  "=f"(s3[25]),  "=f"(s3[26]),  "=f"(s3[27]),
                            "=f"(s3[28]),  "=f"(s3[29]),  "=f"(s3[30]),  "=f"(s3[31])
                          : "r"(s_pipe_addr + (CONFIG::S::BN >> 1) + (CONFIG::S::BN >> 2) + (CONFIG::S::BN >> 3)));

              // guarantee tcgen05.ld operations have been executed
              asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");

              // guarantee all (warp) prior tcgen05.ld operations are ordered before all subsequent tcgen05.mma operations
              asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");

              // arrive on warpgroup s tmem buffer empty barrier
              asm volatile("barrier.cta.arrive %0, %1;\n" :: "r"(CONFIG::SOFTMAX::EMPTY_BARRIER), "n"(WARPGROUP_SIZE) : "memory");

              // rmem -> tmem
              {
                // wait on p mma mbarrier
                const uint32_t p_mma_mbar_addr = p_pipe_mbar_addr + 8;
                mbarrier_try_wait(p_mma_mbar_addr, (bitfield >> 16) & 0x1);

                asm volatile("tcgen05.st.sync.aligned.32x32b.x64.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64};\n"
                            :: "r"(p_pipe_addr),
                               "r"(s_bf16[0][0]),  "r"(s_bf16[0][1]),  "r"(s_bf16[0][2]),  "r"(s_bf16[0][3]),
                               "r"(s_bf16[0][4]),  "r"(s_bf16[0][5]),  "r"(s_bf16[0][6]),  "r"(s_bf16[0][7]),
                               "r"(s_bf16[0][8]),  "r"(s_bf16[0][9]),  "r"(s_bf16[0][10]), "r"(s_bf16[0][11]),
                               "r"(s_bf16[0][12]), "r"(s_bf16[0][13]), "r"(s_bf16[0][14]), "r"(s_bf16[0][15]),
                               "r"(s_bf16[0][16]), "r"(s_bf16[0][17]), "r"(s_bf16[0][18]), "r"(s_bf16[0][19]),
                               "r"(s_bf16[0][20]), "r"(s_bf16[0][21]), "r"(s_bf16[0][22]), "r"(s_bf16[0][23]),
                               "r"(s_bf16[0][24]), "r"(s_bf16[0][25]), "r"(s_bf16[0][26]), "r"(s_bf16[0][27]),
                               "r"(s_bf16[0][28]), "r"(s_bf16[0][29]), "r"(s_bf16[0][30]), "r"(s_bf16[0][31]),
                               "r"(s_bf16[0][32]), "r"(s_bf16[0][33]), "r"(s_bf16[0][34]), "r"(s_bf16[0][35]),
                               "r"(s_bf16[0][36]), "r"(s_bf16[0][37]), "r"(s_bf16[0][38]), "r"(s_bf16[0][39]),
                               "r"(s_bf16[0][40]), "r"(s_bf16[0][41]), "r"(s_bf16[0][42]), "r"(s_bf16[0][43]),
                               "r"(s_bf16[0][44]), "r"(s_bf16[0][45]), "r"(s_bf16[0][46]), "r"(s_bf16[0][47]),
                               "r"(s_bf16[0][48]), "r"(s_bf16[0][49]), "r"(s_bf16[0][50]), "r"(s_bf16[0][51]),
                               "r"(s_bf16[0][52]), "r"(s_bf16[0][53]), "r"(s_bf16[0][54]), "r"(s_bf16[0][55]),
                               "r"(s_bf16[0][56]), "r"(s_bf16[0][57]), "r"(s_bf16[0][58]), "r"(s_bf16[0][59]),
                               "r"(s_bf16[0][60]), "r"(s_bf16[0][61]), "r"(s_bf16[0][62]), "r"(s_bf16[0][63]));

                // guarantee tcgen05.st operation has been executed
                asm volatile("tcgen05.wait::st.sync.aligned;\n" ::: "memory");

                // guarantee all (warp) prior tcgen05.st operations are ordered before all subsequent tcgen05.mma operations
                asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");

                // guarantee all (warpgroup) prior tcgen05.st operations have been executed and that p tmem buffer is full
                asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(CONFIG::SOFTMAX::FULL_BARRIER), "n"(WARPGROUP_SIZE) : "memory");
              }

              // compute row max
              float new_max = -INFINITY;
              #pragma unroll
              for (int i = 0; i < CONFIG::S::BN >> 2; i++) {
                new_max = fmaxf(new_max, s1[i]);
              }
              #pragma unroll
              for (int i = 0; i < CONFIG::S::BN >> 3; i++) {
                new_max = fmaxf(new_max, s2[i]);
              }
              #pragma unroll
              for (int i = 0; i < CONFIG::S::BN >> 3; i++) {
                if (offset_n + (CONFIG::S::BN >> 2) + (CONFIG::S::BN >> 3) + i <= diagonal) {
                  new_max = fmaxf(new_max, s3[i]);
                }
              }

              // conditional rescale
              new_max *= CONFIG::SOFTMAX::LAMBDA;
              const bool rescale = new_max - max > CONFIG::SOFTMAX::RESCALE_THRESHOLD;

              // update active max
              const float old_max = max;
              max = rescale ? new_max : max;

              // compute rescale factor
              const float rescale_factor = ex2_mufu(old_max - max);

              // wait on warp softmax-correction payload empty barrier
              asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(correction_payload_empty_barrier), "r"(2 * WARP_SIZE) : "memory");

              // store correction payload
              asm volatile("st.shared::cta.b32 [%0], %1;\n" :: "r"(correction_payload_addr), "f"(rescale_factor) : "memory");

              // arrive on warp softmax-correction payload full barrier
              asm volatile("barrier.cta.arrive %0, %1;\n" :: "r"(correction_payload_full_barrier), "r"(2 * WARP_SIZE) : "memory");

              // exponentiate via mufu
              #pragma unroll
              for (int i = 0; i < CONFIG::SOFTMAX::COUNTS::HALF::MUFU; i++) {
                s1[i] = ex2_mufu(__fmaf_rn(CONFIG::SOFTMAX::LAMBDA, s1[i], -max));
              }
              #pragma unroll
              for (int i = 0; i < CONFIG::SOFTMAX::COUNTS::QUARTER::MUFU; i++) {
                s2[i] = ex2_mufu(__fmaf_rn(CONFIG::SOFTMAX::LAMBDA, s2[i], -max));
              }
              #pragma unroll
              for (int i = 0; i < CONFIG::SOFTMAX::COUNTS::QUARTER::MUFU; i++) {
                s3[i] = ex2_mufu(__fmaf_rn(CONFIG::SOFTMAX::LAMBDA, s3[i], -max));
              }

              // exponentiate via polynomial approximation
              #pragma unroll
              for (int i = 0; i < CONFIG::SOFTMAX::COUNTS::HALF::POLYNOMIAL; i++) {
                s1[CONFIG::SOFTMAX::COUNTS::HALF::MUFU + i] =
                  ex2_polynomial(__fmaf_rn(CONFIG::SOFTMAX::LAMBDA, s1[CONFIG::SOFTMAX::COUNTS::HALF::MUFU + i], -max));
              }
              #pragma unroll
              for (int i = 0; i < CONFIG::SOFTMAX::COUNTS::QUARTER::POLYNOMIAL; i++) {
                s2[CONFIG::SOFTMAX::COUNTS::QUARTER::MUFU + i] =
                  ex2_polynomial(__fmaf_rn(CONFIG::SOFTMAX::LAMBDA, s2[CONFIG::SOFTMAX::COUNTS::QUARTER::MUFU + i], -max));
              }
              #pragma unroll
              for (int i = 0; i < CONFIG::SOFTMAX::COUNTS::QUARTER::POLYNOMIAL; i++) {
                s3[CONFIG::SOFTMAX::COUNTS::QUARTER::MUFU + i] =
                  ex2_polynomial(__fmaf_rn(CONFIG::SOFTMAX::LAMBDA, s3[CONFIG::SOFTMAX::COUNTS::QUARTER::MUFU + i], -max));
              }

              // apply causal mask
              #pragma unroll
              for (int i = 0; i < CONFIG::S::BN >> 3; i++) {
                if (offset_n + (CONFIG::S::BN >> 2) + (CONFIG::S::BN >> 3) + i > diagonal) {
                  s3[i] = 0.0f;
                }
              }

              // compute row sum
              float new_l = 0.0f;
              #pragma unroll
              for (int i = 0; i < CONFIG::S::BN >> 2; i++) {
                new_l += s1[i];
              }
              #pragma unroll
              for (int i = 0; i < CONFIG::S::BN >> 3; i++) {
                new_l += s2[i];
                new_l += s3[i];
              }

              // update l
              l = __fmaf_rn(l, rescale_factor, new_l);

              // f32 -> bf16
              #pragma unroll
              for (int iter_pack = 0; iter_pack < CONFIG::S::BN >> 3; iter_pack++) {
                nv_bfloat162 packed = __float22bfloat162_rn({s1[iter_pack * 2], s1[iter_pack * 2 + 1]});
                s_bf16[1][iter_pack] = *reinterpret_cast<uint32_t*>(&packed);
              }
              #pragma unroll
              for (int iter_pack = 0; iter_pack < CONFIG::S::BN >> 4; iter_pack++) {
                nv_bfloat162 packed = __float22bfloat162_rn({s2[iter_pack * 2], s2[iter_pack * 2 + 1]});
                s_bf16[1][iter_pack + (CONFIG::S::BN >> 3)] = *reinterpret_cast<uint32_t*>(&packed);
              }
              #pragma unroll
              for (int iter_pack = 0; iter_pack < CONFIG::S::BN >> 4; iter_pack++) {
                nv_bfloat162 packed = __float22bfloat162_rn({s3[iter_pack * 2], s3[iter_pack * 2 + 1]});
                s_bf16[1][iter_pack + (CONFIG::S::BN >> 3) + (CONFIG::S::BN >> 4)] = *reinterpret_cast<uint32_t*>(&packed);
              }
            }

            // rmem -> tmem
            // wait on p mma mbarrier
            const uint32_t p_mma_mbar_addr = p_pipe_mbar_addr + 16 + 8;
            mbarrier_try_wait(p_mma_mbar_addr, (bitfield >> 16) & 0x1);

            asm volatile("tcgen05.st.sync.aligned.32x32b.x64.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64};\n"
                        :: "r"(p_pipe_addr + CONFIG::O::P_PIPE_BUFFER_WIDTH),
                           "r"(s_bf16[1][0]),  "r"(s_bf16[1][1]),  "r"(s_bf16[1][2]),  "r"(s_bf16[1][3]),
                           "r"(s_bf16[1][4]),  "r"(s_bf16[1][5]),  "r"(s_bf16[1][6]),  "r"(s_bf16[1][7]),
                           "r"(s_bf16[1][8]),  "r"(s_bf16[1][9]),  "r"(s_bf16[1][10]), "r"(s_bf16[1][11]),
                           "r"(s_bf16[1][12]), "r"(s_bf16[1][13]), "r"(s_bf16[1][14]), "r"(s_bf16[1][15]),
                           "r"(s_bf16[1][16]), "r"(s_bf16[1][17]), "r"(s_bf16[1][18]), "r"(s_bf16[1][19]),
                           "r"(s_bf16[1][20]), "r"(s_bf16[1][21]), "r"(s_bf16[1][22]), "r"(s_bf16[1][23]),
                           "r"(s_bf16[1][24]), "r"(s_bf16[1][25]), "r"(s_bf16[1][26]), "r"(s_bf16[1][27]),
                           "r"(s_bf16[1][28]), "r"(s_bf16[1][29]), "r"(s_bf16[1][30]), "r"(s_bf16[1][31]),
                           "r"(s_bf16[1][32]), "r"(s_bf16[1][33]), "r"(s_bf16[1][34]), "r"(s_bf16[1][35]),
                           "r"(s_bf16[1][36]), "r"(s_bf16[1][37]), "r"(s_bf16[1][38]), "r"(s_bf16[1][39]),
                           "r"(s_bf16[1][40]), "r"(s_bf16[1][41]), "r"(s_bf16[1][42]), "r"(s_bf16[1][43]),
                           "r"(s_bf16[1][44]), "r"(s_bf16[1][45]), "r"(s_bf16[1][46]), "r"(s_bf16[1][47]),
                           "r"(s_bf16[1][48]), "r"(s_bf16[1][49]), "r"(s_bf16[1][50]), "r"(s_bf16[1][51]),
                           "r"(s_bf16[1][52]), "r"(s_bf16[1][53]), "r"(s_bf16[1][54]), "r"(s_bf16[1][55]),
                           "r"(s_bf16[1][56]), "r"(s_bf16[1][57]), "r"(s_bf16[1][58]), "r"(s_bf16[1][59]),
                           "r"(s_bf16[1][60]), "r"(s_bf16[1][61]), "r"(s_bf16[1][62]), "r"(s_bf16[1][63]));

            // guarantee tcgen05.st operation has been executed
            asm volatile("tcgen05.wait::st.sync.aligned;\n" ::: "memory");

            // guarantee all (warp) prior tcgen05.st operations are ordered before all subsequent tcgen05.mma operations
            asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");

            // guarantee all (warpgroup) prior tcgen05.st operations have been executed and that p tmem buffer is full
            asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(CONFIG::SOFTMAX::FULL_BARRIER), "n"(WARPGROUP_SIZE) : "memory");

            // cta 0 and cta 1 execute mbarrier arrive operation on cta 0 p softmax mbarrier
            if (softmax_warp_id == 0 && elect_thread()) {
              const uint32_t p_softmax_mbar_addr = (p_pipe_mbar_addr + 16) & 0xFEFFFFFF;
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
      asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(CONFIG::SOFTMAX::STORE_PAYLOAD_EMPTY_BARRIER), "r"(2 * WARPGROUP_SIZE) : "memory");

      // store store payload
      asm volatile("st.shared::cta.b32 [%0], %1;\n" :: "r"(store_payload_addr), "f"(l) : "memory");

      // arrive on warpgroup softmax-store payload full barrier
      asm volatile("barrier.cta.arrive %0, %1;\n" :: "r"(CONFIG::SOFTMAX::STORE_PAYLOAD_FULL_BARRIER), "r"(2 * WARPGROUP_SIZE) : "memory");
    }
  } else if (warpgroup_id == 2) {
    // request registers
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(88));

    uint32_t cluster_id;
    asm volatile("mov.u32 %0, %%clusterid.x;\n" : "=r"(cluster_id));

    uint32_t cta_rank;
    asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(cta_rank));

    uint32_t lane_id;
    asm volatile("mov.u32 %0, %%laneid;\n" : "=r"(lane_id));

    const uint32_t correction_warp_id = warp_id % 4;
    const uint32_t correction_lane_id = (correction_warp_id * WARP_SIZE) + lane_id;
    
    const uint32_t num_tasks = g.T / CONFIG::O::TASK_HEIGHT;

    uint32_t p_buf_idx = 0;

    const uint32_t o_pipe_addr = __tmem_base_addr + (((cta_rank * 128) + (correction_warp_id * 32)) << 16) + CONFIG::O::O_PIPE_OFFSET;
    const uint32_t o_pipe_mbar_addr = __mbar_base_addr + CONFIG::O::O_PIPE_MBAR_OFFSET;
    const uint32_t p_pipe_mbar_addr = __mbar_base_addr + CONFIG::O::P_PIPE_MBAR_OFFSET;

    const uint32_t correction_payload_empty_barrier = CONFIG::SOFTMAX::CORRECTION_PAYLOAD_EMPTY_BARRIER + correction_warp_id;
    const uint32_t correction_payload_full_barrier = CONFIG::SOFTMAX::CORRECTION_PAYLOAD_FULL_BARRIER + correction_warp_id;
    const uint32_t correction_payload_addr = __smem_base_addr + CONFIG::SOFTMAX::CORRECTION_PAYLOAD_PIPE_OFFSET + (correction_lane_id * CONFIG::SOFTMAX::CORRECTION_PAYLOAD_PIPE_BUFFER_SIZE);

    // arrive on warp softmax-correction payload empty barrier to start cycle
    asm volatile("barrier.cta.arrive %0, %1;\n" :: "r"(correction_payload_empty_barrier), "r"(2 * WARP_SIZE) : "memory");

    for (int task_id = cluster_id; task_id < num_tasks; task_id += NUM_CLUSTERS) {
      const uint32_t task_start_m = task_id * CONFIG::O::TASK_HEIGHT;
      const uint32_t task_finish_m = task_start_m + CONFIG::O::TASK_HEIGHT;
      const uint32_t num_p_tiles = (task_finish_m + (CONFIG::S::BN - 1)) / CONFIG::O::BK;

      #pragma unroll
      for (int iter_p = 0; iter_p < num_p_tiles; iter_p++) {
        // wait on warp softmax-correction payload full barrier
        asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(correction_payload_full_barrier), "r"(2 * WARP_SIZE) : "memory");

        // load correction payload
        float rescale_factor;
        asm volatile("ld.shared::cta.b32 %0, [%1];\n" : "=f"(rescale_factor) : "r"(correction_payload_addr));

        // arrive on warp softmax-correction payload empty barrier
        asm volatile("barrier.cta.arrive %0, %1;\n" :: "r"(correction_payload_empty_barrier), "r"(2 * WARP_SIZE) : "memory");

        // conditional rescale
        const bool lane_rescale = rescale_factor != 1.0f;
        const bool warp_rescale = __any_sync(0xffffffffu, lane_rescale);

        if (warp_rescale) {
          #pragma unroll 1
          for (int iter_stage = 0; iter_stage < CONFIG::O::BN >> 6; iter_stage++) {
            // tmem -> rmem
            float o[CONFIG::O::BN >> 1];
            const uint32_t tmem_addr = o_pipe_addr + (iter_stage * CONFIG::O::BN >> 1);
            asm volatile("tcgen05.ld.sync.aligned.32x32b.x64.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, [%64];\n"
                        : "=f"(o[0]),   "=f"(o[1]),   "=f"(o[2]),   "=f"(o[3]),
                          "=f"(o[4]),   "=f"(o[5]),   "=f"(o[6]),   "=f"(o[7]),
                          "=f"(o[8]),   "=f"(o[9]),   "=f"(o[10]),  "=f"(o[11]),
                          "=f"(o[12]),  "=f"(o[13]),  "=f"(o[14]),  "=f"(o[15]),
                          "=f"(o[16]),  "=f"(o[17]),  "=f"(o[18]),  "=f"(o[19]),
                          "=f"(o[20]),  "=f"(o[21]),  "=f"(o[22]),  "=f"(o[23]),
                          "=f"(o[24]),  "=f"(o[25]),  "=f"(o[26]),  "=f"(o[27]),
                          "=f"(o[28]),  "=f"(o[29]),  "=f"(o[30]),  "=f"(o[31]),
                          "=f"(o[32]),  "=f"(o[33]),  "=f"(o[34]),  "=f"(o[35]),
                          "=f"(o[36]),  "=f"(o[37]),  "=f"(o[38]),  "=f"(o[39]),
                          "=f"(o[40]),  "=f"(o[41]),  "=f"(o[42]),  "=f"(o[43]),
                          "=f"(o[44]),  "=f"(o[45]),  "=f"(o[46]),  "=f"(o[47]),
                          "=f"(o[48]),  "=f"(o[49]),  "=f"(o[50]),  "=f"(o[51]),
                          "=f"(o[52]),  "=f"(o[53]),  "=f"(o[54]),  "=f"(o[55]),
                          "=f"(o[56]),  "=f"(o[57]),  "=f"(o[58]),  "=f"(o[59]),
                          "=f"(o[60]),  "=f"(o[61]),  "=f"(o[62]),  "=f"(o[63])
                        : "r"(tmem_addr));

            // guarantee tcgen05.ld operation has been executed
            asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");

            // rescale o
            #pragma unroll
            for (int i = 0; i < CONFIG::O::BN >> 1; i++) {
              o[i] *= rescale_factor;
            }

            // rmem -> tmem
            asm volatile("tcgen05.st.sync.aligned.32x32b.x64.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64};\n"
                        :: "r"(tmem_addr)
                           "f"(o[0]),   "f"(o[1]),   "f"(o[2]),   "f"(o[3]),
                           "f"(o[4]),   "f"(o[5]),   "f"(o[6]),   "f"(o[7]),
                           "f"(o[8]),   "f"(o[9]),   "f"(o[10]),  "f"(o[11]),
                           "f"(o[12]),  "f"(o[13]),  "f"(o[14]),  "f"(o[15]),
                           "f"(o[16]),  "f"(o[17]),  "f"(o[18]),  "f"(o[19]),
                           "f"(o[20]),  "f"(o[21]),  "f"(o[22]),  "f"(o[23]),
                           "f"(o[24]),  "f"(o[25]),  "f"(o[26]),  "f"(o[27]),
                           "f"(o[28]),  "f"(o[29]),  "f"(o[30]),  "f"(o[31]),
                           "f"(o[32]),  "f"(o[33]),  "f"(o[34]),  "f"(o[35]),
                           "f"(o[36]),  "f"(o[37]),  "f"(o[38]),  "f"(o[39]),
                           "f"(o[40]),  "f"(o[41]),  "f"(o[42]),  "f"(o[43]),
                           "f"(o[44]),  "f"(o[45]),  "f"(o[46]),  "f"(o[47]),
                           "f"(o[48]),  "f"(o[49]),  "f"(o[50]),  "f"(o[51]),
                           "f"(o[52]),  "f"(o[53]),  "f"(o[54]),  "f"(o[55]),
                           "f"(o[56]),  "f"(o[57]),  "f"(o[58]),  "f"(o[59]),
                           "f"(o[60]),  "f"(o[61]),  "f"(o[62]),  "f"(o[63]));

            // guarantee tcgen05.st operation has been executed
            asm volatile("tcgen05.wait::st.sync.aligned;\n" ::: "memory");
          }

          // guarantee all (thread) prior tcgen05.st operations are ordered before all subsequent tcgen05.mma operations
          asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");
        }

        // guarantee all (warpgroup) prior tcgen05.st operations have been executed and that o tmem buffer is completely full
        asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(CONFIG::O::CORRECTION_BARRIER), "n"(WARPGROUP_SIZE) : "memory");

        // cta 0 and cta 1 execute mbarrier arrive operation on cta 0 p softmax mbarrier
        if (correction_warp_id == 0 && elect_thread()) {
          const uint32_t p_softmax_mbar_addr = (p_pipe_mbar_addr + (p_buf_idx * 16)) & 0xFEFFFFFF;
          asm volatile("mbarrier.arrive.relaxed.cta.shared::cluster.b64 _, [%0];\n" :: "r"(p_softmax_mbar_addr) : "memory");
        }

        // cycle through p pipe buffers
        p_buf_idx = (p_buf_idx + 1) % CONFIG::O::P_PIPE_DEPTH;
      }
    }
  } else {
    // request registers
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(152));

    uint32_t cluster_id;
    asm volatile("mov.u32 %0, %%clusterid.x;\n" : "=r"(cluster_id));

    uint32_t cta_rank;
    asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(cta_rank));

    uint32_t lane_id;
    asm volatile("mov.u32 %0, %%laneid;\n" : "=r"(lane_id));

    const uint32_t store_warp_id = warp_id % 4;
    const uint32_t store_lane_id = (store_warp_id * WARP_SIZE) + lane_id;

    const uint32_t num_tasks = g.T / CONFIG::O::TASK_HEIGHT;

    const uint32_t o_pipe_addr = __tmem_base_addr + CONFIG::O::O_PIPE_OFFSET + (((cta_rank * 128) + (store_warp_id * 32)) << 16);
    const uint32_t store_pipe_addr = __smem_base_addr + CONFIG::O::STORE_PIPE_OFFSET;

    const uint32_t o_pipe_mbar_addr = __mbar_base_addr + CONFIG::O::O_PIPE_MBAR_OFFSET;
    const uint32_t tmem_dealloc_mbar_addr = __mbar_base_addr + CONFIG::TMEM_DEALLOC_MBAR_OFFSET;

    const uint32_t store_payload_addr = __smem_base_addr + CONFIG::SOFTMAX::STORE_PAYLOAD_PIPE_OFFSET + (store_lane_id * CONFIG::SOFTMAX::STORE_PAYLOAD_PIPE_BUFFER_SIZE);

    uint32_t bitfield = 0xFFFF0000;
    uint32_t buf_idx = 0;

    // create o cache policy
    uint64_t o_cache_policy;
    constexpr float o_fraction = 1.0f;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, %1;\n" : "=l"(o_cache_policy) : "f"(o_fraction));

    // arrive on warpgroup softmax-store payload empty barrier to start cycle
    asm volatile("barrier.cta.arrive %0, %1;\n" :: "r"(CONFIG::SOFTMAX::STORE_PAYLOAD_EMPTY_BARRIER), "r"(2 * WARPGROUP_SIZE) : "memory");

    for (int task_id = cluster_id; task_id < num_tasks; task_id += NUM_CLUSTERS) {
      const uint32_t offset_m = (task_id * CONFIG::O::TASK_HEIGHT) + (cta_rank * CONFIG::O::BM);

      // wait on warpgroup softmax-store payload full barrier
      asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(CONFIG::SOFTMAX::STORE_PAYLOAD_FULL_BARRIER), "r"(2 * WARPGROUP_SIZE) : "memory");

      // load store payload
      float normalizer;
      asm volatile("ld.shared::cta.b32 %0, [%1];\n" : "=f"(normalizer) : "r"(store_payload_addr));

      // arrive on warpgroup softmax-store empty barrier
      asm volatile("barrier.cta.arrive %0, %1;\n" :: "r"(CONFIG::SOFTMAX::STORE_PAYLOAD_EMPTY_BARRIER), "r"(2 * WARPGROUP_SIZE) : "memory");

      // compute normalizer inverse
      const float norm_inv = 1 / normalizer;

      // wait on o compute mbarrier
      const uint32_t compute_mbar_addr = o_pipe_mbar_addr;
      mbarrier_try_wait(compute_mbar_addr, bitfield & 0x1);

      // // tmem -> rmem
      // float o[CONFIG::O::BN >> 1];
      // asm volatile("tcgen05.ld.sync.aligned.32x32b.x64.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, [%64];\n"
      //             : "=f"(o[0]),   "=f"(o[1]),   "=f"(o[2]),   "=f"(o[3]),
      //               "=f"(o[4]),   "=f"(o[5]),   "=f"(o[6]),   "=f"(o[7]),
      //               "=f"(o[8]),   "=f"(o[9]),   "=f"(o[10]),  "=f"(o[11]),
      //               "=f"(o[12]),  "=f"(o[13]),  "=f"(o[14]),  "=f"(o[15]),
      //               "=f"(o[16]),  "=f"(o[17]),  "=f"(o[18]),  "=f"(o[19]),
      //               "=f"(o[20]),  "=f"(o[21]),  "=f"(o[22]),  "=f"(o[23]),
      //               "=f"(o[24]),  "=f"(o[25]),  "=f"(o[26]),  "=f"(o[27]),
      //               "=f"(o[28]),  "=f"(o[29]),  "=f"(o[30]),  "=f"(o[31]),
      //               "=f"(o[32]),  "=f"(o[33]),  "=f"(o[34]),  "=f"(o[35]),
      //               "=f"(o[36]),  "=f"(o[37]),  "=f"(o[38]),  "=f"(o[39]),
      //               "=f"(o[40]),  "=f"(o[41]),  "=f"(o[42]),  "=f"(o[43]),
      //               "=f"(o[44]),  "=f"(o[45]),  "=f"(o[46]),  "=f"(o[47]),
      //               "=f"(o[48]),  "=f"(o[49]),  "=f"(o[50]),  "=f"(o[51]),
      //               "=f"(o[52]),  "=f"(o[53]),  "=f"(o[54]),  "=f"(o[55]),
      //               "=f"(o[56]),  "=f"(o[57]),  "=f"(o[58]),  "=f"(o[59]),
      //               "=f"(o[60]),  "=f"(o[61]),  "=f"(o[62]),  "=f"(o[63])
      //             : "r"(o_pipe_addr));

      // // guarantee tcgen05.ld operation has been executed
      // asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");

      // // normalize o
      // #pragma unroll
      // for (int i = 0; i < CONFIG::O::BN >> 1; i++) {
      //   o[i] *= norm_inv;
      // }

      // // f32 -> bf16
      // uint32_t o_bf16[CONFIG::O::BN >> 1];
      // #pragma unroll
      // for (int iter_pack = 0; iter_pack < CONFIG::O::BN >> 2; iter_pack++) {
      //   nv_bfloat162 packed = __float22bfloat162_rn({o[iter_pack * 2], o[iter_pack * 2 + 1]});
      //   o_bf16[iter_pack] = *reinterpret_cast<uint32_t*>(&packed);
      // }

      // asm volatile("tcgen05.ld.sync.aligned.32x32b.x64.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, [%64];\n"
      //             : "=f"(o[0]),   "=f"(o[1]),   "=f"(o[2]),   "=f"(o[3]),
      //               "=f"(o[4]),   "=f"(o[5]),   "=f"(o[6]),   "=f"(o[7]),
      //               "=f"(o[8]),   "=f"(o[9]),   "=f"(o[10]),  "=f"(o[11]),
      //               "=f"(o[12]),  "=f"(o[13]),  "=f"(o[14]),  "=f"(o[15]),
      //               "=f"(o[16]),  "=f"(o[17]),  "=f"(o[18]),  "=f"(o[19]),
      //               "=f"(o[20]),  "=f"(o[21]),  "=f"(o[22]),  "=f"(o[23]),
      //               "=f"(o[24]),  "=f"(o[25]),  "=f"(o[26]),  "=f"(o[27]),
      //               "=f"(o[28]),  "=f"(o[29]),  "=f"(o[30]),  "=f"(o[31]),
      //               "=f"(o[32]),  "=f"(o[33]),  "=f"(o[34]),  "=f"(o[35]),
      //               "=f"(o[36]),  "=f"(o[37]),  "=f"(o[38]),  "=f"(o[39]),
      //               "=f"(o[40]),  "=f"(o[41]),  "=f"(o[42]),  "=f"(o[43]),
      //               "=f"(o[44]),  "=f"(o[45]),  "=f"(o[46]),  "=f"(o[47]),
      //               "=f"(o[48]),  "=f"(o[49]),  "=f"(o[50]),  "=f"(o[51]),
      //               "=f"(o[52]),  "=f"(o[53]),  "=f"(o[54]),  "=f"(o[55]),
      //               "=f"(o[56]),  "=f"(o[57]),  "=f"(o[58]),  "=f"(o[59]),
      //               "=f"(o[60]),  "=f"(o[61]),  "=f"(o[62]),  "=f"(o[63])
      //             : "r"(o_pipe_addr + (CONFIG::O::BN >> 1)));

      // // guarantee tcgen05.ld operation has been executed
      // asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");

      // // guarantee all (warp) prior tcgen05.ld operations are ordered before all subsequent tcgen05.mma operations
      // asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");

      // // guarantee all (warpgroup) prior tcgen05.ld operations have been executed and that o tmem buffer is completely drained
      // asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(CONFIG::O::STORE_BARRIER), "n"(WARPGROUP_SIZE) : "memory");

      // // cta 0 and cta 1 execute mbarrier arrive operation on cta 0 o drain mbarrier
      // if (store_warp_id == 0 && elect_thread()) {
      //   const uint32_t drain_mbar_addr = (compute_mbar_addr + 8) & 0xFEFFFFFF;
      //   asm volatile("mbarrier.arrive.relaxed.cta.shared::cluster.b64 _, [%0];\n" :: "r"(drain_mbar_addr) : "memory");
      // }

      // // normalize o
      // #pragma unroll
      // for (int i = 0; i < CONFIG::O::BN >> 1; i++) {
      //   o[i] *= norm_inv;
      // }

      // // f32 -> bf16
      // #pragma unroll
      // for (int iter_pack = 0; iter_pack < CONFIG::O::BN >> 2; iter_pack++) {
      //   nv_bfloat162 packed = __float22bfloat162_rn({o[iter_pack * 2], o[iter_pack * 2 + 1]});
      //   o_bf16[32 + iter_pack] = *reinterpret_cast<uint32_t*>(&packed);
      // }

      // tmem -> rmem
      float o[CONFIG::O::BN];
      asm volatile("tcgen05.ld.sync.aligned.32x32b.x64.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, [%64];\n"
                  : "=f"(o[0]),   "=f"(o[1]),   "=f"(o[2]),   "=f"(o[3]),
                    "=f"(o[4]),   "=f"(o[5]),   "=f"(o[6]),   "=f"(o[7]),
                    "=f"(o[8]),   "=f"(o[9]),   "=f"(o[10]),  "=f"(o[11]),
                    "=f"(o[12]),  "=f"(o[13]),  "=f"(o[14]),  "=f"(o[15]),
                    "=f"(o[16]),  "=f"(o[17]),  "=f"(o[18]),  "=f"(o[19]),
                    "=f"(o[20]),  "=f"(o[21]),  "=f"(o[22]),  "=f"(o[23]),
                    "=f"(o[24]),  "=f"(o[25]),  "=f"(o[26]),  "=f"(o[27]),
                    "=f"(o[28]),  "=f"(o[29]),  "=f"(o[30]),  "=f"(o[31]),
                    "=f"(o[32]),  "=f"(o[33]),  "=f"(o[34]),  "=f"(o[35]),
                    "=f"(o[36]),  "=f"(o[37]),  "=f"(o[38]),  "=f"(o[39]),
                    "=f"(o[40]),  "=f"(o[41]),  "=f"(o[42]),  "=f"(o[43]),
                    "=f"(o[44]),  "=f"(o[45]),  "=f"(o[46]),  "=f"(o[47]),
                    "=f"(o[48]),  "=f"(o[49]),  "=f"(o[50]),  "=f"(o[51]),
                    "=f"(o[52]),  "=f"(o[53]),  "=f"(o[54]),  "=f"(o[55]),
                    "=f"(o[56]),  "=f"(o[57]),  "=f"(o[58]),  "=f"(o[59]),
                    "=f"(o[60]),  "=f"(o[61]),  "=f"(o[62]),  "=f"(o[63])
                  : "r"(o_pipe_addr));
      asm volatile("tcgen05.ld.sync.aligned.32x32b.x64.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, [%64];\n"
                  : "=f"(o[64]),  "=f"(o[65]),  "=f"(o[66]),  "=f"(o[67]),
                    "=f"(o[68]),  "=f"(o[69]),  "=f"(o[70]),  "=f"(o[71]),
                    "=f"(o[72]),  "=f"(o[73]),  "=f"(o[74]),  "=f"(o[75]),
                    "=f"(o[76]),  "=f"(o[77]),  "=f"(o[78]),  "=f"(o[79]),
                    "=f"(o[80]),  "=f"(o[81]),  "=f"(o[82]),  "=f"(o[83]),
                    "=f"(o[84]),  "=f"(o[85]),  "=f"(o[86]),  "=f"(o[87]),
                    "=f"(o[88]),  "=f"(o[89]),  "=f"(o[90]),  "=f"(o[91]),
                    "=f"(o[92]),  "=f"(o[93]),  "=f"(o[94]),  "=f"(o[95]),
                    "=f"(o[96]),  "=f"(o[97]),  "=f"(o[98]),  "=f"(o[99]),
                    "=f"(o[100]), "=f"(o[101]), "=f"(o[102]), "=f"(o[103]),
                    "=f"(o[104]), "=f"(o[105]), "=f"(o[106]), "=f"(o[107]),
                    "=f"(o[108]), "=f"(o[109]), "=f"(o[110]), "=f"(o[111]),
                    "=f"(o[112]), "=f"(o[113]), "=f"(o[114]), "=f"(o[115]),
                    "=f"(o[116]), "=f"(o[117]), "=f"(o[118]), "=f"(o[119]),
                    "=f"(o[120]), "=f"(o[121]), "=f"(o[122]), "=f"(o[123]),
                    "=f"(o[124]), "=f"(o[125]), "=f"(o[126]), "=f"(o[127])
                  : "r"(o_pipe_addr + (CONFIG::O::BN >> 1)));
      // // asm volatile("tcgen05.ld.sync.aligned.32x32b.x128.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111, %112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127}, [%128];\n"
      // //             : "=f"(o[0]),   "=f"(o[1]),   "=f"(o[2]),   "=f"(o[3]),
      // //               "=f"(o[4]),   "=f"(o[5]),   "=f"(o[6]),   "=f"(o[7]),
      // //               "=f"(o[8]),   "=f"(o[9]),   "=f"(o[10]),  "=f"(o[11]),
      // //               "=f"(o[12]),  "=f"(o[13]),  "=f"(o[14]),  "=f"(o[15]),
      // //               "=f"(o[16]),  "=f"(o[17]),  "=f"(o[18]),  "=f"(o[19]),
      // //               "=f"(o[20]),  "=f"(o[21]),  "=f"(o[22]),  "=f"(o[23]),
      // //               "=f"(o[24]),  "=f"(o[25]),  "=f"(o[26]),  "=f"(o[27]),
      // //               "=f"(o[28]),  "=f"(o[29]),  "=f"(o[30]),  "=f"(o[31]),
      // //               "=f"(o[32]),  "=f"(o[33]),  "=f"(o[34]),  "=f"(o[35]),
      // //               "=f"(o[36]),  "=f"(o[37]),  "=f"(o[38]),  "=f"(o[39]),
      // //               "=f"(o[40]),  "=f"(o[41]),  "=f"(o[42]),  "=f"(o[43]),
      // //               "=f"(o[44]),  "=f"(o[45]),  "=f"(o[46]),  "=f"(o[47]),
      // //               "=f"(o[48]),  "=f"(o[49]),  "=f"(o[50]),  "=f"(o[51]),
      // //               "=f"(o[52]),  "=f"(o[53]),  "=f"(o[54]),  "=f"(o[55]),
      // //               "=f"(o[56]),  "=f"(o[57]),  "=f"(o[58]),  "=f"(o[59]),
      // //               "=f"(o[60]),  "=f"(o[61]),  "=f"(o[62]),  "=f"(o[63]),
      // //               "=f"(o[64]),  "=f"(o[65]),  "=f"(o[66]),  "=f"(o[67]),
      // //               "=f"(o[68]),  "=f"(o[69]),  "=f"(o[70]),  "=f"(o[71]),
      // //               "=f"(o[72]),  "=f"(o[73]),  "=f"(o[74]),  "=f"(o[75]),
      // //               "=f"(o[76]),  "=f"(o[77]),  "=f"(o[78]),  "=f"(o[79]),
      // //               "=f"(o[80]),  "=f"(o[81]),  "=f"(o[82]),  "=f"(o[83]),
      // //               "=f"(o[84]),  "=f"(o[85]),  "=f"(o[86]),  "=f"(o[87]),
      // //               "=f"(o[88]),  "=f"(o[89]),  "=f"(o[90]),  "=f"(o[91]),
      // //               "=f"(o[92]),  "=f"(o[93]),  "=f"(o[94]),  "=f"(o[95]),
      // //               "=f"(o[96]),  "=f"(o[97]),  "=f"(o[98]),  "=f"(o[99]),
      // //               "=f"(o[100]), "=f"(o[101]), "=f"(o[102]), "=f"(o[103]),
      // //               "=f"(o[104]), "=f"(o[105]), "=f"(o[106]), "=f"(o[107]),
      // //               "=f"(o[108]), "=f"(o[109]), "=f"(o[110]), "=f"(o[111]),
      // //               "=f"(o[112]), "=f"(o[113]), "=f"(o[114]), "=f"(o[115]),
      // //               "=f"(o[116]), "=f"(o[117]), "=f"(o[118]), "=f"(o[119]),
      // //               "=f"(o[120]), "=f"(o[121]), "=f"(o[122]), "=f"(o[123]),
      // //               "=f"(o[124]), "=f"(o[125]), "=f"(o[126]), "=f"(o[127])
      // //             : "r"(o_pipe_addr));

      // guarantee tcgen05.ld operation has been executed
      asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");

      // guarantee all (warp) prior tcgen05.ld operations are ordered before all subsequent tcgen05.mma operations
      asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");

      // guarantee all (warpgroup) prior tcgen05.ld operations have been executed and that o tmem buffer is completely drained
      asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(CONFIG::O::STORE_BARRIER), "n"(WARPGROUP_SIZE) : "memory");

      // cta 0 and cta 1 execute mbarrier arrive operation on cta 0 o drain mbarrier
      if (store_warp_id == 0 && elect_thread()) {
        const uint32_t drain_mbar_addr = (compute_mbar_addr + 8) & 0xFEFFFFFF;
        asm volatile("mbarrier.arrive.relaxed.cta.shared::cluster.b64 _, [%0];\n" :: "r"(drain_mbar_addr) : "memory");
      }

      // normalize o
      #pragma unroll
      for (int i = 0; i < CONFIG::O::BN; i++) {
        o[i] *= norm_inv;
      }

      // f32 -> bf16
      uint32_t o_bf16[CONFIG::O::BN >> 1];
      #pragma unroll
      for (int iter_pack = 0; iter_pack < CONFIG::O::BN >> 1; iter_pack++) {
        nv_bfloat162 packed = __float22bfloat162_rn({o[iter_pack * 2], o[iter_pack * 2 + 1]});
        o_bf16[iter_pack] = *reinterpret_cast<uint32_t*>(&packed);
      }

      // rmem -> gmem
      for (int iter_stage = 0; iter_stage < CONFIG::O::STORE_STAGES; iter_stage++) {
        const uint32_t stage_offset_idx = iter_stage * (CONFIG::STORE_TMA_K >> 1);

        const uint32_t store_buf_base_addr = store_pipe_addr + (buf_idx * CONFIG::O::STORE_PIPE_BUFFER_SIZE);
        const uint32_t warp_base_addr = store_buf_base_addr + (store_warp_id * 32 * CONFIG::O::STORE_PIPE_BUFFER_WIDTH);
        const uint32_t swizzle_base_addr = warp_base_addr + ((lane_id >> 3) * 8 * CONFIG::O::STORE_PIPE_BUFFER_WIDTH);

        // rmem -> smem
        const uint32_t row = lane_id & 0x7;
        const uint32_t row_offset = row * CONFIG::O::STORE_PIPE_BUFFER_WIDTH;
        #pragma unroll
        for (int n = 0; n < CONFIG::STORE_TMA_K >> 3; n++) {
          const uint32_t swizzle_col = n ^ row;
          const uint32_t swizzle_offset = row_offset + (swizzle_col * 16);

          const uint32_t swizzle_addr = swizzle_base_addr + swizzle_offset;
          const uint32_t idx = stage_offset_idx + (n * 4);
          asm volatile("st.shared::cta.v4.b32 [%0], {%1, %2, %3, %4};\n"
                      :: "r"(swizzle_addr), "r"(o_bf16[idx]), "r"(o_bf16[idx + 1]), "r"(o_bf16[idx + 2]), "r"(o_bf16[idx + 3]) : "memory");
        }

        // guarantee all (warpgroup) st.shared::cta operations have been executed
        asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(CONFIG::O::STORE_BARRIER), "n"(WARPGROUP_SIZE) : "memory");

        // smem -> gmem
        if (store_warp_id == 0 && elect_thread()) {
          // guarantee all st.shared::cta operations are visible to async proxy
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");

          // issue tma store
          asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.tile.bulk_group.L2::cache_hint [%0, {%1, %2, %3}], [%4], %5;\n"
                      :: "l"((const void*)&g.o_tmap), "r"(0), "r"(offset_m), "r"(iter_stage), "r"(store_buf_base_addr), "l"(o_cache_policy) : "memory");

          // commit tma
          asm volatile("cp.async.bulk.commit_group;\n");
        }

        // cycle through o store pipe buffers
        buf_idx = (buf_idx + 1) % CONFIG::O::STORE_PIPE_DEPTH;
      }

      // flip o compute phase
      bitfield ^= 0x1;
    }

    if (store_warp_id == 0) {
      // cta 0 and cta 1 execute mbarrier arrive operation on peer tmem dealloc mbarrier
      if (elect_thread()) {
        asm volatile("mbarrier.arrive.relaxed.cta.shared::cluster.b64 _, [%0];\n" :: "r"(tmem_dealloc_mbar_addr ^ (1 << 24)) : "memory");
      }

      // deallocate tmem
      mbarrier_try_wait(tmem_dealloc_mbar_addr, 0);
      asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, %1;\n" :: "r"(__tmem_base_addr), "r"(512));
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

template<typename CONFIG>
__host__ void run(uint32_t T) {
  std::cout << "Shape - B: " << 1 << ", T: " << T << ", h: " << 1 << ", d: " << CONFIG::D << std::endl;

  // allocate device memory
  __nv_bfloat16* q_ptr;
  __nv_bfloat16* k_ptr;
  __nv_bfloat16* v_ptr;
  __nv_bfloat16* o_ptr;

  const size_t size_q = size_t(T) * CONFIG::D;
  const size_t size_k = size_t(T) * CONFIG::D;
  const size_t size_v = size_t(T) * CONFIG::D;
  const size_t size_o = size_t(T) * CONFIG::D;
  CHECK_CUDA(cudaMalloc(&q_ptr, size_q * sizeof(__nv_bfloat16)));
  CHECK_CUDA(cudaMalloc(&k_ptr, size_k * sizeof(__nv_bfloat16)));
  CHECK_CUDA(cudaMalloc(&v_ptr, size_v * sizeof(__nv_bfloat16)));
  CHECK_CUDA(cudaMalloc(&o_ptr, size_o * sizeof(__nv_bfloat16)));
  std::cout << "Allocated device memory" << std::endl;

  // initialize device memory with random values
  constexpr uint64_t seed = 2024;
  util::fill<__nv_bfloat16, util::FillMode::UNIFORM>(q_ptr, size_q, seed * 100, -1.0f, 1.0f);
  util::fill<__nv_bfloat16, util::FillMode::UNIFORM>(k_ptr, size_k, seed * 100 + 1, -1.0f, 1.0f);
  util::fill<__nv_bfloat16, util::FillMode::UNIFORM>(v_ptr, size_v, seed * 100 + 2, -1.0f, 1.0f);
  util::fill<__nv_bfloat16, util::FillMode::CONSTANT>(o_ptr, size_o, 0.0f);
  CHECK_CUDA(cudaDeviceSynchronize());
  std::cout << "Initialized device memory" << std::endl;

  // prepare kernel inputs
  CUtensorMap q_tmap;
  CUtensorMap k_tmap;
  CUtensorMap v_tmap;
  CUtensorMap o_tmap;

  init_3d_tensor_map<CONFIG::S::BM, CONFIG::LOAD_TMA_K, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B>(&q_tmap, q_ptr, T, CONFIG::D);
  init_3d_tensor_map<CONFIG::S::BM, CONFIG::LOAD_TMA_K, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B>(&k_tmap, k_ptr, T, CONFIG::D);
  init_3d_tensor_map<CONFIG::S::BM, CONFIG::LOAD_TMA_K, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B>(&v_tmap, v_ptr, CONFIG::D, T);
  init_3d_tensor_map<CONFIG::S::BM, CONFIG::LOAD_TMA_K, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B>(&o_tmap, o_ptr, T, CONFIG::D);

  globals g = globals{q_tmap, k_tmap, v_tmap, o_tmap, T};

  // set kernel attributes
  constexpr int smem_size = CONFIG::S::SMEM_SIZE + CONFIG::O::SMEM_SIZE;
  CHECK_CUDA(cudaFuncSetAttribute(kernel<CONFIG>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size));

  // create cuda stream
  cudaStream_t stream;
  CHECK_CUDA(cudaStreamCreate(&stream));

  // prepare kernel launch config
  const uint32_t num_tasks = T / CONFIG::O::TASK_HEIGHT;
  const uint32_t num_clusters = std::min(num_tasks, NUM_CLUSTERS);
  dim3 grid(num_clusters * CLUSTER_SIZE);
  dim3 block(CTA_SIZE);
  util::LaunchConfig launch_config(grid, block, smem_size, stream, CLUSTER_SIZE, CLUSTER_SIZE);

  // launch kernel
  CHECK_CUDA(cudaLaunchKernelEx(launch_config, kernel<CONFIG>, g));
}

template<typename CONFIG>
__host__ void test() {}

template<typename CONFIG>
__host__ void benchmark() {}

__host__
int main() {
  run<config<8.0f, 10>>(32768);
}
