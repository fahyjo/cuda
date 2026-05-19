#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <thread>
#include <chrono>
#include <vector>
#include <iostream>
#include <iomanip>
#include "profiler.h"
#include "trace.h"


#define CHECK_CUDA(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            std::cerr << "CUDA error in " << __FILE__ << " line " << __LINE__ << ": " << cudaGetErrorString(err) << std::endl; \
            exit(EXIT_FAILURE); \
        } \
    } while(0)

#define CHECK_CU(call) \
    do { \
        CUresult err = call; \
        if (err != CUDA_SUCCESS) { \
            const char* err_name; \
            const char* err_str; \
            cuGetErrorName(err, &err_name); \
            cuGetErrorString(err, &err_str); \
            std::cerr << "CUDA Driver API error in " << __FILE__ << " line " << __LINE__ \
                      << ":\n    " << (err_name ? err_name : "Unknown Name") \
                      << " - " << (err_str ? err_str : "Unknown Description") << std::endl; \
            exit(EXIT_FAILURE); \
        } \
    } while(0)


template<uint32_t _BM, uint32_t _BN, uint32_t _BK, uint32_t _LOAD_TMA_K, uint32_t _STORE_TMA_K, uint32_t _MMA_K, int _LOAD_PIPE_DEPTH, int _COMPUTE_PIPE_DEPTH, int _STORE_PIPE_DEPTH, bool _PROFILE, uint32_t _TAIL_STORE_TMA_K, uint32_t _TAIL_STORE_PIPE_DEPTH>
struct config {
  // run type
  static constexpr bool PROFILE = _PROFILE;

  // launch config
  static constexpr int WARP_SIZE = 32;
  static constexpr int WARPGROUP_SIZE = WARP_SIZE * 4;
  static constexpr int CTA_SIZE = WARP_SIZE * 12;
  static constexpr int NUM_CLUSTERS = 74;
  static constexpr int CLUSTER_SIZE = 2 ;

  // task size
  static constexpr int TASK_SIZE = 4 * _BM * _BN;

  // output tile in C dims
  static constexpr uint32_t BM = _BM;
  static constexpr uint32_t BN = _BN;
  static constexpr uint32_t BK = _BK;

  // load tma swizzle dim
  static constexpr uint32_t LOAD_TMA_K = _LOAD_TMA_K;

  // store tma swizzle dim
  static constexpr uint32_t STORE_TMA_K = _STORE_TMA_K;
  static constexpr uint32_t TAIL_STORE_TMA_K = _TAIL_STORE_TMA_K;

  // mma shared dim
  static constexpr uint32_t MMA_K = _MMA_K;

  // load pipeline depth
  static constexpr int LOAD_PIPE_DEPTH = _LOAD_PIPE_DEPTH;

  // num load pipeline mbarriers
  static constexpr int LOAD_PIPE_MBARRIERS = _LOAD_PIPE_DEPTH * 2;

  // load pipeline buffer size
  static constexpr uint32_t A_PARTITION_SIZE = _BM * _LOAD_TMA_K * sizeof(nv_bfloat16);
  static constexpr uint32_t B_PARTITION_SIZE = (_BN / 2) * _LOAD_TMA_K * sizeof(nv_bfloat16);
  static constexpr uint32_t LOAD_PIPE_BUFFER_SIZE = A_PARTITION_SIZE + 2 * B_PARTITION_SIZE;

  // compute pipeline depth
  static constexpr int COMPUTE_PIPE_DEPTH = _COMPUTE_PIPE_DEPTH;

  // num compute pipeline mbarriers
  static constexpr int COMPUTE_PIPE_MBARRIERS = _COMPUTE_PIPE_DEPTH * 2;

  // store pipeline depth
  static constexpr int STORE_PIPE_DEPTH = _STORE_PIPE_DEPTH;
  static constexpr int TAIL_STORE_PIPE_DEPTH = _TAIL_STORE_PIPE_DEPTH;

  // store pipeline buffer size
  static constexpr int STORE_PIPE_BUFFER_SIZE = _BM * _STORE_TMA_K * sizeof(nv_bfloat16);
  static constexpr int TAIL_STORE_PIPE_BUFFER_SIZE = _BM * _TAIL_STORE_TMA_K * sizeof(nv_bfloat16);

  // num store warpgroups
  static constexpr int STORE_WARPGROUPS = 2;

  // cta smem size
  static constexpr int SMEM_SIZE = LOAD_PIPE_DEPTH * LOAD_PIPE_BUFFER_SIZE + STORE_WARPGROUPS * STORE_PIPE_DEPTH * STORE_PIPE_BUFFER_SIZE;

  // scheduler mbarriers
  static constexpr int SCHEDULER_MBARRIERS = 3;
};

struct globals {
  CUtensorMap a_tmap;
  CUtensorMap b_tmap;
  CUtensorMap c_tmap;
  CUtensorMap c_tmap_2;

  nv_bfloat16* C_ptr;

  uint64_t* profiler_ptr;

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
void clc_is_canceled(uint32_t response_addr, uint32_t &is_valid, uint32_t &cta_id) {
  asm volatile(
    "{\n\t"
    ".reg .b128 handle;\n\t"
    ".reg .pred p;\n\t"
    "mov.s32 %0, 0;\n\t"
    "ld.shared.b128 handle, [%2];\n\t"
    "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 p, handle;\n\t"
    "@p mov.s32 %0, 1;\n\t"
    "clusterlaunchcontrol.query_cancel.get_first_ctaid::x.b32.b128 %1, handle;\n\t"
    "}\n\t"
    : "=r"(is_valid), "=r"(cta_id)
    : "r"(response_addr)
    : "memory"
  );
}

__device__ __forceinline__
uint64_t encode_desc(uint64_t desc) {
  return (desc & 0x3'FFFFULL) >> 4ULL;
}

template<typename CONFIG>
__launch_bounds__(CONFIG::CTA_SIZE, 1)
__global__ void kernel(const __grid_constant__ globals g) {
  // initialize profiler
  Profiler<CONFIG::WARP_SIZE> profiler;
  if constexpr (CONFIG::PROFILE) {
    if (elect_thread()) {
      profiler.init(g.profiler_ptr);
      profiler.start(ProfilerTag::Prologue);
    }
  }

  const int warpgroup_id = threadIdx.x / CONFIG::WARPGROUP_SIZE;
  const int warp_id = threadIdx.x / CONFIG::WARP_SIZE;
  const int lane_id = threadIdx.x % CONFIG::WARP_SIZE;

  const int grid_k = g.K / CONFIG::BK;

  uint32_t cluster_id;
  asm volatile("mov.u32 %0, %%clusterid.x;\n" : "=r"(cluster_id));

  uint32_t cta_rank;
  asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(cta_rank));

  // set up smem
  extern __shared__ __align__(1024) char __smem[];
  const uint32_t store_pipe_addr = static_cast<uint32_t>(__cvta_generic_to_shared(__smem));
  const uint32_t load_pipe_addr = store_pipe_addr + (CONFIG::STORE_WARPGROUPS * CONFIG::STORE_PIPE_DEPTH * CONFIG::STORE_PIPE_BUFFER_SIZE);

  // set up mbarriers
  __shared__ __align__(8) uint64_t __mbars[CONFIG::LOAD_PIPE_MBARRIERS + CONFIG::COMPUTE_PIPE_MBARRIERS + CONFIG::SCHEDULER_MBARRIERS];
  const uint32_t load_pipe_mbar_addr = static_cast<uint32_t>(__cvta_generic_to_shared(__mbars));
  const uint32_t compute_pipe_mbar_addr = load_pipe_mbar_addr + (CONFIG::LOAD_PIPE_MBARRIERS * 8);
  const uint32_t scheduler_mbar_addr = compute_pipe_mbar_addr + (CONFIG::COMPUTE_PIPE_MBARRIERS * 8);

  // holds try cancel response
  __shared__ __align__(16) uint8_t __try_cancel_resp[16];
  const uint32_t try_cancel_resp_addr = static_cast<uint32_t>(__cvta_generic_to_shared(__try_cancel_resp));

  // holds tmem addr
  __shared__ uint32_t tmem_addr[1];

  if (warp_id == 0 && elect_thread()) {
    // initialize load pipeline mbarriers
    #pragma unroll
    for (int i = 0; i < CONFIG::LOAD_PIPE_DEPTH; i++) {
      // cta 0 and cta 1 load warps send tma completion signal to cta 0
      const uint32_t tma_mbar_addr = load_pipe_mbar_addr + (i * 16);
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(tma_mbar_addr), "r"(2));

      // cta 0 compute warps send mma completion signal to both cta 0 and cta 1
      const uint32_t mma_mbar_addr = tma_mbar_addr + 8;
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(mma_mbar_addr), "r"(2));
    }

    // initialize compute pipeline mbarriers
    #pragma unroll
    for (int i = 0; i < CONFIG::COMPUTE_PIPE_DEPTH; i++) {
      // cta 0 compute warps send compute completion signal to both cta 0 and cta 1
      const uint32_t compute_mbar_addr = compute_pipe_mbar_addr + (i * 16);
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(compute_mbar_addr), "r"(1));

      // cta 0 and cta 1 store warpgroups send store completion signal to cta 0
      const uint32_t store_mbar_addr = compute_mbar_addr + 8;
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(store_mbar_addr), "r"(2));
    }

    // initialize scheduler mbarriers
    // cta 0 and cta 1 load warps send task completion signal to cta 0
    const uint32_t curr_task_mbar_addr = scheduler_mbar_addr;
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(curr_task_mbar_addr), "r"(2));

    // cta 0 scheduler warp sends try_cancel completion signal to cta 0 and cta 1
    const uint32_t try_cancel_mbar_addr = curr_task_mbar_addr + 8;
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(try_cancel_mbar_addr), "r"(1));

    // cta 0 scheduler, load, compute warps and store warpgroups send is_canceled completion signal to cta 0
    // cta 1 load warp and store warpgroups send is_canceled completion signal to cta 0
    const uint32_t is_canceled_mbar_addr = try_cancel_mbar_addr + 8;
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(is_canceled_mbar_addr), "r"(9));

    // guarantee mbarrier init visible to rest of threads in cluster via generic proxy
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");

    // guarantee mbarrier init visible to async proxy in cluster
    asm volatile("fence.proxy.async.shared::cluster;\n" ::: "memory");
  } else if (warp_id == 1) {
    // allocate tmem
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(tmem_addr));
    asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], %1;\n" :: "r"(addr), "r"(CONFIG::BN * 2));
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;\n");
  }

  // cluster sync
  asm volatile("barrier.cluster.arrive.relaxed.aligned;\n");
  asm volatile("barrier.cluster.wait.acquire.aligned;\n");
  if constexpr (CONFIG::PROFILE) if (elect_thread()) profiler.stop();

  // read tmem address
  const uint32_t t_addr = tmem_addr[0];

  // map task_id to coordinates (task = 2BM * 2BN)
  auto compute_task_coords = [&](int task_id) -> std::tuple<uint32_t, uint32_t> {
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
  };

  // matrix multiplicand descriptor
  auto make_desc = [](uint32_t addr) -> uint64_t {
    constexpr uint64_t SBO = 8 * CONFIG::LOAD_TMA_K * sizeof(nv_bfloat16);
    return encode_desc((uint64_t) addr)
          | (encode_desc(SBO) << 32ULL)
          | (1ULL << 46ULL)
          | (2ULL << 61ULL);
  };

  if (warpgroup_id == 2) {
    // relinquish registers
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(88));

    if (warp_id == 8 && elect_thread()) {
      int task_id = cluster_id;
      uint32_t try_cancel_phase = 0;

      int buf_idx = 0;
      uint32_t mma_phase = 1;

      while(true) {
        const auto [task_m, task_n] = compute_task_coords(task_id);
        const int offset_m = (task_m * 2 * CONFIG::BM) + (cta_rank * CONFIG::BM);
        const int offset_n_1 = (task_n * 2 * CONFIG::BN) + (cta_rank * (CONFIG::BN / 2));
        const int offset_n_2 = offset_n_1 + CONFIG::BN;

        for (int k_iter = 0; k_iter < grid_k; k_iter++) {
          // wait on mma mbarrier
          if constexpr (CONFIG::PROFILE) profiler.start(ProfilerTag::MMAWait);
          const uint32_t mma_mbar_addr = load_pipe_mbar_addr + (buf_idx * 16) + 8;
          mbarrier_try_wait(mma_mbar_addr, mma_phase);
          if constexpr (CONFIG::PROFILE) profiler.stop();

          // cta 0 and cta 1 execute arrive / expect-tx operation on cta 0 tma mbarrier
          if constexpr (CONFIG::PROFILE) profiler.start(ProfilerTag::TMAIssue);
          const uint32_t tma_mbar_addr = (load_pipe_mbar_addr + (buf_idx * 16)) & 0xFEFFFFFF;
          asm volatile("mbarrier.arrive.expect_tx.relaxed.cta.shared::cluster.b64 _, [%0], %1;\n"
                      :: "r"(tma_mbar_addr), "r"(CONFIG::LOAD_PIPE_BUFFER_SIZE) : "memory");

          // issue tmas
          // cta 0 and cta 1 execute complete-tx operation on cta 0 tma mbarrier
          const uint32_t a_partition_addr = load_pipe_addr + (buf_idx * CONFIG::LOAD_PIPE_BUFFER_SIZE);
          const uint32_t b_1_partition_addr = a_partition_addr + CONFIG::A_PARTITION_SIZE;
          const uint32_t b_2_partition_addr = b_1_partition_addr + CONFIG::B_PARTITION_SIZE;
          asm volatile("cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes.cta_group::2 [%0], [%1, {%2, %3, %4}], [%5];\n"
                      :: "r"(a_partition_addr), "l"((const void*)&g.a_tmap), "r"(0), "r"(offset_m), "r"(k_iter), "r"(tma_mbar_addr) : "memory");
          asm volatile("cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes.cta_group::2 [%0], [%1, {%2, %3, %4}], [%5];\n"
                      :: "r"(b_1_partition_addr), "l"((const void*)&g.b_tmap), "r"(0), "r"(offset_n_1), "r"(k_iter), "r"(tma_mbar_addr) : "memory");
          asm volatile("cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes.cta_group::2 [%0], [%1, {%2, %3, %4}], [%5];\n"
                      :: "r"(b_2_partition_addr), "l"((const void*)&g.b_tmap), "r"(0), "r"(offset_n_2), "r"(k_iter), "r"(tma_mbar_addr) : "memory");
          if constexpr (CONFIG::PROFILE) profiler.stop();

          // flip mma phase when cycle through buffers
          buf_idx = (buf_idx + 1) % CONFIG::LOAD_PIPE_DEPTH;
          if (buf_idx == 0) {
            mma_phase ^= 1;
          }
        }

        // cta 0 and cta 1 execute arrive operation on cta 0 curr_task mbarrier
        const uint32_t curr_task_mbar_addr = scheduler_mbar_addr & 0xFEFFFFFF;
        asm volatile("mbarrier.arrive.relaxed.cta.shared::cluster.b64 _, [%0];\n" :: "r"(curr_task_mbar_addr) : "memory");

        // wait on try_cancel mbarrier
        if constexpr (CONFIG::PROFILE) profiler.start(ProfilerTag::NextTaskWait);
        const uint32_t try_cancel_mbar_addr = scheduler_mbar_addr + 8;
        mbarrier_try_wait(try_cancel_mbar_addr, try_cancel_phase);
        try_cancel_phase ^= 1;

        // issue is_canceled
        uint32_t is_valid, cta_id;
        clc_is_canceled(try_cancel_resp_addr, is_valid, cta_id);
        if constexpr (CONFIG::PROFILE) profiler.stop();

        // exit if there is no next task
        if (!is_valid) {
          break;
        }
        task_id = cta_id / 2;
      }
    } else if (cta_rank == 0 && (warp_id == 9 || warp_id == 10) && elect_thread()) {
      // instruction descriptor
      const uint32_t i_desc = (1U << 4U)
                            | (1U << 7U)
                            | (1U << 10U)
                            | (CONFIG::BN >> 3U << 17U)
                            | ((CONFIG::BM * 2) >> 4U << 24U);

      const int compute_warp_id = warp_id == 9 ? 0 : 1;
      const uint32_t tmem_dst = t_addr + compute_warp_id * CONFIG::BN;

      uint32_t try_cancel_phase = 0;
      
      int buf_idx = 0;
      uint32_t tma_phase = 0;
      uint32_t store_phase = 1;
      
      while(true) {
        // wait on store mbarrier
        if constexpr (CONFIG::PROFILE) profiler.start(ProfilerTag::StoreWait);
        const uint32_t store_mbar_addr = compute_pipe_mbar_addr + (compute_warp_id * 16) + 8;
        mbarrier_try_wait(store_mbar_addr, store_phase);
        store_phase ^= 1;
        if constexpr (CONFIG::PROFILE) profiler.stop();

        for (int k_iter = 0; k_iter < grid_k; k_iter++) {
          // wait on tma mbarrier
          if constexpr (CONFIG::PROFILE) profiler.start(ProfilerTag::TMAWait);
          const uint32_t tma_mbar_addr = load_pipe_mbar_addr + (buf_idx * 16);
          mbarrier_try_wait(tma_mbar_addr, tma_phase);
          if constexpr (CONFIG::PROFILE) profiler.stop();

          // issue mma
          if constexpr (CONFIG::PROFILE) profiler.start(ProfilerTag::MMAIssue);
          const uint32_t a_partition_addr = load_pipe_addr + (buf_idx * CONFIG::LOAD_PIPE_BUFFER_SIZE);
          const uint32_t b_partition_addr = a_partition_addr + CONFIG::A_PARTITION_SIZE + (compute_warp_id * CONFIG::B_PARTITION_SIZE);

          // k1_iter iterates across contiguous (BM * LOAD_TMA_K) / (BN / 2 * LOAD_TMA_K) chunks in smem
          // k2_iter iterates across non-contiguous (BM * MMA_K) / (BN / 2 * MMA_K) sized chunks
          // within each contiguous (BM * LOAD_TMA_K) / (BN / 2 * LOAD_TMA_K) chunk
          // manually unroll k1_iter = 0 iteration to disable acc
          {
            asm volatile(
              "{\n\t"
              ".reg .pred p;\n\t"
              "setp.ne.b32 p, %4, 0;\n\t"
              "tcgen05.mma.cta_group::2.kind::f16 [%0], %1, %2, %3, p;\n\t"
              "}\n\t"
              :: "r"(tmem_dst), "l"(make_desc(a_partition_addr)), "l"(make_desc(b_partition_addr)), "r"(i_desc), "r"(k_iter)
            );

            for (int k2_iter = 1; k2_iter < CONFIG::LOAD_TMA_K / CONFIG::MMA_K; k2_iter++) {
              const uint64_t a_desc = make_desc(a_partition_addr + (k2_iter * CONFIG::MMA_K * sizeof(nv_bfloat16)));
              const uint64_t b_desc = make_desc(b_partition_addr + (k2_iter * CONFIG::MMA_K * sizeof(nv_bfloat16)));
              asm volatile(
                "{\n\t"
                ".reg .pred p;\n\t"
                "setp.ne.b32 p, %4, 0;\n\t"
                "tcgen05.mma.cta_group::2.kind::f16 [%0], %1, %2, %3, p;\n\t"
                "}\n\t"
                :: "r"(tmem_dst), "l"(a_desc), "l"(b_desc), "r"(i_desc), "r"(1)
              );
            }
          }
          for (int k1_iter = 1; k1_iter < CONFIG::BK / CONFIG::LOAD_TMA_K; k1_iter++) {
            for (int k2_iter = 0; k2_iter < CONFIG::LOAD_TMA_K / CONFIG::MMA_K; k2_iter++) {
              const uint64_t a_desc = make_desc(a_partition_addr
                                        + (k1_iter * CONFIG::BM * CONFIG::LOAD_TMA_K * sizeof(nv_bfloat16))
                                        + (k2_iter * CONFIG::MMA_K * sizeof(nv_bfloat16)));
              const uint64_t b_desc = make_desc(b_partition_addr
                                        + (k1_iter * (CONFIG::BN / 2) * CONFIG::LOAD_TMA_K * sizeof(nv_bfloat16))
                                        + (k2_iter * CONFIG::MMA_K * sizeof(nv_bfloat16)));
              asm volatile(
                "{\n\t"
                ".reg .pred p;\n\t"
                "setp.ne.b32 p, %4, 0;\n\t"
                "tcgen05.mma.cta_group::2.kind::f16 [%0], %1, %2, %3, p;\n\t"
                "}\n\t"
                :: "r"(tmem_dst), "l"(a_desc), "l"(b_desc), "r"(i_desc), "r"(1)
              );
            }
          }

          // commit mma
          // cta 0 executes mbarrier arrive operation on cta 0 and cta 1 mma mbarrier
          const uint32_t mma_mbar_addr = tma_mbar_addr + 8;
          constexpr uint16_t cta_mask = 0x0003;
          asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;\n"
                      :: "r"(mma_mbar_addr), "h"(cta_mask) : "memory");
          if constexpr (CONFIG::PROFILE) profiler.stop();

          // flip tma phase when cycle through buffers
          buf_idx = (buf_idx + 1) % CONFIG::LOAD_PIPE_DEPTH;
          if (buf_idx == 0) {
            tma_phase ^= 1;
          }
        }

        // cta 0 executes final mbarrier arrive operation on cta 0 and cta 1 compute mbarrier
        const uint32_t compute_mbar_addr = compute_pipe_mbar_addr + (compute_warp_id * 16);
        constexpr uint16_t cta_mask = 0x0003;
        asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;\n"
                    :: "r"(compute_mbar_addr), "h"(cta_mask) : "memory");

        // wait on try_cancel mbarrier
        if constexpr (CONFIG::PROFILE) profiler.start(ProfilerTag::NextTaskWait);
        const uint32_t try_cancel_mbar_addr = scheduler_mbar_addr + 8;
        mbarrier_try_wait(try_cancel_mbar_addr, try_cancel_phase);
        try_cancel_phase ^= 1;

        // issue is_canceled
        uint32_t is_valid, cta_id;
        clc_is_canceled(try_cancel_resp_addr, is_valid, cta_id);
        if constexpr (CONFIG::PROFILE) profiler.stop();

        // exit if there is no next task
        if (!is_valid) {
          break;
        }
      }
    } else if (cta_rank == 0 && warp_id == 11 && elect_thread()) {
      uint32_t curr_task_phase = 0;
      uint32_t try_cancel_phase = 0;

      while (true) {
        // wait on curr_task mbarrier
        if constexpr (CONFIG::PROFILE) profiler.start(ProfilerTag::CurrTaskWait);
        const uint32_t curr_task_mbar_addr = scheduler_mbar_addr;
        mbarrier_try_wait(curr_task_mbar_addr, curr_task_phase);
        curr_task_phase ^= 1;
        if constexpr (CONFIG::PROFILE) profiler.stop();

        // cta 0 executes arrive and expect-tx operations on cta 0 and cta 1 try_cancel mbarrier
        if constexpr (CONFIG::PROFILE) profiler.start(ProfilerTag::NextTaskWait);
        const uint32_t try_cancel_mbar_addr = curr_task_mbar_addr + 8;
        asm volatile("mbarrier.arrive.expect_tx.relaxed.cta.shared::cluster.b64 _, [%0], %1;\n"
                    :: "r"(try_cancel_mbar_addr), "r"(16) : "memory");
        asm volatile("mbarrier.arrive.expect_tx.relaxed.cta.shared::cluster.b64 _, [%0], %1;\n"
                    :: "r"(try_cancel_mbar_addr | 0x01000000), "r"(16) : "memory");

        // issue try_cancel
        // cta 0 executes complete-tx operation on cta 0 and cta 1 try_cancel mbarrier
        asm volatile("clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.multicast::cluster::all.b128 [%0], [%1];\n"
                    :: "r"(try_cancel_resp_addr), "r"(try_cancel_mbar_addr) : "memory");

        // wait on try_cancel mbarrier
        mbarrier_try_wait(try_cancel_mbar_addr, try_cancel_phase);
        try_cancel_phase ^= 1;

        // issue is_canceled
        uint32_t is_valid, cta_id;
        clc_is_canceled(try_cancel_resp_addr, is_valid, cta_id);
        if constexpr (CONFIG::PROFILE) profiler.stop();

        // exit if there is no next task
        if (!is_valid) {
          break;
        }
      }
    }
  } else {
    // request registers
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(208));
    const int store_warp_id = warp_id % 4;

    int task_id = cluster_id;
    uint32_t compute_phase = 0;
    uint32_t try_cancel_phase = 0;
    
    while(true) {
      const auto [task_m, task_n] = compute_task_coords(task_id);
      const int offset_m = (task_m * 2 * CONFIG::BM) + (cta_rank * CONFIG::BM);
      const int offset_n = (task_n * 2 * CONFIG::BN) + (warpgroup_id * CONFIG::BN);

      // wait on try_cancel mbarrier
      const uint32_t try_cancel_mbar_addr = scheduler_mbar_addr + 8;
      mbarrier_try_wait(try_cancel_mbar_addr, try_cancel_phase);
      try_cancel_phase ^= 1;

      // issue is_canceled
      uint32_t is_valid, cta_id;
      clc_is_canceled(try_cancel_resp_addr, is_valid, cta_id);

      // wait on compute mbarrier
      if constexpr (CONFIG::PROFILE) if (elect_thread()) profiler.start(ProfilerTag::ComputeWait);
      const uint32_t compute_mbar_addr = compute_pipe_mbar_addr + (warpgroup_id * 16);
      mbarrier_try_wait(compute_mbar_addr, compute_phase);
      compute_phase ^= 1;
      if constexpr (CONFIG::PROFILE) if (elect_thread()) profiler.stop();

      // ensure all subsequent async tcgen05 memory operations are ordered after all prior async tcgen05 memory operations
      //asm volatile("tcgen05.fence::after_thread_sync;\n");

      // there is another task
      if (is_valid) {
        // tmem -> rmem
        if constexpr (CONFIG::PROFILE) if (elect_thread()) profiler.start(ProfilerTag::TmemToRmem);
        uint32_t reg[128];
        for (int m = 0; m < 2; m++) {
          const int row = (cta_rank * 128) + (store_warp_id * 32) + (m * 16);
          for (int n = 0; n < CONFIG::BN / 128; n++) {
            const int col = warpgroup_id * CONFIG::BN + n * 128;
            const int addr = t_addr + (row << 16) + col;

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

            for (int i = 0; i < 32; i ++) {
              nv_bfloat162 packed = __float22bfloat162_rn({tmp[i * 2], tmp[i * 2 + 1]});
              reg[(m * 64) + (n * 32) + i] = *reinterpret_cast<uint32_t*>(&packed);
            }
          }
        }

        // guarantee tmem is completely drained before signaling that it is safe to accumulate into tmem
        asm volatile("bar.sync %0, %1;\n" :: "r"(warpgroup_id + 1), "n"(CONFIG::WARPGROUP_SIZE) : "memory");
        
        // cta 0 and cta 1 execute mbarrier arrive operation on cta 0 store mbarrier
        if (store_warp_id == 0 && elect_thread()) {
          const uint32_t store_mbar_addr = (compute_mbar_addr + 8) & 0xFEFFFFFF;
          asm volatile("mbarrier.arrive.relaxed.cta.shared::cluster.b64 _, [%0];\n" :: "r"(store_mbar_addr) : "memory");
        }
        if constexpr (CONFIG::PROFILE) if (elect_thread()) profiler.stop();

        // rmem -> smem -> gmem
        if constexpr (CONFIG::PROFILE) if (elect_thread()) profiler.start(ProfilerTag::RmemToGmem);
        int buf_idx = 0;
        for (int i = 0; i < CONFIG::BN / CONFIG::STORE_TMA_K; i++) {
          // wait until there is only one open, committed tma group
          asm volatile("cp.async.bulk.wait_group %0;\n" :: "n"(1) : "memory");
          asm volatile("bar.sync %0, %1;\n" :: "r"(warpgroup_id + 1), "n"(CONFIG::WARPGROUP_SIZE) : "memory");

          const uint32_t store_buf_base_addr = store_pipe_addr
                                    + (warpgroup_id * CONFIG::STORE_PIPE_DEPTH * CONFIG::STORE_PIPE_BUFFER_SIZE)
                                    + (buf_idx * CONFIG::STORE_PIPE_BUFFER_SIZE);
          const uint32_t warp_base_addr = store_buf_base_addr + (store_warp_id * 32 * 64);

          // rmem -> smem
          for (int m = 0; m < 2; m++) {
            const uint32_t swizzle_base_addr = warp_base_addr + (m * 16 * 64) + (((lane_id % 16) / 8) * 8 * 64);
            const int row = lane_id % 8;
            
            for (int n = 0; n < 2; n++) {
              const int col = (n * 2) + (lane_id / 16);
              const int swizzle_col = col ^ ((row & 0b110) >> 1);
              const uint32_t offset = row * 64 + swizzle_col * 16;

              const int reg_idx = i * 8 + m * 64 + n * 4;
              asm volatile("stmatrix.sync.aligned.m8n8.x4.shared::cta.b16 [%0], {%1, %2, %3, %4};\n"
                          :: "r"(swizzle_base_addr + offset), "r"(reg[reg_idx]), "r"(reg[reg_idx + 1]), "r"(reg[reg_idx + 2]), "r"(reg[reg_idx + 3]) : "memory");
            }
          }

          // guarantee all stmatrix operations have been executed and are visible to every other thread in warpgroup
          asm volatile("bar.sync %0, %1;\n" :: "r"(warpgroup_id + 1), "n"(CONFIG::WARPGROUP_SIZE) : "memory");

          // smem -> gmem
          if (store_warp_id == 0 && elect_thread()) {
            // guarantee all stmatrix operations are visible to async proxy
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");

            // issue tma
            asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group [%0, {%1, %2}], [%3];\n"
                        :: "l"((const void*)&g.c_tmap), "r"(offset_n + i * CONFIG::STORE_TMA_K), "r"(offset_m), "r"(store_buf_base_addr) : "memory");
            
            // commit tma
            asm volatile("cp.async.bulk.commit_group;\n");
          }

          // cycle through store pipe buffers
          buf_idx = (buf_idx + 1) % CONFIG::STORE_PIPE_DEPTH;
        }

        // wait for all committed tma groups to complete
        asm volatile("cp.async.bulk.wait_group %0;\n" :: "n"(0) : "memory");
        asm volatile("bar.sync %0, %1;\n" :: "r"(warpgroup_id + 1), "n"(CONFIG::WARPGROUP_SIZE) : "memory");
        if constexpr (CONFIG::PROFILE) if (elect_thread()) profiler.stop();

        task_id = cta_id / 2;
      } else {
        int buf_idx = 0;
        for (int i = 0; i < 2; i++) {
          // tmem -> rmem
          uint32_t reg[64];
          for (int m = 0; m < 2; m++) {
            const int row = (cta_rank * 128) + (store_warp_id * 32) + (m * 16);
            const int col = warpgroup_id * CONFIG::BN + i * 128;
            const int addr = t_addr + (row << 16) + col;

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

            // f32 -> bf16
            for (int j = 0; j < 32; j++) {
              nv_bfloat162 packed = __float22bfloat162_rn({tmp[j * 2], tmp[j * 2 + 1]});
              reg[(m * 32) + j] = *reinterpret_cast<uint32_t*>(&packed);
            }
          }

          // rmem -> smem -> gmem
          for (int j = 0; j < 2; j++) {
            const uint32_t store_buf_base_addr = store_pipe_addr
                                      + (warpgroup_id * CONFIG::TAIL_STORE_PIPE_DEPTH * CONFIG::TAIL_STORE_PIPE_BUFFER_SIZE)
                                      + ((buf_idx + j) * CONFIG::TAIL_STORE_PIPE_BUFFER_SIZE);
            const uint32_t warp_base_addr = store_buf_base_addr + (store_warp_id * 32 * 128);

            for (int m = 0; m < 2; m++) {
              const uint32_t swizzle_base_addr = warp_base_addr + (m * 16 * 128) + (((lane_id % 16) / 8) * 8 * 128);
              const int row = lane_id % 8;

              for (int n = 0; n < 4; n++) {
                const int col = (n * 2) + (lane_id / 16);
                const int swizzle_col = col ^ row;
                const uint32_t offset = row * 128 + swizzle_col * 16;

                const int reg_idx = j * 16 + m * 32 + n * 4;
                asm volatile("stmatrix.sync.aligned.m8n8.x4.shared::cta.b16 [%0], {%1, %2, %3, %4};\n"
                            :: "r"(swizzle_base_addr + offset), "r"(reg[reg_idx]), "r"(reg[reg_idx + 1]), "r"(reg[reg_idx + 2]), "r"(reg[reg_idx + 3]) : "memory");
              }
            }
          }

          // guarantee all stmatrix operations have been executed and are visible to every other thread in warpgroup
          asm volatile("bar.sync %0, %1;\n" :: "r"(warpgroup_id + 1), "n"(CONFIG::WARPGROUP_SIZE) : "memory");

          if (store_warp_id == 0 && elect_thread()) {
            // guarantee all stmatrix operations are visible to async proxy
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");

            for (int j = 0; j < 2; j++) {
              const uint32_t store_buf_base_addr = store_pipe_addr
                                      + (warpgroup_id * CONFIG::TAIL_STORE_PIPE_DEPTH * CONFIG::TAIL_STORE_PIPE_BUFFER_SIZE)
                                      + ((buf_idx + j) * CONFIG::TAIL_STORE_PIPE_BUFFER_SIZE);
              // issue tma
              asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group [%0, {%1, %2}], [%3];\n"
                          :: "l"((const void*)&g.c_tmap_2), "r"(offset_n + ((2 * i) + j) * CONFIG::TAIL_STORE_TMA_K), "r"(offset_m), "r"(store_buf_base_addr) : "memory");

              // commit tma
              asm volatile("cp.async.bulk.commit_group;\n");
            }
          }

          // cycle through store pipe buffers
          buf_idx += 2;
        }

        // wait for all committed tma groups to complete
        asm volatile("cp.async.bulk.wait_group %0;\n" :: "n"(0) : "memory");
        asm volatile("bar.sync %0, %1;\n" :: "r"(warpgroup_id + 1), "n"(CONFIG::WARPGROUP_SIZE) : "memory");

        // exit since there is no next task
        break;
      }      
    }
  }

  if constexpr (CONFIG::PROFILE) if (elect_thread()) profiler.flush();

  // cluster sync
  asm volatile("barrier.cluster.arrive.relaxed.aligned;\n");
  asm volatile("barrier.cluster.wait.acquire.aligned;\n");

  // deallocate tmem
  if (warp_id == 1) {
    asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, %1;\n" :: "r"(t_addr), "r"(CONFIG::BN * 2));
  }
}

template<typename CONFIG>
__host__ void init_3d_tensor_map(CUtensorMap* tmap, nv_bfloat16* ptr, uint64_t global_height, uint64_t global_width, uint32_t box_height) {
  constexpr uint32_t tensor_rank = 3;

  const uint64_t global_dim[tensor_rank] = {CONFIG::LOAD_TMA_K, global_height, global_width / CONFIG::LOAD_TMA_K};
  const uint64_t global_strides[tensor_rank-1] = {global_width * sizeof(nv_bfloat16), CONFIG::LOAD_TMA_K * sizeof(nv_bfloat16)};

  const uint32_t box_dim[tensor_rank] = {CONFIG::LOAD_TMA_K, box_height, CONFIG::BK / CONFIG::LOAD_TMA_K};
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
    CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B,
    CUtensorMapL2promotion_enum::CU_TENSOR_MAP_L2_PROMOTION_NONE,
    CUtensorMapFloatOOBfill_enum::CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE
  ));
}

template<typename CONFIG>
__host__ void init_2d_tensor_map(CUtensorMap* tmap, nv_bfloat16* ptr, uint64_t global_height, uint64_t global_width, uint32_t box_height) {
  constexpr uint32_t tensor_rank = 2;

  const uint64_t global_dim[tensor_rank] = {global_width, global_height};
  const uint64_t global_strides[tensor_rank-1] = {global_width * sizeof(nv_bfloat16)};

  const uint32_t box_dim[tensor_rank] = {CONFIG::STORE_TMA_K, box_height};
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
    CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_64B,
    CUtensorMapL2promotion_enum::CU_TENSOR_MAP_L2_PROMOTION_NONE,
    CUtensorMapFloatOOBfill_enum::CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE
  ));
}

template<typename CONFIG>
__host__ void init_2d_tensor_map_2(CUtensorMap* tmap, nv_bfloat16* ptr, uint64_t global_height, uint64_t global_width, uint32_t box_height) {
  constexpr uint32_t tensor_rank = 2;

  const uint64_t global_dim[tensor_rank] = {global_width, global_height};
  const uint64_t global_strides[tensor_rank-1] = {global_width * sizeof(nv_bfloat16)};

  const uint32_t box_dim[tensor_rank] = {CONFIG::TAIL_STORE_TMA_K, box_height};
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

enum class FillMode { CONSTANT, RANDOM };

template <typename T, FillMode mode>
__global__ void fill_kernel(T* data, size_t count, uint64_t seed, float min_val = 0., float max_val = 0.) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        float val;
        if constexpr (mode == FillMode::CONSTANT) {
            val = min_val;
        } else if constexpr (mode == FillMode::RANDOM) {
            // Splitmix64 hash for uniform random bits
            uint64_t x = seed + idx;
            x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
            x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
            x = x ^ (x >> 31);
            // Upper 24 bits to float in [0,1)
            float u = (float)(x >> 40) * (1.0f / 16777216.0f);
            // Scale to [min_val, max_val]
            val = u * (max_val - min_val) + min_val;
        }
        data[idx] = __float2bfloat16_rn(val);
    }
}

template <typename T, FillMode mode>
static inline void fill(T* data, size_t count, float value) {
    static_assert(mode == FillMode::CONSTANT, "Use fill<T, FillMode::CONSTANT> for constant fill");
    dim3 block(256);
    dim3 grid((count + 255) / 256);
    fill_kernel<T, mode><<<grid, block>>>(data, count, 0, value, 0.0f);
}

template <typename T, FillMode mode>
static inline void fill(T* data, size_t count, uint64_t seed, float min_val, float max_val) {
    static_assert(mode == FillMode::RANDOM, "Use fill<T, FillMode::RANDOM> for random fill");
    dim3 block(256);
    dim3 grid((count + 255) / 256);
    fill_kernel<T, mode><<<grid, block>>>(data, count, seed, min_val, max_val);
}

template <typename InputT, typename OutputT, bool transpose_b>
__global__ void reference_gemm_kernel(OutputT* D, InputT const* A, InputT const* B, int M, int N, int K) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < M && col < N) {
        float acc = 0.0f;
        for (int k = 0; k < K; ++k) {
            float a = __bfloat162float(A[row * K + k]);
            float b;
            if constexpr (transpose_b)
                b = __bfloat162float(B[col * K + k]);
            else
                b = __bfloat162float(B[k * N + col]);
            acc += a * b;
        }
        D[row * N + col] = __float2bfloat16_rn(acc);
    }
}

template <typename InputT, typename OutputT, bool transpose_b = true>
static inline void reference_gemm(OutputT* D, InputT const* A, InputT const* B, int M, int N, int K) {
    dim3 block(16, 16);
    dim3 grid((N + 15) / 16, (M + 15) / 16);
    reference_gemm_kernel<InputT, OutputT, transpose_b><<<grid, block>>>(D, A, B, M, N, K);
}

template <bool CLUSTER = false, bool PDL = false>
struct LaunchConfig {
  static constexpr unsigned int num_attributes = CLUSTER ? (PDL ? 3 : 2) : 1;

  cudaLaunchAttribute attributes[num_attributes];
  cudaLaunchConfig_t config = {0};

  __host__ inline LaunchConfig(dim3 grid, dim3 block, size_t dynamic_shared_memory, 
                                cudaStream_t stream, dim3 cluster_preferred, dim3 cluster_minimum) noexcept requires(CLUSTER) {
      attributes[0].id = cudaLaunchAttributePreferredClusterDimension;
      attributes[0].val.preferredClusterDim.x = cluster_preferred.x;
      attributes[0].val.preferredClusterDim.y = cluster_preferred.y;
      attributes[0].val.preferredClusterDim.z = cluster_preferred.z;
      attributes[1].id = cudaLaunchAttributeClusterDimension;
      attributes[1].val.clusterDim.x = cluster_minimum.x;
      attributes[1].val.clusterDim.y = cluster_minimum.y;
      attributes[1].val.clusterDim.z = cluster_minimum.z;
      if constexpr (PDL) {
          attributes[2].id = cudaLaunchAttributeProgrammaticStreamSerialization;
          attributes[2].val.programmaticStreamSerializationAllowed = 1;
      }
      config.attrs = attributes;
      config.numAttrs = num_attributes;
      config.gridDim = grid;
      config.blockDim = block;
      config.dynamicSmemBytes= dynamic_shared_memory;
      config.stream = stream;
  }

  __host__ inline LaunchConfig(dim3 grid, dim3 block, size_t dynamic_shared_memory, 
                                cudaStream_t stream, dim3 cluster) noexcept requires(CLUSTER)
      : LaunchConfig(grid, block, dynamic_shared_memory, stream, cluster, cluster) { }

  __host__ inline operator const cudaLaunchConfig_t*() const noexcept { return &config; }
};

template <typename T>
static inline void check_correctness(T const* d_out, T const* d_out_ref, size_t count) {
    std::vector<T> h_out(count);
    std::vector<T> h_out_ref(count);

    cudaMemcpy(h_out.data(), d_out, count * sizeof(T), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_out_ref.data(), d_out_ref, count * sizeof(T), cudaMemcpyDeviceToHost);

    double abs_sum = 0.0, abs_max = 0.0;
    double err_sum = 0.0, err_max = 0.0;

    for (size_t i = 0; i < count; ++i) {
        float val = __bfloat162float(h_out[i]);
        float ref = __bfloat162float(h_out_ref[i]);
        float err = std::abs(val - ref);

        abs_sum += std::abs(val);
        abs_max = std::max(abs_max, (double)std::abs(val));
        err_sum += err;
        err_max = std::max(err_max, (double)err);
    }

    double abs_mean = abs_sum / count;
    double err_mean = err_sum / count;

    std::cout << "abs mean: " << std::setw(12) << abs_mean << std::endl;
    std::cout << "abs max:  " << std::setw(12) << abs_max << std::endl;
    std::cout << "err mean: " << std::setw(12) << err_mean << std::endl;
    std::cout << "err max:  " << std::setw(12) << err_max << std::endl << std::endl;
}

template<typename PROFILER>
static inline void process_profile(uint64_t* d_out, size_t count, const std::string& profile_filename) {
  std::vector<uint64_t> h_out(count);
  CHECK_CUDA(cudaMemcpy(h_out.data(), d_out, count * sizeof(uint64_t), cudaMemcpyDeviceToHost));

  // extract profile
  Profile profile = Profile::from_buffer<PROFILER>(h_out.data(), 74, 2, 12);

  // produce chrome trace
  ChromeTrace trace = ChromeTrace::from_profile(profile);

  // serialize and persist chrome trace
  trace.to_json(profile_filename);
}

// template<typename CONFIG, typename PROFILER>
// __host__
// void profile(int M, int N, int K) {
//   std::cout << "Shape: " << M << " * " << N << " * " << K << std::endl;

//   // cooldown between profiles
//   std::this_thread::sleep_for(std::chrono::milliseconds(500));

//   // l2 cache eviction - multiple buffer groups
//   int l2_cache_size;
//   CHECK_CUDA(cudaDeviceGetAttribute(&l2_cache_size, cudaDevAttrL2CacheSize, 0));
//   const size_t cache_footprint = 2 * (size_t(M) * K + size_t(N) * K + size_t(M) * N);
//   const size_t min_cache_footprint = size_t(l2_cache_size) * 3;
//   const int buf_count = (cache_footprint > min_cache_footprint) ? 1 : int(min_cache_footprint / cache_footprint) + 1;

//   // allocate device memory
//   std::vector<nv_bfloat16*> a_ptrs(buf_count);
//   std::vector<nv_bfloat16*> b_ptrs(buf_count);
//   std::vector<nv_bfloat16*> d_ptrs(buf_count);
//   nv_bfloat16* ref_ptr;
//   uint64_t* profile_ptr;

//   size_t size_a = size_t(M) * K;
//   size_t size_b = size_t(N) * K;
//   size_t size_d = size_t(M) * N;
//   size_t size_profile = size_t(CONFIG::NUM_CLUSTERS) * PROFILER::CLUSTER_PROFILE_SIZE;
//   for (int i = 0; i < buf_count; i++) {
//     CHECK_CUDA(cudaMalloc(&a_ptrs[i], size_a * sizeof(nv_bfloat16)));
//     CHECK_CUDA(cudaMalloc(&b_ptrs[i], size_b * sizeof(nv_bfloat16)));
//     CHECK_CUDA(cudaMalloc(&d_ptrs[i], size_d * sizeof(nv_bfloat16)));
//   }
//   CHECK_CUDA(cudaMalloc(&ref_ptr, size_d * sizeof(nv_bfloat16)));
//   CHECK_CUDA(cudaMalloc(&profile_ptr, size_profile * sizeof(uint64_t)));
//   std::cout << "Allocated device memory" << std::endl;

//   // initialize device memory with random values
//   uint64_t seed = 2024;
//   for (int i = 0; i < buf_count; i++) {
//     fill<nv_bfloat16, FillMode::RANDOM>(a_ptrs[i], size_a, seed + i * 100, -1.0f, 1.0f);
//     fill<nv_bfloat16, FillMode::RANDOM>(b_ptrs[i], size_b, seed + i * 100 + 1, -1.0f, 1.0f);
//     fill<nv_bfloat16, FillMode::CONSTANT>(d_ptrs[i], size_d, 0.0f);
//   }
//   fill<nv_bfloat16, FillMode::CONSTANT>(ref_ptr, size_d, 0.0f);
//   fill<uint64_t, FillMode::CONSTANT>(profile_ptr, size_profile, 0);
//   CHECK_CUDA(cudaDeviceSynchronize());
//   std::cout << "Initialized device memory" << std::endl;

//   // compute reference GEMM on device
//   reference_gemm<nv_bfloat16, nv_bfloat16>(ref_ptr, a_ptrs[0], b_ptrs[0], M, N, K);
//   CHECK_CUDA(cudaDeviceSynchronize());
//   std::cout << "Computed reference GEMM on device" << std::endl;

//   // prepare kernel inputs
//   std::vector<CUtensorMap> a_tmaps;
//   std::vector<CUtensorMap> b_tmaps;
//   std::vector<CUtensorMap> d_tmaps;
//   for (int i = 0; i < buf_count; i++) {
//     CUtensorMap a_tmap;
//     init_3d_tensor_map<CONFIG>(&a_tmap, a_ptrs[i], M, K, CONFIG::BM);
//     a_tmaps.push_back(a_tmap);

//     CUtensorMap b_tmap;
//     init_3d_tensor_map<CONFIG>(&b_tmap, b_ptrs[i], N, K, CONFIG::BN / 2);
//     b_tmaps.push_back(b_tmap);

//     CUtensorMap d_tmap;
//     init_2d_tensor_map<CONFIG>(&d_tmap, d_ptrs[i], M, N, CONFIG::BM);
//     d_tmaps.push_back(d_tmap);
//   }

//   std::vector<globals> g;
//   for (int i = 0; i < buf_count; i++) {
//       g.push_back(globals{a_tmaps[i], b_tmaps[i], d_tmaps[i], d_ptrs[i], profile_ptr, K});
//   }

//   // set kernel attributes
//   CHECK_CUDA(cudaFuncSetAttribute(kernel<CONFIG>, cudaFuncAttributeMaxDynamicSharedMemorySize, CONFIG::SMEM_SIZE));

//   // create cuda stream
//   cudaStream_t stream;
//   CHECK_CUDA(cudaStreamCreate(&stream));

//   // prepare kernel launch config
//   const int num_tasks = (M * N) / CONFIG::TASK_SIZE;
//   dim3 grid(CONFIG::CLUSTER_SIZE * num_tasks);
//   dim3 block(CONFIG::CTA_SIZE);
//   LaunchConfig<true, false> launch_config(grid, block, CONFIG::SMEM_SIZE, stream, CONFIG::CLUSTER_SIZE);

//   // iters
//   constexpr int warmup_iters = 500;
//   constexpr int profile_iters = 1;

//   // warmup
//   for (int i = 0; i < warmup_iters; i++) {
//     int idx = i % buf_count;
//     cudaLaunchKernelEx(launch_config, kernel<CONFIG>, g[idx]);
//   }
//   CHECK_CUDA(cudaStreamSynchronize(stream));

//   fill<uint64_t, FillMode::CONSTANT>(profile_ptr, size_profile, 0);
//   CHECK_CUDA(cudaDeviceSynchronize());

//   // profile
//   cudaEvent_t start, stop;
//   CHECK_CUDA(cudaEventCreate(&start));
//   CHECK_CUDA(cudaEventCreate(&stop));

//   CHECK_CUDA(cudaEventRecord(start, stream));
//   for (int i = 0; i < profile_iters; i++) {
//     int idx = i % buf_count;
//     cudaLaunchKernelEx(launch_config, kernel<CONFIG>, g[idx]);
//   }
//   CHECK_CUDA(cudaEventRecord(stop, stream));
//   CHECK_CUDA(cudaStreamSynchronize(stream));

//   // calculate runtime and throughput
//   float ms = 0;
//   CHECK_CUDA(cudaEventElapsedTime(&ms, start, stop));

//   double runtime_ms = static_cast<double>(ms) / profile_iters;
//   double runtime_us = runtime_ms * 1000.0;
//   double runtime_s = runtime_ms / 1000.0;
//   int64_t flops = int64_t(2) * M * N * K;
//   double tflops = (double(flops) / 1e12) / runtime_s;

//   std::cout << "Average Runtime: " << runtime_us << " us" << std::endl;
//   std::cout << "Average Throughput: " << tflops << " TFLOPs" << std::endl;

//   // verify results
//   check_correctness(d_ptrs[0], ref_ptr, size_d);

//   // process profile
//   process_profile<PROFILER>(profile_ptr, size_profile, "profile.json");

//   // clean up
//   CHECK_CUDA(cudaEventDestroy(start));
//   CHECK_CUDA(cudaEventDestroy(stop));
//   CHECK_CUDA(cudaStreamDestroy(stream));
//   CHECK_CUDA(cudaFree(ref_ptr));
//   CHECK_CUDA(cudaFree(profile_ptr));
//   for (int i = 0; i < buf_count; i++) {
//     CHECK_CUDA(cudaFree(a_ptrs[i]));
//     CHECK_CUDA(cudaFree(b_ptrs[i]));
//     CHECK_CUDA(cudaFree(d_ptrs[i]));
//   }
// }

template<typename CONFIG>
__host__
void benchmark(int M, int N, int K) {
  std::cout << "Shape: " << M << " * " << N << " * " << K << std::endl;

  // cooldown between benchmarks
  std::this_thread::sleep_for(std::chrono::milliseconds(500));

  // l2 cache eviction - multiple buffer groups
  int l2_cache_size;
  CHECK_CUDA(cudaDeviceGetAttribute(&l2_cache_size, cudaDevAttrL2CacheSize, 0));
  const size_t cache_footprint = 2 * (size_t(M) * K + size_t(N) * K + size_t(M) * N);
  const size_t min_cache_footprint = size_t(l2_cache_size) * 3;
  const int buf_count = (cache_footprint > min_cache_footprint) ? 1 : int(min_cache_footprint / cache_footprint) + 1;

  // allocate device memory
  std::vector<nv_bfloat16*> a_ptrs(buf_count);
  std::vector<nv_bfloat16*> b_ptrs(buf_count);
  std::vector<nv_bfloat16*> d_ptrs(buf_count);
  nv_bfloat16* ref_ptr;

  size_t size_a = size_t(M) * K;
  size_t size_b = size_t(N) * K;
  size_t size_d = size_t(M) * N;
  for (int i = 0; i < buf_count; i++) {
    CHECK_CUDA(cudaMalloc(&a_ptrs[i], size_a * sizeof(nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&b_ptrs[i], size_b * sizeof(nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_ptrs[i], size_d * sizeof(nv_bfloat16)));
  }
  CHECK_CUDA(cudaMalloc(&ref_ptr, size_d * sizeof(nv_bfloat16)));
  std::cout << "Allocated device memory" << std::endl;

  // initialize device memory with random values
  uint64_t seed = 2024;
  for (int i = 0; i < buf_count; i++) {
    fill<nv_bfloat16, FillMode::RANDOM>(a_ptrs[i], size_a, seed + i * 100, -1.0f, 1.0f);
    fill<nv_bfloat16, FillMode::RANDOM>(b_ptrs[i], size_b, seed + i * 100 + 1, -1.0f, 1.0f);
    fill<nv_bfloat16, FillMode::CONSTANT>(d_ptrs[i], size_d, 0.0f);
  }
  fill<nv_bfloat16, FillMode::CONSTANT>(ref_ptr, size_d, 0.0f);
  CHECK_CUDA(cudaDeviceSynchronize());
  std::cout << "Initialized device memory" << std::endl;

  // compute reference GEMM on device
  reference_gemm<nv_bfloat16, nv_bfloat16>(ref_ptr, a_ptrs[0], b_ptrs[0], M, N, K);
  CHECK_CUDA(cudaDeviceSynchronize());
  std::cout << "Computed reference GEMM on device" << std::endl;

  // prepare kernel inputs
  std::vector<CUtensorMap> a_tmaps;
  std::vector<CUtensorMap> b_tmaps;
  std::vector<CUtensorMap> d_tmaps;
  std::vector<CUtensorMap> d_tmaps_2;
  for (int i = 0; i < buf_count; i++) {
    CUtensorMap a_tmap;
    init_3d_tensor_map<CONFIG>(&a_tmap, a_ptrs[i], M, K, CONFIG::BM);
    a_tmaps.push_back(a_tmap);

    CUtensorMap b_tmap;
    init_3d_tensor_map<CONFIG>(&b_tmap, b_ptrs[i], N, K, CONFIG::BN / 2);
    b_tmaps.push_back(b_tmap);

    CUtensorMap d_tmap;
    init_2d_tensor_map<CONFIG>(&d_tmap, d_ptrs[i], M, N, CONFIG::BM);
    d_tmaps.push_back(d_tmap);

    CUtensorMap d_tmap_2;
    init_2d_tensor_map_2<CONFIG>(&d_tmap_2, d_ptrs[i], M, N, CONFIG::BM);
    d_tmaps_2.push_back(d_tmap_2);
  }

  uint64_t* profile_ptr = nullptr;
  std::vector<globals> g;
  for (int i = 0; i < buf_count; i++) {
      g.push_back(globals{a_tmaps[i], b_tmaps[i], d_tmaps[i], d_tmaps_2[i], d_ptrs[i], profile_ptr, K});
  }

  // set kernel attributes
  CHECK_CUDA(cudaFuncSetAttribute(kernel<CONFIG>, cudaFuncAttributeMaxDynamicSharedMemorySize, CONFIG::SMEM_SIZE));

  // create cuda stream
  cudaStream_t stream;
  CHECK_CUDA(cudaStreamCreate(&stream));

  // prepare kernel launch config
  const int num_tasks = (M * N) / CONFIG::TASK_SIZE;
  dim3 grid(CONFIG::CLUSTER_SIZE * num_tasks);
  dim3 block(CONFIG::CTA_SIZE);
  LaunchConfig<true, false> launch_config(grid, block, CONFIG::SMEM_SIZE, stream, CONFIG::CLUSTER_SIZE);

  // iters
  constexpr int warmup_iters = 500;
  constexpr int benchmark_iters = 100;

  // warmup
  for (int i = 0; i < warmup_iters; i++) {
    int idx = i % buf_count;
    cudaLaunchKernelEx(launch_config, kernel<CONFIG>, g[idx]);
  }
  CHECK_CUDA(cudaStreamSynchronize(stream));

  // benchmark
  cudaEvent_t start, stop;
  CHECK_CUDA(cudaEventCreate(&start));
  CHECK_CUDA(cudaEventCreate(&stop));

  CHECK_CUDA(cudaEventRecord(start, stream));
  for (int i = 0; i < benchmark_iters; i++) {
    int idx = i % buf_count;
    cudaLaunchKernelEx(launch_config, kernel<CONFIG>, g[idx]);
  }
  CHECK_CUDA(cudaEventRecord(stop, stream));
  CHECK_CUDA(cudaStreamSynchronize(stream));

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
  check_correctness(d_ptrs[0], ref_ptr, size_d);

  // clean up
  CHECK_CUDA(cudaEventDestroy(start));
  CHECK_CUDA(cudaEventDestroy(stop));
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
  constexpr bool is_profile = false;

  if constexpr (is_profile) {
    // BM, BN, BK, LOAD_TMA_K, STORE_TMA_K, MMA_K, LOAD_PIPE_DEPTH, COMPUTE_PIPE_DEPTH, STORE_PIPE_DEPTH, PROFILE
    // profile<config<128, 256, 64, 64, 32, 16, 4, 2, 2, is_profile>, Profiler<32>>(1024, 1024, 1024);
    // profile<config<128, 256, 64, 64, 32, 16, 4, 2, 2, is_profile>, Profiler<32>>(2048, 2048, 2048);
    // profile<config<128, 256, 64, 64, 32, 16, 4, 2, 2, is_profile>, Profiler<32>>(4096, 4096, 4096);
    // profile<config<128, 256, 64, 64, 32, 16, 4, 2, 2, is_profile>, Profiler<32>>(8192, 8192, 8192);
    // profile<config<128, 256, 64, 64, 32, 16, 4, 2, 2, is_profile>, Profiler<32>>(16384, 16384, 16384);
  } else {
    // BM, BN, BK, LOAD_TMA_K, STORE_TMA_K, MMA_K, LOAD_PIPE_DEPTH, COMPUTE_PIPE_DEPTH, STORE_PIPE_DEPTH, PROFILE
    // benchmark<config<128, 256, 64, 64, 32, 16, 4, 2, 2, is_profile>>(1024, 1024, 1024);
    // benchmark<config<128, 256, 64, 64, 32, 16, 4, 2, 2, is_profile>>(2048, 2048, 2048);
    benchmark<config<128, 256, 64, 64, 32, 16, 4, 2, 2, is_profile, 64, 4>>(4096, 4096, 4096);
    benchmark<config<128, 256, 64, 64, 32, 16, 4, 2, 2, is_profile, 64, 4>>(4096, 4096, 4096);
    benchmark<config<128, 256, 64, 64, 32, 16, 4, 2, 2, is_profile, 64, 4>>(8192, 8192, 8192);
    benchmark<config<128, 256, 64, 64, 32, 16, 4, 2, 2, is_profile, 64, 4>>(8192, 8192, 8192);
    benchmark<config<128, 256, 64, 64, 32, 16, 4, 2, 2, is_profile, 64, 4>>(16384, 16384, 16384);
    benchmark<config<128, 256, 64, 64, 32, 16, 4, 2, 2, is_profile, 64, 4>>(16384, 16384, 16384);
  }
  
  return 0;
}
