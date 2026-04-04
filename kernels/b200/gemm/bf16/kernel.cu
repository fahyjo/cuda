#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <thread>
#include <chrono>
#include <vector>
#include <iostream>
#include <iomanip>


#define CHECK_CUDA(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            std::cerr << "CUDA error in " << __FILE__ << " line " << __LINE__ << ": " << cudaGetErrorString(err) << std::endl; \
            exit(1); \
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
            exit(1); \
        } \
    } while(0)

constexpr int WARP_SIZE = 32;
constexpr int CTA_SIZE = 192;

template<uint32_t _BM, uint32_t _BN, int _BK, int _TMA_K, int _MMA_K, int _PIPELINE_DEPTH, int _TMEM_PIPELINE_DEPTH>
struct config {
  // output tile in C
  static constexpr uint32_t BM = _BM;
  static constexpr uint32_t BN = _BN;
  static constexpr int BK = _BK;

  // tma swizzling dim
  static constexpr int TMA_K = _TMA_K;

  // mma shared dim
  static constexpr int MMA_K = _MMA_K;

  // pipeline depth
  static constexpr int PIPELINE_DEPTH = _PIPELINE_DEPTH;

  // tmem pipeline depth
  static constexpr int TMEM_PIPELINE_DEPTH = _TMEM_PIPELINE_DEPTH;
};

struct globals {
  // A / B tensor maps
  CUtensorMap a_tmap;
  CUtensorMap b_tmap;

  nv_bfloat16* C_ptr;

  int M;
  int N;
  int K;
};

__device__ inline uint32_t elect_thread() {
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

__device__ inline void mbarrier_try_wait(uint32_t addr, uint32_t phase) {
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

__device__ inline uint64_t encode_desc(uint64_t desc) {
  return (desc & 0x3'FFFFULL) >> 4ULL;
}

template<typename CONFIG>
__launch_bounds__(CTA_SIZE, 1)
__global__ void kernel(const __grid_constant__ globals g) {
  const int tid = threadIdx.x;
  const int bid = blockIdx.x;

  const int warp_id = tid / WARP_SIZE;
  const int lane_id = tid % WARP_SIZE;

  const int num_blocks = gridDim.x;
  const int grid_m = g.M / CONFIG::BM;
  const int grid_n = g.N / CONFIG::BN;
  const int num_tiles = grid_m * grid_n;

  const int grid_k = g.K / CONFIG::BK;

  uint32_t cta_rank;
  asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(cta_rank));

  // set up smem
  extern __shared__ __align__(1024) char smem[];
  const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  const uint32_t a_size = CONFIG::BM * CONFIG::BK * sizeof(nv_bfloat16);
  const uint32_t b_size = (CONFIG::BN / 2) * CONFIG::BK * sizeof(nv_bfloat16);
  const uint32_t buf_size = a_size + b_size;

  // set up mbarriers
  constexpr int pipeline_mbarriers = CONFIG::PIPELINE_DEPTH * 2;
  constexpr int tmem_pipeline_mbarriers = CONFIG::TMEM_PIPELINE_DEPTH * 2;
  __shared__ __align__(8) uint64_t mbars[pipeline_mbarriers + tmem_pipeline_mbarriers];
  const uint32_t pipeline_mbar_addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbars));
  const uint32_t tmem_pipeline_mbar_addr = pipeline_mbar_addr + (pipeline_mbarriers * 8);

  // set up tmem
  __shared__ uint32_t tmem_addr[1];

  if (warp_id == 0 && elect_thread()) {
    // initialize pipeline mbarriers
    #pragma unroll
    for (int i = 0; i < CONFIG::PIPELINE_DEPTH; i++) {
      // cta 0 and cta 1 send tma completion signal to cta 0
      const uint32_t tma_mbar_addr = pipeline_mbar_addr + (i * 16);
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(tma_mbar_addr), "r"(2));

      // cta 0 sends mma completion signal to both cta 0 and cta 1
      const uint32_t mma_mbar_addr = tma_mbar_addr + 8;
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(mma_mbar_addr), "r"(1));
    }

    // initialize tmem pipeline mbarriers
    #pragma unroll
    for (int i = 0; i < CONFIG::TMEM_PIPELINE_DEPTH; i++) {
      // cta 0 and cta 1 send store completion signal to store mbarrier
      const uint32_t store_mbar_addr = tmem_pipeline_mbar_addr + (i * 16);
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(store_mbar_addr), "r"(8));

      // cta 0 sends compute completion signal to cta 0 and cta 1 compute mbarrier
      const uint32_t compute_mbar_addr = store_mbar_addr + 8;
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(compute_mbar_addr), "r"(1));
    }

    // guarantee mbarrier init visible to rest of threads in cluster via generic proxy
    asm volatile("fence.mbarrier_init.release.cluster;\n");

    // guarantee mbarrier init visible to async proxy in cluster
    asm volatile("fence.proxy.async.shared::cluster;\n");
  } else if (warp_id == 1) {
    // allocate tmem
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(tmem_addr));
    asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], %1;\n" :: "r"(addr), "r"(CONFIG::BN * 2));
  }

  // cluster sync
  asm volatile("barrier.cluster.arrive.release.aligned;\n");
  asm volatile("barrier.cluster.wait.acquire.aligned;\n");

  const uint32_t t_addr = tmem_addr[0];

  auto compute_tile_coords = [&](int tid) -> std::tuple<int, int> {
    int tid_m = tid / (grid_n * 2) * 2 + (tid % 2);
    int tid_n = (tid / 2) % grid_n;
    return {tid_m, tid_n};
  };

  // instruction descriptor
  const uint32_t i_desc = (1U << 4U)
                        | (1U << 7U)
                        | (1U << 10U)
                        | (CONFIG::BN >> 3U << 17U)
                        | ((CONFIG::BM * 2) >> 4U << 24U);

  // matrix multiplicand descriptor
  auto make_desc = [](uint32_t addr) -> uint64_t {
    constexpr uint64_t SBO = 8 * CONFIG::TMA_K * sizeof(nv_bfloat16);
    return encode_desc((uint64_t) addr)
          | (encode_desc(SBO) << 32ULL)
          | (1ULL << 46ULL)
          | (2ULL << 61ULL);
  };

  if (warp_id == 0 && elect_thread()) {
    int buf_idx = 0;
    uint32_t mma_phase = 1;

    for (int tid = bid; tid < num_tiles; tid += num_blocks) {
      auto [tid_m, tid_n] = compute_tile_coords(tid);
      const int offset_m = tid_m * CONFIG::BM;
      const int offset_n = (tid_n * CONFIG::BN) + cta_rank * (CONFIG::BN / 2);

      for (int k_iter = 0; k_iter < grid_k; k_iter ++) {
        // wait on mma mbarrier
        const uint32_t mma_mbar_addr = pipeline_mbar_addr + (buf_idx * 16) + 8;
        mbarrier_try_wait(mma_mbar_addr, mma_phase);

        // cta 0 and cta 1 execute expect-tx operation on cta 0 tma mbarrier
        const uint32_t tma_mbar_addr = (pipeline_mbar_addr + (buf_idx * 16)) & 0xFEFFFFFF;
        asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cluster.b64 _, [%0], %1;\n"
                    :: "r"(tma_mbar_addr), "r"(buf_size) : "memory");

        // issue tmas
        // cta 0 and cta 1 execute complete-tx operation on cta 0 tma mbarrier
        const uint32_t a_partition_addr = smem_addr + (buf_idx * buf_size);
        const uint32_t b_partition_addr = a_partition_addr + a_size;
        asm volatile("cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes.cta_group::2 [%0], [%1, {%2, %3, %4}], [%5];\n"
                    :: "r"(a_partition_addr), "l"((const void*)&g.a_tmap), "r"(0), "r"(offset_m), "r"(k_iter), "r"(tma_mbar_addr) : "memory");
        asm volatile("cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes.cta_group::2 [%0], [%1, {%2, %3, %4}], [%5];\n"
                    :: "r"(b_partition_addr), "l"((const void*)&g.b_tmap), "r"(0), "r"(offset_n), "r"(k_iter), "r"(tma_mbar_addr) : "memory");

        // flip mma phase when cycle through buffers
        buf_idx = (buf_idx + 1) % CONFIG::PIPELINE_DEPTH;
        if (buf_idx == 0) {
          mma_phase ^= 1;
        }
      }
    }
  } else if (cta_rank == 0 && warp_id == 1 && elect_thread()) {
    int buf_idx = 0;
    uint32_t tma_phase = 0;
    uint32_t store_phase = 1;
    
    for (int tid = bid; tid < num_tiles; tid += num_blocks) {
      // wait on store mbarrier
      const uint32_t store_mbar_addr = tmem_pipeline_mbar_addr;
      mbarrier_try_wait(store_mbar_addr, store_phase);

      for (int k_iter = 0; k_iter < grid_k; k_iter ++) {
        // wait on tma mbarrier
        const uint32_t tma_mbar_addr = pipeline_mbar_addr + (buf_idx * 16);
        mbarrier_try_wait(tma_mbar_addr, tma_phase);

        // issue mma
        const uint32_t a_partition_addr = smem_addr + (buf_idx * buf_size);
        const uint32_t b_partition_addr = a_partition_addr + a_size;

        // k1_iter iterates across contiguous (BM * TMA_K) / (BN / 2 * TMA_K) chunks in smem
        // k2_iter iterates across non-contiguous (BM * MMA_K) / (BN / 2 * MMA_K) sized chunks
        // within each contiguous (BM * TMA_K) / (BN / 2 * TMA_K) chunk
        // manually unroll k1_iter = 0 iteration to disable acc
        {
          asm volatile(
            "{\n\t"
            ".reg .pred p;\n\t"
            "setp.ne.b32 p, %4, 0;\n\t"
            "tcgen05.mma.cta_group::2.kind::f16 [%0], %1, %2, %3, p;\n\t"
            "}\n\t"
            :: "r"(t_addr), "l"(make_desc(a_partition_addr)), "l"(make_desc(b_partition_addr)), "r"(i_desc), "r"(k_iter)
          );

          for (int k2_iter = 1; k2_iter < CONFIG::TMA_K / CONFIG::MMA_K; k2_iter ++) {
            const uint64_t a_desc = make_desc(a_partition_addr + (k2_iter * CONFIG::MMA_K * sizeof(nv_bfloat16)));
            const uint64_t b_desc = make_desc(b_partition_addr + (k2_iter * CONFIG::MMA_K * sizeof(nv_bfloat16)));
            asm volatile(
              "{\n\t"
              ".reg .pred p;\n\t"
              "setp.ne.b32 p, %4, 0;\n\t"
              "tcgen05.mma.cta_group::2.kind::f16 [%0], %1, %2, %3, p;\n\t"
              "}\n\t"
              :: "r"(t_addr), "l"(a_desc), "l"(b_desc), "r"(i_desc), "r"(1)
            );
          }
        }
        for (int k1_iter = 1; k1_iter < CONFIG::BK / CONFIG::TMA_K; k1_iter ++) {
          for (int k2_iter = 0; k2_iter < CONFIG::TMA_K / CONFIG::MMA_K; k2_iter ++) {
            const uint64_t a_desc = make_desc(a_partition_addr
                                      + (k1_iter * CONFIG::BM * CONFIG::TMA_K * sizeof(nv_bfloat16))
                                      + (k2_iter * CONFIG::MMA_K * sizeof(nv_bfloat16)));
            const uint64_t b_desc = make_desc(b_partition_addr
                                      + (k1_iter * (CONFIG::BN / 2) * CONFIG::TMA_K * sizeof(nv_bfloat16))
                                      + (k2_iter * CONFIG::MMA_K * sizeof(nv_bfloat16)));
            asm volatile(
              "{\n\t"
              ".reg .pred p;\n\t"
              "setp.ne.b32 p, %4, 0;\n\t"
              "tcgen05.mma.cta_group::2.kind::f16 [%0], %1, %2, %3, p;\n\t"
              "}\n\t"
              :: "r"(t_addr), "l"(a_desc), "l"(b_desc), "r"(i_desc), "r"(1)
            );
          }
        }

        // commit mma
        // cta 0 executes mbarrier arrive operation on cta 0 and cta 1 mma mbarrier
        const uint32_t mma_mbar_addr = tma_mbar_addr + 8;
        constexpr uint16_t cta_mask = 0x0003;
        asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;\n"
                    :: "r"(mma_mbar_addr), "h"(cta_mask) : "memory");


        // flip tma phase when cycle through buffers
        buf_idx = (buf_idx + 1) % CONFIG::PIPELINE_DEPTH;
        if (buf_idx == 0) {
          tma_phase ^= 1;
        }
      }

      // cta 0 executes final mbarrier arrive operation on cta 0 and cta 1 compute mbarrier
      const uint32_t compute_mbar_addr = store_mbar_addr + 8;
      constexpr uint16_t cta_mask = 0x0003;
      asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;\n"
                  :: "r"(compute_mbar_addr), "h"(cta_mask) : "memory");
      
      store_phase ^= 1;
    }
  } else if (warp_id >= 2) {
    int compute_phase = 0;

    for (int tid = bid; tid < num_tiles; tid += num_blocks) {
      auto [tid_m, tid_n] = compute_tile_coords(tid);

      // wait on compute mbarrier
      const uint32_t compute_mbar_addr = tmem_pipeline_mbar_addr + 8;
      mbarrier_try_wait(compute_mbar_addr, compute_phase);

      // ensure all subsequent async tcgen05 memory operations are ordered after all prior async tcgen05 memory operations
      asm volatile("tcgen05.fence::after_thread_sync;");

      const int store_warp_id = warp_id % 4;
      const int store_tid = store_warp_id * WARP_SIZE + lane_id;

      for (int n_iter = 0; n_iter < CONFIG::BN / 8; n_iter ++) {
        float tmp[8];

        const int row = cta_rank * 128 + store_warp_id * 32;
        const int col = n_iter * 8;
        const int addr = t_addr + (row << 16) + col;

        asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];\n"
                    : "=f"(tmp[0]), "=f"(tmp[1]), "=f"(tmp[2]), "=f"(tmp[3]),
                      "=f"(tmp[4]), "=f"(tmp[5]), "=f"(tmp[6]), "=f"(tmp[7])
                    : "r"(addr));
        asm volatile("tcgen05.wait::ld.sync.aligned;\n");

        nv_bfloat162 out[4];
        #pragma unroll
        for (int i = 0; i < 4; i ++) {
          out[i] = __float22bfloat162_rn({tmp[i * 2], tmp[i * 2 + 1]});
        }

        nv_bfloat16 *out_ptr = g.C_ptr + (tid_m * CONFIG::BM + store_tid) * g.N + (tid_n * CONFIG::BN + n_iter * 8);
        reinterpret_cast<int4*>(out_ptr)[0] = reinterpret_cast<int4*>(out)[0];
      }

      if (elect_thread()) {
        // cta 0 and cta 1 execute mbarrier arrive operation on cta 0 store mbarrier
        const uint32_t store_mbar_addr = tmem_pipeline_mbar_addr & 0xFEFFFFFF;
        asm volatile("mbarrier.arrive.release.cta.shared::cluster.b64 _, [%0];\n" :: "r"(store_mbar_addr) : "memory");
      }

      compute_phase ^= 1;
    }
  }

  // cluster sync
  asm volatile("barrier.cluster.arrive.relaxed.aligned;\n");
  asm volatile("barrier.cluster.wait.acquire.aligned;\n");

  // deallocate tmem
  if (warp_id == 0) {
    asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, %1;\n" :: "r"(t_addr), "r"(CONFIG::BN * 2));
  }
}

template<typename CONFIG>
__host__ void init_tensor_map(CUtensorMap* tmap, nv_bfloat16* ptr, uint64_t global_height, uint64_t global_width, uint32_t box_height) {
  constexpr uint32_t tensor_rank = 3;

  const uint64_t global_dim[tensor_rank] = {CONFIG::TMA_K, global_height, global_width / CONFIG::TMA_K};
  const uint64_t global_strides[tensor_rank-1] = {global_width * sizeof(nv_bfloat16), CONFIG::TMA_K * sizeof(nv_bfloat16)};

  const uint32_t box_dim[tensor_rank] = {CONFIG::TMA_K, box_height, CONFIG::BK / CONFIG::TMA_K};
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
    std::cout << "err max:  " << std::setw(12) << err_max << std::endl;
}

template<typename CONFIG>
__host__ void benchmark(size_t M, size_t N, size_t K) {
  // cooldown between benchmarks
  std::this_thread::sleep_for(std::chrono::milliseconds(500));

  // l2 cache eviction - multiple buffer groups
  int l2_cache_size;
  cudaDeviceGetAttribute(&l2_cache_size, cudaDevAttrL2CacheSize, 0);
  const size_t arg_size = 2 * (size_t(M) * K + size_t(N) * K + size_t(M) * N);
  const size_t ideal_arg_size = size_t(l2_cache_size) * 3;
  const int arg_group_count = (arg_size > ideal_arg_size) ? 1 : int(ideal_arg_size / arg_size) + 1;

  // allocate device memory
  std::vector<nv_bfloat16*> a_ptrs(arg_group_count);
  std::vector<nv_bfloat16*> b_ptrs(arg_group_count);
  std::vector<nv_bfloat16*> c_ptrs(arg_group_count);
  nv_bfloat16* ref_ptr;
  for (int i = 0; i < arg_group_count; i++) {
      CHECK_CUDA(cudaMalloc(&a_ptrs[i], M*K*sizeof(nv_bfloat16)));
      CHECK_CUDA(cudaMalloc(&b_ptrs[i], K*N*sizeof(nv_bfloat16)));
      CHECK_CUDA(cudaMalloc(&c_ptrs[i], M*N*sizeof(nv_bfloat16)));
  }
  CHECK_CUDA(cudaMalloc(&ref_ptr, M*N*sizeof(nv_bfloat16)));
  std::cout << "Allocated device memory" << std::endl;

  // initialize matrices with random values on device
  uint64_t seed = 2024;
  for (int i = 0; i < arg_group_count; i++) {
      fill<nv_bfloat16, FillMode::RANDOM>(a_ptrs[i], M*K, seed + i*100, -1.0f, 1.0f);
      fill<nv_bfloat16, FillMode::RANDOM>(b_ptrs[i], K*N, seed + i*100 + 1, -1.0f, 1.0f);
      fill<nv_bfloat16, FillMode::CONSTANT>(c_ptrs[i], M*N, 0.0f);
  }
  fill<nv_bfloat16, FillMode::CONSTANT>(ref_ptr, M*N, 0.0f);
  CHECK_CUDA(cudaDeviceSynchronize());
  std::cout << "Initialized matrices on device" << std::endl;

  // compute reference GEMM on device
  reference_gemm<nv_bfloat16, nv_bfloat16>(ref_ptr, a_ptrs[0], b_ptrs[0], M, N, K);
  CHECK_CUDA(cudaDeviceSynchronize());
  std::cout << "Computed reference GEMM on device" << std::endl;

  // prepare kernel inputs
  std::vector<CUtensorMap> a_tmaps;
  std::vector<CUtensorMap> b_tmaps;
  for (int i = 0; i < arg_group_count; i ++) {
    CUtensorMap a_tmap;
    init_tensor_map<CONFIG>(&a_tmap, a_ptrs[i], M, K, CONFIG::BM);
    a_tmaps.push_back(a_tmap);

    CUtensorMap b_tmap;
    init_tensor_map<CONFIG>(&b_tmap, b_ptrs[i], N, K, CONFIG::BN / 2);
    b_tmaps.push_back(b_tmap);
  }

  std::vector<globals> g;
  for (int i = 0; i < arg_group_count; i++) {
      g.push_back(globals{a_tmaps[i], b_tmaps[i], c_ptrs[i], static_cast<int>(M), static_cast<int>(N), static_cast<int>(K)});
  }

  // set kernel attributes
  constexpr int ab_size = (CONFIG::BM + (CONFIG::BN / 2)) * CONFIG::BK * CONFIG::PIPELINE_DEPTH;
  constexpr int smem_size = ab_size * sizeof(nv_bfloat16);
  CHECK_CUDA(cudaFuncSetAttribute(kernel<CONFIG>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size));

  // prepare kernel launch config
  dim3 grid(148);
  dim3 block(CTA_SIZE);
  LaunchConfig<true, true> launch_config(grid, block, smem_size, 0, 2);

  // number of iterations
  int warmup_iters = 500;
  int benchmark_iters = 100;

  // cuda events
  cudaEvent_t start, stop;
  CHECK_CUDA(cudaEventCreate(&start));
  CHECK_CUDA(cudaEventCreate(&stop));

  CHECK_CUDA(cudaDeviceSynchronize());

  // warmup
  for (int i = 0; i < warmup_iters; i++) {
    int idx = i % arg_group_count;
    cudaLaunchKernelEx(launch_config, kernel<CONFIG>, g[idx]);
  }

  CHECK_CUDA(cudaEventRecord(start));

  // benchmark
  for (int i = 0; i < benchmark_iters; i ++) {
    int idx = i % arg_group_count;
    cudaLaunchKernelEx(launch_config, kernel<CONFIG>, g[idx]);
  }

  CHECK_CUDA(cudaEventRecord(stop));
  CHECK_CUDA(cudaDeviceSynchronize());

  // calculate runtime and throughput
  float milliseconds;
  CHECK_CUDA(cudaEventElapsedTime(&milliseconds, start, stop));
  double microseconds = milliseconds * 1000.0 / benchmark_iters;
  double flops = double(2.0) * M * N * K;
  double tflops = (flops / microseconds) / 1e6;
  std::cout << "Average Runtime: " << microseconds << " us\n";
  std::cout << "Average Throughput: " << tflops << " TFLOPs\n";

  // verify results
  check_correctness(c_ptrs[0], ref_ptr, M * N);

  // clean up
  for (int i = 0; i < arg_group_count; i++) {
      CHECK_CUDA(cudaFree(a_ptrs[i]));
      CHECK_CUDA(cudaFree(b_ptrs[i]));
      CHECK_CUDA(cudaFree(c_ptrs[i]));
  }
  CHECK_CUDA(cudaFree(ref_ptr));
  CHECK_CUDA(cudaEventDestroy(start));
  CHECK_CUDA(cudaEventDestroy(stop));
}

__host__ int main() {

  // BM, BN, BK, TMA_K, MMA_K, PIPELINE_DEPTH, TMEM_PIPELINE_DEPTH
  benchmark<config<128, 256, 64, 64, 16, 6, 1>>(1024, 1024, 1024);
  benchmark<config<128, 256, 64, 64, 16, 6, 1>>(2048, 2048, 2048);
  benchmark<config<128, 256, 64, 64, 16, 6, 1>>(4096, 4096, 4096);
  benchmark<config<128, 256, 64, 64, 16, 6, 1>>(8192, 8192, 8192);
  
  return 0;
}