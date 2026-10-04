namespace util = bench::util;

namespace tasks::mha {

template<float _RESCALE_THRESHOLD, uint32_t _APPROX_PERCENT, uint32_t _HEADS_PER_GROUP>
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
    static constexpr uint32_t Q_PIPE_MBAR_OFFSET = 0;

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
    static constexpr uint32_t SMEM_SIZE = (Q_PIPE_DEPTH * Q_PIPE_BUFFER_SIZE) + (K_PIPE_DEPTH * K_PIPE_BUFFER_SIZE);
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
    static constexpr uint32_t SMEM_SIZE = (V_PIPE_DEPTH * V_PIPE_BUFFER_SIZE) + (STORE_PIPE_DEPTH * STORE_PIPE_BUFFER_SIZE);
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
    static constexpr uint32_t SMEM_SIZE = (SOFTMAX_PAYLOAD_PIPE_DEPTH * SOFTMAX_PAYLOAD_PIPE_BUFFER_SIZE) + (CORRECTION_PAYLOAD_PIPE_DEPTH * CORRECTION_PAYLOAD_PIPE_BUFFER_SIZE) + (STORE_PAYLOAD_PIPE_DEPTH * STORE_PAYLOAD_PIPE_BUFFER_SIZE);
  };

  // tmem config
  static constexpr uint32_t TMEM_DEALLOC_MBARS = 1;
  static constexpr uint32_t TMEM_DEALLOC_MBAR_OFFSET = O::O_PIPE_MBAR_OFFSET + (O::O_PIPE_MBARS * 8);
  static constexpr uint32_t TMEM_COLS = 512;

  // totals
  static constexpr uint32_t MBARS = S::MBARS + O::MBARS + TMEM_DEALLOC_MBARS;
  static constexpr uint32_t SMEM_SIZE = S::SMEM_SIZE + O::SMEM_SIZE + SOFTMAX::SMEM_SIZE;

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
  void allocate_device_memory(size_t buf_count, const size_t const std::vector<__nv_bfloat16*> &out_ptrs) {
    q_ptrs.resize(buf_count);
    k_ptrs.resize(buf_count);
    v_ptrs.resize(buf_count);
    o_ptrs = out_ptrs;

    for (size_t i = 0; i < buf_count; i++) {
      CHECK_CUDA(cudaMalloc(&q_ptrs[i], size_qo * sizeof(__nv_bfloat16)));
      CHECK_CUDA(cudaMalloc(&k_ptrs[i], size_kv * sizeof(__nv_bfloat16)));
      CHECK_CUDA(cudaMalloc(&v_ptrs[i], size_kv * sizeof(__nv_bfloat16)));
    }
  }

  __host__
  void initialize_device_memory(size_t buf_count, uint64_t seed, size_t seed_offset) {
    for (size_t i = 0; i < buf_count; i++) {
      util::fill<__nv_bfloat16, util::FillMode::UNIFORM>(q_ptrs[i], size_qo, seed + i * 100 + seed_offset, -1.0f, 1.0f);
      util::fill<__nv_bfloat16, util::FillMode::UNIFORM>(k_ptrs[i], size_kv, seed + i * 100 + seed_offset + 1, -1.0f, 1.0f);
      util::fill<__nv_bfloat16, util::FillMode::UNIFORM>(v_ptrs[i], size_kv, seed + i * 100 + seed_offset + 2, -1.0f, 1.0f);
    }
  }

  __host__
  void prepare_kernel_inputs(size_t buf_count, uint32_t B, uint32_t T, uint32_t d_model, uint32_t d_kv) {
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
}