#include <cuda.h>
#include <cuda_bf16.h>
#include <iostream>
#include "macros.cuh"
#include "util.cuh"

namespace util = bench::util;

static constexpr uint32_t WARP_SIZE = 32;
static constexpr uint32_t WARPGROUP_SIZE = WARP_SIZE * 4;
static constexpr uint32_t CTA_SIZE = WARPGROUP_SIZE * 4;
static constexpr uint32_t CLUSTER_SIZE = 2;
static constexpr uint32_t NUM_CLUSTERS = 74;

template<uint32_t _GQA_RATIO>
struct config {
  // head dim
  static constexpr uint32_t D = 128;

  // gqa config
  static constexpr uint32_t GQA_RATIO = _GQA_RATIO;

  // tma swizzle dims
  static constexpr uint32_t LOAD_TMA_K = 64;

  // mma contraction dim
  static constexpr uint32_t MMA_K = 16;

  // smem offsets
  static constexpr uint32_t _K_PIPE_OFFSET = 0;
  static constexpr uint32_t _K_PIPE_SIZE = 64 * 1024;

  static constexpr uint32_t _Q_PIPE_OFFSET = _K_PIPE_OFFSET + _K_PIPE_SIZE;
  static constexpr uint32_t _Q_PIPE_SIZE = 32 * 1024;

  static constexpr uint32_t _V_PIPE_OFFSET = _Q_PIPE_OFFSET + _Q_PIPE_SIZE;
  static constexpr uint32_t _V_PIPE_SIZE = 32 * 1024;

  static constexpr uint32_t _dO_PIPE_OFFSET = _V_PIPE_OFFSET + _V_PIPE_SIZE;
  static constexpr uint32_t _dO_PIPE_SIZE = 32 * 1024;

  static constexpr uint32_t _dS_PIPE_OFFSET = _dO_PIPE_OFFSET + _dO_PIPE_SIZE;
  static constexpr uint32_t _dS_PIPE_SIZE = 32 * 1024;

  static constexpr uint32_t _LOAD_PIPE_OFFSET = 0;
  static constexpr uint32_t _LOAD_PIPE_SIZE = _K_PIPE_SIZE + _Q_PIPE_SIZE + _V_PIPE_SIZE + _dO_PIPE_SIZE + _dS_PIPE_SIZE;

  static constexpr uint32_t _dS_STAGE_OFFSET = _LOAD_PIPE_OFFSET + _LOAD_PIPE_SIZE;
  static constexpr uint32_t _dS_STAGE_SIZE = 16 * 1024;

  static constexpr uint32_t _STORE_PIPE_OFFSET = _dS_STAGE_OFFSET + _dS_STAGE_SIZE;
  static constexpr uint32_t _STORE_PIPE_SIZE = 16 * 1024;

  static constexpr uint32_t _MISC_PIPE_OFFSET = _STORE_PIPE_OFFSET + _STORE_PIPE_SIZE;
  static constexpr uint32_t _MISC_PIPE_SIZE = 2 * 1024;

  struct S {
    // output s.t tile dims
    static constexpr uint32_t BM = 128;
    static constexpr uint32_t BN = 128;
    static constexpr uint32_t BK = 64;

    // k load pipe
    static constexpr uint32_t K_PIPE_DEPTH = 2;
    static constexpr uint32_t K_PIPE_BUFFER_SIZE = BM * BK * sizeof(__nv_bfloat16);
    static constexpr uint32_t K_PIPE_OFFSET = _K_PIPE_OFFSET;

    static constexpr uint32_t K_PIPE_MBARS = K_PIPE_DEPTH * 2;
    static constexpr uint32_t K_PIPE_MBAR_OFFSET = 0;

    // q load pipe
    static constexpr uint32_t Q_PIPE_DEPTH = 2;
    static constexpr uint32_t Q_PIPE_BUFFER_SIZE = (BN >> 1) * BK * sizeof(__nv_bfloat16);
    static constexpr uint32_t Q_PIPE_OFFSET = _Q_PIPE_OFFSET;

    static constexpr uint32_t Q_PIPE_MBARS = Q_PIPE_DEPTH * 2;
    static constexpr uint32_t Q_PIPE_MBAR_OFFSET = K_PIPE_MBAR_OFFSET + (K_PIPE_MBARS * 8);

    // s.t compute pipe
    static constexpr uint32_t S_PIPE_DEPTH = 1;
    static constexpr uint32_t S_PIPE_BUFFER_WIDTH = BN;
    static constexpr uint32_t S_PIPE_OFFSET = 0;

    static constexpr uint32_t S_PIPE_MBARS = S_PIPE_DEPTH * 2;
    static constexpr uint32_t S_PIPE_MBAR_OFFSET = Q_PIPE_MBAR_OFFSET + (Q_PIPE_MBARS * 8);

    // mma instruction descriptor
    static constexpr uint32_t I_DESC = (1U << 4U)               // D = f32
                                     | (1U << 7U)               // A = bf16
                                     | (1U << 10U)              // B = bf16
                                     | (BN >> 3U << 17U)        // N dim
                                     | ((BM * 2) >> 4U << 24U); // M dim

    // contraction axis chunk degree
    static constexpr uint32_t GRID_K = D / BK;

    // totals
    static constexpr uint32_t MBARS = K_PIPE_MBARS + Q_PIPE_MBARS + S_PIPE_MBARS;
    static constexpr uint32_t SMEM_SIZE = (K_PIPE_DEPTH * K_PIPE_BUFFER_SIZE) + (Q_PIPE_DEPTH * Q_PIPE_BUFFER_SIZE);
  };

  struct dP {
    // output dP.t tile dims
    static constexpr uint32_t BM = 128;
    static constexpr uint32_t BN = 128;
    static constexpr uint32_t BK = 64;

    // v load pipe
    static constexpr uint32_t V_PIPE_DEPTH = 2;
    static constexpr uint32_t V_PIPE_BUFFER_SIZE = BM * BK * sizeof(__nv_bfloat16);
    static constexpr uint32_t V_PIPE_OFFSET = _V_PIPE_OFFSET;

    static constexpr uint32_t V_PIPE_MBARS = V_PIPE_DEPTH * 2;
    static constexpr uint32_t V_PIPE_MBAR_OFFSET = S::S_PIPE_MBAR_OFFSET + (S::S_PIPE_MBARS * 8);

    // dO load pipe
    static constexpr uint32_t dO_PIPE_DEPTH = 2;
    static constexpr uint32_t dO_PIPE_BUFFER_SIZE = (BN >> 1) * BK * sizeof(__nv_bfloat16);
    static constexpr uint32_t dO_PIPE_OFFSET = _dO_PIPE_OFFSET;

    static constexpr uint32_t dO_PIPE_MBARS = dO_PIPE_DEPTH * 2;
    static constexpr uint32_t dO_PIPE_MBAR_OFFSET = V_PIPE_MBAR_OFFSET + (V_PIPE_MBARS * 8);

    // dP.t compute pipe
    static constexpr uint32_t dP_PIPE_DEPTH = 1;
    static constexpr uint32_t dP_PIPE_BUFFER_WIDTH = BN;
    static constexpr uint32_t dP_PIPE_OFFSET = 256;

    static constexpr uint32_t dP_PIPE_MBARS = dP_PIPE_DEPTH * 1;
    static constexpr uint32_t dP_PIPE_MBAR_OFFSET = dO_PIPE_MBAR_OFFSET + (dO_PIPE_MBARS * 8);

    // mma instruction descriptor
    static constexpr uint32_t I_DESC = (1U << 4U)               // D = f32
                                     | (1U << 7U)               // A = bf16
                                     | (1U << 10U)              // B = bf16
                                     | (BN >> 3U << 17U)        // N dim
                                     | ((BM * 2) >> 4U << 24U); // M dim

    // contraction axis chunk degree
    static constexpr uint32_t GRID_K = D / BK;

    // totals
    static constexpr uint32_t MBARS = V_PIPE_MBARS + dO_PIPE_MBARS + dP_PIPE_MBARS;
    static constexpr uint32_t SMEM_SIZE = (V_PIPE_DEPTH * V_PIPE_BUFFER_SIZE) + (dO_PIPE_DEPTH * dO_PIPE_BUFFER_SIZE);
  };

  struct dQ {
    // output dQ tile dims
    static constexpr uint32_t BM = 64;
    static constexpr uint32_t BN = 128;
    static constexpr uint32_t BK = 128;

    // tma swizzle dim
    static constexpr uint32_t STORE_TMA_K = 32;

    // dS pipe
    static constexpr uint32_t dS_PIPE_DEPTH = 2;
    static constexpr uint32_t dS_PIPE_BUFFER_SIZE = BK * BM * sizeof(__nv_bfloat16);
    static constexpr uint32_t dS_PIPE_BUFFER_WIDTH = BM * sizeof(__nv_bfloat16);
    static constexpr uint32_t dS_PIPE_OFFSET = _dS_PIPE_OFFSET;

    // dS stage buffer
    static constexpr uint32_t dS_STAGE_OFFSET = _dS_STAGE_OFFSET;
    static constexpr uint32_t dS_STAGE_WARP_SIZE = 32 * dS_PIPE_BUFFER_WIDTH;

    static constexpr uint32_t dS_PIPE_MBARS = dS_PIPE_DEPTH * 2;
    static constexpr uint32_t dS_PIPE_MBAR_OFFSET = dP::dP_PIPE_MBAR_OFFSET + (dP::dP_PIPE_MBARS * 8);

    static constexpr uint32_t dS_RELAY_MBARS = 1;
    static constexpr uint32_t dS_RELAY_MBAR_OFFSET = dS_PIPE_MBAR_OFFSET + (dS_PIPE_MBARS * 8);

    // k load pipe
    static constexpr uint32_t K_PIPE_DEPTH = 2;
    static constexpr uint32_t K_PIPE_BUFFER_SIZE = BK * (BN >> 1) * sizeof(__nv_bfloat16);
    static constexpr uint32_t K_PIPE_OFFSET = _K_PIPE_OFFSET + (S::K_PIPE_DEPTH * S::K_PIPE_BUFFER_SIZE);

    static constexpr uint32_t K_PIPE_MBARS = K_PIPE_DEPTH * 2;
    static constexpr uint32_t K_PIPE_MBAR_OFFSET = dS_RELAY_MBAR_OFFSET + (dS_RELAY_MBARS * 8);

    // dQ compute pipe
    static constexpr uint32_t dQ_PIPE_DEPTH = 1;
    static constexpr uint32_t dQ_PIPE_OFFSET = 64;

    static constexpr uint32_t dQ_PIPE_MBARS = dQ_PIPE_DEPTH * 2;
    static constexpr uint32_t dQ_PIPE_MBAR_OFFSET = K_PIPE_MBAR_OFFSET + (K_PIPE_MBARS * 8);

    // mma instruction descriptor
    static constexpr uint32_t I_DESC = (1U << 4U)               // D = f32
                                     | (1U << 7U)               // A = bf16
                                     | (1U << 10U)              // B = bf16
                                     | (1U << 15U)              // A = mn-major
                                     | (1U << 16U)              // B = mn-major
                                     | (BN >> 3U << 17U)        // N dim
                                     | ((BM * 2) >> 4U << 24U); // M dim

    // contraction axis chunk degree
    static constexpr uint32_t GRID_K = (dP::BM << 1) / BK;

    // mma stages
    static constexpr uint32_t MMA_STAGES = BK / MMA_K / 4;

    // store pipe
    static constexpr uint32_t STORE_PIPE_DEPTH = 2;
    static constexpr uint32_t STORE_PIPE_BUFFER_SIZE = BM * STORE_TMA_K * sizeof(float);
    static constexpr uint32_t STORE_PIPE_BUFFER_WIDTH = STORE_TMA_K * sizeof(float);
    static constexpr uint32_t STORE_PIPE_OFFSET = _STORE_PIPE_OFFSET;

    static constexpr uint32_t STORE_PIPE_MBARS = STORE_PIPE_DEPTH * 2;
    static constexpr uint32_t STORE_PIPE_MBAR_OFFSET = dQ_PIPE_MBAR_OFFSET + (dQ_PIPE_MBARS * 8);

    // store pipe k
    static constexpr uint32_t STORE_PIPE_DEPTH_K = 4;
    static constexpr uint32_t STORE_PIPE_K_BUFFER_SIZE = BM * STORE_TMA_K * sizeof(float);
    static constexpr uint32_t STORE_PIPE_K_BUFFER_WIDTH = STORE_TMA_K * sizeof(float);
    static constexpr uint32_t STORE_PIPE_K_OFFSET = K_PIPE_OFFSET;

    static constexpr uint32_t STORE_PIPE_K_FULL_MBARS = STORE_PIPE_DEPTH_K;
    static constexpr uint32_t STORE_PIPE_K_FULL_MBAR_OFFSET = STORE_PIPE_MBAR_OFFSET + (STORE_PIPE_MBARS * 8);

    static constexpr uint32_t STORE_PIPE_K_EMPTY_MBARS = K_PIPE_DEPTH;
    static constexpr uint32_t STORE_PIPE_K_EMPTY_MBAR_OFFSET = STORE_PIPE_K_FULL_MBAR_OFFSET + (STORE_PIPE_K_FULL_MBARS * 8);

    static constexpr uint32_t STORE_STAGES = (BN >> 1) / STORE_TMA_K;

    // totals
    static constexpr uint32_t MBARS = dS_PIPE_MBARS + dS_RELAY_MBARS + K_PIPE_MBARS + dQ_PIPE_MBARS + STORE_PIPE_MBARS + STORE_PIPE_K_FULL_MBARS + STORE_PIPE_K_EMPTY_MBARS;
    static constexpr uint32_t SMEM_SIZE = (dS_PIPE_DEPTH * dS_PIPE_BUFFER_SIZE) + (K_PIPE_DEPTH * K_PIPE_BUFFER_SIZE) + dS_PIPE_BUFFER_SIZE;
  };

  struct P {
    // p.t compute pipe
    static constexpr uint32_t P_PIPE_DEPTH = 1;
    static constexpr uint32_t P_PIPE_BUFFER_WIDTH = S::BN >> 1;
    static constexpr uint32_t P_PIPE_OFFSET = 0;

    static constexpr uint32_t P_PIPE_MBARS = P_PIPE_DEPTH * 1;
    static constexpr uint32_t P_PIPE_MBAR_OFFSET = dQ::STORE_PIPE_K_EMPTY_MBAR_OFFSET + (dQ::STORE_PIPE_K_EMPTY_MBARS * 8);

    // lse pipe
    static constexpr uint32_t LSE_PIPE_DEPTH = 2;
    static constexpr uint32_t LSE_PIPE_BUFFER_SIZE = S::BN * sizeof(float);
    static constexpr uint32_t LSE_PIPE_OFFSET = _MISC_PIPE_OFFSET;

    static constexpr uint32_t LSE_PIPE_MBARS = LSE_PIPE_DEPTH * 2;
    static constexpr uint32_t LSE_PIPE_MBAR_OFFSET = P_PIPE_MBAR_OFFSET + (P_PIPE_MBARS * 8);

    static constexpr uint32_t P_WARPGROUP_BARRIER = 3;

    // log2(e) * d^(-1/2)
    static constexpr float LAMBDA = 1.4426950408889634f / 11.313708498984761f;

    // totals
    static constexpr uint32_t MBARS = P_PIPE_MBARS + LSE_PIPE_MBARS;
    static constexpr uint32_t SMEM_SIZE = LSE_PIPE_DEPTH * LSE_PIPE_BUFFER_SIZE;
  };

  struct dS {
    // dS.t compute pipe
    static constexpr uint32_t dS_PIPE_DEPTH = 1;
    static constexpr uint32_t dS_PIPE_BUFFER_WIDTH = dP::BN >> 1;
    static constexpr uint32_t dS_PIPE_OFFSET = 256;

    static constexpr uint32_t dS_PIPE_MBARS = dS_PIPE_DEPTH * 1;
    static constexpr uint32_t dS_PIPE_MBAR_OFFSET = P::LSE_PIPE_MBAR_OFFSET + (P::LSE_PIPE_MBARS * 8);

    static constexpr uint32_t STAGE_K = 8;
    static constexpr uint32_t STAGES = dS_PIPE_BUFFER_WIDTH / STAGE_K;

    // delta pipe
    static constexpr uint32_t DELTA_PIPE_DEPTH = 2;
    static constexpr uint32_t DELTA_PIPE_BUFFER_SIZE = dP::BN * sizeof(float);
    static constexpr uint32_t DELTA_PIPE_OFFSET = P::LSE_PIPE_OFFSET + (P::LSE_PIPE_DEPTH * P::LSE_PIPE_BUFFER_SIZE);

    static constexpr uint32_t DELTA_PIPE_MBARS = DELTA_PIPE_DEPTH * 2;
    static constexpr uint32_t DELTA_PIPE_MBAR_OFFSET = dS_PIPE_MBAR_OFFSET + (dS_PIPE_MBARS * 8);

    static constexpr uint32_t dS_WARPGROUP_BARRIER = 4;

    // d^(-1/2)
    static constexpr float LAMBDA = 1 / 11.313708498984761f;

    // totals
    static constexpr uint32_t MBARS = dS_PIPE_MBARS + DELTA_PIPE_MBARS;
    static constexpr uint32_t SMEM_SIZE = DELTA_PIPE_DEPTH * DELTA_PIPE_BUFFER_SIZE;
  };

  struct dK {
    // output dK tile dims
    static constexpr uint32_t BM = 128;
    static constexpr uint32_t BN = 128;
    static constexpr uint32_t BK = 128;

    // q load pipe
    static constexpr uint32_t Q_PIPE_DEPTH = 1;
    static constexpr uint32_t Q_PIPE_BUFFER_SIZE = BK * (BN >> 1) * sizeof(__nv_bfloat16);
    static constexpr uint32_t Q_PIPE_OFFSET = _Q_PIPE_OFFSET + (S::Q_PIPE_DEPTH * S::Q_PIPE_BUFFER_SIZE);

    static constexpr uint32_t Q_PIPE_MBARS = Q_PIPE_DEPTH * 2;
    static constexpr uint32_t Q_PIPE_MBAR_OFFSET = dS::DELTA_PIPE_MBAR_OFFSET + (dS::DELTA_PIPE_MBARS * 8);

    // dK compute pipe
    static constexpr uint32_t dK_PIPE_DEPTH = 1;
    static constexpr uint32_t dK_PIPE_OFFSET = 384;

    static constexpr uint32_t dK_PIPE_MBARS = dK_PIPE_DEPTH * 2;
    static constexpr uint32_t dK_PIPE_MBAR_OFFSET = Q_PIPE_MBAR_OFFSET + (Q_PIPE_MBARS * 8);

    // mma instruction descriptor
    static constexpr uint32_t I_DESC = (1U << 4U)               // D = f32
                                     | (1U << 7U)               // A = bf16
                                     | (1U << 10U)              // B = bf16
                                     | (1U << 16U)              // B = mn-major
                                     | (BN >> 3U << 17U)        // N dim
                                     | ((BM * 2) >> 4U << 24U); // M dim

    // mma stages
    static constexpr uint32_t MMA_STAGES = BK / MMA_K / 4;

    // totals
    static constexpr uint32_t MBARS = Q_PIPE_MBARS + dK_PIPE_MBARS;
    static constexpr uint32_t SMEM_SIZE = Q_PIPE_DEPTH * Q_PIPE_BUFFER_SIZE;
  };

  struct dV {
    // output dV tile dims
    static constexpr uint32_t BM = 128;
    static constexpr uint32_t BN = 128;
    static constexpr uint32_t BK = 128;

    // dO load pipe
    static constexpr uint32_t dO_PIPE_DEPTH = 1;
    static constexpr uint32_t dO_PIPE_BUFFER_SIZE = BK * (BN >> 1) * sizeof(__nv_bfloat16);
    static constexpr uint32_t dO_PIPE_OFFSET = _dO_PIPE_OFFSET + (dP::dO_PIPE_DEPTH * dP::dO_PIPE_BUFFER_SIZE);

    static constexpr uint32_t dO_PIPE_MBARS = dO_PIPE_DEPTH * 2;
    static constexpr uint32_t dO_PIPE_MBAR_OFFSET = dK::dK_PIPE_MBAR_OFFSET + (dK::dK_PIPE_MBARS * 8);

    // dV compute pipe
    static constexpr uint32_t dV_PIPE_DEPTH = 1;
    static constexpr uint32_t dV_PIPE_OFFSET = 128;

    static constexpr uint32_t dV_PIPE_MBARS = dV_PIPE_DEPTH * 2;
    static constexpr uint32_t dV_PIPE_MBAR_OFFSET = dO_PIPE_MBAR_OFFSET + (dO_PIPE_MBARS * 8);

    // mma instruction descriptor
    static constexpr uint32_t I_DESC = (1U << 4U)               // D = f32
                                     | (1U << 7U)               // A = bf16
                                     | (1U << 10U)              // B = bf16
                                     | (1U << 16U)              // B = mn-major
                                     | (BN >> 3U << 17U)        // N dim
                                     | ((BM * 2) >> 4U << 24U); // M dim

    // mma stages
    static constexpr uint32_t MMA_STAGES = BK / MMA_K / 4;

    // totals
    static constexpr uint32_t MBARS = dO_PIPE_MBARS + dV_PIPE_MBARS;
    static constexpr uint32_t SMEM_SIZE = dO_PIPE_DEPTH * dO_PIPE_BUFFER_SIZE;
  };

  struct dKV {
    // output dKV tile dims
    static constexpr uint32_t BM = 128;

    // store tma swizzle dim
    static constexpr uint32_t STORE_TMA_K = 32;

    // store pipe
    static constexpr uint32_t STORE_PIPE_DEPTH = 2;
    static constexpr uint32_t STORE_PIPE_BUFFER_SIZE = BM * STORE_TMA_K * sizeof(__nv_bfloat16);
    static constexpr uint32_t STORE_PIPE_BUFFER_WIDTH = STORE_TMA_K * sizeof(__nv_bfloat16);
    static constexpr uint32_t STORE_PIPE_OFFSET = _STORE_PIPE_OFFSET;

    static constexpr uint32_t STORE_PIPE_MBARS = STORE_PIPE_DEPTH;
    static constexpr uint32_t STORE_PIPE_MBAR_OFFSET = dV::dV_PIPE_MBAR_OFFSET + (dV::dV_PIPE_MBARS * 8);

    // barriers
    static constexpr uint32_t FULL_BARRIER = 12;
    static constexpr uint32_t EMPTY_BARRIER = 14;

    // ticket mbarriers
    static constexpr uint32_t TICKET_MBARS = 2;
    static constexpr uint32_t TICKET_MBAR_OFFSET = STORE_PIPE_MBAR_OFFSET + (STORE_PIPE_MBARS * 8);

    // totals
    static constexpr uint32_t MBARS = STORE_PIPE_MBARS + TICKET_MBARS;

    static_assert(BM == dK::BM);
    static_assert(BM == dV::BM);
  };

  struct CVT {
    // dQ tile dims
    static constexpr uint32_t BM = 64;
    static constexpr uint32_t BN = D;

    // tma swizzle dim
    static constexpr uint32_t TMA_K = 32;

    // load pipe
    static constexpr uint32_t LOAD_PIPE_DEPTH = 16;
    static constexpr uint32_t LOAD_PIPE_BUFFER_SIZE = BM * TMA_K * sizeof(float);
    static constexpr uint32_t LOAD_PIPE_BUFFER_WIDTH = TMA_K * sizeof(float);

    static constexpr uint32_t LOAD_PIPE_MBARS = LOAD_PIPE_DEPTH * 2;
    static constexpr uint32_t LOAD_PIPE_MBAR_OFFSET = dKV::TICKET_MBAR_OFFSET + (dKV::TICKET_MBARS * 8);

    // store pipe
    static constexpr uint32_t STORE_PIPE_DEPTH = LOAD_PIPE_DEPTH;
    static constexpr uint32_t STORE_PIPE_BUFFER_SIZE = BM * TMA_K * sizeof(__nv_bfloat16);
    static constexpr uint32_t STORE_PIPE_BUFFER_WIDTH = TMA_K * sizeof(__nv_bfloat16);

    static constexpr uint32_t STORE_PIPE_MBARS = LOAD_PIPE_DEPTH;
    static constexpr uint32_t STORE_PIPE_MBAR_OFFSET = LOAD_PIPE_MBAR_OFFSET + (LOAD_PIPE_MBARS * 8);

    static constexpr uint32_t PIPE_BUFFER_OFFSET(uint32_t idx) {
      constexpr uint32_t OFFSETS[LOAD_PIPE_DEPTH] = {
        S::K_PIPE_OFFSET,
        S::K_PIPE_OFFSET + (1 * LOAD_PIPE_BUFFER_SIZE),
        S::K_PIPE_OFFSET + (2 * LOAD_PIPE_BUFFER_SIZE),
        S::K_PIPE_OFFSET + (3 * LOAD_PIPE_BUFFER_SIZE),
        S::Q_PIPE_OFFSET,
        S::Q_PIPE_OFFSET + (1 * LOAD_PIPE_BUFFER_SIZE),
        dP::dO_PIPE_OFFSET,
        dP::dO_PIPE_OFFSET + (1 * LOAD_PIPE_BUFFER_SIZE),
        dP::V_PIPE_OFFSET,
        dP::V_PIPE_OFFSET + (1 * LOAD_PIPE_BUFFER_SIZE),
        dP::V_PIPE_OFFSET + (2 * LOAD_PIPE_BUFFER_SIZE),
        dP::V_PIPE_OFFSET + (3 * LOAD_PIPE_BUFFER_SIZE),
        dQ::K_PIPE_OFFSET,
        dQ::K_PIPE_OFFSET + (1 * LOAD_PIPE_BUFFER_SIZE),
        dQ::K_PIPE_OFFSET + (2 * LOAD_PIPE_BUFFER_SIZE),
        dQ::K_PIPE_OFFSET + (3 * LOAD_PIPE_BUFFER_SIZE),
      };

      return OFFSETS[idx];
    }

    // task pipe
    static constexpr uint32_t TASK_PIPE_DEPTH = 2;
    static constexpr uint32_t TASK_PIPE_MBARS = TASK_PIPE_DEPTH * 2;
    static constexpr uint32_t TASK_PIPE_MBAR_OFFSET = STORE_PIPE_MBAR_OFFSET + (STORE_PIPE_MBARS * 8);

    // tma stages
    static constexpr uint32_t STAGES = BN / TMA_K;
    static constexpr uint32_t SLOTS = LOAD_PIPE_DEPTH / STAGES;

    // totals
    static constexpr uint32_t MBARS = LOAD_PIPE_MBARS + STORE_PIPE_MBARS + TASK_PIPE_MBARS;

    static_assert(BM == dQ::BM);
    static_assert(TMA_K == dQ::STORE_TMA_K);
    static_assert(LOAD_PIPE_DEPTH % STAGES == 0);
    static_assert(S::K_PIPE_DEPTH * S::K_PIPE_BUFFER_SIZE == 4 * LOAD_PIPE_BUFFER_SIZE);
    static_assert(S::Q_PIPE_DEPTH * S::Q_PIPE_BUFFER_SIZE == 2 * LOAD_PIPE_BUFFER_SIZE);
    static_assert(dP::V_PIPE_DEPTH * dP::V_PIPE_BUFFER_SIZE == 4 * LOAD_PIPE_BUFFER_SIZE);
    static_assert(dP::dO_PIPE_DEPTH * dP::dO_PIPE_BUFFER_SIZE == 2 * LOAD_PIPE_BUFFER_SIZE);
    static_assert(dQ::K_PIPE_DEPTH * dQ::K_PIPE_BUFFER_SIZE == 4 * LOAD_PIPE_BUFFER_SIZE);
  };

  static constexpr uint32_t TICKET_STRIDE = 32;

  // prologue load
  static constexpr uint32_t PROLOGUE_LOAD_MBARS = 1;
  static constexpr uint32_t PROLOGUE_LOAD_MBAR_OFFSET = CVT::TASK_PIPE_MBAR_OFFSET + (CVT::TASK_PIPE_MBARS * 8);

  // tmem config
  static constexpr uint32_t TMEM_DEALLOC_MBARS = 1;
  static constexpr uint32_t TMEM_DEALLOC_MBAR_OFFSET = PROLOGUE_LOAD_MBAR_OFFSET + (PROLOGUE_LOAD_MBARS * 8);
  static constexpr uint32_t TMEM_COLS = 512;

  // task pipe
  static constexpr uint32_t TASK_PIPE_DEPTH = 2;
  static constexpr uint32_t TASK_PIPE_MBARS = TASK_PIPE_DEPTH * 2;
  static constexpr uint32_t TASK_PIPE_MBAR_OFFSET = TMEM_DEALLOC_MBAR_OFFSET + (TMEM_DEALLOC_MBARS * 8);

  static constexpr uint32_t TASK_HEIGHT = dK::BM * 2;

  // totals
  static constexpr uint32_t MBARS = S::MBARS + dP::MBARS + dQ::MBARS + P::MBARS + dS::MBARS + dK::MBARS + dV::MBARS + dKV::MBARS + CVT::MBARS + PROLOGUE_LOAD_MBARS + TMEM_DEALLOC_MBARS + TASK_PIPE_MBARS;
  static constexpr uint32_t SMEM_SIZE = S::SMEM_SIZE + dP::SMEM_SIZE + dQ::SMEM_SIZE + P::SMEM_SIZE + dS::SMEM_SIZE + dK::SMEM_SIZE + dV::SMEM_SIZE + _STORE_PIPE_SIZE;

  // assert load pipe
  static_assert((S::K_PIPE_DEPTH * S::K_PIPE_BUFFER_SIZE) + (dQ::K_PIPE_DEPTH * dQ::K_PIPE_BUFFER_SIZE) == _K_PIPE_SIZE);
  static_assert((S::Q_PIPE_DEPTH * S::Q_PIPE_BUFFER_SIZE) + (dK::Q_PIPE_DEPTH * dK::Q_PIPE_BUFFER_SIZE) == _Q_PIPE_SIZE);
  static_assert(dP::V_PIPE_DEPTH * dP::V_PIPE_BUFFER_SIZE == _V_PIPE_SIZE);
  static_assert((dP::dO_PIPE_DEPTH * dP::dO_PIPE_BUFFER_SIZE) + (dV::dO_PIPE_DEPTH * dV::dO_PIPE_BUFFER_SIZE) == _dO_PIPE_SIZE);
  static_assert(dQ::dS_PIPE_DEPTH * dQ::dS_PIPE_BUFFER_SIZE == _dS_PIPE_SIZE);

  // assert dS stage buffer
  static_assert(dQ::dS_PIPE_BUFFER_SIZE == _dS_STAGE_SIZE);
  static_assert(dQ::dS_PIPE_BUFFER_WIDTH == (dP::BN >> 4) * 16);

  // assert store pipe
  static_assert(dQ::STORE_PIPE_OFFSET == _STORE_PIPE_OFFSET);
  static_assert(dQ::STORE_PIPE_DEPTH * dQ::STORE_PIPE_BUFFER_SIZE == _STORE_PIPE_SIZE);
  static_assert(dQ::STORE_STAGES * dQ::STORE_PIPE_BUFFER_SIZE == dQ::K_PIPE_BUFFER_SIZE);
  static_assert(dKV::STORE_PIPE_OFFSET == _STORE_PIPE_OFFSET);
  static_assert(dKV::STORE_PIPE_DEPTH * dKV::STORE_PIPE_BUFFER_SIZE == _STORE_PIPE_SIZE);

  // assert misc pipe
  static_assert((P::LSE_PIPE_DEPTH * P::LSE_PIPE_BUFFER_SIZE) + (dS::DELTA_PIPE_DEPTH * dS::DELTA_PIPE_BUFFER_SIZE) == _MISC_PIPE_SIZE);

  // assert dynamic smem
  static_assert(SMEM_SIZE == 226 * 1024);
  static_assert(SMEM_SIZE == _LOAD_PIPE_SIZE + _dS_STAGE_SIZE + _STORE_PIPE_SIZE + _MISC_PIPE_SIZE);

  // assert static smem
  static_assert((MBARS * 8) + sizeof(uint32_t) + (TASK_PIPE_DEPTH * sizeof(uint32_t)) + (CVT::TASK_PIPE_DEPTH * sizeof(uint32_t)) <= 1024);

  static_assert(TASK_HEIGHT == 2 * S::BN);
  static_assert(S::BM == dQ::BK);
};

struct globals {
  const CUtensorMap q_tmap_s;
  const CUtensorMap q_tmap_dK;
  const CUtensorMap k_tmap;
  const CUtensorMap v_tmap;

  const CUtensorMap dQ_tmap;
  const CUtensorMap dQ_tmap_bf16;
  const CUtensorMap dK_tmap;
  const CUtensorMap dV_tmap;
  const CUtensorMap dO_tmap_dP;
  const CUtensorMap dO_tmap_dV;

  const float* lse_ptr;
  const float* delta_ptr;

  const uint32_t B;
  const uint32_t T;
  const uint32_t d_model;
  const uint32_t d_kv;

  uint32_t* dQ_ticket_ptr;
  uint32_t* dKV_ticket_ptr;

  uint32_t* task_counter_ptr;
  uint32_t* cvt_task_counter_ptr;

  uint32_t epoch;
};

struct task {
  uint32_t m_blk;
  uint32_t row;
  uint32_t q_head;
  uint32_t kv_head;
  uint32_t b;
};

template<typename CONFIG>
__device__ __forceinline__
task decode_task(uint32_t task_id, uint32_t T, uint32_t d_model) {
  const uint32_t heads_per_sequence = d_model / CONFIG::D;

  const uint32_t tasks_per_head = T / CONFIG::TASK_HEIGHT;
  const uint32_t head_id = task_id / tasks_per_head;
  const uint32_t local_task_id = task_id % tasks_per_head;

  task t;
  t.m_blk = tasks_per_head - 1 - local_task_id;
  t.b = head_id / heads_per_sequence;
  t.q_head = head_id % heads_per_sequence;
  t.kv_head = t.q_head / CONFIG::GQA_RATIO;
  t.row = t.b * T;
  return t;
}

struct cvt_task {
  uint32_t b;
  uint32_t h;
  uint32_t m_blk;
};

template<typename CONFIG>
__device__ __forceinline__
cvt_task decode_cvt_task(uint32_t task_id, uint32_t B, uint32_t T, uint32_t d_model) {
  const uint32_t heads_per_sequence = d_model / CONFIG::D;
  const uint32_t num_heads = B * heads_per_sequence;

  const uint32_t tasks_per_head = T / CONFIG::CVT::BM;
  const uint32_t head_idx = task_id / tasks_per_head;

  uint32_t num_clusters;
  asm volatile("mov.u32 %0, %%nclusterid.x;\n" : "=r"(num_clusters));

  const uint32_t attn_tasks_per_head = T / CONFIG::TASK_HEIGHT;
  const uint32_t num_in_flight_heads = min(num_heads, ((2 * num_clusters) + attn_tasks_per_head - 1) / attn_tasks_per_head);

  const uint32_t num_finished_heads = num_heads - num_in_flight_heads;
  const uint32_t head_id = (head_idx < num_finished_heads) ? (num_finished_heads - 1 - head_idx) : head_idx;

  cvt_task t;
  t.b = head_id / heads_per_sequence;
  t.h = head_id % heads_per_sequence;
  t.m_blk = task_id % tasks_per_head;
  return t;
}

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
    "@P1 bra DONE;\n\t"
    "bra.uni LAB_WAIT;\n\t"
    "DONE:\n\t"
    "}\n\t"
    :: "r"(addr), "r"(phase), "r"(ticks)
    : "memory"
  );
}

__device__ __forceinline__
void mbarrier_try_wait_cluster(uint32_t addr, uint32_t phase) {
  const uint32_t ticks = 0x989680;
  asm volatile(
    "{\n\t"
    ".reg .pred P1;\n\t"
    "LAB_WAIT:\n\t"
    "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P1, [%0], %1, %2;\n\t"
    "@P1 bra DONE;\n\t"
    "bra.uni LAB_WAIT;\n\t"
    "DONE:\n\t"
    "}\n\t"
    :: "r"(addr), "r"(phase), "r"(ticks)
    : "memory"
  );
}

__device__ __forceinline__
void sub2(float &d0, float &d1, float a0, float a1, const float b0, const float b1) {
  asm(
    "{\n\t"
    ".reg .b64 a, b, d;\n\t"
    "mov.b64 a, {%2, %3};\n\t"
    "mov.b64 b, {%4, %5};\n\t"
    "sub.rn.ftz.f32x2 d, a, b;\n\t"
    "mov.b64 {%0, %1}, d;\n\t"
    "}"
    : "=f"(d0), "=f"(d1)
    : "f"(a0), "f"(a1), "f"(b0), "f"(b1)
  );
}

__device__ __forceinline__
void mul2(float &d0, float &d1, float a0, float a1, const float b0, const float b1) {
  asm(
    "{\n\t"
    ".reg .b64 a, b, d;\n\t"
    "mov.b64 a, {%2, %3};\n\t"
    "mov.b64 b, {%4, %5};\n\t"
    "mul.rn.ftz.f32x2 d, a, b;\n\t"
    "mov.b64 {%0, %1}, d;\n\t"
    "}"
    : "=f"(d0), "=f"(d1)
    : "f"(a0), "f"(a1), "f"(b0), "f"(b1)
  );
}

__device__ __forceinline__
void fma2(float &d0, float &d1, float a0, float a1, const float b0, const float b1, const float c0, const float c1) {
  asm(
    "{\n\t"
    ".reg .b64 a, b, c, d;\n\t"
    "mov.b64 a, {%2, %3};\n\t"
    "mov.b64 b, {%4, %5};\n\t"
    "mov.b64 c, {%6, %7};\n\t"
    "fma.rn.ftz.f32x2 d, a, b, c;\n\t"
    "mov.b64 {%0, %1}, d;\n\t"
    "}"
    : "=f"(d0), "=f"(d1)
    : "f"(a0), "f"(a1), "f"(b0), "f"(b1), "f"(c0), "f"(c1)
  );
}

__device__ __forceinline__
float ex2_mufu(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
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

  // set up task pipe
  __shared__ uint32_t __task_pipe[CONFIG::TASK_PIPE_DEPTH];
  const uint32_t __task_pipe_base_addr = static_cast<uint32_t>(__cvta_generic_to_shared(__task_pipe));

  // set up cvt task pipe
  __shared__ uint32_t __cvt_task_pipe[CONFIG::CVT::TASK_PIPE_DEPTH];
  const uint32_t __cvt_task_pipe_base_addr = static_cast<uint32_t>(__cvta_generic_to_shared(__cvt_task_pipe));

  if (warp_id == 0 && elect_thread()) {
    {
      const uint32_t k_pipe_mbar_addr = __mbar_base_addr + CONFIG::S::K_PIPE_MBAR_OFFSET;
      const uint32_t q_pipe_mbar_addr = __mbar_base_addr + CONFIG::S::Q_PIPE_MBAR_OFFSET;
      const uint32_t s_pipe_mbar_addr = __mbar_base_addr + CONFIG::S::S_PIPE_MBAR_OFFSET;

      // initialize s.t k load pipe mbarriers
      #pragma unroll
      for (int i = 0; i < CONFIG::S::K_PIPE_DEPTH; i++) {
        // cta 0 and cta 1 load warps send tma completion signal to cta 0
        const uint32_t tma_mbar_addr = k_pipe_mbar_addr + (i * 16);
        asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(tma_mbar_addr), "n"(2));

        // cta 0 compute warp sends mma completion signal to both cta 0 and cta 1
        const uint32_t mma_mbar_addr = tma_mbar_addr + 8;
        asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(mma_mbar_addr), "n"(1));
      }

      // initialize s.t q load pipe mbarriers
      #pragma unroll
      for (int i = 0; i < CONFIG::S::Q_PIPE_DEPTH; i++) {
        // cta 0 and cta 1 load warps send tma completion signal to cta 0
        const uint32_t tma_mbar_addr = q_pipe_mbar_addr + (i * 16);
        asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(tma_mbar_addr), "n"(2));

        // cta 0 compute warp sends mma completion signal to both cta 0 and cta 1
        const uint32_t mma_mbar_addr = tma_mbar_addr + 8;
        asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(mma_mbar_addr), "n"(1));
      }

      // initialize s.t compute pipe mbarriers
      #pragma unroll
      for (int i = 0; i < CONFIG::S::S_PIPE_DEPTH; i++) {
        // cta 0 compute warp sends compute completion signal to both cta 0 and cta 1
        const uint32_t compute_mbar_addr = s_pipe_mbar_addr + (i * 16);
        asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(compute_mbar_addr), "n"(1));

        // cta 0 and cta 1 softmax warpgroups send drain completion signal to cta 0
        const uint32_t drain_mbar_addr = compute_mbar_addr + 8;
        asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(drain_mbar_addr), "n"(2));
      }
    }

    {
      const uint32_t v_pipe_mbar_addr = __mbar_base_addr + CONFIG::dP::V_PIPE_MBAR_OFFSET;
      const uint32_t dO_pipe_mbar_addr = __mbar_base_addr + CONFIG::dP::dO_PIPE_MBAR_OFFSET;
      const uint32_t dP_pipe_mbar_addr = __mbar_base_addr + CONFIG::dP::dP_PIPE_MBAR_OFFSET;

      // initialize v load pipe mbarriers
      #pragma unroll
      for (int i = 0; i < CONFIG::dP::V_PIPE_DEPTH; i++) {
        // cta 0 and cta 1 load warps send tma completion signal to cta 0
        const uint32_t tma_mbar_addr = v_pipe_mbar_addr + (i * 16);
        asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(tma_mbar_addr), "n"(2));

        // cta 0 compute warp sends mma completion signal to both cta 0 and cta 1
        const uint32_t mma_mbar_addr = tma_mbar_addr + 8;
        asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(mma_mbar_addr), "n"(1));
      }

      // initialize dP.t dO load pipe mbarriers
      #pragma unroll
      for (int i = 0; i < CONFIG::dP::dO_PIPE_DEPTH; i++) {
        // cta 0 and cta 1 load warps send tma completion signal to cta 0
        const uint32_t tma_mbar_addr = dO_pipe_mbar_addr + (i * 16);
        asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(tma_mbar_addr), "n"(2));

        // cta 0 compute warp sends mma completion signal to both cta 0 and cta 1
        const uint32_t mma_mbar_addr = tma_mbar_addr + 8;
        asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(mma_mbar_addr), "n"(1));
      }

      // initialize dP.t compute pipe mbarriers
      #pragma unroll
      for (int i = 0; i < CONFIG::dP::dP_PIPE_DEPTH; i++) {
        // cta 0 compute warp sends compute completion signal to both cta 0 and cta 1
        const uint32_t compute_mbar_addr = dP_pipe_mbar_addr + (i * 8);
        asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(compute_mbar_addr), "n"(1));
      }
    }

    {
      const uint32_t dO_pipe_mbar_addr = __mbar_base_addr + CONFIG::dV::dO_PIPE_MBAR_OFFSET;
      const uint32_t dV_pipe_mbar_addr = __mbar_base_addr + CONFIG::dV::dV_PIPE_MBAR_OFFSET;

      // initialize dV dO load pipe mbarriers
      #pragma unroll
      for (int i = 0; i < CONFIG::dV::dO_PIPE_DEPTH; i++) {
        // cta 0 and cta 1 load warps send tma completion signal to cta 0
        const uint32_t tma_mbar_addr = dO_pipe_mbar_addr + (i * 16);
        asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(tma_mbar_addr), "n"(2));

        // cta 0 compute warp sends mma completion signal to both cta 0 and cta 1
        const uint32_t mma_mbar_addr = tma_mbar_addr + 8;
        asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(mma_mbar_addr), "n"(1));
      }

      // initialize dV compute pipe mbarriers
      #pragma unroll
      for (int i = 0; i < CONFIG::dV::dV_PIPE_DEPTH; i++) {
        // cta 0 compute warp sends compute completion signal to both cta 0 and cta 1
        const uint32_t compute_mbar_addr = dV_pipe_mbar_addr + (i * 16);
        asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(compute_mbar_addr), "n"(1));

        // cta 0 and cta 1 reduction warpgroup warps send drain completion signal to cta 0
        const uint32_t drain_mbar_addr = compute_mbar_addr + 8;
        asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(drain_mbar_addr), "n"(8));
      }
    }

    {
      const uint32_t q_pipe_mbar_addr = __mbar_base_addr + CONFIG::dK::Q_PIPE_MBAR_OFFSET;
      const uint32_t dK_pipe_mbar_addr = __mbar_base_addr + CONFIG::dK::dK_PIPE_MBAR_OFFSET;

      // initialize dK q load pipe mbarriers
      #pragma unroll
      for (int i = 0; i < CONFIG::dK::Q_PIPE_DEPTH; i++) {
        // cta 0 and cta 1 load warps send tma completion signal to cta 0
        const uint32_t tma_mbar_addr = q_pipe_mbar_addr + (i * 16);
        asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(tma_mbar_addr), "n"(2));

        // cta 0 compute warp sends mma completion signal to both cta 0 and cta 1
        const uint32_t mma_mbar_addr = tma_mbar_addr + 8;
        asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(mma_mbar_addr), "n"(1));
      }

      // initialize dK compute pipe mbarriers
      #pragma unroll
      for (int i = 0; i < CONFIG::dK::dK_PIPE_DEPTH; i++) {
        // cta 0 compute warp sends compute completion signal to both cta 0 and cta 1
        const uint32_t compute_mbar_addr = dK_pipe_mbar_addr + (i * 16);
        asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(compute_mbar_addr), "n"(1));

        // cta 0 and cta 1 reduction warpgroup warps send drain completion signal to cta 0
        const uint32_t drain_mbar_addr = compute_mbar_addr + 8;
        asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(drain_mbar_addr), "n"(8));
      }
    }

    {
      const uint32_t store_pipe_mbar_addr = __mbar_base_addr + CONFIG::dKV::STORE_PIPE_MBAR_OFFSET;
      const uint32_t ticket_mbar_addr = __mbar_base_addr + CONFIG::dKV::TICKET_MBAR_OFFSET;

      // initialize dKV store pipe mbarriers
      #pragma unroll
      for (int i = 0; i < CONFIG::dKV::STORE_PIPE_DEPTH; i++) {
        // cta 0 / cta 1 reduction warpgroup warp sends store empty signal to cta 0 / cta 1
        const uint32_t store_empty_mbar_addr = store_pipe_mbar_addr + (i * 8);
        asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(store_empty_mbar_addr), "n"(1));
      }

      // initialize dKV ticket mbarriers
      {
        // cta 0 / cta 1 reduction warp sends dKV ticket acquire signal to cta 0 / cta 1
        const uint32_t ticket_acquire_mbar_addr = ticket_mbar_addr;
        asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(ticket_acquire_mbar_addr), "n"(1));

        // cta 0 / cta 1 reduction warpgroup warp sends dKV ticket release signal to cta 0 / cta 1
        const uint32_t ticket_release_mbar_addr = ticket_acquire_mbar_addr + 8;
        asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(ticket_release_mbar_addr), "n"(1));
      }
    }

    {
      const uint32_t dS_pipe_mbar_addr = __mbar_base_addr + CONFIG::dQ::dS_PIPE_MBAR_OFFSET;
      const uint32_t dS_relay_mbar_addr = __mbar_base_addr + CONFIG::dQ::dS_RELAY_MBAR_OFFSET;
      const uint32_t k_pipe_mbar_addr = __mbar_base_addr + CONFIG::dQ::K_PIPE_MBAR_OFFSET;
      const uint32_t dQ_pipe_mbar_addr = __mbar_base_addr + CONFIG::dQ::dQ_PIPE_MBAR_OFFSET;
      const uint32_t store_pipe_mbar_addr = __mbar_base_addr + CONFIG::dQ::STORE_PIPE_MBAR_OFFSET;
      const uint32_t store_pipe_k_full_mbar_addr = __mbar_base_addr + CONFIG::dQ::STORE_PIPE_K_FULL_MBAR_OFFSET;
      const uint32_t store_pipe_k_empty_mbar_addr = __mbar_base_addr + CONFIG::dQ::STORE_PIPE_K_EMPTY_MBAR_OFFSET;

      // initialize dS pipe mbarriers
      #pragma unroll
      for (int i = 0; i < CONFIG::dQ::dS_PIPE_DEPTH; i++) {
        // buf 0: cta 0 own-smem wg warps (4) + cta 1 relay (1)
        // buf 1: cta 1 dsmem wg warps arrive / expect-tx before their cp.async.bulk (4) + cta 1 relay (1)
        const uint32_t store_mbar_addr = dS_pipe_mbar_addr + (i * 16);
        asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(store_mbar_addr), "n"(5));

        // cta 0 compute warp sends mma completion signal to both cta 0 and cta 1
        const uint32_t mma_mbar_addr = store_mbar_addr + 8;
        asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(mma_mbar_addr), "n"(1));
      }

      // initialize dS relay mbarrier
      // cta 0 softmax warpgroup 0 warps send store completion signal to cta 1
      // cta 1 softmax warpgroup 1 warps send store completion signal to cta 1
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(dS_relay_mbar_addr), "n"(8));

      // initialize dQ k load pipe mbarriers
      #pragma unroll
      for (int i = 0; i < CONFIG::dQ::K_PIPE_DEPTH; i++) {
        // cta 0 and cta 1 load warps send tma completion signal to cta 0
        const uint32_t tma_mbar_addr = k_pipe_mbar_addr + (i * 16);
        asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(tma_mbar_addr), "n"(2));

        // cta 0 compute warp sends mma completion signal to both cta 0 and cta 1
        const uint32_t mma_mbar_addr = tma_mbar_addr + 8;
        asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(mma_mbar_addr), "n"(1));
      }

      // initialize dQ compute pipe mbarriers
      #pragma unroll
      for (int i = 0; i < CONFIG::dQ::dQ_PIPE_DEPTH; i++) {
        // cta 0 compute warp sends compute completion signal to both cta 0 and cta 1
        const uint32_t compute_mbar_addr = dQ_pipe_mbar_addr + (i * 16);
        asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(compute_mbar_addr), "n"(1));

        // cta 0 and cta 1 reduction warpgroup warps send drain completion signal to cta 0
        const uint32_t drain_mbar_addr = compute_mbar_addr + 8;
        asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(drain_mbar_addr), "n"(8));
      }

      // initialize dQ store pipe mbarriers
      #pragma unroll
      for (int i = 0; i < CONFIG::dQ::STORE_PIPE_DEPTH; i++) {
        // cta 0 / cta 1 reduction warpgroup warp pair send store full signal to cta 0 / cta 1
        const uint32_t store_full_mbar_addr = store_pipe_mbar_addr + (i * 16);
        asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(store_full_mbar_addr), "n"(2));

        // cta 0 / cta 1 reduction warp sends store empty signal to cta 0 / cta 1
        const uint32_t store_empty_mbar_addr = store_full_mbar_addr + 8;
        asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(store_empty_mbar_addr), "n"(1));
      }

      // initialize dQ store pipe k full mbarriers
      #pragma unroll
      for (int i = 0; i < CONFIG::dQ::STORE_PIPE_K_FULL_MBARS; i++) {
        // cta 0 / cta 1 reduction warpgroup warp pair sends store full signal to cta 0 / cta 1
        const uint32_t store_full_mbar_addr = store_pipe_k_full_mbar_addr + (i * 8);
        asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(store_full_mbar_addr), "n"(2));
      }

      // initialize dQ store pipe k empty mbarriers
      #pragma unroll
      for (int i = 0; i < CONFIG::dQ::STORE_PIPE_K_EMPTY_MBARS; i++) {
        // cta 0 / cta 1 reduction warp sends store empty signal to cta 0 / cta 1
        const uint32_t store_empty_mbar_addr = store_pipe_k_empty_mbar_addr + (i * 8);
        asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(store_empty_mbar_addr), "n"(1));
      }
    }

    {
      const uint32_t p_pipe_mbar_addr = __mbar_base_addr + CONFIG::P::P_PIPE_MBAR_OFFSET;

      // initialize p.t softmax pipe mbarriers
      #pragma unroll
      for (int i = 0; i < CONFIG::P::P_PIPE_DEPTH; i++) {
        // cta 0 and cta 1 softmax warpgroup warps send softmax completion signal to cta 0
        const uint32_t softmax_mbar_addr = p_pipe_mbar_addr + (i * 8);
        asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(softmax_mbar_addr), "n"(16));
      }
    }

    {
      const uint32_t dS_pipe_mbar_addr = __mbar_base_addr + CONFIG::dS::dS_PIPE_MBAR_OFFSET;

      // initialize dS.t compute pipe mbarriers
      #pragma unroll
      for (int i = 0; i < CONFIG::dS::dS_PIPE_DEPTH; i++) {
        // cta 0 and cta 1 softmax warpgroup warps send compute completion signal to cta 0
        const uint32_t compute_mbar_addr = dS_pipe_mbar_addr + (i * 8);
        asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(compute_mbar_addr), "n"(16));
      }
    }

    {
      const uint32_t lse_pipe_mbar_addr = __mbar_base_addr + CONFIG::P::LSE_PIPE_MBAR_OFFSET;
      const uint32_t delta_pipe_mbar_addr = __mbar_base_addr + CONFIG::dS::DELTA_PIPE_MBAR_OFFSET;

      // initialize lse load pipe mbarriers
      #pragma unroll
      for (int i = 0; i < CONFIG::P::LSE_PIPE_DEPTH; i++) {
        // cta 0 / cta 1 softmax warpgroup load warps send load completion signal to cta 0 / cta 1
        const uint32_t load_mbar_addr = lse_pipe_mbar_addr + (i * 16);
        asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(load_mbar_addr), "n"(1));

        // cta 0 / cta 1 softmax warpgroup warps send drain completion signal to cta 0 / cta 1
        const uint32_t drain_mbar_addr = load_mbar_addr + 8;
        asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(drain_mbar_addr), "n"(8));
      }

      // initialize delta load pipe mbarriers
      #pragma unroll
      for (int i = 0; i < CONFIG::dS::DELTA_PIPE_DEPTH; i++) {
        // cta 0 / cta 1 softmax warpgroup load warps send load completion signal to cta 0 / cta 1
        const uint32_t load_mbar_addr = delta_pipe_mbar_addr + (i * 16);
        asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(load_mbar_addr), "n"(1));

        // cta 0 / cta 1 softmax warpgroup warps send drain completion signal to cta 0 / cta 1
        const uint32_t drain_mbar_addr = load_mbar_addr + 8;
        asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(drain_mbar_addr), "n"(8));
      }
    }

    // initialize prologue load mbarrier
    const uint32_t prologue_load_mbar_addr = __mbar_base_addr + CONFIG::PROLOGUE_LOAD_MBAR_OFFSET;
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(prologue_load_mbar_addr), "n"(1));

    // initialize tmem dealloc mbarrier
    const uint32_t tmem_dealloc_mbar_addr = __mbar_base_addr + CONFIG::TMEM_DEALLOC_MBAR_OFFSET;
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(tmem_dealloc_mbar_addr), "n"(1));

    const uint32_t task_pipe_mbar_addr = __mbar_base_addr + CONFIG::TASK_PIPE_MBAR_OFFSET;

    // initialize task pipe mbarriers
    uint32_t init_cta_rank;
    asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(init_cta_rank));
    #pragma unroll
    for (int i = 0; i < CONFIG::TASK_PIPE_DEPTH; i++) {
      // cta 0 producer warp sends task full signal to cta 0 and cta 1
      const uint32_t full_mbar_addr = task_pipe_mbar_addr + (i * 16);
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(full_mbar_addr), "n"(1));

      // cta 0 consumers (load warp 1, compute warp, reduction warp, softmax wg 0, softmax wg 1, reduction wg) + cta 1 relay warp send task empty signal to cta 0
      // cta 1 consumers (load warp 0, load warp 1, reduction warp, softmax wg 0, softmax wg 1, reduction wg) send task empty signal to cta 1
      const uint32_t empty_mbar_addr = full_mbar_addr + 8;
      const uint32_t empty_count = (init_cta_rank == 0) ? 16 : 15;
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(empty_mbar_addr), "r"(empty_count));
    }

    {
      const uint32_t load_pipe_mbar_addr = __mbar_base_addr + CONFIG::CVT::LOAD_PIPE_MBAR_OFFSET;
      const uint32_t store_pipe_mbar_addr = __mbar_base_addr + CONFIG::CVT::STORE_PIPE_MBAR_OFFSET;
      const uint32_t task_pipe_mbar_addr = __mbar_base_addr + CONFIG::CVT::TASK_PIPE_MBAR_OFFSET;

      // initialize cvt load pipe mbarriers
      #pragma unroll
      for (int i = 0; i < CONFIG::CVT::LOAD_PIPE_DEPTH; i++) {
        // cta 0 / cta 1 cvt load warp sends tma completion signal to cta 0 / cta 1
        const uint32_t full_mbar_addr = load_pipe_mbar_addr + (i * 16);
        asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(full_mbar_addr), "n"(1));

        // cta 0 / cta 1 load warp 1 sends store read completion signal to cta 0 / cta 1
        const uint32_t empty_mbar_addr = full_mbar_addr + 8;
        asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(empty_mbar_addr), "n"(1));
      }

      // initialize cvt store pipe mbarriers
      #pragma unroll
      for (int i = 0; i < CONFIG::CVT::STORE_PIPE_DEPTH; i++) {
        // cta 0 / cta 1 softmax warpgroup warp sends store full signal to cta 0 / cta 1
        const uint32_t full_mbar_addr = store_pipe_mbar_addr + (i * 8);
        asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(full_mbar_addr), "n"(1));
      }

      // initialize cvt task pipe mbarriers
      #pragma unroll
      for (int i = 0; i < CONFIG::CVT::TASK_PIPE_DEPTH; i++) {
        // cta 0 / cta 1 cvt load warp sends task full signal to cta 0 / cta 1
        const uint32_t full_mbar_addr = task_pipe_mbar_addr + (i * 16);
        asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(full_mbar_addr), "n"(1));

        // cta 0 / cta 1 consumers (cvt store warp, softmax wg 0, softmax wg 1) send task empty signal to cta 0 / cta 1
        const uint32_t empty_mbar_addr = full_mbar_addr + 8;
        asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(empty_mbar_addr), "n"(9));
      }
    }

    // guarantee mbarrier init visible to rest of threads in cluster via generic proxy
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");

    // guarantee mbarrier init visible to async proxy in cluster
    asm volatile("fence.proxy.async.shared::cluster;\n" ::: "memory");
  } else if (warp_id == 12) {
    // allocate tmem
    const uint32_t tmem_base_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&__tmem_base_addr));
    asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], %1;\n" :: "r"(tmem_base_addr), "r"(CONFIG::TMEM_COLS));
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;\n");

    // guarantee tcgen05.alloc operation is ordered before cluster sync
    asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");
  }

  // cluster sync
  asm volatile("barrier.cluster.arrive.release.aligned;\n");
  asm volatile("barrier.cluster.wait.acquire.aligned;\n");

  // guarantee all subsequent tcgen05 operations are ordered after tcgen05.alloc operation
  asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

  if (warpgroup_id == 0) {
    // relinquish registers
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(40));

    uint32_t cluster_id;
    asm volatile("mov.u32 %0, %%clusterid.x;\n" : "=r"(cluster_id));

    uint32_t cta_rank;
    asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(cta_rank));

    const uint32_t num_tasks = g.B * (g.d_model / CONFIG::D) * (g.T / CONFIG::TASK_HEIGHT);

    uint32_t bitfield = 0xFFFF0000;

    if (warp_id == 0 && elect_thread()) {
      // create evict normal cache policy
      uint64_t evict_normal_cache_policy;
      constexpr float evict_normal_fraction = 1.0f;
      asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, %1;\n" : "=l"(evict_normal_cache_policy) : "f"(evict_normal_fraction));

      // create evict last cache policy
      uint64_t evict_last_cache_policy;
      constexpr float evict_last_fraction = 1.0f;
      asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, %1;\n" : "=l"(evict_last_cache_policy) : "f"(evict_last_fraction));

      const uint32_t grid_n = g.T / CONFIG::S::BN;

      const uint32_t k_pipe_addr_s = __smem_base_addr + CONFIG::S::K_PIPE_OFFSET;
      const uint32_t q_pipe_addr_s = __smem_base_addr + CONFIG::S::Q_PIPE_OFFSET;

      const uint32_t v_pipe_addr = __smem_base_addr + CONFIG::dP::V_PIPE_OFFSET;
      const uint32_t dO_pipe_addr_dP = __smem_base_addr + CONFIG::dP::dO_PIPE_OFFSET;

      const uint32_t k_pipe_mbar_addr_s = __mbar_base_addr + CONFIG::S::K_PIPE_MBAR_OFFSET;
      const uint32_t q_pipe_mbar_addr_s = __mbar_base_addr + CONFIG::S::Q_PIPE_MBAR_OFFSET;

      const uint32_t v_pipe_mbar_addr = __mbar_base_addr + CONFIG::dP::V_PIPE_MBAR_OFFSET;
      const uint32_t dO_pipe_mbar_addr_dP = __mbar_base_addr + CONFIG::dP::dO_PIPE_MBAR_OFFSET;

      const uint32_t prologue_load_mbar_addr = __mbar_base_addr + CONFIG::PROLOGUE_LOAD_MBAR_OFFSET;

      const uint32_t task_pipe_mbar_addr = __mbar_base_addr + CONFIG::TASK_PIPE_MBAR_OFFSET;

      for (uint32_t task_id = cluster_id; task_id < num_tasks;) {
        const task t = decode_task<CONFIG>(task_id, g.T, g.d_model);
        const uint32_t task_start_m = t.m_blk * CONFIG::TASK_HEIGHT;
        const uint32_t task_start_n = task_start_m / CONFIG::S::BN;

        // unroll first s.t / dP.t tile
        {
          #pragma unroll
          for (int iter_k = 0; iter_k < CONFIG::S::GRID_K; iter_k++) {
            // wait on k mma mbarrier
            const uint32_t k_mma_mbar_addr = k_pipe_mbar_addr_s + (iter_k * 16) + 8;
            mbarrier_try_wait(k_mma_mbar_addr, (bitfield >> 16) & 0x1);

            // cta 0 and cta 1 execute arrive / expect-tx operation on cta 0 k tma mbarrier
            const uint32_t k_tma_mbar_addr = (k_pipe_mbar_addr_s + (iter_k * 16)) & 0xFEFFFFFF;
            asm volatile("mbarrier.arrive.expect_tx.relaxed.cluster.shared::cluster.b64 _, [%0], %1;\n"
                        :: "r"(k_tma_mbar_addr), "r"(CONFIG::S::K_PIPE_BUFFER_SIZE) : "memory");

            // issue k tma
            // cta 0 and cta 1 execute complete-tx operation on cta 0 k tma mbarrier
            const uint32_t k_buf_addr = k_pipe_addr_s + (iter_k * CONFIG::S::K_PIPE_BUFFER_SIZE);
            const uint32_t offset_m = t.row + task_start_m + (cta_rank * CONFIG::S::BM);
            asm volatile("cp.async.bulk.tensor.4d.shared::cta.global.mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint [%0], [%1, {%2, %3, %4, %5}], [%6], %7;\n"
                        :: "r"(k_buf_addr), "l"((const void*)&g.k_tmap), "r"(0), "r"(iter_k), "r"(t.kv_head), "r"(offset_m), "r"(k_tma_mbar_addr), "l"(evict_normal_cache_policy) : "memory");

            // wait on q mma mbarrier
            const uint32_t q_mma_mbar_addr = q_pipe_mbar_addr_s + (iter_k * 16) + 8;
            mbarrier_try_wait(q_mma_mbar_addr, (bitfield >> 17) & 0x1);

            // cta 0 and cta 1 execute arrive / expect-tx operation on cta 0 q tma mbarrier
            const uint32_t q_tma_mbar_addr = (q_pipe_mbar_addr_s + (iter_k * 16)) & 0xFEFFFFFF;
            asm volatile("mbarrier.arrive.expect_tx.relaxed.cluster.shared::cluster.b64 _, [%0], %1;\n"
                        :: "r"(q_tma_mbar_addr), "r"(CONFIG::S::Q_PIPE_BUFFER_SIZE) : "memory");

            // issue q tma
            // cta 0 and cta 1 execute complete-tx operation on cta 0 q tma mbarrier
            const uint32_t q_buf_addr = q_pipe_addr_s + (iter_k * CONFIG::S::Q_PIPE_BUFFER_SIZE);
            const uint32_t offset_n = t.row + task_start_m + (cta_rank * (CONFIG::S::BN >> 1));
            asm volatile("cp.async.bulk.tensor.4d.shared::cta.global.mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint [%0], [%1, {%2, %3, %4, %5}], [%6], %7;\n"
                        :: "r"(q_buf_addr), "l"((const void*)&g.q_tmap_s), "r"(0), "r"(iter_k), "r"(t.q_head), "r"(offset_n), "r"(q_tma_mbar_addr), "l"(evict_last_cache_policy) : "memory");
          }

          #pragma unroll
          for (int iter_k = 0; iter_k < CONFIG::dP::GRID_K; iter_k++) {
            // wait on v mma mbarrier
            const uint32_t v_mma_mbar_addr = v_pipe_mbar_addr + (iter_k * 16) + 8;
            mbarrier_try_wait(v_mma_mbar_addr, (bitfield >> 18) & 0x1);

            // cta 0 and cta 1 execute arrive / expect-tx operation on cta 0 v tma mbarrier
            const uint32_t v_tma_mbar_addr = (v_pipe_mbar_addr + (iter_k * 16)) & 0xFEFFFFFF;
            asm volatile("mbarrier.arrive.expect_tx.relaxed.cluster.shared::cluster.b64 _, [%0], %1;\n"
                        :: "r"(v_tma_mbar_addr), "r"(CONFIG::dP::V_PIPE_BUFFER_SIZE) : "memory");

            // issue v tma
            // cta 0 and cta 1 execute complete-tx operation on cta 0 v tma mbarrier
            const uint32_t v_buf_addr = v_pipe_addr + (iter_k * CONFIG::dP::V_PIPE_BUFFER_SIZE);
            const uint32_t offset_m = t.row + task_start_m + (cta_rank * CONFIG::dP::BM);
            asm volatile("cp.async.bulk.tensor.4d.shared::cta.global.mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint [%0], [%1, {%2, %3, %4, %5}], [%6], %7;\n"
                        :: "r"(v_buf_addr), "l"((const void*)&g.v_tmap), "r"(0), "r"(iter_k), "r"(t.kv_head), "r"(offset_m), "r"(v_tma_mbar_addr), "l"(evict_normal_cache_policy) : "memory");

            // wait on dO mma mbarrier
            const uint32_t dO_mma_mbar_addr = dO_pipe_mbar_addr_dP + (iter_k * 16) + 8;
            mbarrier_try_wait(dO_mma_mbar_addr, (bitfield >> 19) & 0x1);

            // cta 0 and cta 1 execute arrive / expect-tx operation on cta 0 dO tma mbarrier
            const uint32_t dO_tma_mbar_addr = (dO_pipe_mbar_addr_dP + (iter_k * 16)) & 0xFEFFFFFF;
            asm volatile("mbarrier.arrive.expect_tx.relaxed.cluster.shared::cluster.b64 _, [%0], %1;\n"
                        :: "r"(dO_tma_mbar_addr), "r"(CONFIG::dP::dO_PIPE_BUFFER_SIZE) : "memory");

            // issue dO tma
            // cta 0 and cta 1 execute complete-tx operation on cta 0 dO tma mbarrier
            const uint32_t dO_buf_addr = dO_pipe_addr_dP + (iter_k * CONFIG::dP::dO_PIPE_BUFFER_SIZE);
            const uint32_t offset_n = t.row + task_start_m + (cta_rank * (CONFIG::dP::BN >> 1));
            asm volatile("cp.async.bulk.tensor.4d.shared::cta.global.mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint [%0], [%1, {%2, %3, %4, %5}], [%6], %7;\n"
                        :: "r"(dO_buf_addr), "l"((const void*)&g.dO_tmap_dP), "r"(0), "r"(iter_k), "r"(t.q_head), "r"(offset_n), "r"(dO_tma_mbar_addr), "l"(evict_last_cache_policy) : "memory");
          }

          // flip q mma phase when cycle through q pipe buffers
          bitfield ^= (0x1 << 17);

          // flip dO mma phase when cycle through dO pipe buffers
          bitfield ^= (0x1 << 19);
        }

        // execute arrive operation on prologue load mbarrier
        asm volatile("mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0];\n" :: "r"(prologue_load_mbar_addr) : "memory");

        #pragma unroll 1
        for (int iter_n = task_start_n + 1; iter_n < grid_n; iter_n++) {
          #pragma unroll
          for (int iter_k = 0; iter_k < CONFIG::S::GRID_K; iter_k++) {
            // wait on q mma mbarrier
            const uint32_t q_mma_mbar_addr = q_pipe_mbar_addr_s + (iter_k * 16) + 8;
            mbarrier_try_wait(q_mma_mbar_addr, (bitfield >> 17) & 0x1);

            // cta 0 and cta 1 execute arrive / expect-tx operation on cta 0 q tma mbarrier
            const uint32_t q_tma_mbar_addr = (q_pipe_mbar_addr_s + (iter_k * 16)) & 0xFEFFFFFF;
            asm volatile("mbarrier.arrive.expect_tx.relaxed.cluster.shared::cluster.b64 _, [%0], %1;\n"
                        :: "r"(q_tma_mbar_addr), "r"(CONFIG::S::Q_PIPE_BUFFER_SIZE) : "memory");

            // issue q tma
            // cta 0 and cta 1 execute complete-tx operation on cta 0 q tma mbarrier
            const uint32_t q_buf_addr = q_pipe_addr_s + (iter_k * CONFIG::S::Q_PIPE_BUFFER_SIZE);
            const uint32_t offset_n = t.row + (iter_n * CONFIG::S::BN) + (cta_rank * (CONFIG::S::BN >> 1));
            asm volatile("cp.async.bulk.tensor.4d.shared::cta.global.mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint [%0], [%1, {%2, %3, %4, %5}], [%6], %7;\n"
                        :: "r"(q_buf_addr), "l"((const void*)&g.q_tmap_s), "r"(0), "r"(iter_k), "r"(t.q_head), "r"(offset_n), "r"(q_tma_mbar_addr), "l"(evict_last_cache_policy) : "memory");
          }

          #pragma unroll
          for (int iter_k = 0; iter_k < CONFIG::dP::GRID_K; iter_k++) {
            // wait on dO mma mbarrier
            const uint32_t dO_mma_mbar_addr = dO_pipe_mbar_addr_dP + (iter_k * 16) + 8;
            mbarrier_try_wait(dO_mma_mbar_addr, (bitfield >> 19) & 0x1);

            // cta 0 and cta 1 execute arrive / expect-tx operation on cta 0 dO tma mbarrier
            const uint32_t dO_tma_mbar_addr = (dO_pipe_mbar_addr_dP + (iter_k * 16)) & 0xFEFFFFFF;
            asm volatile("mbarrier.arrive.expect_tx.relaxed.cluster.shared::cluster.b64 _, [%0], %1;\n"
                        :: "r"(dO_tma_mbar_addr), "r"(CONFIG::dP::dO_PIPE_BUFFER_SIZE) : "memory");

            // issue dO tma
            // cta 0 and cta 1 execute complete-tx operation on cta 0 dO tma mbarrier
            const uint32_t dO_buf_addr = dO_pipe_addr_dP + (iter_k * CONFIG::dP::dO_PIPE_BUFFER_SIZE);
            const uint32_t offset_n = t.row + (iter_n * CONFIG::dP::BN) + (cta_rank * (CONFIG::dP::BN >> 1));
            asm volatile("cp.async.bulk.tensor.4d.shared::cta.global.mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint [%0], [%1, {%2, %3, %4, %5}], [%6], %7;\n"
                        :: "r"(dO_buf_addr), "l"((const void*)&g.dO_tmap_dP), "r"(0), "r"(iter_k), "r"(t.q_head), "r"(offset_n), "r"(dO_tma_mbar_addr), "l"(evict_last_cache_policy) : "memory");
          }

          if (iter_n == task_start_n + 1) {
            const uint32_t k_pipe_addr_dQ = __smem_base_addr + CONFIG::dQ::K_PIPE_OFFSET;
            const uint32_t k_pipe_mbar_addr_dQ = __mbar_base_addr + CONFIG::dQ::K_PIPE_MBAR_OFFSET;
            const uint32_t dQ_store_pipe_k_mbar_addr = __mbar_base_addr + CONFIG::dQ::STORE_PIPE_K_EMPTY_MBAR_OFFSET;

            #pragma unroll
            for (int iter_k = 0; iter_k < CONFIG::dQ::GRID_K; iter_k++) {
              // wait on k mma mbarrier
              const uint32_t k_mma_mbar_addr = k_pipe_mbar_addr_dQ + (iter_k * 16) + 8;
              mbarrier_try_wait(k_mma_mbar_addr, (bitfield >> 20) & 0x1);

              // wait on dQ store empty mbarrier
              const uint32_t dQ_store_empty_mbar_addr = dQ_store_pipe_k_mbar_addr + (iter_k * 8);
              mbarrier_try_wait(dQ_store_empty_mbar_addr, (bitfield >> 21) & 0x1);

              // cta 0 and cta 1 execute arrive / expect-tx operation on cta 0 k tma mbarrier
              const uint32_t k_tma_mbar_addr = (k_pipe_mbar_addr_dQ + (iter_k * 16)) & 0xFEFFFFFF;
              asm volatile("mbarrier.arrive.expect_tx.relaxed.cluster.shared::cluster.b64 _, [%0], %1;\n"
                          :: "r"(k_tma_mbar_addr), "r"(CONFIG::dQ::K_PIPE_BUFFER_SIZE) : "memory");

              // issue k tma
              // cta 0 and cta 1 execute complete-tx operation on cta 0 k tma mbarrier
              const uint32_t k_buf_addr = k_pipe_addr_dQ + (iter_k * CONFIG::dQ::K_PIPE_BUFFER_SIZE);
              const uint32_t offset_k = t.row + task_start_m + (iter_k * CONFIG::dQ::BK);
              asm volatile("cp.async.bulk.tensor.4d.shared::cta.global.mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint [%0], [%1, {%2, %3, %4, %5}], [%6], %7;\n"
                          :: "r"(k_buf_addr), "l"((const void*)&g.k_tmap), "r"(0), "r"(cta_rank), "r"(t.kv_head), "r"(offset_k), "r"(k_tma_mbar_addr), "l"(evict_normal_cache_policy) : "memory");
            }
          }

          // flip q mma phase when cycle through q pipe buffers
          bitfield ^= (0x1 << 17);

          // flip dO mma phase when cycle through dO pipe buffers
          bitfield ^= (0x1 << 19);
        }

        // flip s.t k mma phase when cycle through k pipe buffers
        bitfield ^= (0x1 << 16);

        // flip v mma phase when cycle through v pipe buffers
        bitfield ^= (0x1 << 18);

        // flip dQ k mma phase when cycle through k pipe buffers
        bitfield ^= (0x1 << 20);

        // flip dQ k stage phase (one task-final dQ staging per task)
        bitfield ^= (0x1 << 21);

        if (cta_rank == 0) {
          // wait on cta 0 task empty mbarrier
          const uint32_t task_empty_mbar_addr = task_pipe_mbar_addr + ((bitfield & 0x1) * 16) + 8;
          mbarrier_try_wait_cluster(task_empty_mbar_addr, ((bitfield >> 22) & 0x1));

          // claim next task
          uint32_t claim;
          asm volatile("atom.relaxed.gpu.global.add.u32 %0, [%1], 1;\n" : "=r"(claim) : "l"(g.task_counter_ptr) : "memory");

          uint32_t num_clusters;
          asm volatile("mov.u32 %0, %%nclusterid.x;\n" : "=r"(num_clusters));

          task_id = num_clusters + (claim - (g.epoch * num_tasks));

          // store task id (rmem -> smem)
          const uint32_t task_buf_addr = __task_pipe_base_addr + ((bitfield & 0x1) * sizeof(uint32_t));
          asm volatile("st.shared::cta.u32 [%0], %1;\n" :: "r"(task_buf_addr), "r"(task_id) : "memory");

          // cta 0 executes arrive operation on cta 0 task full mbarrier
          const uint32_t task_full_mbar_addr = task_pipe_mbar_addr + ((bitfield & 0x1) * 16);
          asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];\n" :: "r"(task_full_mbar_addr) : "memory");

          // cta 0 executes arrive / expect-tx operation on cta 1 task full mbarrier
          const uint32_t task_full_mbar_addr_peer = task_full_mbar_addr | (0x1 << 24);
          asm volatile("mbarrier.arrive.expect_tx.relaxed.cluster.shared::cluster.b64 _, [%0], %1;\n"
                      :: "r"(task_full_mbar_addr_peer), "n"(sizeof(uint32_t)) : "memory");

          // store task id (rmem -> dsmem)
          const uint32_t task_buf_addr_peer = task_buf_addr | (0x1 << 24);
          asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];\n"
                      :: "r"(task_buf_addr_peer), "r"(task_id), "r"(task_full_mbar_addr_peer) : "memory");

          // flip task parity
          bitfield ^= 0x1;

          // flip task empty phase when cycle through task pipe buffers
          if (!(bitfield & 0x1)) {
            bitfield ^= (0x1 << 22);
          }
        } else {
          // wait on task full mbarrier
          const uint32_t task_full_mbar_addr = task_pipe_mbar_addr + ((bitfield & 0x1) * 16);
          mbarrier_try_wait_cluster(task_full_mbar_addr, (bitfield >> 1) & 0x1);

          // load next task (smem -> rmem)
          const uint32_t task_buf_addr = __task_pipe_base_addr + ((bitfield & 0x1) * sizeof(uint32_t));
          asm volatile("ld.shared::cta.u32 %0, [%1];\n" : "=r"(task_id) : "r"(task_buf_addr) : "memory");

          // cta 1 executes arrive operation on cta 1 task empty mbarrier
          const uint32_t task_empty_mbar_addr = task_full_mbar_addr + 8;
          asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];\n" :: "r"(task_empty_mbar_addr) : "memory");

          // flip task parity
          bitfield ^= 0x1;

          // flip task full phase when cycle through task pipe buffers
          if (!(bitfield & 0x1)) {
            bitfield ^= (0x1 << 1);
          }
        }
      }

      {
        const uint64_t ticket_base_addr = static_cast<uint64_t>(__cvta_generic_to_global(g.dQ_ticket_ptr));

        const uint32_t num_cvt_tasks = g.B * (g.d_model / CONFIG::D) * (g.T / CONFIG::CVT::BM);

        const uint32_t cvt_load_pipe_mbar_addr = __mbar_base_addr + CONFIG::CVT::LOAD_PIPE_MBAR_OFFSET;
        const uint32_t cvt_task_pipe_mbar_addr = __mbar_base_addr + CONFIG::CVT::TASK_PIPE_MBAR_OFFSET;

        uint32_t task_id = (cluster_id * CLUSTER_SIZE) + cta_rank;

        // create cache policy
        uint64_t cache_policy;
        constexpr float fraction = 1.0f;
        asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, %1;\n" : "=l"(cache_policy) : "f"(fraction));

        // first four cvt tasks
        #pragma unroll
        for (int task_idx = 0; task_idx < CONFIG::CVT::SLOTS && task_id < num_cvt_tasks; task_idx++) {
          const cvt_task task = decode_cvt_task<CONFIG>(task_id, g.B, g.T, g.d_model);
          const uint32_t offset_m = (task.b * g.T) + (task.m_blk * CONFIG::CVT::BM);

          // claim next task
          uint32_t claim;
          asm volatile("atom.relaxed.gpu.global.add.u32 %0, [%1], 1;\n" : "=r"(claim) : "l"(g.cvt_task_counter_ptr) : "memory");

          // acquire ticket
          const uint64_t ticket_addr = ticket_base_addr + ((((task.b * (g.d_model / CONFIG::D) + task.h) * (g.T / CONFIG::CVT::BM)) + task.m_blk) * CONFIG::TICKET_STRIDE * sizeof(uint32_t));
          const uint32_t expected_ticket = (g.epoch + 1) * ((task.m_blk >> 2) + 1);
          uint32_t ticket;
          do {
            asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];\n" : "=r"(ticket) : "l"(ticket_addr) : "memory");
            if (ticket != expected_ticket) __nanosleep(64);
          } while (ticket != expected_ticket);

          // order the dQ ticket acquire operation before all subsequent memory operations
          asm volatile("fence.acquire.gpu;\n" ::: "memory");

          // order all prior generic proxy reads before all subsequent async proxy reads
          asm volatile("fence.proxy.async.global;\n" ::: "memory");

          if (task_idx == 0) {
            #pragma unroll
            for (int i = 0; i < CONFIG::S::K_PIPE_DEPTH; i++) {
              // wait on k mma mbarrier
              const uint32_t k_mma_mbar_addr = k_pipe_mbar_addr_s + (i * 16) + 8;
              mbarrier_try_wait(k_mma_mbar_addr, (bitfield >> 16) & 0x1);

              #pragma unroll
              for (int j = 0; j < CONFIG::S::K_PIPE_BUFFER_SIZE / CONFIG::CVT::LOAD_PIPE_BUFFER_SIZE; j++) {
                // cta 0 / cta 1 execute arrive / expect-tx operation on cta 0 / cta 1 cvt full mbarrier
                const uint32_t full_mbar_addr = cvt_load_pipe_mbar_addr + (task_idx * CONFIG::CVT::STAGES * 16) + (((i * 2) + j) * 16);
                asm volatile("mbarrier.arrive.expect_tx.relaxed.cta.shared::cta.b64 _, [%0], %1;\n"
                            :: "r"(full_mbar_addr), "r"(CONFIG::CVT::LOAD_PIPE_BUFFER_SIZE) : "memory");

                // issue dQ tma
                // cta 0 / cta 1 execute complete-tx operation on cta 0 / cta 1 cvt full mbarrier
                const uint32_t buf_addr = __smem_base_addr + CONFIG::CVT::PIPE_BUFFER_OFFSET((task_idx * CONFIG::CVT::STAGES) + (i * 2) + j);
                asm volatile("cp.async.bulk.tensor.4d.shared::cta.global.mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint [%0], [%1, {%2, %3, %4, %5}], [%6], %7;\n"
                            :: "r"(buf_addr), "l"((const void*)&g.dQ_tmap), "r"(0), "r"(i*2+j), "r"(task.h), "r"(offset_m), "r"(full_mbar_addr), "l"(cache_policy) : "memory");
              }
            }
          } else if (task_idx == 1) {
            #pragma unroll 
            for (int i = 0; i < CONFIG::S::Q_PIPE_DEPTH; i++) {
              // wait on q mma mbarrier
              const uint32_t q_mma_mbar_addr = q_pipe_mbar_addr_s + (i * 16) + 8;
              mbarrier_try_wait(q_mma_mbar_addr, (bitfield >> 17) & 0x1);

              // cta 0 / cta 1 execute arrive / expect-tx operation on cta 0 / cta 1 cvt full mbarrier
              const uint32_t full_mbar_addr = cvt_load_pipe_mbar_addr + (task_idx * CONFIG::CVT::STAGES * 16) + (i * 16);
              asm volatile("mbarrier.arrive.expect_tx.relaxed.cta.shared::cta.b64 _, [%0], %1;\n"
                          :: "r"(full_mbar_addr), "r"(CONFIG::CVT::LOAD_PIPE_BUFFER_SIZE) : "memory");

              // issue dQ tma
              // cta 0 / cta 1 execute complete-tx operation on cta 0 / cta 1 cvt full mbarrier
              const uint32_t buf_addr = __smem_base_addr + CONFIG::CVT::PIPE_BUFFER_OFFSET((task_idx * CONFIG::CVT::STAGES) + i);
              asm volatile("cp.async.bulk.tensor.4d.shared::cta.global.mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint [%0], [%1, {%2, %3, %4, %5}], [%6], %7;\n"
                          :: "r"(buf_addr), "l"((const void*)&g.dQ_tmap), "r"(0), "r"(i), "r"(task.h), "r"(offset_m), "r"(full_mbar_addr), "l"(cache_policy) : "memory");
            }

            #pragma unroll 
            for (int i = 0; i < CONFIG::dP::dO_PIPE_DEPTH; i++) {
              // wait on dO mma mbarrier
              const uint32_t dO_mma_mbar_addr = dO_pipe_mbar_addr_dP + (i * 16) + 8;
              mbarrier_try_wait(dO_mma_mbar_addr, (bitfield >> 19) & 0x1);

              // cta 0 / cta 1 execute arrive / expect-tx operation on cta 0 / cta 1 cvt full mbarrier
              const uint32_t full_mbar_addr = cvt_load_pipe_mbar_addr + (task_idx * CONFIG::CVT::STAGES * 16) + ((i + 2) * 16);
              asm volatile("mbarrier.arrive.expect_tx.relaxed.cta.shared::cta.b64 _, [%0], %1;\n"
                          :: "r"(full_mbar_addr), "r"(CONFIG::CVT::LOAD_PIPE_BUFFER_SIZE) : "memory");

              // issue dQ tma
              // cta 0 / cta 1 execute complete-tx operation on cta 0 / cta 1 cvt full mbarrier
              const uint32_t buf_addr = __smem_base_addr + CONFIG::CVT::PIPE_BUFFER_OFFSET((task_idx * CONFIG::CVT::STAGES) + i + 2);
              asm volatile("cp.async.bulk.tensor.4d.shared::cta.global.mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint [%0], [%1, {%2, %3, %4, %5}], [%6], %7;\n"
                          :: "r"(buf_addr), "l"((const void*)&g.dQ_tmap), "r"(0), "r"(i + 2), "r"(task.h), "r"(offset_m), "r"(full_mbar_addr), "l"(cache_policy) : "memory");
            }
          } else if (task_idx == 2) {
            #pragma unroll
            for (int i = 0; i < CONFIG::dP::V_PIPE_DEPTH; i++) {
              // wait on v mma mbarrier
              const uint32_t v_mma_mbar_addr = v_pipe_mbar_addr + (i * 16) + 8;
              mbarrier_try_wait(v_mma_mbar_addr, (bitfield >> 18) & 0x1);

              #pragma unroll
              for (int j = 0; j < CONFIG::dP::V_PIPE_BUFFER_SIZE / CONFIG::CVT::LOAD_PIPE_BUFFER_SIZE; j++) {
                // cta 0 / cta 1 execute arrive / expect-tx operation on cta 0 / cta 1 cvt full mbarrier
                const uint32_t full_mbar_addr = cvt_load_pipe_mbar_addr + (task_idx * CONFIG::CVT::STAGES * 16) + (((i * 2) + j) * 16);
                asm volatile("mbarrier.arrive.expect_tx.relaxed.cta.shared::cta.b64 _, [%0], %1;\n"
                            :: "r"(full_mbar_addr), "r"(CONFIG::CVT::LOAD_PIPE_BUFFER_SIZE) : "memory");

                // issue dQ tma
                // cta 0 / cta 1 execute complete-tx operation on cta 0 / cta 1 cvt full mbarrier
                const uint32_t buf_addr = __smem_base_addr + CONFIG::CVT::PIPE_BUFFER_OFFSET((task_idx * CONFIG::CVT::STAGES) + (i * 2) + j);
                asm volatile("cp.async.bulk.tensor.4d.shared::cta.global.mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint [%0], [%1, {%2, %3, %4, %5}], [%6], %7;\n"
                            :: "r"(buf_addr), "l"((const void*)&g.dQ_tmap), "r"(0), "r"(i*2+j), "r"(task.h), "r"(offset_m), "r"(full_mbar_addr), "l"(cache_policy) : "memory");
              }
            }
          } else if (task_idx == 3) {
            const uint32_t k_pipe_mbar_addr_dQ = __mbar_base_addr + CONFIG::dQ::K_PIPE_MBAR_OFFSET;
            const uint32_t dQ_store_pipe_k_mbar_addr = __mbar_base_addr + CONFIG::dQ::STORE_PIPE_K_EMPTY_MBAR_OFFSET;

            #pragma unroll
            for (int i = 0; i < CONFIG::dQ::K_PIPE_DEPTH; i++) {
              // wait on k mma mbarrier
              const uint32_t k_mma_mbar_addr = k_pipe_mbar_addr_dQ + (i * 16) + 8;
              mbarrier_try_wait(k_mma_mbar_addr, (bitfield >> 20) & 0x1);

              // wait on dQ store empty mbarrier
              const uint32_t dQ_store_empty_mbar_addr = dQ_store_pipe_k_mbar_addr + (i * 8);
              mbarrier_try_wait(dQ_store_empty_mbar_addr, (bitfield >> 21) & 0x1);

              #pragma unroll
              for (int j = 0; j < CONFIG::dQ::K_PIPE_BUFFER_SIZE / CONFIG::CVT::LOAD_PIPE_BUFFER_SIZE; j++) {
                // cta 0 / cta 1 execute arrive / expect-tx operation on cta 0 / cta 1 cvt full mbarrier
                const uint32_t full_mbar_addr = cvt_load_pipe_mbar_addr + (task_idx * CONFIG::CVT::STAGES * 16) + (((i * 2) + j) * 16);
                asm volatile("mbarrier.arrive.expect_tx.relaxed.cta.shared::cta.b64 _, [%0], %1;\n"
                            :: "r"(full_mbar_addr), "r"(CONFIG::CVT::LOAD_PIPE_BUFFER_SIZE) : "memory");

                // issue dQ tma
                // cta 0 / cta 1 execute complete-tx operation on cta 0 / cta 1 cvt full mbarrier
                const uint32_t buf_addr = __smem_base_addr + CONFIG::CVT::PIPE_BUFFER_OFFSET((task_idx * CONFIG::CVT::STAGES) + (i * 2) + j);
                asm volatile("cp.async.bulk.tensor.4d.shared::cta.global.mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint [%0], [%1, {%2, %3, %4, %5}], [%6], %7;\n"
                            :: "r"(buf_addr), "l"((const void*)&g.dQ_tmap), "r"(0), "r"(i*2+j), "r"(task.h), "r"(offset_m), "r"(full_mbar_addr), "l"(cache_policy) : "memory");
              }
            }
          }

          // wait on task empty mbarrier
          const uint32_t task_empty_mbar_addr = cvt_task_pipe_mbar_addr + (((bitfield >> 2) & 0x1) * 16) + 8;
          mbarrier_try_wait(task_empty_mbar_addr, (bitfield >> 23) & 0x1);

          uint32_t num_clusters;
          asm volatile("mov.u32 %0, %%nclusterid.x;\n" : "=r"(num_clusters));

          task_id = (num_clusters * CLUSTER_SIZE) + (claim - (g.epoch * num_cvt_tasks));

          // store task id (rmem -> smem)
          const uint32_t task_buf_addr = __cvt_task_pipe_base_addr + (((bitfield >> 2) & 0x1) * sizeof(uint32_t));
          asm volatile("st.shared::cta.u32 [%0], %1;\n" :: "r"(task_buf_addr), "r"(task_id) : "memory");

          // cta 0 / cta 1 executes arrive operation on cta 0 / cta 1 task full mbarrier
          const uint32_t task_full_mbar_addr = task_empty_mbar_addr - 8;
          asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];\n" :: "r"(task_full_mbar_addr) : "memory");

          // flip cvt task parity
          bitfield ^= (0x1 << 2);

          // flip cvt task empty phase when cycle through cvt task pipe buffers
          if (!((bitfield >> 2) & 0x1)) {
            bitfield ^= (0x1 << 23);
          }
        }

        #pragma unroll 4
        for (int task_idx = 0; task_id < num_cvt_tasks; task_idx++) {
          const uint32_t slot = task_idx % CONFIG::CVT::SLOTS;
          const cvt_task task = decode_cvt_task<CONFIG>(task_id, g.B, g.T, g.d_model);
          const uint32_t offset_m = (task.b * g.T) + (task.m_blk * CONFIG::CVT::BM);

          // claim next task
          uint32_t claim;
          asm volatile("atom.relaxed.gpu.global.add.u32 %0, [%1], 1;\n" : "=r"(claim) : "l"(g.cvt_task_counter_ptr) : "memory");

          // acquire ticket
          const uint64_t ticket_addr = ticket_base_addr + ((((task.b * (g.d_model / CONFIG::D) + task.h) * (g.T / CONFIG::CVT::BM)) + task.m_blk) * CONFIG::TICKET_STRIDE * sizeof(uint32_t));
          const uint32_t expected_ticket = (g.epoch + 1) * ((task.m_blk >> 2) + 1);
          uint32_t ticket;
          do {
            asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];\n" : "=r"(ticket) : "l"(ticket_addr) : "memory");
            if (ticket != expected_ticket) __nanosleep(64);
          } while (ticket != expected_ticket);

          // order the dQ ticket acquire operation before all subsequent memory operations
          asm volatile("fence.acquire.gpu;\n" ::: "memory");

          // order all prior generic proxy reads before all subsequent async proxy reads
          asm volatile("fence.proxy.async.global;\n" ::: "memory");

          #pragma unroll
          for (int iter_stage = 0; iter_stage < CONFIG::CVT::STAGES; iter_stage++) {
            // wait on cvt empty mbarrier
            const uint32_t empty_mbar_addr = cvt_load_pipe_mbar_addr + (slot * CONFIG::CVT::STAGES * 16) + (iter_stage * 16) + 8;
            mbarrier_try_wait(empty_mbar_addr, (bitfield >> 3) & 0x1);

            // cta 0 / cta 1 executes arrive / expect-tx operation on cta 0 / cta 1 cvt full mbarrier
            const uint32_t full_mbar_addr = empty_mbar_addr - 8;
            asm volatile("mbarrier.arrive.expect_tx.relaxed.cta.shared::cta.b64 _, [%0], %1;\n"
                        :: "r"(full_mbar_addr), "r"(CONFIG::CVT::LOAD_PIPE_BUFFER_SIZE) : "memory");

            // issue dQ tma
            // cta 0 / cta 1 executes complete-tx operation on cta 0 / cta 1 cvt full mbarrier
            const uint32_t buf_addr = __smem_base_addr + CONFIG::CVT::PIPE_BUFFER_OFFSET((slot * CONFIG::CVT::STAGES) + iter_stage);
            asm volatile("cp.async.bulk.tensor.4d.shared::cta.global.mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint [%0], [%1, {%2, %3, %4, %5}], [%6], %7;\n"
                        :: "r"(buf_addr), "l"((const void*)&g.dQ_tmap), "r"(0), "r"(iter_stage), "r"(task.h), "r"(offset_m), "r"(full_mbar_addr), "l"(cache_policy) : "memory");
          }

          // wait on task empty mbarrier
          const uint32_t task_empty_mbar_addr = cvt_task_pipe_mbar_addr + (((bitfield >> 2) & 0x1) * 16) + 8;
          mbarrier_try_wait(task_empty_mbar_addr, (bitfield >> 23) & 0x1);

          uint32_t num_clusters;
          asm volatile("mov.u32 %0, %%nclusterid.x;\n" : "=r"(num_clusters));

          task_id = (num_clusters * CLUSTER_SIZE) + (claim - (g.epoch * num_cvt_tasks));

          // store task id (rmem -> smem)
          const uint32_t task_buf_addr = __cvt_task_pipe_base_addr + (((bitfield >> 2) & 0x1) * sizeof(uint32_t));
          asm volatile("st.shared::cta.u32 [%0], %1;\n" :: "r"(task_buf_addr), "r"(task_id) : "memory");

          // cta 0 / cta 1 executes arrive operation on cta 0 / cta 1 task full mbarrier
          const uint32_t task_full_mbar_addr = task_empty_mbar_addr - 8;
          asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];\n" :: "r"(task_full_mbar_addr) : "memory");

          // flip cvt task parity
          bitfield ^= (0x1 << 2);

          // flip cvt task empty phase when cycle through cvt task pipe buffers
          if (!((bitfield >> 2) & 0x1)) {
            bitfield ^= (0x1 << 23);
          }

          // flip cvt empty phase when cycle through cvt load pipe slots
          if (slot + 1 == CONFIG::CVT::SLOTS) {
            bitfield ^= (0x1 << 3);
          }
        }
      }
    } else if (warp_id == 1 && elect_thread()) {
      // create evict last cache policy
      uint64_t evict_last_cache_policy;
      constexpr float evict_last_fraction = 1.0f;
      asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, %1;\n" : "=l"(evict_last_cache_policy) : "f"(evict_last_fraction));

      const uint32_t grid_k = g.T / CONFIG::dV::BK;

      const uint32_t q_pipe_addr_dK = __smem_base_addr + CONFIG::dK::Q_PIPE_OFFSET;
      const uint32_t dO_pipe_addr_dV = __smem_base_addr + CONFIG::dV::dO_PIPE_OFFSET;

      const uint32_t q_pipe_mbar_addr_dK = __mbar_base_addr + CONFIG::dK::Q_PIPE_MBAR_OFFSET;
      const uint32_t dO_pipe_mbar_addr_dV = __mbar_base_addr + CONFIG::dV::dO_PIPE_MBAR_OFFSET;

      const uint32_t prologue_load_mbar_addr = __mbar_base_addr + CONFIG::PROLOGUE_LOAD_MBAR_OFFSET;

      const uint32_t task_pipe_mbar_addr = __mbar_base_addr + CONFIG::TASK_PIPE_MBAR_OFFSET;

      for (uint32_t task_id = cluster_id; task_id < num_tasks;) {
        const task t = decode_task<CONFIG>(task_id, g.T, g.d_model);
        const uint32_t task_start_m = t.m_blk * CONFIG::TASK_HEIGHT;
        const uint32_t task_start_k = task_start_m / CONFIG::dV::BK;

        // wait on prologue load mbarrier
        mbarrier_try_wait(prologue_load_mbar_addr, bitfield & 0x1);

        for (int iter_k = task_start_k; iter_k < grid_k; iter_k++) {
          // wait on dO mma mbarrier
          const uint32_t dO_mma_mbar_addr = dO_pipe_mbar_addr_dV + 8;
          mbarrier_try_wait(dO_mma_mbar_addr, (bitfield >> 16) & 0x1);

          // cta 0 and cta 1 execute arrive / expect-tx operation on cta 0 dO tma mbarrier
          const uint32_t dO_tma_mbar_addr = dO_pipe_mbar_addr_dV & 0xFEFFFFFF;
          asm volatile("mbarrier.arrive.expect_tx.relaxed.cluster.shared::cluster.b64 _, [%0], %1;\n"
                      :: "r"(dO_tma_mbar_addr), "r"(CONFIG::dV::dO_PIPE_BUFFER_SIZE) : "memory");

          // issue dO tma
          // cta 0 and cta 1 execute complete-tx operation on cta 0 dO tma mbarrier
          const uint32_t dO_buf_addr = dO_pipe_addr_dV;
          const uint32_t dO_offset_k = t.row + (iter_k * CONFIG::dV::BK);
          asm volatile("cp.async.bulk.tensor.4d.shared::cta.global.mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint [%0], [%1, {%2, %3, %4, %5}], [%6], %7;\n"
                      :: "r"(dO_buf_addr), "l"((const void*)&g.dO_tmap_dV), "r"(0), "r"(cta_rank), "r"(t.q_head), "r"(dO_offset_k), "r"(dO_tma_mbar_addr), "l"(evict_last_cache_policy) : "memory");

          // wait on q mma mbarrier
          const uint32_t q_mma_mbar_addr = q_pipe_mbar_addr_dK + 8;
          mbarrier_try_wait(q_mma_mbar_addr, (bitfield >> 17) & 0x1);

          // cta 0 and cta 1 execute arrive / expect-tx operation on cta 0 q tma mbarrier
          const uint32_t q_tma_mbar_addr = q_pipe_mbar_addr_dK & 0xFEFFFFFF;
          asm volatile("mbarrier.arrive.expect_tx.relaxed.cluster.shared::cluster.b64 _, [%0], %1;\n"
                      :: "r"(q_tma_mbar_addr), "r"(CONFIG::dK::Q_PIPE_BUFFER_SIZE) : "memory");

          // issue q tma
          // cta 0 and cta 1 execute complete-tx operation on cta 0 q tma mbarrier
          const uint32_t q_buf_addr = q_pipe_addr_dK;
          const uint32_t q_offset_k = t.row + (iter_k * CONFIG::dK::BK);
          asm volatile("cp.async.bulk.tensor.4d.shared::cta.global.mbarrier::complete_tx::bytes.cta_group::2.L2::cache_hint [%0], [%1, {%2, %3, %4, %5}], [%6], %7;\n"
                      :: "r"(q_buf_addr), "l"((const void*)&g.q_tmap_dK), "r"(0), "r"(cta_rank), "r"(t.q_head), "r"(q_offset_k), "r"(q_tma_mbar_addr), "l"(evict_last_cache_policy) : "memory");

          // flip dO mma phase when cycle through dO pipe buffers
          bitfield ^= (0x1 << 16);

          // flip q mma phase when cycle through q pipe buffers
          bitfield ^= (0x1 << 17);
        }

        // flip prologue load phase
        bitfield ^= 0x1;

        // wait on task full mbarrier
        const uint32_t task_full_mbar_addr = task_pipe_mbar_addr + (((bitfield >> 1) & 0x1) * 16);
        if (cta_rank == 0) {
          mbarrier_try_wait(task_full_mbar_addr, (bitfield >> 2) & 0x1);
        } else {
          mbarrier_try_wait_cluster(task_full_mbar_addr, (bitfield >> 2) & 0x1);
        }

        // load next task (smem -> rmem)
        const uint32_t task_buf_addr = __task_pipe_base_addr + (((bitfield >> 1) & 0x1) * sizeof(uint32_t));
        asm volatile("ld.shared::cta.u32 %0, [%1];\n" : "=r"(task_id) : "r"(task_buf_addr) : "memory");

        // cta 0 / cta 1 executes arrive operation on cta 0 / cta 1 task empty mbarrier
        const uint32_t task_empty_mbar_addr = task_full_mbar_addr + 8;
        asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];\n" :: "r"(task_empty_mbar_addr) : "memory");

        // flip task parity
        bitfield ^= (0x1 << 1);

        // flip task full phase when cycle through task pipe buffers
        if (!((bitfield >> 1) & 0x1)) {
          bitfield ^= (0x1 << 2);
        }
      }

      {
        const uint32_t num_cvt_tasks = g.B * (g.d_model / CONFIG::D) * (g.T / CONFIG::CVT::BM);

        const uint32_t task_pipe_mbar_addr = __mbar_base_addr + CONFIG::CVT::TASK_PIPE_MBAR_OFFSET;
        const uint32_t __load_pipe_mbar_addr = __mbar_base_addr + CONFIG::CVT::LOAD_PIPE_MBAR_OFFSET;
        const uint32_t __store_pipe_mbar_addr = __mbar_base_addr + CONFIG::CVT::STORE_PIPE_MBAR_OFFSET;

        uint32_t task_id = (cluster_id * CLUSTER_SIZE) + cta_rank;

        // create cache policy
        uint64_t cache_policy;
        constexpr float fraction = 1.0f;
        asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, %1;\n" : "=l"(cache_policy) : "f"(fraction));

        #pragma unroll 4
        for (int task_idx = 0; task_id < num_cvt_tasks; task_idx++) {
          const cvt_task task = decode_cvt_task<CONFIG>(task_id, g.B, g.T, g.d_model);
          const uint32_t offset_m = (task.b * g.T) + (task.m_blk * CONFIG::CVT::BM);

          const uint32_t slot = task_idx % CONFIG::CVT::SLOTS;
          const uint32_t load_pipe_mbar_addr = __load_pipe_mbar_addr + (slot * CONFIG::CVT::STAGES * 16);
          const uint32_t store_pipe_mbar_addr = __store_pipe_mbar_addr + (slot * CONFIG::CVT::STAGES * 8);

          #pragma unroll
          for (int iter_stage = 0; iter_stage < CONFIG::CVT::STAGES; iter_stage++) {
            // wait on cvt full mbarrier
            const uint32_t full_mbar_addr = store_pipe_mbar_addr + (iter_stage * 8);
            mbarrier_try_wait(full_mbar_addr, (bitfield >> 5) & 0x1);

            // issue tma store (smem -> gmem)
            const uint32_t store_buf_addr = __smem_base_addr + CONFIG::CVT::PIPE_BUFFER_OFFSET((slot * CONFIG::CVT::STAGES) + iter_stage);
            asm volatile("cp.async.bulk.tensor.4d.global.shared::cta.bulk_group.L2::cache_hint [%0, {%1, %2, %3, %4}], [%5], %6;\n"
                        :: "l"((const void*)&g.dQ_tmap_bf16), "r"(0), "r"(iter_stage), "r"(task.h), "r"(offset_m), "r"(store_buf_addr), "l"(cache_policy) : "memory");

            // commit tma store
            asm volatile("cp.async.bulk.commit_group;\n");
          }

          // guarantee tma store has finished reading store pipe buffer 0 smem
          asm volatile("cp.async.bulk.wait_group.read 3;\n" ::: "memory");

          // cta 0 / cta 1 executes arrive operation on cta 0 / cta 1 buffer 0 cvt empty mbarrier
          const uint32_t empty_mbar_addr_buf_0 = load_pipe_mbar_addr + 8;
          asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];\n" :: "r"(empty_mbar_addr_buf_0) : "memory");

          // guarantee tma store has finished reading store pipe buffer 1 smem
          asm volatile("cp.async.bulk.wait_group.read 2;\n" ::: "memory");

          // cta 0 / cta 1 executes arrive operation on cta 0 / cta 1 buffer 1 cvt empty mbarrier
          const uint32_t empty_mbar_addr_buf_1 = empty_mbar_addr_buf_0 + 16;
          asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];\n" :: "r"(empty_mbar_addr_buf_1) : "memory");

          // guarantee tma store has finished reading store pipe buffer 2 smem
          asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory");

          // cta 0 / cta 1 executes arrive operation on cta 0 / cta 1 buffer 2 cvt empty mbarrier
          const uint32_t empty_mbar_addr_buf_2 = empty_mbar_addr_buf_1 + 16;
          asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];\n" :: "r"(empty_mbar_addr_buf_2) : "memory");

          // guarantee tma store has finished reading store pipe buffer 3 smem
          asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");

          // cta 0 / cta 1 executes arrive operation on cta 0 / cta 1 buffer 3 cvt empty mbarrier
          const uint32_t empty_mbar_addr_buf_3 = empty_mbar_addr_buf_2 + 16;
          asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];\n" :: "r"(empty_mbar_addr_buf_3) : "memory");

          // wait on task full mbarrier
          const uint32_t task_full_mbar_addr = task_pipe_mbar_addr + (((bitfield >> 3) & 0x1) * 16);
          mbarrier_try_wait(task_full_mbar_addr, (bitfield >> 4) & 0x1);

          // load task id (smem -> rmem)
          const uint32_t task_buf_addr = __cvt_task_pipe_base_addr + (((bitfield >> 3) & 0x1) * sizeof(uint32_t));
          asm volatile("ld.shared::cta.u32 %0, [%1];\n" : "=r"(task_id) : "r"(task_buf_addr) : "memory");

          // cta 0 / cta 1 executes arrive operation on cta 0 / cta 1 task empty mbarrier
          const uint32_t task_empty_mbar_addr = task_full_mbar_addr + 8;
          asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];\n" :: "r"(task_empty_mbar_addr) : "memory");

          // flip cvt task parity
          bitfield ^= (0x1 << 3);

          // flip cvt task full phase when cycle through cvt task pipe buffers
          if (!((bitfield >> 3) & 0x1)) {
            bitfield ^= (0x1 << 4);
          }

          // flip cvt full phase when cycle through cvt store pipe slots
          if (slot + 1 == CONFIG::CVT::SLOTS) {
            bitfield ^= (0x1 << 5);
          }
        }
      }
    } else if (cta_rank == 0 && warp_id == 2 && elect_thread()) {
      const uint32_t grid_n = g.T / CONFIG::S::BN;

      // s.t
      const uint32_t k_pipe_addr_s = __smem_base_addr + CONFIG::S::K_PIPE_OFFSET;
      const uint32_t q_pipe_addr_s = __smem_base_addr + CONFIG::S::Q_PIPE_OFFSET;
      const uint32_t s_pipe_addr = __tmem_base_addr + CONFIG::S::S_PIPE_OFFSET;

      const uint32_t k_pipe_mbar_addr_s = __mbar_base_addr + CONFIG::S::K_PIPE_MBAR_OFFSET;
      const uint32_t q_pipe_mbar_addr_s = __mbar_base_addr + CONFIG::S::Q_PIPE_MBAR_OFFSET;
      const uint32_t s_pipe_mbar_addr = __mbar_base_addr + CONFIG::S::S_PIPE_MBAR_OFFSET;

      // dK
      const uint32_t dS_pipe_addr_dK = __tmem_base_addr + CONFIG::dS::dS_PIPE_OFFSET;
      const uint32_t q_pipe_addr_dK = __smem_base_addr + CONFIG::dK::Q_PIPE_OFFSET;
      const uint32_t dK_pipe_addr = __tmem_base_addr + CONFIG::dK::dK_PIPE_OFFSET;

      const uint32_t dS_pipe_mbar_addr_dK = __mbar_base_addr + CONFIG::dS::dS_PIPE_MBAR_OFFSET;
      const uint32_t q_pipe_mbar_addr_dK = __mbar_base_addr + CONFIG::dK::Q_PIPE_MBAR_OFFSET;
      const uint32_t dK_pipe_mbar_addr = __mbar_base_addr + CONFIG::dK::dK_PIPE_MBAR_OFFSET;

      // dP.t
      const uint32_t v_pipe_addr = __smem_base_addr + CONFIG::dP::V_PIPE_OFFSET;
      const uint32_t dO_pipe_addr_dP = __smem_base_addr + CONFIG::dP::dO_PIPE_OFFSET;
      const uint32_t dP_pipe_addr = __tmem_base_addr + CONFIG::dP::dP_PIPE_OFFSET;

      const uint32_t v_pipe_mbar_addr = __mbar_base_addr + CONFIG::dP::V_PIPE_MBAR_OFFSET;
      const uint32_t dO_pipe_mbar_addr_dP = __mbar_base_addr + CONFIG::dP::dO_PIPE_MBAR_OFFSET;
      const uint32_t dP_pipe_mbar_addr = __mbar_base_addr + CONFIG::dP::dP_PIPE_MBAR_OFFSET;

      // dQ
      const uint32_t k_pipe_addr_dQ = __smem_base_addr + CONFIG::dQ::K_PIPE_OFFSET;
      const uint32_t dS_pipe_addr_dQ = __smem_base_addr + CONFIG::dQ::dS_PIPE_OFFSET;
      const uint32_t dQ_pipe_addr = __tmem_base_addr + CONFIG::dQ::dQ_PIPE_OFFSET;

      const uint32_t k_pipe_mbar_addr_dQ = __mbar_base_addr + CONFIG::dQ::K_PIPE_MBAR_OFFSET;
      const uint32_t dS_pipe_mbar_addr_dQ = __mbar_base_addr + CONFIG::dQ::dS_PIPE_MBAR_OFFSET;
      const uint32_t dQ_pipe_mbar_addr = __mbar_base_addr + CONFIG::dQ::dQ_PIPE_MBAR_OFFSET;

      // dV
      const uint32_t p_pipe_addr = __tmem_base_addr + CONFIG::P::P_PIPE_OFFSET;
      const uint32_t dO_pipe_addr_dV = __smem_base_addr + CONFIG::dV::dO_PIPE_OFFSET;
      const uint32_t dV_pipe_addr = __tmem_base_addr + CONFIG::dV::dV_PIPE_OFFSET;

      const uint32_t p_pipe_mbar_addr = __mbar_base_addr + CONFIG::P::P_PIPE_MBAR_OFFSET;
      const uint32_t dO_pipe_mbar_addr_dV = __mbar_base_addr + CONFIG::dV::dO_PIPE_MBAR_OFFSET;
      const uint32_t dV_pipe_mbar_addr = __mbar_base_addr + CONFIG::dV::dV_PIPE_MBAR_OFFSET;

      const uint32_t task_pipe_mbar_addr = __mbar_base_addr + CONFIG::TASK_PIPE_MBAR_OFFSET;

      for (uint32_t task_id = cluster_id; task_id < num_tasks;) {
        const task t = decode_task<CONFIG>(task_id, g.T, g.d_model);
        const uint32_t task_start_m = t.m_blk * CONFIG::TASK_HEIGHT;
        const uint32_t task_start_n = task_start_m / CONFIG::S::BN;

        // unroll prologue
        {
          {
            // wait on dQ drain mbarrier
            const uint32_t dQ_drain_mbar_addr = dQ_pipe_mbar_addr + 8;
            mbarrier_try_wait(dQ_drain_mbar_addr, (bitfield >> 16) & 0x1);

            // guarantee all subsequent tcgen05.mma operations are ordered after all prior tcgen05.ld operations
            asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

            #pragma unroll
            for (int iter_k = 0; iter_k < CONFIG::S::GRID_K; iter_k++) {
              // wait on k tma mbarrier
              const uint32_t k_tma_mbar_addr = k_pipe_mbar_addr_s + (iter_k * 16);
              mbarrier_try_wait(k_tma_mbar_addr, bitfield & 0x1);

              // wait on q tma mbarrier
              const uint32_t q_tma_mbar_addr = q_pipe_mbar_addr_s + (iter_k * 16);
              mbarrier_try_wait(q_tma_mbar_addr, (bitfield >> 1) & 0x1);

              // issue s.t mma
              const uint32_t k_buf_addr = k_pipe_addr_s + (iter_k * CONFIG::S::K_PIPE_BUFFER_SIZE);
              const uint32_t q_buf_addr = q_pipe_addr_s + (iter_k * CONFIG::S::Q_PIPE_BUFFER_SIZE);

              #pragma unroll
              for (int iter_mma = 0; iter_mma < 4; iter_mma++) {
                const uint64_t k_desc = make_tile_desc<CONFIG::LOAD_TMA_K>(k_buf_addr + (iter_mma * CONFIG::MMA_K * sizeof(__nv_bfloat16)));
                const uint64_t q_desc = make_tile_desc<CONFIG::LOAD_TMA_K>(q_buf_addr + (iter_mma * CONFIG::MMA_K * sizeof(__nv_bfloat16)));
                asm volatile(
                  "{\n\t"
                  ".reg .pred p;\n\t"
                  "setp.ne.b32 p, %4, 0;\n\t"
                  "tcgen05.mma.cta_group::2.kind::f16 [%0], %1, %2, %3, p;\n\t"
                  "}\n\t"
                  :: "r"(s_pipe_addr), "l"(k_desc), "l"(q_desc), "r"(CONFIG::S::I_DESC), "r"(iter_k | iter_mma)
                );
              }

              // commit s.t mma
              // cta 0 executes arrive operation on cta 0 and cta 1 q mma mbarrier
              const uint32_t q_mma_mbar_addr = q_tma_mbar_addr + 8;
              constexpr uint16_t q_cta_mask = 0x0003;
              asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;\n"
                          :: "r"(q_mma_mbar_addr), "h"(q_cta_mask) : "memory");
            }

            // commit s.t mma
            // cta 0 executes final arrive operation on cta 0 and cta 1 s.t compute mbarrier
            const uint32_t compute_mbar_addr = s_pipe_mbar_addr;
            constexpr uint16_t cta_mask = 0x0003;
            asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;\n"
                        :: "r"(compute_mbar_addr), "h"(cta_mask) : "memory");

            // flip q tma phase when cycle through q pipe buffers
            bitfield ^= (0x1 << 1);
          }

          {
            #pragma unroll
            for (int iter_k = 0; iter_k < CONFIG::dP::GRID_K; iter_k++) {
              // wait on v tma mbarrier
              const uint32_t v_tma_mbar_addr = v_pipe_mbar_addr + (iter_k * 16);
              mbarrier_try_wait(v_tma_mbar_addr, (bitfield >> 2) & 0x1);

              // wait on dO tma mbarrier
              const uint32_t dO_tma_mbar_addr = dO_pipe_mbar_addr_dP + (iter_k * 16);
              mbarrier_try_wait(dO_tma_mbar_addr, (bitfield >> 3) & 0x1);

              // issue dP.t mma
              const uint32_t v_buf_addr = v_pipe_addr + (iter_k * CONFIG::dP::V_PIPE_BUFFER_SIZE);
              const uint32_t dO_buf_addr = dO_pipe_addr_dP + (iter_k * CONFIG::dP::dO_PIPE_BUFFER_SIZE);

              #pragma unroll
              for (int iter_mma = 0; iter_mma < 4; iter_mma++) {
                const uint64_t v_desc = make_tile_desc<CONFIG::LOAD_TMA_K>(v_buf_addr + (iter_mma * CONFIG::MMA_K * sizeof(__nv_bfloat16)));
                const uint64_t dO_desc = make_tile_desc<CONFIG::LOAD_TMA_K>(dO_buf_addr + (iter_mma * CONFIG::MMA_K * sizeof(__nv_bfloat16)));
                asm volatile(
                  "{\n\t"
                  ".reg .pred p;\n\t"
                  "setp.ne.b32 p, %4, 0;\n\t"
                  "tcgen05.mma.cta_group::2.kind::f16 [%0], %1, %2, %3, p;\n\t"
                  "}\n\t"
                  :: "r"(dP_pipe_addr), "l"(v_desc), "l"(dO_desc), "r"(CONFIG::dP::I_DESC), "r"(iter_k | iter_mma)
                );
              }

              // commit dP.t mma
              // cta 0 executes arrive operation on cta 0 and cta 1 dO mma mbarrier
              const uint32_t dO_mma_mbar_addr = dO_tma_mbar_addr + 8;
              constexpr uint16_t dO_cta_mask = 0x0003;
              asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;\n"
                          :: "r"(dO_mma_mbar_addr), "h"(dO_cta_mask) : "memory");
            }

            // commit dP.t mma
            // cta 0 executes final arrive operation on cta 0 and cta 1 dP.t compute mbarrier
            const uint32_t compute_mbar_addr = dP_pipe_mbar_addr;
            constexpr uint16_t cta_mask = 0x0003;
            asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;\n"
                        :: "r"(compute_mbar_addr), "h"(cta_mask) : "memory");

            // flip dO tma phase when cycle through dO pipe buffers
            bitfield ^= (0x1 << 3);
          }

          // wait on s.t drain mbarrier
          const uint32_t s_drain_mbar_addr = s_pipe_mbar_addr + 8;
          mbarrier_try_wait(s_drain_mbar_addr, (bitfield >> 10) & 0x1);

          // flip s.t drain phase when cycle through s.t compute pipe buffers
          bitfield ^= (0x1 << 10);

          {
            // wait on dV drain mbarrier
            const uint32_t dV_drain_mbar_addr = dV_pipe_mbar_addr + 8;
            mbarrier_try_wait(dV_drain_mbar_addr, (bitfield >> 17) & 0x1);

            // wait on p.t softmax mbarrier
            const uint32_t softmax_mbar_addr = p_pipe_mbar_addr;
            mbarrier_try_wait(softmax_mbar_addr, (bitfield >> 4) & 0x1);

            // guarantee all subsequent tcgen05.mma operations are ordered after all prior tcgen05.ld/st operations
            asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

            // wait on dO tma mbarrier
            const uint32_t dO_tma_mbar_addr = dO_pipe_mbar_addr_dV;
            mbarrier_try_wait(dO_tma_mbar_addr, (bitfield >> 5) & 0x1);

            // issue dV mma
            #pragma unroll
            for (int iter_stage = 0; iter_stage < CONFIG::dV::MMA_STAGES; iter_stage++) {
              const uint32_t p_stage_offset = iter_stage * (CONFIG::P::P_PIPE_BUFFER_WIDTH / CONFIG::dV::MMA_STAGES);
              const uint32_t dO_stage_offset = iter_stage * (CONFIG::dV::dO_PIPE_BUFFER_SIZE / CONFIG::dV::MMA_STAGES);

              #pragma unroll
              for (int iter_mma = 0; iter_mma < 4; iter_mma++) {
                const uint32_t p_atom_addr = p_pipe_addr + p_stage_offset + (iter_mma * (CONFIG::MMA_K >> 1));
                const uint64_t dO_desc = make_tile_desc<CONFIG::LOAD_TMA_K>(dO_pipe_addr_dV + dO_stage_offset + (iter_mma * CONFIG::MMA_K * CONFIG::LOAD_TMA_K * sizeof(__nv_bfloat16)));
                asm volatile(
                  "{\n\t"
                  ".reg .pred p;\n\t"
                  "setp.ne.b32 p, %4, 0;\n\t"
                  "tcgen05.mma.cta_group::2.kind::f16 [%0], [%1], %2, %3, p;\n\t"
                  "}\n\t"
                  :: "r"(dV_pipe_addr), "r"(p_atom_addr), "l"(dO_desc), "r"(CONFIG::dV::I_DESC), "r"(iter_stage | iter_mma)
                );
              }
            }

            // commit dV mma
            // cta 0 executes arrive operation on cta 0 and cta 1 dO mma mbarrier
            const uint32_t dO_mma_mbar_addr = dO_pipe_mbar_addr_dV + 8;
            constexpr uint16_t dO_cta_mask = 0x0003;
            asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;\n"
                        :: "r"(dO_mma_mbar_addr), "h"(dO_cta_mask) : "memory");

            // flip p.t softmax phase when cycle through p.t compute pipe buffers
            bitfield ^= (0x1 << 4);

            // flip dO tma phase when cycle through dO pipe buffers
            bitfield ^= (0x1 << 5);
          }
        }

        for (int iter_n = task_start_n + 1; iter_n < grid_n; iter_n++) {
          {
            // wait on dQ drain mbarrier
            const uint32_t dQ_drain_mbar_addr = dQ_pipe_mbar_addr + 8;
            mbarrier_try_wait(dQ_drain_mbar_addr, (bitfield >> 16) & 0x1);

            // guarantee all subsequent tcgen05.mma operations are ordered after all prior tcgen05.ld operations
            asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

            #pragma unroll
            for (int iter_k = 0; iter_k < CONFIG::S::GRID_K; iter_k++) {
              // wait on q tma mbarrier
              const uint32_t q_tma_mbar_addr = q_pipe_mbar_addr_s + (iter_k * 16);
              mbarrier_try_wait(q_tma_mbar_addr, (bitfield >> 1) & 0x1);

              // issue s.t mma
              const uint32_t k_buf_addr = k_pipe_addr_s + (iter_k * CONFIG::S::K_PIPE_BUFFER_SIZE);
              const uint32_t q_buf_addr = q_pipe_addr_s + (iter_k * CONFIG::S::Q_PIPE_BUFFER_SIZE);

              #pragma unroll
              for (int iter_mma = 0; iter_mma < 4; iter_mma++) {
                const uint64_t k_desc = make_tile_desc<CONFIG::LOAD_TMA_K>(k_buf_addr + (iter_mma * CONFIG::MMA_K * sizeof(__nv_bfloat16)));
                const uint64_t q_desc = make_tile_desc<CONFIG::LOAD_TMA_K>(q_buf_addr + (iter_mma * CONFIG::MMA_K * sizeof(__nv_bfloat16)));
                asm volatile(
                  "{\n\t"
                  ".reg .pred p;\n\t"
                  "setp.ne.b32 p, %4, 0;\n\t"
                  "tcgen05.mma.cta_group::2.kind::f16 [%0], %1, %2, %3, p;\n\t"
                  "}\n\t"
                  :: "r"(s_pipe_addr), "l"(k_desc), "l"(q_desc), "r"(CONFIG::S::I_DESC), "r"(iter_k | iter_mma)
                );
              }

              // commit s.t mma
              // cta 0 executes arrive operation on cta 0 and cta 1 q mma mbarrier
              const uint32_t q_mma_mbar_addr = q_tma_mbar_addr + 8;
              constexpr uint16_t q_cta_mask = 0x0003;
              asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;\n"
                          :: "r"(q_mma_mbar_addr), "h"(q_cta_mask) : "memory");
            }

            // commit s.t mma
            // cta 0 executes final arrive operation on cta 0 and cta 1 s.t compute mbarrier
            const uint32_t compute_mbar_addr = s_pipe_mbar_addr;
            constexpr uint16_t cta_mask = 0x0003;
            asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;\n"
                        :: "r"(compute_mbar_addr), "h"(cta_mask) : "memory");

            // commit s.t mma
            // cta 0 executes task-final arrive operation on cta 0 and cta 1 k mma mbarrier
            if (iter_n + 1 == grid_n) {
              #pragma unroll
              for (int i = 0; i < CONFIG::S::K_PIPE_DEPTH; i++) {
                const uint32_t k_mma_mbar_addr = k_pipe_mbar_addr_s + (i * 16) + 8;
                constexpr uint16_t k_cta_mask = 0x0003;
                asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;\n"
                            :: "r"(k_mma_mbar_addr), "h"(k_cta_mask) : "memory");
              }
            }

            // flip q tma phase when cycle through q pipe buffers
            bitfield ^= (0x1 << 1);

            // flip dQ drain phase when cycle through dQ compute pipe buffers
            bitfield ^= (0x1 << 16);
          }

          {
            if (iter_n == task_start_n + 1) {
              // wait on dK drain mbarrier
              const uint32_t dK_drain_mbar_addr = dK_pipe_mbar_addr + 8;
              mbarrier_try_wait(dK_drain_mbar_addr, (bitfield >> 18) & 0x1);
            }

            // wait on dS.t compute mbarrier
            const uint32_t dS_compute_mbar_addr = dS_pipe_mbar_addr_dK;
            mbarrier_try_wait(dS_compute_mbar_addr, (bitfield >> 6) & 0x1);

            // guarantee all subsequent tcgen05.mma operations are ordered after all prior tcgen05.ld/st operations
            asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

            // wait on q tma mbarrier
            const uint32_t q_tma_mbar_addr = q_pipe_mbar_addr_dK;
            mbarrier_try_wait(q_tma_mbar_addr, (bitfield >> 7) & 0x1);

            // issue dK mma
            #pragma unroll
            for (int iter_stage = 0; iter_stage < CONFIG::dK::MMA_STAGES; iter_stage++) {
              const uint32_t dS_stage_offset = iter_stage * (CONFIG::dS::dS_PIPE_BUFFER_WIDTH / CONFIG::dK::MMA_STAGES);
              const uint32_t q_stage_offset = iter_stage * (CONFIG::dK::Q_PIPE_BUFFER_SIZE / CONFIG::dK::MMA_STAGES);
              const uint32_t stage_pred = (iter_n != task_start_n + 1) | iter_stage;

              #pragma unroll
              for (int iter_mma = 0; iter_mma < 4; iter_mma++) {
                const uint32_t dS_atom_addr = dS_pipe_addr_dK + dS_stage_offset + (iter_mma * (CONFIG::MMA_K >> 1));
                const uint64_t q_desc = make_tile_desc<CONFIG::LOAD_TMA_K>(q_pipe_addr_dK + q_stage_offset + (iter_mma * CONFIG::MMA_K * CONFIG::LOAD_TMA_K * sizeof(__nv_bfloat16)));
                asm volatile(
                  "{\n\t"
                  ".reg .pred p;\n\t"
                  "setp.ne.b32 p, %4, 0;\n\t"
                  "tcgen05.mma.cta_group::2.kind::f16 [%0], [%1], %2, %3, p;\n\t"
                  "}\n\t"
                  :: "r"(dK_pipe_addr), "r"(dS_atom_addr), "l"(q_desc), "r"(CONFIG::dK::I_DESC), "r"(stage_pred | iter_mma)
                );
              }
            }

            // commit dK mma
            // cta 0 executes arrive operation on cta 0 and cta 1 q mma mbarrier
            const uint32_t q_mma_mbar_addr = q_pipe_mbar_addr_dK + 8;
            constexpr uint16_t q_cta_mask = 0x0003;
            asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;\n"
                        :: "r"(q_mma_mbar_addr), "h"(q_cta_mask) : "memory");

            // flip dS.t compute phase when cycle through dS.t compute pipe buffers
            bitfield ^= (0x1 << 6);

            // flip q tma phase when cycle through q pipe buffers
            bitfield ^= (0x1 << 7);
          }

          {
            #pragma unroll
            for (int iter_k = 0; iter_k < CONFIG::dP::GRID_K; iter_k++) {
              // wait on dO tma mbarrier
              const uint32_t dO_tma_mbar_addr = dO_pipe_mbar_addr_dP + (iter_k * 16);
              mbarrier_try_wait(dO_tma_mbar_addr, (bitfield >> 3) & 0x1);

              // issue dP.t mma
              const uint32_t v_buf_addr = v_pipe_addr + (iter_k * CONFIG::dP::V_PIPE_BUFFER_SIZE);
              const uint32_t dO_buf_addr = dO_pipe_addr_dP + (iter_k * CONFIG::dP::dO_PIPE_BUFFER_SIZE);

              #pragma unroll
              for (int iter_mma = 0; iter_mma < 4; iter_mma++) {
                const uint64_t v_desc = make_tile_desc<CONFIG::LOAD_TMA_K>(v_buf_addr + (iter_mma * CONFIG::MMA_K * sizeof(__nv_bfloat16)));
                const uint64_t dO_desc = make_tile_desc<CONFIG::LOAD_TMA_K>(dO_buf_addr + (iter_mma * CONFIG::MMA_K * sizeof(__nv_bfloat16)));
                asm volatile(
                  "{\n\t"
                  ".reg .pred p;\n\t"
                  "setp.ne.b32 p, %4, 0;\n\t"
                  "tcgen05.mma.cta_group::2.kind::f16 [%0], %1, %2, %3, p;\n\t"
                  "}\n\t"
                  :: "r"(dP_pipe_addr), "l"(v_desc), "l"(dO_desc), "r"(CONFIG::dP::I_DESC), "r"(iter_k | iter_mma)
                );
              }

              // commit dP.t mma
              // cta 0 executes arrive operation on cta 0 and cta 1 dO mma mbarrier
              const uint32_t dO_mma_mbar_addr = dO_tma_mbar_addr + 8;
              constexpr uint16_t dO_cta_mask = 0x0003;
              asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;\n"
                          :: "r"(dO_mma_mbar_addr), "h"(dO_cta_mask) : "memory");
            }

            // commit dP.t mma
            // cta 0 executes final arrive operation on cta 0 and cta 1 dP.t compute mbarrier
            const uint32_t compute_mbar_addr = dP_pipe_mbar_addr;
            constexpr uint16_t cta_mask = 0x0003;
            asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;\n"
                        :: "r"(compute_mbar_addr), "h"(cta_mask) : "memory");

            // commit dP.t mma
            // cta 0 executes task-final arrive operation on cta 0 and cta 1 v mma mbarrier
            if (iter_n + 1 == grid_n) {
              #pragma unroll
              for (int i = 0; i < CONFIG::dP::V_PIPE_DEPTH; i++) {
                const uint32_t v_mma_mbar_addr = v_pipe_mbar_addr + (i * 16) + 8;
                constexpr uint16_t v_cta_mask = 0x0003;
                asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;\n"
                            :: "r"(v_mma_mbar_addr), "h"(v_cta_mask) : "memory");
              }
            }

            // flip dO tma phase when cycle through dO pipe buffers
            bitfield ^= (0x1 << 3);
          }

          {
            // wait on s.t drain mbarrier
            const uint32_t s_drain_mbar_addr = s_pipe_mbar_addr + 8;
            mbarrier_try_wait(s_drain_mbar_addr, (bitfield >> 10) & 0x1);

            // guarantee all subsequent tcgen05.mma operations are ordered after all prior tcgen05.ld operations
            asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

            #pragma unroll
            for (int iter_k = 0; iter_k < CONFIG::dQ::GRID_K; iter_k++) {
              // wait on dS store mbarrier
              const uint32_t dS_store_mbar_addr = dS_pipe_mbar_addr_dQ + (iter_k * 16);
              mbarrier_try_wait_cluster(dS_store_mbar_addr, (bitfield >> 8) & 0x1);

              // wait on k tma mbarrier
              if (iter_n == task_start_n + 1) {
                const uint32_t k_tma_mbar_addr = k_pipe_mbar_addr_dQ + (iter_k * 16);
                mbarrier_try_wait(k_tma_mbar_addr, (bitfield >> 9) & 0x1);
              }

              // issue dQ mma
              const uint32_t dS_buf_addr = dS_pipe_addr_dQ + (iter_k * CONFIG::dQ::dS_PIPE_BUFFER_SIZE);
              const uint32_t k_buf_addr = k_pipe_addr_dQ + (iter_k * CONFIG::dQ::K_PIPE_BUFFER_SIZE);

              #pragma unroll
              for (int iter_stage = 0; iter_stage < CONFIG::dQ::MMA_STAGES; iter_stage++) {
                const uint32_t dS_stage_offset = iter_stage * (CONFIG::dQ::dS_PIPE_BUFFER_SIZE / CONFIG::dQ::MMA_STAGES);
                const uint32_t k_stage_offset = iter_stage * (CONFIG::dQ::K_PIPE_BUFFER_SIZE / CONFIG::dQ::MMA_STAGES);

                #pragma unroll
                for (int iter_mma = 0; iter_mma < 4; iter_mma++) {
                  const uint64_t dS_desc = make_tile_desc<CONFIG::LOAD_TMA_K>(dS_buf_addr + dS_stage_offset + (iter_mma * CONFIG::MMA_K * CONFIG::LOAD_TMA_K * sizeof(__nv_bfloat16)));
                  const uint64_t k_desc = make_tile_desc<CONFIG::LOAD_TMA_K>(k_buf_addr + k_stage_offset + (iter_mma * CONFIG::MMA_K * CONFIG::LOAD_TMA_K * sizeof(__nv_bfloat16)));
                  asm volatile(
                    "{\n\t"
                    ".reg .pred p;\n\t"
                    "setp.ne.b32 p, %4, 0;\n\t"
                    "tcgen05.mma.cta_group::2.kind::f16 [%0], %1, %2, %3, p;\n\t"
                    "}\n\t"
                    :: "r"(dQ_pipe_addr), "l"(dS_desc), "l"(k_desc), "r"(CONFIG::dQ::I_DESC), "r"(iter_k | iter_stage | iter_mma)
                  );
                }
              }

              // commit dQ mma
              // cta 0 executes arrive operation on cta 0 and cta 1 dS mma mbarrier
              const uint32_t dS_mma_mbar_addr = dS_store_mbar_addr + 8;
              constexpr uint16_t dS_cta_mask = 0x0003;
              asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;\n"
                          :: "r"(dS_mma_mbar_addr), "h"(dS_cta_mask) : "memory");
            }

            // commit dQ mma
            // cta 0 executes final arrive operation on cta 0 and cta 1 dQ compute mbarrier
            const uint32_t compute_mbar_addr = dQ_pipe_mbar_addr;
            constexpr uint16_t cta_mask = 0x0003;
            asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;\n"
                        :: "r"(compute_mbar_addr), "h"(cta_mask) : "memory");

            // flip s.t drain phase when cycle through s.t compute pipe buffers
            bitfield ^= (0x1 << 10);

            // flip dS store phase when cycle through dS pipe buffers
            bitfield ^= (0x1 << 8);
          }

          {
            // wait on p.t softmax mbarrier
            const uint32_t softmax_mbar_addr = p_pipe_mbar_addr;
            mbarrier_try_wait(softmax_mbar_addr, (bitfield >> 4) & 0x1);

            // guarantee all subsequent tcgen05.mma operations are ordered after all prior tcgen05.st operations
            asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

            // wait on dO tma mbarrier
            const uint32_t dO_tma_mbar_addr = dO_pipe_mbar_addr_dV;
            mbarrier_try_wait(dO_tma_mbar_addr, (bitfield >> 5) & 0x1);

            // issue dV mma
            #pragma unroll
            for (int iter_stage = 0; iter_stage < CONFIG::dV::MMA_STAGES; iter_stage++) {
              const uint32_t p_stage_offset = iter_stage * (CONFIG::P::P_PIPE_BUFFER_WIDTH / CONFIG::dV::MMA_STAGES);
              const uint32_t dO_stage_offset = iter_stage * (CONFIG::dV::dO_PIPE_BUFFER_SIZE / CONFIG::dV::MMA_STAGES);

              #pragma unroll
              for (int iter_mma = 0; iter_mma < 4; iter_mma++) {
                const uint32_t p_atom_addr = p_pipe_addr + p_stage_offset + (iter_mma * (CONFIG::MMA_K >> 1));
                const uint64_t dO_desc = make_tile_desc<CONFIG::LOAD_TMA_K>(dO_pipe_addr_dV + dO_stage_offset + (iter_mma * CONFIG::MMA_K * CONFIG::LOAD_TMA_K * sizeof(__nv_bfloat16)));
                asm volatile(
                  "{\n\t"
                  ".reg .pred p;\n\t"
                  "setp.ne.b32 p, %4, 0;\n\t"
                  "tcgen05.mma.cta_group::2.kind::f16 [%0], [%1], %2, %3, p;\n\t"
                  "}\n\t"
                  :: "r"(dV_pipe_addr), "r"(p_atom_addr), "l"(dO_desc), "r"(CONFIG::dV::I_DESC), "r"(1)
                );
              }
            }

            // commit dV mma
            // cta 0 executes arrive operation on cta 0 and cta 1 dO mma mbarrier
            const uint32_t dO_mma_mbar_addr = dO_pipe_mbar_addr_dV + 8;
            constexpr uint16_t dO_cta_mask = 0x0003;
            asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;\n"
                        :: "r"(dO_mma_mbar_addr), "h"(dO_cta_mask) : "memory");

            // commit dV mma
            // cta 0 executes task-final arrive operation on cta 0 and cta 1 dV compute mbarrier
            if (iter_n + 1 == grid_n) {
              const uint32_t compute_mbar_addr = dV_pipe_mbar_addr;
              constexpr uint16_t cta_mask = 0x0003;
              asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;\n"
                          :: "r"(compute_mbar_addr), "h"(cta_mask) : "memory");
            }

            // flip p.t softmax phase when cycle through p.t compute pipe buffers
            bitfield ^= (0x1 << 4);

            // flip dO tma phase when cycle through dO pipe buffers
            bitfield ^= (0x1 << 5);
          }
        }

        // unroll epilogue
        {
          {
            // wait on dS.t compute mbarrier
            const uint32_t dS_compute_mbar_addr = dS_pipe_mbar_addr_dK;
            mbarrier_try_wait(dS_compute_mbar_addr, (bitfield >> 6) & 0x1);

            // guarantee all subsequent tcgen05.mma operations are ordered after all prior tcgen05.st operations
            asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

            // wait on q tma mbarrier
            const uint32_t q_tma_mbar_addr = q_pipe_mbar_addr_dK;
            mbarrier_try_wait(q_tma_mbar_addr, (bitfield >> 7) & 0x1);

            // issue dK mma
            #pragma unroll
            for (int iter_stage = 0; iter_stage < CONFIG::dK::MMA_STAGES; iter_stage++) {
              const uint32_t dS_stage_offset = iter_stage * (CONFIG::dS::dS_PIPE_BUFFER_WIDTH / CONFIG::dK::MMA_STAGES);
              const uint32_t q_stage_offset = iter_stage * (CONFIG::dK::Q_PIPE_BUFFER_SIZE / CONFIG::dK::MMA_STAGES);

              #pragma unroll
              for (int iter_mma = 0; iter_mma < 4; iter_mma++) {
                const uint32_t dS_atom_addr = dS_pipe_addr_dK + dS_stage_offset + (iter_mma * (CONFIG::MMA_K >> 1));
                const uint64_t q_desc = make_tile_desc<CONFIG::LOAD_TMA_K>(q_pipe_addr_dK + q_stage_offset + (iter_mma * CONFIG::MMA_K * CONFIG::LOAD_TMA_K * sizeof(__nv_bfloat16)));
                asm volatile(
                  "{\n\t"
                  ".reg .pred p;\n\t"
                  "setp.ne.b32 p, %4, 0;\n\t"
                  "tcgen05.mma.cta_group::2.kind::f16 [%0], [%1], %2, %3, p;\n\t"
                  "}\n\t"
                  :: "r"(dK_pipe_addr), "r"(dS_atom_addr), "l"(q_desc), "r"(CONFIG::dK::I_DESC), "r"(1)
                );
              }
            }

            // commit dK mma
            // cta 0 executes arrive operation on cta 0 and cta 1 q mma mbarrier
            const uint32_t q_mma_mbar_addr = q_pipe_mbar_addr_dK + 8;
            constexpr uint16_t q_cta_mask = 0x0003;
            asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;\n"
                        :: "r"(q_mma_mbar_addr), "h"(q_cta_mask) : "memory");

            // commit dK mma
            // cta 0 executes task-final arrive operation on cta 0 and cta 1 dK compute mbarrier
            const uint32_t compute_mbar_addr = dK_pipe_mbar_addr;
            constexpr uint16_t cta_mask = 0x0003;
            asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;\n"
                        :: "r"(compute_mbar_addr), "h"(cta_mask) : "memory");

            // flip dS.t compute phase when cycle through dS.t compute pipe buffers
            bitfield ^= (0x1 << 6);

            // flip q tma phase when cycle through q pipe buffers
            bitfield ^= (0x1 << 7);
          }

          {
            // wait on dQ drain mbarrier
            const uint32_t dQ_drain_mbar_addr = dQ_pipe_mbar_addr + 8;
            mbarrier_try_wait(dQ_drain_mbar_addr, (bitfield >> 16) & 0x1);

            // guarantee all subsequent tcgen05.mma operations are ordered after all prior tcgen05.ld operations
            asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

            #pragma unroll
            for (int iter_k = 0; iter_k < CONFIG::dQ::GRID_K; iter_k++) {
              // wait on dS store mbarrier
              const uint32_t dS_store_mbar_addr = dS_pipe_mbar_addr_dQ + (iter_k * 16);
              mbarrier_try_wait_cluster(dS_store_mbar_addr, (bitfield >> 8) & 0x1);

              // issue dQ mma
              const uint32_t dS_buf_addr = dS_pipe_addr_dQ + (iter_k * CONFIG::dQ::dS_PIPE_BUFFER_SIZE);
              const uint32_t k_buf_addr = k_pipe_addr_dQ + (iter_k * CONFIG::dQ::K_PIPE_BUFFER_SIZE);

              #pragma unroll
              for (int iter_stage = 0; iter_stage < CONFIG::dQ::MMA_STAGES; iter_stage++) {
                const uint32_t dS_stage_offset = iter_stage * (CONFIG::dQ::dS_PIPE_BUFFER_SIZE / CONFIG::dQ::MMA_STAGES);
                const uint32_t k_stage_offset = iter_stage * (CONFIG::dQ::K_PIPE_BUFFER_SIZE / CONFIG::dQ::MMA_STAGES);

                #pragma unroll
                for (int iter_mma = 0; iter_mma < 4; iter_mma++) {
                  const uint64_t dS_desc = make_tile_desc<CONFIG::LOAD_TMA_K>(dS_buf_addr + dS_stage_offset + (iter_mma * CONFIG::MMA_K * CONFIG::LOAD_TMA_K * sizeof(__nv_bfloat16)));
                  const uint64_t k_desc = make_tile_desc<CONFIG::LOAD_TMA_K>(k_buf_addr + k_stage_offset + (iter_mma * CONFIG::MMA_K * CONFIG::LOAD_TMA_K * sizeof(__nv_bfloat16)));
                  asm volatile(
                    "{\n\t"
                    ".reg .pred p;\n\t"
                    "setp.ne.b32 p, %4, 0;\n\t"
                    "tcgen05.mma.cta_group::2.kind::f16 [%0], %1, %2, %3, p;\n\t"
                    "}\n\t"
                    :: "r"(dQ_pipe_addr), "l"(dS_desc), "l"(k_desc), "r"(CONFIG::dQ::I_DESC), "r"(iter_k | iter_stage | iter_mma)
                  );
                }
              }

              // commit dQ mma
              // cta 0 executes arrive operation on cta 0 and cta 1 dS mma mbarrier
              const uint32_t dS_mma_mbar_addr = dS_store_mbar_addr + 8;
              constexpr uint16_t dS_cta_mask = 0x0003;
              asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;\n"
                          :: "r"(dS_mma_mbar_addr), "h"(dS_cta_mask) : "memory");
            }

            // commit dQ mma
            // cta 0 executes final arrive operation on cta 0 and cta 1 dQ compute mbarrier
            const uint32_t compute_mbar_addr = dQ_pipe_mbar_addr;
            constexpr uint16_t cta_mask = 0x0003;
            asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;\n"
                        :: "r"(compute_mbar_addr), "h"(cta_mask) : "memory");

            // commit dQ mma
            // cta 0 executes task-final arrive operation on cta 0 and cta 1 k mma mbarrier
            #pragma unroll
            for (int i = 0; i < CONFIG::dQ::K_PIPE_DEPTH; i++) {
              const uint32_t k_mma_mbar_addr = k_pipe_mbar_addr_dQ + (i * 16) + 8;
              constexpr uint16_t k_cta_mask = 0x0003;
              asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;\n"
                          :: "r"(k_mma_mbar_addr), "h"(k_cta_mask) : "memory");
            }

            // flip dS store phase when cycle through dS pipe buffers
            bitfield ^= (0x1 << 8);

            // flip dQ drain phase when cycle through dQ compute pipe buffers
            bitfield ^= (0x1 << 16);
          }
        }

        // flip s.t k tma phase when cycle through k pipe buffers
        bitfield ^= 0x1;

        // flip dP.t v tma phase when cycle through v pipe buffers
        bitfield ^= (0x1 << 2);

        // flip dQ k tma phase when cycle through k pipe buffers
        bitfield ^= (0x1 << 9);

        // flip dV drain phase when cycle through dV compute pipe buffers
        bitfield ^= (0x1 << 17);

        // flip dK drain phase when cycle through dK compute pipe buffers
        bitfield ^= (0x1 << 18);

        // wait on task full mbarrier
        const uint32_t task_full_mbar_addr = task_pipe_mbar_addr + (((bitfield >> 11) & 0x1) * 16);
        mbarrier_try_wait(task_full_mbar_addr, (bitfield >> 12) & 0x1);

        // load next task (smem -> rmem)
        const uint32_t task_buf_addr = __task_pipe_base_addr + (((bitfield >> 11) & 0x1) * sizeof(uint32_t));
        asm volatile("ld.shared::cta.u32 %0, [%1];\n" : "=r"(task_id) : "r"(task_buf_addr) : "memory");

        // cta 0 executes arrive operation on cta 0 task empty mbarrier
        const uint32_t task_empty_mbar_addr = task_full_mbar_addr + 8;
        asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];\n" :: "r"(task_empty_mbar_addr) : "memory");

        // flip task parity
        bitfield ^= (0x1 << 11);

        // flip task full phase when cycle through task pipe buffers
        if (!((bitfield >> 11) & 0x1)) {
          bitfield ^= (0x1 << 12);
        }
      }
    } else if (cta_rank == 1 && warp_id == 2 && elect_thread()) {
      const uint32_t grid_n = g.T / CONFIG::S::BN;

      const uint32_t dS_relay_mbar_addr = __mbar_base_addr + CONFIG::dQ::dS_RELAY_MBAR_OFFSET;
      const uint32_t dS_pipe_mbar_addr_dQ = __mbar_base_addr + CONFIG::dQ::dS_PIPE_MBAR_OFFSET;

      const uint32_t task_pipe_mbar_addr = __mbar_base_addr + CONFIG::TASK_PIPE_MBAR_OFFSET;

      for (uint32_t task_id = cluster_id; task_id < num_tasks;) {
        const task t = decode_task<CONFIG>(task_id, g.T, g.d_model);
        const uint32_t task_start_n = (t.m_blk * CONFIG::TASK_HEIGHT) / CONFIG::S::BN;

        for (int iter_n = task_start_n; iter_n < grid_n; iter_n++) {
          // wait on dS relay mbarrier
          mbarrier_try_wait_cluster(dS_relay_mbar_addr, bitfield & 0x1);

          // order all prior generic proxy and async proxy writes before all subsequent generic proxy writes
          asm volatile("fence.release.cluster;\n" ::: "memory");

          // cta 1 executes arrive operation on cta 0 dS store buffer 0 mbarrier
          const uint32_t dS_store_mbar_addr_buf_0 = dS_pipe_mbar_addr_dQ & 0xFEFFFFFF;
          asm volatile("mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [%0];\n" :: "r"(dS_store_mbar_addr_buf_0) : "memory");

          // cta 1 executes arrive operation on cta 0 dS store buffer 1 mbarrier
          const uint32_t dS_store_mbar_addr_buf_1 = (dS_pipe_mbar_addr_dQ + 16) & 0xFEFFFFFF;
          asm volatile("mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [%0];\n" :: "r"(dS_store_mbar_addr_buf_1) : "memory");

          // flip dS relay phase
          bitfield ^= 0x1;
        }

        if ((bitfield >> 5) & 0x1) {
          // wait on cta 1 task empty mbarrier
          const uint32_t task_empty_mbar_addr = task_pipe_mbar_addr + (((bitfield >> 3) & 0x1) * 16) + 8;
          mbarrier_try_wait(task_empty_mbar_addr, (bitfield >> 4) & 0x1);

          // cta 1 executes arrive operation on cta 0 task empty mbarrier
          asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];\n" :: "r"(task_empty_mbar_addr & 0xFEFFFFFF) : "memory");

          // flip task empty parity
          bitfield ^= (0x1 << 3);

          // flip task empty phase when cycle through task pipe buffers
          if (!((bitfield >> 3) & 0x1)) {
            bitfield ^= (0x1 << 4);
          }
        }

        // wait on task full mbarrier
        const uint32_t task_full_mbar_addr = task_pipe_mbar_addr + (((bitfield >> 1) & 0x1) * 16);
        mbarrier_try_wait_cluster(task_full_mbar_addr, (bitfield >> 2) & 0x1);

        // load next task (smem -> rmem)
        const uint32_t task_buf_addr = __task_pipe_base_addr + (((bitfield >> 1) & 0x1) * sizeof(uint32_t));
        asm volatile("ld.shared::cta.u32 %0, [%1];\n" : "=r"(task_id) : "r"(task_buf_addr) : "memory");

        // flip task parity
        bitfield ^= (0x1 << 1);

        // flip task full phase when cycle through task pipe buffers
        if (!((bitfield >> 1) & 0x1)) {
          bitfield ^= (0x1 << 2);
        }

        // mark the task just read as pending forward of its cta 1 task empty signal
        bitfield |= (0x1 << 5);
      }
    } else if (warp_id == 3 && elect_thread()) {
      const uint32_t grid_n = g.T / CONFIG::S::BN;

      const uint64_t dQ_ticket_base_addr = static_cast<uint64_t>(__cvta_generic_to_global(g.dQ_ticket_ptr));
      const uint64_t dKV_ticket_base_addr = static_cast<uint64_t>(__cvta_generic_to_global(g.dKV_ticket_ptr));

      const uint32_t dKV_ticket_mbar_addr = __mbar_base_addr + CONFIG::dKV::TICKET_MBAR_OFFSET;

      const uint32_t store_pipe_addr = __smem_base_addr + CONFIG::_STORE_PIPE_OFFSET;
      const uint32_t dQ_store_pipe_mbar_addr = __mbar_base_addr + CONFIG::dQ::STORE_PIPE_MBAR_OFFSET;

      const uint32_t dQ_store_pipe_k_addr = __smem_base_addr + CONFIG::dQ::STORE_PIPE_K_OFFSET;
      const uint32_t dQ_store_pipe_k_full_mbar_addr = __mbar_base_addr + CONFIG::dQ::STORE_PIPE_K_FULL_MBAR_OFFSET;
      const uint32_t dQ_store_pipe_k_empty_mbar_addr = __mbar_base_addr + CONFIG::dQ::STORE_PIPE_K_EMPTY_MBAR_OFFSET;

      const uint32_t task_pipe_mbar_addr = __mbar_base_addr + CONFIG::TASK_PIPE_MBAR_OFFSET;

      uint64_t cache_policy;
      constexpr float fraction = 1.0f;
      asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, %1;\n" : "=l"(cache_policy) : "f"(fraction));

      for (uint32_t task_id = cluster_id; task_id < num_tasks;) {
        const task t = decode_task<CONFIG>(task_id, g.T, g.d_model);
        const uint32_t task_start_m = t.m_blk * CONFIG::TASK_HEIGHT;
        const uint32_t task_start_n = task_start_m / CONFIG::S::BN;

        uint32_t prefetched_ticket = ~0u;

        for (int iter_n = task_start_n; iter_n + 1 < grid_n; iter_n++) {
          const uint32_t offset_m = t.row + (iter_n * CONFIG::dQ::BM * 2) + (cta_rank * CONFIG::dQ::BM);

          // acquire dQ ticket
          const uint64_t ticket_addr = dQ_ticket_base_addr + ((((t.b * (g.d_model / CONFIG::D) + t.q_head) * grid_n * 2) + (iter_n * 2) + cta_rank) * CONFIG::TICKET_STRIDE * sizeof(uint32_t));
          const uint32_t expected_ticket = (g.epoch * ((iter_n >> 1) + 1)) + ((iter_n >> 1) - t.m_blk);
          uint32_t ticket = prefetched_ticket;
          prefetched_ticket = ~0u;
          if (ticket == expected_ticket) {
            // order the dQ ticket acquire operation before all subsequent memory operations
            asm volatile("fence.acquire.gpu;\n" ::: "memory");
          } else {
            do {
              asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];\n" : "=r"(ticket) : "l"(ticket_addr) : "memory");
              if (ticket != expected_ticket) __nanosleep(64);
            } while (ticket != expected_ticket);

            // order the dQ ticket acquire operation before all subsequent memory operations
            asm volatile("fence.acquire.gpu;\n" ::: "memory");
          }

          // order all prior generic proxy reads before all subsequent async proxy writes
          asm volatile("fence.proxy.async.global;\n" ::: "memory");

          #pragma unroll
          for (int iter_stage = 0; iter_stage < CONFIG::dQ::STORE_STAGES; iter_stage++) {
            #pragma unroll
            for (int iter_buf = 0; iter_buf < CONFIG::dQ::STORE_PIPE_DEPTH; iter_buf++) {
              // wait on dQ store full mbarrier
              const uint32_t dQ_store_full_mbar_addr = dQ_store_pipe_mbar_addr + (iter_buf * 16);
              mbarrier_try_wait(dQ_store_full_mbar_addr, bitfield & 0x1);

              // issue tma store (smem -> gmem)
              const uint32_t offset_n = (iter_buf * CONFIG::dQ::STORE_STAGES) + iter_stage;
              const uint32_t store_buf_addr = store_pipe_addr + (iter_buf * CONFIG::dQ::STORE_PIPE_BUFFER_SIZE);
              if ((iter_n >> 1) == t.m_blk) {
                asm volatile("cp.async.bulk.tensor.4d.global.shared::cta.bulk_group.L2::cache_hint [%0, {%1, %2, %3, %4}], [%5], %6;\n"
                            :: "l"((const void*)&g.dQ_tmap), "r"(0), "r"(offset_n), "r"(t.q_head), "r"(offset_m), "r"(store_buf_addr), "l"(cache_policy) : "memory");
              } else {
                asm volatile("cp.reduce.async.bulk.tensor.4d.global.shared::cta.add.bulk_group.L2::cache_hint [%0, {%1, %2, %3, %4}], [%5], %6;\n"
                            :: "l"((const void*)&g.dQ_tmap), "r"(0), "r"(offset_n), "r"(t.q_head), "r"(offset_m), "r"(store_buf_addr), "l"(cache_policy) : "memory");
              }

              // commit tma store
              asm volatile("cp.async.bulk.commit_group;\n");
            }

            // prefetch the next dQ ticket
            if (iter_stage + 1 == CONFIG::dQ::STORE_STAGES && iter_n + 2 < grid_n) {
              const uint64_t next_ticket_addr = dQ_ticket_base_addr + ((((t.b * (g.d_model / CONFIG::D) + t.q_head) * grid_n * 2) + ((iter_n + 1) * 2) + cta_rank) * CONFIG::TICKET_STRIDE * sizeof(uint32_t));
              asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];\n" : "=r"(prefetched_ticket) : "l"(next_ticket_addr) : "memory");
            }

            // guarantee tma store has finished reading store pipe buffer 0 smem
            asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory");

            // cta 0 / cta 1 execute arrive operation on cta 0 / cta 1 dQ store pipe buffer 0 empty mbarrier
            const uint32_t dQ_store_empty_mbar_addr_buf_0 = dQ_store_pipe_mbar_addr + 8;
            asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];\n" :: "r"(dQ_store_empty_mbar_addr_buf_0) : "memory");

            // guarantee tma store has finished reading store pipe buffer 1 smem
            asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");

            // cta 0 / cta 1 execute arrive operation on cta 0 / cta 1 dQ store pipe buffer 1 empty mbarrier
            const uint32_t dQ_store_empty_mbar_addr_buf_1 = dQ_store_pipe_mbar_addr + 24;
            asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];\n" :: "r"(dQ_store_empty_mbar_addr_buf_1) : "memory");

            // flip dQ store full phase when cycle through dQ store pipe buffers
            bitfield ^= 0x1;
          }

          // guarantee all prior tma stores have been executed
          asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");

          // order all prior async proxy writes before all subsequent generic proxy writes
          asm volatile("fence.proxy.async.global;\n" ::: "memory");

          // release ticket
          asm volatile("red.release.gpu.global.add.u32 [%0], %1;\n" :: "l"(ticket_addr), "n"(1u) : "memory");
        }

        {
          const uint32_t iter_n = grid_n - 1;
          const uint32_t offset_m = t.row + (iter_n * CONFIG::dQ::BM * 2) + (cta_rank * CONFIG::dQ::BM);

          // acquire dQ and dKV tickets
          const uint64_t dQ_ticket_addr = dQ_ticket_base_addr + ((((t.b * (g.d_model / CONFIG::D) + t.q_head) * grid_n * 2) + (iter_n * 2) + cta_rank) * CONFIG::TICKET_STRIDE * sizeof(uint32_t));
          const uint64_t dKV_ticket_addr = dKV_ticket_base_addr + (((t.b * (g.d_kv / CONFIG::D) + t.kv_head) * grid_n + (t.m_blk * 2) + cta_rank) * CONFIG::TICKET_STRIDE * sizeof(uint32_t));

          const uint32_t dQ_expected_ticket = (g.epoch * ((iter_n >> 1) + 1)) + ((iter_n >> 1) - t.m_blk);
          const uint32_t dKV_expected_ticket = (g.epoch * CONFIG::GQA_RATIO) + (t.q_head % CONFIG::GQA_RATIO);

          uint32_t dQ_ticket;
          uint32_t dKV_ticket;
          bool dKV_acquired = false;
          do {
            if constexpr (CONFIG::GQA_RATIO > 1) {
              if (!dKV_acquired) {
                asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];\n" : "=r"(dKV_ticket) : "l"(dKV_ticket_addr) : "memory");
              }
            }
            asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];\n" : "=r"(dQ_ticket) : "l"(dQ_ticket_addr) : "memory");

            if constexpr (CONFIG::GQA_RATIO > 1) {
              if (!dKV_acquired && dKV_ticket == dKV_expected_ticket) {
                dKV_acquired = true;

                // order the dKV ticket acquire operation before all subsequent memory operations
                asm volatile("fence.acquire.gpu;\n" ::: "memory");

                // cta 0 / cta 1 execute arrive operation on cta 0 / cta 1 dKV ticket acquire mbarrier
                const uint32_t dKV_ticket_acquire_mbar_addr = dKV_ticket_mbar_addr;
                asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];\n" :: "r"(dKV_ticket_acquire_mbar_addr) : "memory");
              }
            }

            if (dQ_ticket != dQ_expected_ticket) __nanosleep(64);
          } while (dQ_ticket != dQ_expected_ticket);

          // order the dQ ticket acquire operation before all subsequent memory operations
          asm volatile("fence.acquire.gpu;\n" ::: "memory");

          // order all prior generic proxy reads before all subsequent async proxy writes
          asm volatile("fence.proxy.async.global;\n" ::: "memory");

          #pragma unroll
          for (int iter_buf = 0; iter_buf < CONFIG::dQ::STORE_PIPE_DEPTH_K; iter_buf++) {
            // poll dKV ticket
            if constexpr (CONFIG::GQA_RATIO > 1) {
              if (!dKV_acquired) {
                asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];\n" : "=r"(dKV_ticket) : "l"(dKV_ticket_addr) : "memory");

                if (dKV_ticket == dKV_expected_ticket) {
                  dKV_acquired = true;

                  // order the dKV ticket acquire operation before all subsequent memory operations
                  asm volatile("fence.acquire.gpu;\n" ::: "memory");

                  // cta 0 / cta 1 execute arrive operation on cta 0 / cta 1 dKV ticket acquire mbarrier
                  const uint32_t dKV_ticket_acquire_mbar_addr = dKV_ticket_mbar_addr;
                  asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];\n" :: "r"(dKV_ticket_acquire_mbar_addr) : "memory");
                }
              }
            }

            // wait on dQ store full mbarrier
            const uint32_t dQ_store_full_mbar_addr = dQ_store_pipe_k_full_mbar_addr + (iter_buf * 8);
            mbarrier_try_wait(dQ_store_full_mbar_addr, (bitfield >> 3) & 0x1);

            // issue tma store (smem -> gmem)
            const uint32_t store_buf_addr = dQ_store_pipe_k_addr + (iter_buf * CONFIG::dQ::STORE_PIPE_K_BUFFER_SIZE);
            if ((iter_n >> 1) == t.m_blk) {
              asm volatile("cp.async.bulk.tensor.4d.global.shared::cta.bulk_group.L2::cache_hint [%0, {%1, %2, %3, %4}], [%5], %6;\n"
                          :: "l"((const void*)&g.dQ_tmap), "r"(0), "r"(iter_buf), "r"(t.q_head), "r"(offset_m), "r"(store_buf_addr), "l"(cache_policy) : "memory");
            } else {
              asm volatile("cp.reduce.async.bulk.tensor.4d.global.shared::cta.add.bulk_group.L2::cache_hint [%0, {%1, %2, %3, %4}], [%5], %6;\n"
                          :: "l"((const void*)&g.dQ_tmap), "r"(0), "r"(iter_buf), "r"(t.q_head), "r"(offset_m), "r"(store_buf_addr), "l"(cache_policy) : "memory");
            }

            // commit tma store
            asm volatile("cp.async.bulk.commit_group;\n");
          }

          // acquire dKV ticket
          if constexpr (CONFIG::GQA_RATIO > 1) {
            if (!dKV_acquired) {
              do {
                asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];\n" : "=r"(dKV_ticket) : "l"(dKV_ticket_addr) : "memory");
                if (dKV_ticket != dKV_expected_ticket) __nanosleep(64);
              } while (dKV_ticket != dKV_expected_ticket);

              // order the dKV ticket acquire operation before all subsequent memory operations
              asm volatile("fence.acquire.gpu;\n" ::: "memory");

              // cta 0 / cta 1 execute arrive operation on cta 0 / cta 1 dKV ticket acquire mbarrier
              const uint32_t dKV_ticket_acquire_mbar_addr = dKV_ticket_mbar_addr;
              asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];\n" :: "r"(dKV_ticket_acquire_mbar_addr) : "memory");
            }
          }

          // guarantee tma stores have finished reading k pipe buffer 0 smem
          asm volatile("cp.async.bulk.wait_group.read 2;\n" ::: "memory");

          // cta 0 / cta 1 execute arrive operation on cta 0 / cta 1 store empty mbarrier
          const uint32_t dQ_store_empty_mbar_addr_buf_0 = dQ_store_pipe_k_empty_mbar_addr;
          asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];\n" :: "r"(dQ_store_empty_mbar_addr_buf_0) : "memory");

          // guarantee tma stores have finished reading k pipe buffer 1 smem
          asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");

          // cta 0 / cta 1 execute arrive operation on cta 0 / cta 1 store empty mbarrier
          const uint32_t dQ_store_empty_mbar_addr_buf_1 = dQ_store_pipe_k_empty_mbar_addr + 8;
          asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];\n" :: "r"(dQ_store_empty_mbar_addr_buf_1) : "memory");

          // guarantee all prior tma stores have been executed
          asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");

          // order all prior async proxy writes before all subsequent generic proxy writes
          asm volatile("fence.proxy.async.global;\n" ::: "memory");

          // release dQ ticket
          asm volatile("red.release.gpu.global.add.u32 [%0], %1;\n" :: "l"(dQ_ticket_addr), "n"(1u) : "memory");

          if constexpr (CONFIG::GQA_RATIO > 1) {
            // wait on dKV ticket release mbarrier
            const uint32_t dKV_ticket_release_mbar_addr = dKV_ticket_mbar_addr + 8;
            mbarrier_try_wait(dKV_ticket_release_mbar_addr, (bitfield >> 4) & 0x1);

            // release dKV ticket
            asm volatile("red.release.gpu.global.add.u32 [%0], %1;\n" :: "l"(dKV_ticket_addr), "n"(1u) : "memory");

            // flip dKV ticket release phase
            bitfield ^= (0x1 << 4);
          }

          // flip dQ store k full phase
          bitfield ^= (0x1 << 3);
        }

        // wait on task full mbarrier
        const uint32_t task_full_mbar_addr = task_pipe_mbar_addr + (((bitfield >> 5) & 0x1) * 16);
        if (cta_rank == 0) {
          mbarrier_try_wait(task_full_mbar_addr, ((bitfield >> 6) & 0x1));
        } else {
          mbarrier_try_wait_cluster(task_full_mbar_addr, ((bitfield >> 6) & 0x1));
        }

        // load next task (smem -> rmem)
        const uint32_t task_buf_addr = __task_pipe_base_addr + (((bitfield >> 5) & 0x1) * sizeof(uint32_t));
        asm volatile("ld.shared::cta.u32 %0, [%1];\n" : "=r"(task_id) : "r"(task_buf_addr) : "memory");

        // cta 0 / cta 1 executes arrive operation on cta 0 / cta 1 task empty mbarrier
        const uint32_t task_empty_mbar_addr = task_full_mbar_addr + 8;
        asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];\n" :: "r"(task_empty_mbar_addr) : "memory");

        // flip task parity
        bitfield ^= (0x1 << 5);

        // flip task full phase when cycle through taks pipe buffers
        if (!((bitfield >> 5) & 0x1)) {
          bitfield ^= (0x1 << 6);
        }
      }
    }
  } else if (warpgroup_id == 1 || warpgroup_id == 2) {
    // request registers
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(184));

    uint32_t cluster_id;
    asm volatile("mov.u32 %0, %%clusterid.x;\n" : "=r"(cluster_id));

    uint32_t cta_rank;
    asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(cta_rank));

    uint32_t lane_id;
    asm volatile("mov.u32 %0, %%laneid;\n" : "=r"(lane_id));

    const uint32_t grid_n = g.T / CONFIG::S::BN;

    const uint32_t num_tasks = g.B * (g.d_model / CONFIG::D) * (g.T / CONFIG::TASK_HEIGHT);

    const uint64_t _lse_base_addr = static_cast<uint64_t>(__cvta_generic_to_global(g.lse_ptr));
    const uint64_t _delta_base_addr = static_cast<uint64_t>(__cvta_generic_to_global(g.delta_ptr));

    const uint32_t softmax_warpgroup_id = warpgroup_id - 1;
    const uint32_t softmax_warp_id = warp_id % 4;
    const uint32_t softmax_lane_id = (softmax_warp_id * WARP_SIZE) + lane_id;

    const uint32_t s_pipe_addr = __tmem_base_addr + CONFIG::S::S_PIPE_OFFSET + (softmax_warpgroup_id * (CONFIG::S::S_PIPE_BUFFER_WIDTH >> 1)) + (((cta_rank * 128) + (softmax_warp_id * 32)) << 16);
    const uint32_t p_pipe_addr = __tmem_base_addr + CONFIG::P::P_PIPE_OFFSET + (softmax_warpgroup_id * (CONFIG::P::P_PIPE_BUFFER_WIDTH >> 1)) + (((cta_rank * 128) + (softmax_warp_id * 32)) << 16);
    const uint32_t lse_pipe_addr = __smem_base_addr + CONFIG::P::LSE_PIPE_OFFSET + (softmax_warpgroup_id * (CONFIG::P::LSE_PIPE_BUFFER_SIZE >> 1));

    const uint32_t s_pipe_mbar_addr = __mbar_base_addr + CONFIG::S::S_PIPE_MBAR_OFFSET;
    const uint32_t p_pipe_mbar_addr = __mbar_base_addr + CONFIG::P::P_PIPE_MBAR_OFFSET;
    const uint32_t lse_pipe_mbar_addr = __mbar_base_addr + CONFIG::P::LSE_PIPE_MBAR_OFFSET;

    const uint32_t dP_pipe_addr = __tmem_base_addr + CONFIG::dP::dP_PIPE_OFFSET + (softmax_warpgroup_id * (CONFIG::dP::dP_PIPE_BUFFER_WIDTH >> 1)) + (((cta_rank * 128) + (softmax_warp_id * 32)) << 16);
    const uint32_t dS_pipe_addr = __tmem_base_addr + CONFIG::dS::dS_PIPE_OFFSET + (softmax_warpgroup_id * (CONFIG::dS::dS_PIPE_BUFFER_WIDTH >> 1)) + (((cta_rank * 128) + (softmax_warp_id * 32)) << 16);
    const uint32_t delta_pipe_addr = __smem_base_addr + CONFIG::dS::DELTA_PIPE_OFFSET + (softmax_warpgroup_id * (CONFIG::dS::DELTA_PIPE_BUFFER_SIZE >> 1));

    const uint32_t dP_pipe_mbar_addr = __mbar_base_addr + CONFIG::dP::dP_PIPE_MBAR_OFFSET;
    const uint32_t dS_pipe_mbar_addr = __mbar_base_addr + CONFIG::dS::dS_PIPE_MBAR_OFFSET;
    const uint32_t delta_pipe_mbar_addr = __mbar_base_addr + CONFIG::dS::DELTA_PIPE_MBAR_OFFSET;

    const uint32_t dS_pipe_addr_dQ = __smem_base_addr + CONFIG::dQ::dS_PIPE_OFFSET;
    const uint32_t dS_pipe_mbar_addr_dQ = __mbar_base_addr + CONFIG::dQ::dS_PIPE_MBAR_OFFSET;

    const uint32_t dS_stage_addr = __smem_base_addr + CONFIG::dQ::dS_STAGE_OFFSET;
    const uint32_t dS_relay_mbar_addr = __mbar_base_addr + CONFIG::dQ::dS_RELAY_MBAR_OFFSET;

    const uint32_t task_pipe_mbar_addr = __mbar_base_addr + CONFIG::TASK_PIPE_MBAR_OFFSET;

    uint32_t bitfield = 0xFFFF0000;

    for (uint32_t task_id = cluster_id; task_id < num_tasks;) {
      const task t = decode_task<CONFIG>(task_id, g.T, g.d_model);
      const uint32_t task_start_m = t.m_blk * CONFIG::TASK_HEIGHT;
      const uint32_t task_start_n = task_start_m / CONFIG::S::BN;

      const uint64_t lse_base_addr = _lse_base_addr + (((t.b * (g.d_model / CONFIG::D)) + t.q_head) * g.T) * sizeof(float);
      const uint64_t delta_base_addr = _delta_base_addr + (((t.b * (g.d_model / CONFIG::D)) + t.q_head) * g.T) * sizeof(float);

      // load lse + delta for first s.t / dP.t tile (gmem -> smem)
      if (softmax_warpgroup_id == 0 && softmax_warp_id == 0 && elect_thread()) {
        // create cache policy
        uint64_t cache_policy;
        constexpr float fraction = 1.0f;
        asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, %1;\n" : "=l"(cache_policy) : "f"(fraction));

        // wait on lse drain mbarrier
        const uint32_t lse_drain_mbar_addr = lse_pipe_mbar_addr + (((bitfield >> 3) & 0x1) * 16) + 8;
        mbarrier_try_wait(lse_drain_mbar_addr, (bitfield >> 16) & 0x1);

        // cta 0 / cta 1 executes arrive / expect-tx operation on cta 0 / cta 1 lse load mbarrier
        const uint32_t lse_load_mbar_addr = lse_drain_mbar_addr - 8;
        asm volatile("mbarrier.arrive.expect_tx.relaxed.cta.shared::cta.b64 _, [%0], %1;\n"
                    :: "r"(lse_load_mbar_addr), "n"(CONFIG::P::LSE_PIPE_BUFFER_SIZE) : "memory");

        // issue lse cp.async.bulk
        const uint32_t lse_buf_addr = lse_pipe_addr + (((bitfield >> 3) & 0x1) * CONFIG::P::LSE_PIPE_BUFFER_SIZE);
        const uint64_t lse_addr = lse_base_addr + (task_start_n * CONFIG::P::LSE_PIPE_BUFFER_SIZE);
        asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
                    :: "r"(lse_buf_addr), "l"(lse_addr), "n"(CONFIG::P::LSE_PIPE_BUFFER_SIZE), "r"(lse_load_mbar_addr), "l"(cache_policy) : "memory");

        // wait on delta drain mbarrier
        const uint32_t delta_drain_mbar_addr = delta_pipe_mbar_addr + (((bitfield >> 3) & 0x1) * 16) + 8;
        mbarrier_try_wait(delta_drain_mbar_addr, (bitfield >> 16) & 0x1);

        // cta 0 / cta 1 executes arrive / expect-tx operation on cta 0 / cta 1 delta load mbarrier
        const uint32_t delta_load_mbar_addr = delta_drain_mbar_addr - 8;
        asm volatile("mbarrier.arrive.expect_tx.relaxed.cta.shared::cta.b64 _, [%0], %1;\n"
                    :: "r"(delta_load_mbar_addr), "n"(CONFIG::dS::DELTA_PIPE_BUFFER_SIZE) : "memory");

        // issue delta cp.async.bulk
        const uint32_t delta_buf_addr = delta_pipe_addr + (((bitfield >> 3) & 0x1) * CONFIG::dS::DELTA_PIPE_BUFFER_SIZE);
        const uint64_t delta_addr = delta_base_addr + (task_start_n * CONFIG::dS::DELTA_PIPE_BUFFER_SIZE);
        asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
                    :: "r"(delta_buf_addr), "l"(delta_addr), "n"(CONFIG::dS::DELTA_PIPE_BUFFER_SIZE), "r"(delta_load_mbar_addr), "l"(cache_policy) : "memory");

        // flip lse + delta drain phase when cycle through lse + delta pipe buffers
        bitfield ^= (0x1 << 3);
        if (!((bitfield >> 3) & 0x1)) {
          bitfield ^= (0x1 << 16);
        }
      }

      // unroll first s.t / dP.t tile
      {
        // prefetch lse + delta for next s.t / dP.t tile (gmem -> smem)
        if (softmax_warpgroup_id == 0 && softmax_warp_id == 0 && elect_thread()) {
          // create cache policy
          uint64_t cache_policy;
          constexpr float fraction = 1.0f;
          asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, %1;\n" : "=l"(cache_policy) : "f"(fraction));

          // wait on lse drain mbarrier
          const uint32_t lse_drain_mbar_addr = lse_pipe_mbar_addr + (((bitfield >> 3) & 0x1) * 16) + 8;
          mbarrier_try_wait(lse_drain_mbar_addr, (bitfield >> 16) & 0x1);

          // cta 0 / cta 1 executes arrive / expect-tx operation on cta 0 / cta 1 lse load mbarrier
          const uint32_t lse_load_mbar_addr = lse_drain_mbar_addr - 8;
          asm volatile("mbarrier.arrive.expect_tx.relaxed.cta.shared::cta.b64 _, [%0], %1;\n"
                      :: "r"(lse_load_mbar_addr), "n"(CONFIG::P::LSE_PIPE_BUFFER_SIZE) : "memory");

          // issue lse cp.async.bulk
          const uint32_t lse_buf_addr = lse_pipe_addr + (((bitfield >> 3) & 0x1) * CONFIG::P::LSE_PIPE_BUFFER_SIZE);
          const uint64_t lse_addr = lse_base_addr + ((task_start_n + 1) * CONFIG::P::LSE_PIPE_BUFFER_SIZE);
          asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
                      :: "r"(lse_buf_addr), "l"(lse_addr), "n"(CONFIG::P::LSE_PIPE_BUFFER_SIZE), "r"(lse_load_mbar_addr), "l"(cache_policy) : "memory");

          // wait on delta drain mbarrier
          const uint32_t delta_drain_mbar_addr = delta_pipe_mbar_addr + (((bitfield >> 3) & 0x1) * 16) + 8;
          mbarrier_try_wait(delta_drain_mbar_addr, (bitfield >> 16) & 0x1);

          // cta 0 / cta 1 executes arrive / expect-tx operation on cta 0 / cta 1 delta load mbarrier
          const uint32_t delta_load_mbar_addr = delta_drain_mbar_addr - 8;
          asm volatile("mbarrier.arrive.expect_tx.relaxed.cta.shared::cta.b64 _, [%0], %1;\n"
                      :: "r"(delta_load_mbar_addr), "n"(CONFIG::dS::DELTA_PIPE_BUFFER_SIZE) : "memory");

          // issue delta cp.async.bulk
          const uint32_t delta_buf_addr = delta_pipe_addr + (((bitfield >> 3) & 0x1) * CONFIG::dS::DELTA_PIPE_BUFFER_SIZE);
          const uint64_t delta_addr = delta_base_addr + ((task_start_n + 1) * CONFIG::dS::DELTA_PIPE_BUFFER_SIZE);
          asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
                      :: "r"(delta_buf_addr), "l"(delta_addr), "n"(CONFIG::dS::DELTA_PIPE_BUFFER_SIZE), "r"(delta_load_mbar_addr), "l"(cache_policy) : "memory");

          // flip lse + delta drain phase when cycle through lse + delta pipe buffers
          bitfield ^= (0x1 << 3);
          if (!((bitfield >> 3) & 0x1)) {
            bitfield ^= (0x1 << 16);
          }
        }

        // first s.t tile
        float s[CONFIG::S::BN >> 1] = {0};
        {
          uint32_t p_bf16[CONFIG::S::BN >> 2] = {0};
          if (cta_rank == 0) {
            // wait on lse load mbarrier
            const uint32_t lse_load_mbar_addr = lse_pipe_mbar_addr + (((bitfield >> 4) & 0x1) * 16);
            mbarrier_try_wait(lse_load_mbar_addr, (bitfield >> 5) & 0x1);

            // compute p.t
            if (softmax_warpgroup_id == 0) {
              if (softmax_warp_id == 0) {
                // load lse (smem -> rmem)
                float lse[CONFIG::S::BN >> 1];
                const uint32_t lse_buf_addr = lse_pipe_addr + (((bitfield >> 4) & 0x1) * CONFIG::P::LSE_PIPE_BUFFER_SIZE);
                #pragma unroll
                for (int i = 0; i < CONFIG::S::BN >> 1; i += 4) {
                  const uint32_t lse_addr = lse_buf_addr + (i * sizeof(float));
                  asm volatile("ld.shared::cta.v4.b32 {%0, %1, %2, %3}, [%4];\n"
                              : "=f"(lse[i]), "=f"(lse[i+1]), "=f"(lse[i+2]), "=f"(lse[i+3]) : "r"(lse_addr) : "memory");
                }

                // wait on s.t compute mbarrier
                const uint32_t s_compute_mbar_addr = s_pipe_mbar_addr;
                mbarrier_try_wait(s_compute_mbar_addr, bitfield & 0x1);

                // guarantee all subsequent tcgen05.ld operations are ordered after all prior tcgen05.mma operations
                asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

                // load s.t (tmem -> rmem)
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

                // guarantee all prior tcgen05.ld operations are ordered before all subsequent tcgen05.st operations
                asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");

                // guarantee all prior tcgen05.ld operations have been executed by the other softmax wg
                asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(CONFIG::P::P_WARPGROUP_BARRIER), "r"(2 * WARPGROUP_SIZE));

                // guarantee all subsequent tcgen05.st operations are ordered after all prior tcgen05.ld operations
                asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

                // cta 0 and cta 1 execute arrive operation on cta 0 s.t drain mbarrier
                if (elect_thread()) {
                  const uint32_t s_drain_mbar_addr = (s_compute_mbar_addr + 8) & 0xFEFFFFFF;
                  asm volatile("mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [%0];\n" :: "r"(s_drain_mbar_addr) : "memory");
                }

                // scale + shift exponents + subtract lse
                #pragma unroll
                for (int i = 0; i < CONFIG::S::BN >> 1; i += 2) {
                  fma2(s[i], s[i+1], s[i], s[i+1], CONFIG::P::LAMBDA, CONFIG::P::LAMBDA, lse[i], lse[i+1]);
                }

                // exponentiate
                #pragma unroll
                for (int i = 0; i < CONFIG::S::BN >> 1; i++) {
                  s[i] = ex2_mufu(s[i]);
                }

                // apply causal mask
                #pragma unroll
                for (int i = 0; i < CONFIG::S::BN >> 2; i++) {
                  if (i < softmax_lane_id) {
                    s[i] = 0.0f;
                  }
                }

                // f32 -> bf16
                #pragma unroll
                for (int i = 0; i < CONFIG::S::BN >> 2; i++) {
                  nv_bfloat162 packed = __float22bfloat162_rn({s[i*2], s[i*2+1]});
                  p_bf16[i] = *reinterpret_cast<uint32_t*>(&packed);
                }
              } else if (softmax_warp_id == 1) {
                // load lse (smem -> rmem)
                float lse[CONFIG::S::BN >> 2];
                const uint32_t lse_buf_addr = lse_pipe_addr + (((bitfield >> 4) & 0x1) * CONFIG::P::LSE_PIPE_BUFFER_SIZE) + (CONFIG::P::LSE_PIPE_BUFFER_SIZE >> 2);
                #pragma unroll
                for (int i = 0; i < CONFIG::S::BN >> 2; i += 4) {
                  const uint32_t lse_addr = lse_buf_addr + (i * sizeof(float));
                  asm volatile("ld.shared::cta.v4.b32 {%0, %1, %2, %3}, [%4];\n"
                              : "=f"(lse[i]), "=f"(lse[i+1]), "=f"(lse[i+2]), "=f"(lse[i+3]) : "r"(lse_addr) : "memory");
                }

                // wait on s.t compute mbarrier
                const uint32_t s_compute_mbar_addr = s_pipe_mbar_addr;
                mbarrier_try_wait(s_compute_mbar_addr, bitfield & 0x1);

                // guarantee all subsequent tcgen05.ld operations are ordered after all prior tcgen05.mma operations
                asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

                // load s.t (tmem -> rmem)
                const uint32_t offset = CONFIG::S::BN >> 2;
                asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];\n"
                            : "=f"(s[32]),   "=f"(s[33]),   "=f"(s[34]),   "=f"(s[35]),
                              "=f"(s[36]),   "=f"(s[37]),   "=f"(s[38]),   "=f"(s[39]),
                              "=f"(s[40]),   "=f"(s[41]),   "=f"(s[42]),   "=f"(s[43]),
                              "=f"(s[44]),   "=f"(s[45]),   "=f"(s[46]),   "=f"(s[47]),
                              "=f"(s[48]),   "=f"(s[49]),   "=f"(s[50]),   "=f"(s[51]),
                              "=f"(s[52]),   "=f"(s[53]),   "=f"(s[54]),   "=f"(s[55]),
                              "=f"(s[56]),   "=f"(s[57]),   "=f"(s[58]),   "=f"(s[59]),
                              "=f"(s[60]),   "=f"(s[61]),   "=f"(s[62]),   "=f"(s[63])
                            : "r"(s_pipe_addr + offset));

                // guarantee tcgen05.ld operations have been executed
                asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");

                // guarantee all prior tcgen05.ld operations are ordered before all subsequent tcgen05.st operations
                asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");

                // guarantee all prior tcgen05.ld operations have been executed by the other softmax wg
                asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(CONFIG::P::P_WARPGROUP_BARRIER), "r"(2 * WARPGROUP_SIZE));

                // guarantee all subsequent tcgen05.st operations are ordered after all prior tcgen05.ld operations
                asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

                // scale + shift exponents + subtract lse
                #pragma unroll
                for (int i = 0; i < CONFIG::S::BN >> 2; i += 2) {
                  fma2(s[offset + i], s[offset + i+1], s[offset + i], s[offset + i+1], CONFIG::P::LAMBDA, CONFIG::P::LAMBDA, lse[i], lse[i+1]);
                }

                // exponentiate
                #pragma unroll
                for (int i = 0; i < CONFIG::S::BN >> 2; i++) {
                  s[offset + i] = ex2_mufu(s[offset + i]);
                }

                // apply causal mask
                #pragma unroll
                for (int i = 0; i < CONFIG::S::BN >> 2; i++) {
                  if (offset + i < softmax_lane_id) {
                    s[offset + i] = 0.0f;
                  }
                }

                // f32 -> bf16
                #pragma unroll
                for (int i = 0; i < CONFIG::S::BN >> 3; i++) {
                  nv_bfloat162 packed = __float22bfloat162_rn({s[offset + i*2], s[offset + i*2+1]});
                  p_bf16[(offset >> 1) + i] = *reinterpret_cast<uint32_t*>(&packed);
                }
              } else {
                // wait on s.t compute mbarrier
                const uint32_t s_compute_mbar_addr = s_pipe_mbar_addr;
                mbarrier_try_wait(s_compute_mbar_addr, bitfield & 0x1);

                // guarantee all subsequent tcgen05.st operations are ordered after all prior tcgen05.mma operations
                asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

                // guarantee all prior tcgen05.ld operations have been executed by the other softmax wg
                asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(CONFIG::P::P_WARPGROUP_BARRIER), "r"(2 * WARPGROUP_SIZE));
              }
            } else {
              if (softmax_warp_id == 0 || softmax_warp_id == 1) {
                // load lse (smem -> rmem)
                float lse[CONFIG::S::BN >> 1];
                const uint32_t lse_buf_addr = lse_pipe_addr + (((bitfield >> 4) & 0x1) * CONFIG::P::LSE_PIPE_BUFFER_SIZE);
                #pragma unroll
                for (int i = 0; i < CONFIG::S::BN >> 1; i += 4) {
                  const uint32_t lse_addr = lse_buf_addr + (i * sizeof(float));
                  asm volatile("ld.shared::cta.v4.b32 {%0, %1, %2, %3}, [%4];\n"
                              : "=f"(lse[i]), "=f"(lse[i+1]), "=f"(lse[i+2]), "=f"(lse[i+3]) : "r"(lse_addr) : "memory");
                }

                // wait on s.t compute mbarrier
                const uint32_t s_compute_mbar_addr = s_pipe_mbar_addr;
                mbarrier_try_wait(s_compute_mbar_addr, bitfield & 0x1);

                // guarantee all subsequent tcgen05.ld operations are ordered after all prior tcgen05.mma operations
                asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

                // load s.t (tmem -> rmem)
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

                // guarantee all prior tcgen05.ld operations are ordered before all subsequent tcgen05.st operations
                asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");

                // guarantee all prior tcgen05.ld operations have been executed by the other softmax wg
                asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(CONFIG::P::P_WARPGROUP_BARRIER), "r"(2 * WARPGROUP_SIZE));

                // guarantee all subsequent tcgen05.st operations are ordered after all prior tcgen05.ld operations
                asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

                // scale + shift exponents + subtract lse
                #pragma unroll
                for (int i = 0; i < CONFIG::S::BN >> 1; i += 2) {
                  fma2(s[i], s[i+1], s[i], s[i+1], CONFIG::P::LAMBDA, CONFIG::P::LAMBDA, lse[i], lse[i+1]);
                }

                // exponentiate
                #pragma unroll
                for (int i = 0; i < CONFIG::S::BN >> 1; i++) {
                  s[i] = ex2_mufu(s[i]);
                }

                // f32 -> bf16
                #pragma unroll
                for (int i = 0; i < CONFIG::S::BN >> 2; i++) {
                  nv_bfloat162 packed = __float22bfloat162_rn({s[i*2], s[i*2+1]});
                  p_bf16[i] = *reinterpret_cast<uint32_t*>(&packed);
                }
              } else if (softmax_warp_id == 2) {
                // load lse (smem -> rmem)
                float lse[CONFIG::S::BN >> 1];
                const uint32_t lse_buf_addr = lse_pipe_addr + (((bitfield >> 4) & 0x1) * CONFIG::P::LSE_PIPE_BUFFER_SIZE);
                #pragma unroll
                for (int i = 0; i < CONFIG::S::BN >> 1; i += 4) {
                  const uint32_t lse_addr = lse_buf_addr + (i * sizeof(float));
                  asm volatile("ld.shared::cta.v4.b32 {%0, %1, %2, %3}, [%4];\n"
                              : "=f"(lse[i]), "=f"(lse[i+1]), "=f"(lse[i+2]), "=f"(lse[i+3]) : "r"(lse_addr) : "memory");
                }

                // wait on s.t compute mbarrier
                const uint32_t s_compute_mbar_addr = s_pipe_mbar_addr;
                mbarrier_try_wait(s_compute_mbar_addr, bitfield & 0x1);

                // guarantee all subsequent tcgen05.ld operations are ordered after all prior tcgen05.mma operations
                asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

                // load s.t (tmem -> rmem)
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

                // guarantee all prior tcgen05.ld operations are ordered before all subsequent tcgen05.st operations
                asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");

                // guarantee all prior tcgen05.ld operations have been executed by the other softmax wg
                asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(CONFIG::P::P_WARPGROUP_BARRIER), "r"(2 * WARPGROUP_SIZE));

                // guarantee all subsequent tcgen05.st operations are ordered after all prior tcgen05.ld operations
                asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

                // scale + shift exponents + subtract lse
                #pragma unroll
                for (int i = 0; i < CONFIG::S::BN >> 1; i += 2) {
                  fma2(s[i], s[i+1], s[i], s[i+1], CONFIG::P::LAMBDA, CONFIG::P::LAMBDA, lse[i], lse[i+1]);
                }

                // exponentiate
                #pragma unroll
                for (int i = 0; i < CONFIG::S::BN >> 1; i++) {
                  s[i] = ex2_mufu(s[i]);
                }

                // apply causal mask
                #pragma unroll
                for (int i = 0; i < CONFIG::S::BN >> 2; i++) {
                  if ((CONFIG::S::BN >> 1) + i < softmax_lane_id) {
                    s[i] = 0.0f;
                  }
                }

                // f32 -> bf16
                #pragma unroll
                for (int i = 0; i < CONFIG::S::BN >> 2; i++) {
                  nv_bfloat162 packed = __float22bfloat162_rn({s[i*2], s[i*2+1]});
                  p_bf16[i] = *reinterpret_cast<uint32_t*>(&packed);
                }
              } else {
                // load lse (smem -> rmem)
                float lse[CONFIG::S::BN >> 2];
                const uint32_t lse_buf_addr = lse_pipe_addr + (((bitfield >> 4) & 0x1) * CONFIG::P::LSE_PIPE_BUFFER_SIZE) + (CONFIG::P::LSE_PIPE_BUFFER_SIZE >> 2);
                #pragma unroll
                for (int i = 0; i < CONFIG::S::BN >> 2; i += 4) {
                  const uint32_t lse_addr = lse_buf_addr + (i * sizeof(float));
                  asm volatile("ld.shared::cta.v4.b32 {%0, %1, %2, %3}, [%4];\n"
                              : "=f"(lse[i]), "=f"(lse[i+1]), "=f"(lse[i+2]), "=f"(lse[i+3]) : "r"(lse_addr) : "memory");
                }

                // wait on s.t compute mbarrier
                const uint32_t s_compute_mbar_addr = s_pipe_mbar_addr;
                mbarrier_try_wait(s_compute_mbar_addr, bitfield & 0x1);

                // guarantee all subsequent tcgen05.ld operations are ordered after all prior tcgen05.mma operations
                asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

                // load s.t (tmem -> rmem)
                const uint32_t offset = CONFIG::S::BN >> 2;
                asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];\n"
                            : "=f"(s[32]),   "=f"(s[33]),   "=f"(s[34]),   "=f"(s[35]),
                              "=f"(s[36]),   "=f"(s[37]),   "=f"(s[38]),   "=f"(s[39]),
                              "=f"(s[40]),   "=f"(s[41]),   "=f"(s[42]),   "=f"(s[43]),
                              "=f"(s[44]),   "=f"(s[45]),   "=f"(s[46]),   "=f"(s[47]),
                              "=f"(s[48]),   "=f"(s[49]),   "=f"(s[50]),   "=f"(s[51]),
                              "=f"(s[52]),   "=f"(s[53]),   "=f"(s[54]),   "=f"(s[55]),
                              "=f"(s[56]),   "=f"(s[57]),   "=f"(s[58]),   "=f"(s[59]),
                              "=f"(s[60]),   "=f"(s[61]),   "=f"(s[62]),   "=f"(s[63])
                            : "r"(s_pipe_addr + offset));

                // guarantee tcgen05.ld operations have been executed
                asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");

                // guarantee all prior tcgen05.ld operations are ordered before all subsequent tcgen05.st operations
                asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");

                // guarantee all prior tcgen05.ld operations have been executed by the other softmax wg
                asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(CONFIG::P::P_WARPGROUP_BARRIER), "r"(2 * WARPGROUP_SIZE));

                // guarantee all subsequent tcgen05.st operations are ordered after all prior tcgen05.ld operations
                asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

                // scale + shift exponents + subtract lse
                #pragma unroll
                for (int i = 0; i < CONFIG::S::BN >> 2; i += 2) {
                  fma2(s[offset + i], s[offset + i+1], s[offset + i], s[offset + i+1], CONFIG::P::LAMBDA, CONFIG::P::LAMBDA, lse[i], lse[i+1]);
                }

                // exponentiate
                #pragma unroll
                for (int i = 0; i < CONFIG::S::BN >> 2; i++) {
                  s[offset + i] = ex2_mufu(s[offset + i]);
                }

                // apply causal mask
                #pragma unroll
                for (int i = 0; i < CONFIG::S::BN >> 2; i++) {
                  if ((CONFIG::S::BN >> 1) + offset + i < softmax_lane_id) {
                    s[offset + i] = 0.0f;
                  }
                }

                // f32 -> bf16
                #pragma unroll
                for (int i = 0; i < CONFIG::S::BN >> 3; i++) {
                  nv_bfloat162 packed = __float22bfloat162_rn({s[offset + i*2], s[offset + i*2+1]});
                  p_bf16[(offset >> 1) + i] = *reinterpret_cast<uint32_t*>(&packed);
                }
              }
            }
          } else {
            // wait on lse load mbarrier
            const uint32_t lse_load_mbar_addr = lse_pipe_mbar_addr + (((bitfield >> 4) & 0x1) * 16);
            mbarrier_try_wait(lse_load_mbar_addr, (bitfield >> 5) & 0x1);

            // wait on s.t compute mbarrier
            const uint32_t s_compute_mbar_addr = s_pipe_mbar_addr;
            mbarrier_try_wait(s_compute_mbar_addr, bitfield & 0x1);

            // guarantee all subsequent tcgen05.st operations are ordered after all prior tcgen05.mma operations
            asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

            // cta 0 and cta 1 execute arrive operation on cta 0 s.t drain mbarrier
            if (softmax_warpgroup_id == 0 && softmax_warp_id == 0 && elect_thread()) {
              const uint32_t s_drain_mbar_addr = (s_compute_mbar_addr + 8) & 0xFEFFFFFF;
              asm volatile("mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [%0];\n" :: "r"(s_drain_mbar_addr) : "memory");
            }
          }

          // store p.t (rmem -> tmem)
          asm volatile("tcgen05.st.sync.aligned.32x32b.x32.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32};\n"
                      :: "r"(p_pipe_addr),
                         "r"(p_bf16[0]),  "r"(p_bf16[1]),  "r"(p_bf16[2]),  "r"(p_bf16[3]),
                         "r"(p_bf16[4]),  "r"(p_bf16[5]),  "r"(p_bf16[6]),  "r"(p_bf16[7]),
                         "r"(p_bf16[8]),  "r"(p_bf16[9]),  "r"(p_bf16[10]), "r"(p_bf16[11]),
                         "r"(p_bf16[12]), "r"(p_bf16[13]), "r"(p_bf16[14]), "r"(p_bf16[15]),
                         "r"(p_bf16[16]), "r"(p_bf16[17]), "r"(p_bf16[18]), "r"(p_bf16[19]),
                         "r"(p_bf16[20]), "r"(p_bf16[21]), "r"(p_bf16[22]), "r"(p_bf16[23]),
                         "r"(p_bf16[24]), "r"(p_bf16[25]), "r"(p_bf16[26]), "r"(p_bf16[27]),
                         "r"(p_bf16[28]), "r"(p_bf16[29]), "r"(p_bf16[30]), "r"(p_bf16[31]));

          // guarantee tcgen05.st operations have been executed
          asm volatile("tcgen05.wait::st.sync.aligned;\n" ::: "memory");

          // guarantee all prior tcgen05.st operations are ordered before all subsequent tcgen05.mma operations
          asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");

          // cta 0 and cta 1 execute arrive operation on cta 0 p.t softmax mbarrier
          if (elect_thread()) {
            const uint32_t p_softmax_mbar_addr = p_pipe_mbar_addr & 0xFEFFFFFF;
            asm volatile("mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [%0];\n" :: "r"(p_softmax_mbar_addr) : "memory");
          }
        }

        // first dP.t tile
        {
          uint32_t dS_bf16[CONFIG::dP::BN >> 2] = {0};
          if (cta_rank == 0) {
            if (softmax_warpgroup_id == 0) {
              if (softmax_warp_id == 0) {
                // multiply p.t by softmax scale
                #pragma unroll
                for (int i = 0; i < CONFIG::S::BN >> 1; i += 2) {
                  mul2(s[i], s[i+1], s[i], s[i+1], CONFIG::dS::LAMBDA, CONFIG::dS::LAMBDA);
                }

                // wait on dP.t compute mbarrier
                const uint32_t dP_compute_mbar_addr = dP_pipe_mbar_addr;
                mbarrier_try_wait(dP_compute_mbar_addr, (bitfield >> 1) & 0x1);

                // guarantee all subsequent tcgen05.ld operations are ordered after all prior tcgen05.mma operations
                asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

                // load dP.t (tmem -> rmem)
                float dP[CONFIG::dP::BN >> 1];
                asm volatile("tcgen05.ld.sync.aligned.32x32b.x64.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, [%64];\n"
                            : "=f"(dP[0]),    "=f"(dP[1]),    "=f"(dP[2]),    "=f"(dP[3]),
                              "=f"(dP[4]),    "=f"(dP[5]),    "=f"(dP[6]),    "=f"(dP[7]),
                              "=f"(dP[8]),    "=f"(dP[9]),    "=f"(dP[10]),   "=f"(dP[11]),
                              "=f"(dP[12]),   "=f"(dP[13]),   "=f"(dP[14]),   "=f"(dP[15]),
                              "=f"(dP[16]),   "=f"(dP[17]),   "=f"(dP[18]),   "=f"(dP[19]),
                              "=f"(dP[20]),   "=f"(dP[21]),   "=f"(dP[22]),   "=f"(dP[23]),
                              "=f"(dP[24]),   "=f"(dP[25]),   "=f"(dP[26]),   "=f"(dP[27]),
                              "=f"(dP[28]),   "=f"(dP[29]),   "=f"(dP[30]),   "=f"(dP[31]),
                              "=f"(dP[32]),   "=f"(dP[33]),   "=f"(dP[34]),   "=f"(dP[35]),
                              "=f"(dP[36]),   "=f"(dP[37]),   "=f"(dP[38]),   "=f"(dP[39]),
                              "=f"(dP[40]),   "=f"(dP[41]),   "=f"(dP[42]),   "=f"(dP[43]),
                              "=f"(dP[44]),   "=f"(dP[45]),   "=f"(dP[46]),   "=f"(dP[47]),
                              "=f"(dP[48]),   "=f"(dP[49]),   "=f"(dP[50]),   "=f"(dP[51]),
                              "=f"(dP[52]),   "=f"(dP[53]),   "=f"(dP[54]),   "=f"(dP[55]),
                              "=f"(dP[56]),   "=f"(dP[57]),   "=f"(dP[58]),   "=f"(dP[59]),
                              "=f"(dP[60]),   "=f"(dP[61]),   "=f"(dP[62]),   "=f"(dP[63])
                            : "r"(dP_pipe_addr));

                // guarantee tcgen05.ld operations have been executed
                asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");

                // guarantee all prior tcgen05.ld operations are ordered before all subsequent tcgen05.st operations
                asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");

                // guarantee all prior tcgen05.ld operations have been executed by the other softmax wg
                asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(CONFIG::dS::dS_WARPGROUP_BARRIER), "r"(2 * WARPGROUP_SIZE));

                // guarantee all subsequent tcgen05.st operations are ordered after all prior tcgen05.ld operations
                asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

                // wait on delta load mbarrier
                const uint32_t delta_load_mbar_addr = delta_pipe_mbar_addr + (((bitfield >> 4) & 0x1) * 16);
                mbarrier_try_wait(delta_load_mbar_addr, (bitfield >> 5) & 0x1);

                // compute dS.t
                #pragma unroll
                for (int iter_stage = 0; iter_stage < CONFIG::dS::STAGES; iter_stage++) {
                  const uint32_t stage_offset = iter_stage * CONFIG::dS::STAGE_K;

                  // load delta (smem -> rmem)
                  float delta[CONFIG::dS::STAGE_K];
                  const uint32_t delta_buf_addr = delta_pipe_addr + (((bitfield >> 4) & 0x1) * CONFIG::dS::DELTA_PIPE_BUFFER_SIZE);
                  #pragma unroll
                  for (int i = 0; i < CONFIG::dS::STAGE_K; i += 4) {
                    const uint32_t delta_addr = delta_buf_addr + ((stage_offset + i) * sizeof(float));
                    asm volatile("ld.shared::cta.v4.b32 {%0, %1, %2, %3}, [%4];\n"
                                : "=f"(delta[i]), "=f"(delta[i+1]), "=f"(delta[i+2]), "=f"(delta[i+3]) : "r"(delta_addr) : "memory");
                  }
                  // subtract delta
                  #pragma unroll
                  for (int i = 0; i < CONFIG::dS::STAGE_K; i += 2) {
                    sub2(dP[stage_offset + i], dP[stage_offset + i+1], dP[stage_offset + i], dP[stage_offset + i+1], delta[i], delta[i+1]);
                  }

                  // multiply by p.t
                  #pragma unroll
                  for (int i = 0; i < CONFIG::dS::STAGE_K; i += 2) {
                    mul2(dP[stage_offset + i], dP[stage_offset + i+1], dP[stage_offset + i], dP[stage_offset + i+1], s[stage_offset + i], s[stage_offset + i+1]);
                  }

                  // f32 -> bf16
                  #pragma unroll
                  for (int i = 0; i < CONFIG::dS::STAGE_K >> 1; i++) {
                    nv_bfloat162 packed = __float22bfloat162_rn({dP[stage_offset + i*2], dP[stage_offset + i*2+1]});
                    dS_bf16[(iter_stage * (CONFIG::dS::STAGE_K >> 1)) + i] = *reinterpret_cast<uint32_t*>(&packed);
                  }
                }
              } else if (softmax_warp_id == 1) {
                // multiply p.t by softmax scale
                const uint32_t s_offset = CONFIG::S::BN >> 2;
                #pragma unroll
                for (int i = 0; i < CONFIG::S::BN >> 2; i += 2) {
                  mul2(s[s_offset + i], s[s_offset + i+1], s[s_offset + i], s[s_offset + i+1], CONFIG::dS::LAMBDA, CONFIG::dS::LAMBDA);
                }

                // wait on dP.t compute mbarrier
                const uint32_t dP_compute_mbar_addr = dP_pipe_mbar_addr;
                mbarrier_try_wait(dP_compute_mbar_addr, (bitfield >> 1) & 0x1);

                // guarantee all subsequent tcgen05.ld operations are ordered after all prior tcgen05.mma operations
                asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

                // load dP.t (tmem -> rmem)
                const uint32_t offset = CONFIG::dP::BN >> 2;
                float dP[CONFIG::dP::BN >> 2];
                asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];\n"
                            : "=f"(dP[0]),    "=f"(dP[1]),    "=f"(dP[2]),    "=f"(dP[3]),
                              "=f"(dP[4]),    "=f"(dP[5]),    "=f"(dP[6]),    "=f"(dP[7]),
                              "=f"(dP[8]),    "=f"(dP[9]),    "=f"(dP[10]),   "=f"(dP[11]),
                              "=f"(dP[12]),   "=f"(dP[13]),   "=f"(dP[14]),   "=f"(dP[15]),
                              "=f"(dP[16]),   "=f"(dP[17]),   "=f"(dP[18]),   "=f"(dP[19]),
                              "=f"(dP[20]),   "=f"(dP[21]),   "=f"(dP[22]),   "=f"(dP[23]),
                              "=f"(dP[24]),   "=f"(dP[25]),   "=f"(dP[26]),   "=f"(dP[27]),
                              "=f"(dP[28]),   "=f"(dP[29]),   "=f"(dP[30]),   "=f"(dP[31])
                            : "r"(dP_pipe_addr + offset));

                // guarantee tcgen05.ld operations have been executed
                asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");

                // guarantee all prior tcgen05.ld operations are ordered before all subsequent tcgen05.st operations
                asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");

                // guarantee all prior tcgen05.ld operations have been executed by the other softmax wg
                asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(CONFIG::dS::dS_WARPGROUP_BARRIER), "r"(2 * WARPGROUP_SIZE));

                // guarantee all subsequent tcgen05.st operations are ordered after all prior tcgen05.ld operations
                asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

                // wait on delta load mbarrier
                const uint32_t delta_load_mbar_addr = delta_pipe_mbar_addr + (((bitfield >> 4) & 0x1) * 16);
                mbarrier_try_wait(delta_load_mbar_addr, (bitfield >> 5) & 0x1);

                // compute dS.t
                #pragma unroll
                for (int iter_stage = 0; iter_stage < CONFIG::dS::STAGES >> 1; iter_stage++) {
                  const uint32_t stage_offset = iter_stage * CONFIG::dS::STAGE_K;

                  // load delta (smem -> rmem)
                  float delta[CONFIG::dS::STAGE_K];
                  const uint32_t delta_buf_addr = delta_pipe_addr + (((bitfield >> 4) & 0x1) * CONFIG::dS::DELTA_PIPE_BUFFER_SIZE);
                  #pragma unroll
                  for (int i = 0; i < CONFIG::dS::STAGE_K; i += 4) {
                    const uint32_t delta_addr = delta_buf_addr + ((offset + stage_offset + i) * sizeof(float));
                    asm volatile("ld.shared::cta.v4.b32 {%0, %1, %2, %3}, [%4];\n"
                                : "=f"(delta[i]), "=f"(delta[i+1]), "=f"(delta[i+2]), "=f"(delta[i+3]) : "r"(delta_addr) : "memory");
                  }
                  // subtract delta
                  #pragma unroll
                  for (int i = 0; i < CONFIG::dS::STAGE_K; i += 2) {
                    sub2(dP[stage_offset + i], dP[stage_offset + i+1], dP[stage_offset + i], dP[stage_offset + i+1], delta[i], delta[i+1]);
                  }

                  // multiply by p.t
                  #pragma unroll
                  for (int i = 0; i < CONFIG::dS::STAGE_K; i += 2) {
                    mul2(dP[stage_offset + i], dP[stage_offset + i+1], dP[stage_offset + i], dP[stage_offset + i+1], s[s_offset + stage_offset + i], s[s_offset + stage_offset + i+1]);
                  }

                  // f32 -> bf16
                  #pragma unroll
                  for (int i = 0; i < CONFIG::dS::STAGE_K >> 1; i++) {
                    nv_bfloat162 packed = __float22bfloat162_rn({dP[stage_offset + i*2], dP[stage_offset + i*2+1]});
                    dS_bf16[(offset >> 1) + (iter_stage * (CONFIG::dS::STAGE_K >> 1)) + i] = *reinterpret_cast<uint32_t*>(&packed);
                  }
                }
              } else {
                // wait on dP.t compute mbarrier
                const uint32_t dP_compute_mbar_addr = dP_pipe_mbar_addr;
                mbarrier_try_wait(dP_compute_mbar_addr, (bitfield >> 1) & 0x1);

                // guarantee all subsequent tcgen05.st operations are ordered after all prior tcgen05.mma operations
                asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

                // guarantee all prior tcgen05.ld operations have been executed by the other softmax wg
                asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(CONFIG::dS::dS_WARPGROUP_BARRIER), "r"(2 * WARPGROUP_SIZE));

                // wait on delta load mbarrier
                const uint32_t delta_load_mbar_addr = delta_pipe_mbar_addr + (((bitfield >> 4) & 0x1) * 16);
                mbarrier_try_wait(delta_load_mbar_addr, (bitfield >> 5) & 0x1);              }
            } else {
              if (softmax_warp_id == 0 || softmax_warp_id == 1) {
                // multiply p.t by softmax scale
                #pragma unroll
                for (int i = 0; i < CONFIG::S::BN >> 1; i += 2) {
                  mul2(s[i], s[i+1], s[i], s[i+1], CONFIG::dS::LAMBDA, CONFIG::dS::LAMBDA);
                }

                // wait on dP.t compute mbarrier
                const uint32_t dP_compute_mbar_addr = dP_pipe_mbar_addr;
                mbarrier_try_wait(dP_compute_mbar_addr, (bitfield >> 1) & 0x1);

                // guarantee all subsequent tcgen05.ld operations are ordered after all prior tcgen05.mma operations
                asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

                // load dP.t (tmem -> rmem)
                float dP[CONFIG::dP::BN >> 1];
                asm volatile("tcgen05.ld.sync.aligned.32x32b.x64.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, [%64];\n"
                            : "=f"(dP[0]),    "=f"(dP[1]),    "=f"(dP[2]),    "=f"(dP[3]),
                              "=f"(dP[4]),    "=f"(dP[5]),    "=f"(dP[6]),    "=f"(dP[7]),
                              "=f"(dP[8]),    "=f"(dP[9]),    "=f"(dP[10]),   "=f"(dP[11]),
                              "=f"(dP[12]),   "=f"(dP[13]),   "=f"(dP[14]),   "=f"(dP[15]),
                              "=f"(dP[16]),   "=f"(dP[17]),   "=f"(dP[18]),   "=f"(dP[19]),
                              "=f"(dP[20]),   "=f"(dP[21]),   "=f"(dP[22]),   "=f"(dP[23]),
                              "=f"(dP[24]),   "=f"(dP[25]),   "=f"(dP[26]),   "=f"(dP[27]),
                              "=f"(dP[28]),   "=f"(dP[29]),   "=f"(dP[30]),   "=f"(dP[31]),
                              "=f"(dP[32]),   "=f"(dP[33]),   "=f"(dP[34]),   "=f"(dP[35]),
                              "=f"(dP[36]),   "=f"(dP[37]),   "=f"(dP[38]),   "=f"(dP[39]),
                              "=f"(dP[40]),   "=f"(dP[41]),   "=f"(dP[42]),   "=f"(dP[43]),
                              "=f"(dP[44]),   "=f"(dP[45]),   "=f"(dP[46]),   "=f"(dP[47]),
                              "=f"(dP[48]),   "=f"(dP[49]),   "=f"(dP[50]),   "=f"(dP[51]),
                              "=f"(dP[52]),   "=f"(dP[53]),   "=f"(dP[54]),   "=f"(dP[55]),
                              "=f"(dP[56]),   "=f"(dP[57]),   "=f"(dP[58]),   "=f"(dP[59]),
                              "=f"(dP[60]),   "=f"(dP[61]),   "=f"(dP[62]),   "=f"(dP[63])
                            : "r"(dP_pipe_addr));

                // guarantee tcgen05.ld operations have been executed
                asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");

                // guarantee all prior tcgen05.ld operations are ordered before all subsequent tcgen05.st operations
                asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");

                // guarantee all prior tcgen05.ld operations have been executed by the other softmax wg
                asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(CONFIG::dS::dS_WARPGROUP_BARRIER), "r"(2 * WARPGROUP_SIZE));

                // guarantee all subsequent tcgen05.st operations are ordered after all prior tcgen05.ld operations
                asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

                // wait on delta load mbarrier
                const uint32_t delta_load_mbar_addr = delta_pipe_mbar_addr + (((bitfield >> 4) & 0x1) * 16);
                mbarrier_try_wait(delta_load_mbar_addr, (bitfield >> 5) & 0x1);

                // compute dS.t
                #pragma unroll
                for (int iter_stage = 0; iter_stage < CONFIG::dS::STAGES; iter_stage++) {
                  const uint32_t stage_offset = iter_stage * CONFIG::dS::STAGE_K;

                  // load delta (smem -> rmem)
                  float delta[CONFIG::dS::STAGE_K];
                  const uint32_t delta_buf_addr = delta_pipe_addr + (((bitfield >> 4) & 0x1) * CONFIG::dS::DELTA_PIPE_BUFFER_SIZE);
                  #pragma unroll
                  for (int i = 0; i < CONFIG::dS::STAGE_K; i += 4) {
                    const uint32_t delta_addr = delta_buf_addr + ((stage_offset + i) * sizeof(float));
                    asm volatile("ld.shared::cta.v4.b32 {%0, %1, %2, %3}, [%4];\n"
                                : "=f"(delta[i]), "=f"(delta[i+1]), "=f"(delta[i+2]), "=f"(delta[i+3]) : "r"(delta_addr) : "memory");
                  }
                  // subtract delta
                  #pragma unroll
                  for (int i = 0; i < CONFIG::dS::STAGE_K; i += 2) {
                    sub2(dP[stage_offset + i], dP[stage_offset + i+1], dP[stage_offset + i], dP[stage_offset + i+1], delta[i], delta[i+1]);
                  }

                  // multiply by p.t
                  #pragma unroll
                  for (int i = 0; i < CONFIG::dS::STAGE_K; i += 2) {
                    mul2(dP[stage_offset + i], dP[stage_offset + i+1], dP[stage_offset + i], dP[stage_offset + i+1], s[stage_offset + i], s[stage_offset + i+1]);
                  }

                  // f32 -> bf16
                  #pragma unroll
                  for (int i = 0; i < CONFIG::dS::STAGE_K >> 1; i++) {
                    nv_bfloat162 packed = __float22bfloat162_rn({dP[stage_offset + i*2], dP[stage_offset + i*2+1]});
                    dS_bf16[(iter_stage * (CONFIG::dS::STAGE_K >> 1)) + i] = *reinterpret_cast<uint32_t*>(&packed);
                  }
                }
              } else if (softmax_warp_id == 2) {
                // multiply p.t by softmax scale
                #pragma unroll
                for (int i = 0; i < CONFIG::S::BN >> 1; i += 2) {
                  mul2(s[i], s[i+1], s[i], s[i+1], CONFIG::dS::LAMBDA, CONFIG::dS::LAMBDA);
                }

                // wait on dP.t compute mbarrier
                const uint32_t dP_compute_mbar_addr = dP_pipe_mbar_addr;
                mbarrier_try_wait(dP_compute_mbar_addr, (bitfield >> 1) & 0x1);

                // guarantee all subsequent tcgen05.ld operations are ordered after all prior tcgen05.mma operations
                asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

                // load dP.t (tmem -> rmem)
                float dP[CONFIG::dP::BN >> 1];
                asm volatile("tcgen05.ld.sync.aligned.32x32b.x64.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, [%64];\n"
                            : "=f"(dP[0]),    "=f"(dP[1]),    "=f"(dP[2]),    "=f"(dP[3]),
                              "=f"(dP[4]),    "=f"(dP[5]),    "=f"(dP[6]),    "=f"(dP[7]),
                              "=f"(dP[8]),    "=f"(dP[9]),    "=f"(dP[10]),   "=f"(dP[11]),
                              "=f"(dP[12]),   "=f"(dP[13]),   "=f"(dP[14]),   "=f"(dP[15]),
                              "=f"(dP[16]),   "=f"(dP[17]),   "=f"(dP[18]),   "=f"(dP[19]),
                              "=f"(dP[20]),   "=f"(dP[21]),   "=f"(dP[22]),   "=f"(dP[23]),
                              "=f"(dP[24]),   "=f"(dP[25]),   "=f"(dP[26]),   "=f"(dP[27]),
                              "=f"(dP[28]),   "=f"(dP[29]),   "=f"(dP[30]),   "=f"(dP[31]),
                              "=f"(dP[32]),   "=f"(dP[33]),   "=f"(dP[34]),   "=f"(dP[35]),
                              "=f"(dP[36]),   "=f"(dP[37]),   "=f"(dP[38]),   "=f"(dP[39]),
                              "=f"(dP[40]),   "=f"(dP[41]),   "=f"(dP[42]),   "=f"(dP[43]),
                              "=f"(dP[44]),   "=f"(dP[45]),   "=f"(dP[46]),   "=f"(dP[47]),
                              "=f"(dP[48]),   "=f"(dP[49]),   "=f"(dP[50]),   "=f"(dP[51]),
                              "=f"(dP[52]),   "=f"(dP[53]),   "=f"(dP[54]),   "=f"(dP[55]),
                              "=f"(dP[56]),   "=f"(dP[57]),   "=f"(dP[58]),   "=f"(dP[59]),
                              "=f"(dP[60]),   "=f"(dP[61]),   "=f"(dP[62]),   "=f"(dP[63])
                            : "r"(dP_pipe_addr));

                // guarantee tcgen05.ld operations have been executed
                asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");

                // guarantee all prior tcgen05.ld operations are ordered before all subsequent tcgen05.st operations
                asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");

                // guarantee all prior tcgen05.ld operations have been executed by the other softmax wg
                asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(CONFIG::dS::dS_WARPGROUP_BARRIER), "r"(2 * WARPGROUP_SIZE));

                // guarantee all subsequent tcgen05.st operations are ordered after all prior tcgen05.ld operations
                asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

                // wait on delta load mbarrier
                const uint32_t delta_load_mbar_addr = delta_pipe_mbar_addr + (((bitfield >> 4) & 0x1) * 16);
                mbarrier_try_wait(delta_load_mbar_addr, (bitfield >> 5) & 0x1);

                // compute dS.t
                #pragma unroll
                for (int iter_stage = 0; iter_stage < CONFIG::dS::STAGES; iter_stage++) {
                  const uint32_t stage_offset = iter_stage * CONFIG::dS::STAGE_K;

                  // load delta (smem -> rmem)
                  float delta[CONFIG::dS::STAGE_K];
                  const uint32_t delta_buf_addr = delta_pipe_addr + (((bitfield >> 4) & 0x1) * CONFIG::dS::DELTA_PIPE_BUFFER_SIZE);
                  #pragma unroll
                  for (int i = 0; i < CONFIG::dS::STAGE_K; i += 4) {
                    const uint32_t delta_addr = delta_buf_addr + ((stage_offset + i) * sizeof(float));
                    asm volatile("ld.shared::cta.v4.b32 {%0, %1, %2, %3}, [%4];\n"
                                : "=f"(delta[i]), "=f"(delta[i+1]), "=f"(delta[i+2]), "=f"(delta[i+3]) : "r"(delta_addr) : "memory");
                  }
                  // subtract delta
                  #pragma unroll
                  for (int i = 0; i < CONFIG::dS::STAGE_K; i += 2) {
                    sub2(dP[stage_offset + i], dP[stage_offset + i+1], dP[stage_offset + i], dP[stage_offset + i+1], delta[i], delta[i+1]);
                  }

                  // multiply by p.t
                  #pragma unroll
                  for (int i = 0; i < CONFIG::dS::STAGE_K; i += 2) {
                    mul2(dP[stage_offset + i], dP[stage_offset + i+1], dP[stage_offset + i], dP[stage_offset + i+1], s[stage_offset + i], s[stage_offset + i+1]);
                  }

                  // f32 -> bf16
                  #pragma unroll
                  for (int i = 0; i < CONFIG::dS::STAGE_K >> 1; i++) {
                    nv_bfloat162 packed = __float22bfloat162_rn({dP[stage_offset + i*2], dP[stage_offset + i*2+1]});
                    dS_bf16[(iter_stage * (CONFIG::dS::STAGE_K >> 1)) + i] = *reinterpret_cast<uint32_t*>(&packed);
                  }
                }
              } else {
                // multiply p.t by softmax scale
                const uint32_t s_offset = CONFIG::S::BN >> 2;
                #pragma unroll
                for (int i = 0; i < CONFIG::S::BN >> 2; i += 2) {
                  mul2(s[s_offset + i], s[s_offset + i+1], s[s_offset + i], s[s_offset + i+1], CONFIG::dS::LAMBDA, CONFIG::dS::LAMBDA);
                }

                // wait on dP.t compute mbarrier
                const uint32_t dP_compute_mbar_addr = dP_pipe_mbar_addr;
                mbarrier_try_wait(dP_compute_mbar_addr, (bitfield >> 1) & 0x1);

                // guarantee all subsequent tcgen05.ld operations are ordered after all prior tcgen05.mma operations
                asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

                // load dP.t (tmem -> rmem)
                const uint32_t offset = CONFIG::dP::BN >> 2;
                float dP[CONFIG::dP::BN >> 2];
                asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];\n"
                            : "=f"(dP[0]),    "=f"(dP[1]),    "=f"(dP[2]),    "=f"(dP[3]),
                              "=f"(dP[4]),    "=f"(dP[5]),    "=f"(dP[6]),    "=f"(dP[7]),
                              "=f"(dP[8]),    "=f"(dP[9]),    "=f"(dP[10]),   "=f"(dP[11]),
                              "=f"(dP[12]),   "=f"(dP[13]),   "=f"(dP[14]),   "=f"(dP[15]),
                              "=f"(dP[16]),   "=f"(dP[17]),   "=f"(dP[18]),   "=f"(dP[19]),
                              "=f"(dP[20]),   "=f"(dP[21]),   "=f"(dP[22]),   "=f"(dP[23]),
                              "=f"(dP[24]),   "=f"(dP[25]),   "=f"(dP[26]),   "=f"(dP[27]),
                              "=f"(dP[28]),   "=f"(dP[29]),   "=f"(dP[30]),   "=f"(dP[31])
                            : "r"(dP_pipe_addr + offset));

                // guarantee tcgen05.ld operations have been executed
                asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");

                // guarantee all prior tcgen05.ld operations are ordered before all subsequent tcgen05.st operations
                asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");

                // guarantee all prior tcgen05.ld operations have been executed by the other softmax wg
                asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(CONFIG::dS::dS_WARPGROUP_BARRIER), "r"(2 * WARPGROUP_SIZE));

                // guarantee all subsequent tcgen05.st operations are ordered after all prior tcgen05.ld operations
                asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

                // wait on delta load mbarrier
                const uint32_t delta_load_mbar_addr = delta_pipe_mbar_addr + (((bitfield >> 4) & 0x1) * 16);
                mbarrier_try_wait(delta_load_mbar_addr, (bitfield >> 5) & 0x1);

                // compute dS.t
                #pragma unroll
                for (int iter_stage = 0; iter_stage < CONFIG::dS::STAGES >> 1; iter_stage++) {
                  const uint32_t stage_offset = iter_stage * CONFIG::dS::STAGE_K;

                  // load delta (smem -> rmem)
                  float delta[CONFIG::dS::STAGE_K];
                  const uint32_t delta_buf_addr = delta_pipe_addr + (((bitfield >> 4) & 0x1) * CONFIG::dS::DELTA_PIPE_BUFFER_SIZE);
                  #pragma unroll
                  for (int i = 0; i < CONFIG::dS::STAGE_K; i += 4) {
                    const uint32_t delta_addr = delta_buf_addr + ((offset + stage_offset + i) * sizeof(float));
                    asm volatile("ld.shared::cta.v4.b32 {%0, %1, %2, %3}, [%4];\n"
                                : "=f"(delta[i]), "=f"(delta[i+1]), "=f"(delta[i+2]), "=f"(delta[i+3]) : "r"(delta_addr) : "memory");
                  }
                  // subtract delta
                  #pragma unroll
                  for (int i = 0; i < CONFIG::dS::STAGE_K; i += 2) {
                    sub2(dP[stage_offset + i], dP[stage_offset + i+1], dP[stage_offset + i], dP[stage_offset + i+1], delta[i], delta[i+1]);
                  }

                  // multiply by p.t
                  #pragma unroll
                  for (int i = 0; i < CONFIG::dS::STAGE_K; i += 2) {
                    mul2(dP[stage_offset + i], dP[stage_offset + i+1], dP[stage_offset + i], dP[stage_offset + i+1], s[s_offset + stage_offset + i], s[s_offset + stage_offset + i+1]);
                  }

                  // f32 -> bf16
                  #pragma unroll
                  for (int i = 0; i < CONFIG::dS::STAGE_K >> 1; i++) {
                    nv_bfloat162 packed = __float22bfloat162_rn({dP[stage_offset + i*2], dP[stage_offset + i*2+1]});
                    dS_bf16[(offset >> 1) + (iter_stage * (CONFIG::dS::STAGE_K >> 1)) + i] = *reinterpret_cast<uint32_t*>(&packed);
                  }
                }
              }
            }
          } else {
            // wait on dP.t compute mbarrier
            const uint32_t dP_compute_mbar_addr = dP_pipe_mbar_addr;
            mbarrier_try_wait(dP_compute_mbar_addr, (bitfield >> 1) & 0x1);

            // guarantee all subsequent tcgen05.st operations are ordered after all prior tcgen05.mma operations
            asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

            // guarantee all prior tcgen05.ld operations have been executed by the other softmax wg
            asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(CONFIG::dS::dS_WARPGROUP_BARRIER), "r"(2 * WARPGROUP_SIZE));

            // wait on delta load mbarrier
            const uint32_t delta_load_mbar_addr = delta_pipe_mbar_addr + (((bitfield >> 4) & 0x1) * 16);
            mbarrier_try_wait(delta_load_mbar_addr, (bitfield >> 5) & 0x1);          }

          // store dS.t (rmem -> tmem)
          asm volatile("tcgen05.st.sync.aligned.32x32b.x32.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32};\n"
                      :: "r"(dS_pipe_addr),
                         "r"(dS_bf16[0]),   "r"(dS_bf16[1]),   "r"(dS_bf16[2]),   "r"(dS_bf16[3]),
                         "r"(dS_bf16[4]),   "r"(dS_bf16[5]),   "r"(dS_bf16[6]),   "r"(dS_bf16[7]),
                         "r"(dS_bf16[8]),   "r"(dS_bf16[9]),   "r"(dS_bf16[10]),  "r"(dS_bf16[11]),
                         "r"(dS_bf16[12]),  "r"(dS_bf16[13]),  "r"(dS_bf16[14]),  "r"(dS_bf16[15]),
                         "r"(dS_bf16[16]),  "r"(dS_bf16[17]),  "r"(dS_bf16[18]),  "r"(dS_bf16[19]),
                         "r"(dS_bf16[20]),  "r"(dS_bf16[21]),  "r"(dS_bf16[22]),  "r"(dS_bf16[23]),
                         "r"(dS_bf16[24]),  "r"(dS_bf16[25]),  "r"(dS_bf16[26]),  "r"(dS_bf16[27]),
                         "r"(dS_bf16[28]),  "r"(dS_bf16[29]),  "r"(dS_bf16[30]),  "r"(dS_bf16[31]));

          // guarantee tcgen05.st operations have been executed
          asm volatile("tcgen05.wait::st.sync.aligned;\n" ::: "memory");

          // guarantee all prior tcgen05.st operations are ordered before all subsequent tcgen05.mma operations
          asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");

          // cta 0 and cta 1 execute arrive operation on cta 0 dS.t compute mbarrier
          if (elect_thread()) {
            const uint32_t dS_compute_mbar_addr = dS_pipe_mbar_addr & 0xFEFFFFFF;
            asm volatile("mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [%0];\n" :: "r"(dS_compute_mbar_addr) : "memory");
          }

          // wait on dS mma mbarrier
          const uint32_t dS_mma_mbar_addr = dS_pipe_mbar_addr_dQ + (cta_rank * 16) + 8;
          mbarrier_try_wait(dS_mma_mbar_addr, (bitfield >> 17) & 0x1);

          // store dS
          if (cta_rank == softmax_warpgroup_id) {
            const uint32_t dS_buf_addr = dS_pipe_addr_dQ + (cta_rank * CONFIG::dQ::dS_PIPE_BUFFER_SIZE);
            const uint32_t warp_base_addr = dS_buf_addr + (softmax_warp_id * 32 * CONFIG::dQ::dS_PIPE_BUFFER_WIDTH);
            const uint32_t swizzle_base_addr = warp_base_addr + ((lane_id >> 3) * 8 * CONFIG::dQ::dS_PIPE_BUFFER_WIDTH);

            const uint32_t row = lane_id & 0x7;
            const uint32_t row_offset = row * CONFIG::dQ::dS_PIPE_BUFFER_WIDTH;

            // store dS (rmem -> smem)
            #pragma unroll
            for (int i = 0; i < CONFIG::dP::BN >> 4; i++) {
              const uint32_t swizzle_col = i ^ row;
              const uint32_t swizzle_offset = row_offset + (swizzle_col * 16);

              const uint32_t swizzle_addr = swizzle_base_addr + swizzle_offset;
              const uint32_t idx = i * 4;
              asm volatile("st.shared::cta.v4.b32 [%0], {%1, %2, %3, %4};\n"
                          :: "r"(swizzle_addr), "r"(dS_bf16[idx]), "r"(dS_bf16[idx+1]), "r"(dS_bf16[idx+2]), "r"(dS_bf16[idx+3]) : "memory");
            }

            // order all prior generic proxy writes (dS) and reads (lse + delta) before all subsequent async proxy writes (lse + delta) and reads (dS)
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");

            // order all prior generic proxy writes before all subsequent generic proxy writes
            asm volatile("bar.warp.sync %0;\n" :: "n"(0xFFFFFFFF) : "memory");

            if (elect_thread()) {
              // order all prior generic proxy writes (dS) and reads (lse + delta) before all subsequent generic proxy writes
              asm volatile("fence.release.cta;\n" ::: "memory");

              // cta 0 executes arrive operation on cta 0 dS store mbarrier
              // cta 1 executes arrive operation on cta 1 ds relay mbarrier
              const uint32_t dS_mbar_addr = (cta_rank == 0) ? dS_pipe_mbar_addr_dQ : dS_relay_mbar_addr;
              asm volatile("mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0];\n" :: "r"(dS_mbar_addr) : "memory");

              // cta 0 / cta 1 executes arrive operation on cta 0 / cta 1 lse drain mbarrier
              const uint32_t lse_drain_mbar_addr = lse_pipe_mbar_addr + (((bitfield >> 4) & 0x1) * 16) + 8;
              asm volatile("mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0];\n" :: "r"(lse_drain_mbar_addr) : "memory");

              // cta 0 / cta 1 executes arrive operation on cta 0 / cta 1 delta drain mbarrier
              const uint32_t delta_drain_mbar_addr = delta_pipe_mbar_addr + (((bitfield >> 4) & 0x1) * 16) + 8;
              asm volatile("mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0];\n" :: "r"(delta_drain_mbar_addr) : "memory");
            }
          } else {
            const uint32_t dS_buf_addr = dS_pipe_addr_dQ + (cta_rank * CONFIG::dQ::dS_PIPE_BUFFER_SIZE);
            const uint32_t warp_base_addr_peer = (dS_buf_addr + (softmax_warp_id * 32 * CONFIG::dQ::dS_PIPE_BUFFER_WIDTH)) ^ (0x1 << 24);

            const uint32_t warp_base_addr = dS_stage_addr + (softmax_warp_id * CONFIG::dQ::dS_STAGE_WARP_SIZE);
            const uint32_t swizzle_base_addr = warp_base_addr + ((lane_id >> 3) * 8 * CONFIG::dQ::dS_PIPE_BUFFER_WIDTH);

            const uint32_t row = lane_id & 0x7;
            const uint32_t row_offset = row * CONFIG::dQ::dS_PIPE_BUFFER_WIDTH;

            // stage dS (rmem -> smem)
            #pragma unroll
            for (int i = 0; i < CONFIG::dP::BN >> 4; i++) {
              const uint32_t swizzle_col = i ^ row;
              const uint32_t swizzle_offset = row_offset + (swizzle_col * 16);

              const uint32_t swizzle_addr = swizzle_base_addr + swizzle_offset;
              const uint32_t idx = i * 4;
              asm volatile("st.shared::cta.v4.b32 [%0], {%1, %2, %3, %4};\n"
                          :: "r"(swizzle_addr), "r"(dS_bf16[idx]), "r"(dS_bf16[idx+1]), "r"(dS_bf16[idx+2]), "r"(dS_bf16[idx+3]) : "memory");
            }

            // order all prior generic proxy writes (dS) and reads (lse + delta) before all subsequent async proxy writes (lse + delta) and reads (dS)
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");

            // order all prior generic proxy writes before all subsequent generic proxy writes
            asm volatile("bar.warp.sync %0;\n" :: "n"(0xFFFFFFFF) : "memory");

            if (elect_thread()) {
              // cta 0 executes arrive / expect-tx operation on cta 1 dS relay mbarrier
              // cta 1 executes arrive / expect-tx operation on cta 0 dS store mbarrier
              const uint32_t dS_mbar_addr = (cta_rank == 0) ? (dS_relay_mbar_addr | (0x1 << 24)) : ((dS_pipe_mbar_addr_dQ + 16) & 0xFEFFFFFF);
              asm volatile("mbarrier.arrive.expect_tx.relaxed.cluster.shared::cluster.b64 _, [%0], %1;\n"
                          :: "r"(dS_mbar_addr), "n"(CONFIG::dQ::dS_STAGE_WARP_SIZE) : "memory");

              // store dS (smem -> dsmem)
              asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                          :: "r"(warp_base_addr_peer), "r"(warp_base_addr), "n"(CONFIG::dQ::dS_STAGE_WARP_SIZE), "r"(dS_mbar_addr) : "memory");

              // order all prior generic proxy writes (dS) and reads (lse + delta) before all subsequent generic proxy writes
              asm volatile("fence.release.cta;\n" ::: "memory");

              // cta 0 / cta 1 executes arrive operation on cta 0 / cta 1 lse drain mbarrier
              const uint32_t lse_drain_mbar_addr = lse_pipe_mbar_addr + (((bitfield >> 4) & 0x1) * 16) + 8;
              asm volatile("mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0];\n" :: "r"(lse_drain_mbar_addr) : "memory");

              // cta 0 / cta 1 executes arrive operation on cta 0 / cta 1 delta drain mbarrier
              const uint32_t delta_drain_mbar_addr = delta_pipe_mbar_addr + (((bitfield >> 4) & 0x1) * 16) + 8;
              asm volatile("mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0];\n" :: "r"(delta_drain_mbar_addr) : "memory");
            }
          }
        }

        // flip s.t compute phase when cycle through s.t compute pipe buffers
        bitfield ^= 0x1;

        // flip dP.t compute phase when cycle through dP.t compute pipe buffers
        bitfield ^= (0x1 << 1);

        // flip lse + delta load phase when cycle through lse + delta pipe buffers
        bitfield ^= (0x1 << 4);
        if (!((bitfield >> 4) & 0x1)) {
          bitfield ^= (0x1 << 5);
        }

        // flip dS mma phase when cycle through dS pipe buffers
        bitfield ^= (0x1 << 17);
      }

      // unroll second s.t / dP.t tile
      {
        // prefetch lse + delta for next s.t / dP.t tile (gmem -> smem)
        if (task_start_n + 2 < grid_n && softmax_warpgroup_id == 0 && softmax_warp_id == 0 && elect_thread()) {
          // create cache policy
          uint64_t cache_policy;
          constexpr float fraction = 1.0f;
          asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, %1;\n" : "=l"(cache_policy) : "f"(fraction));

          // wait on lse drain mbarrier
          const uint32_t lse_drain_mbar_addr = lse_pipe_mbar_addr + (((bitfield >> 3) & 0x1) * 16) + 8;
          mbarrier_try_wait(lse_drain_mbar_addr, (bitfield >> 16) & 0x1);

          // cta 0 / cta 1 executes arrive / expect-tx operation on cta 0 / cta 1 lse load mbarrier
          const uint32_t lse_load_mbar_addr = lse_drain_mbar_addr - 8;
          asm volatile("mbarrier.arrive.expect_tx.relaxed.cta.shared::cta.b64 _, [%0], %1;\n"
                      :: "r"(lse_load_mbar_addr), "n"(CONFIG::P::LSE_PIPE_BUFFER_SIZE) : "memory");

          // issue lse cp.async.bulk
          const uint32_t lse_buf_addr = lse_pipe_addr + (((bitfield >> 3) & 0x1) * CONFIG::P::LSE_PIPE_BUFFER_SIZE);
          const uint64_t lse_addr = lse_base_addr + ((task_start_n + 2) * CONFIG::P::LSE_PIPE_BUFFER_SIZE);
          asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
                      :: "r"(lse_buf_addr), "l"(lse_addr), "n"(CONFIG::P::LSE_PIPE_BUFFER_SIZE), "r"(lse_load_mbar_addr), "l"(cache_policy) : "memory");

          // wait on delta drain mbarrier
          const uint32_t delta_drain_mbar_addr = delta_pipe_mbar_addr + (((bitfield >> 3) & 0x1) * 16) + 8;
          mbarrier_try_wait(delta_drain_mbar_addr, (bitfield >> 16) & 0x1);

          // cta 0 / cta 1 executes arrive / expect-tx operation on cta 0 / cta 1 delta load mbarrier
          const uint32_t delta_load_mbar_addr = delta_drain_mbar_addr - 8;
          asm volatile("mbarrier.arrive.expect_tx.relaxed.cta.shared::cta.b64 _, [%0], %1;\n"
                      :: "r"(delta_load_mbar_addr), "n"(CONFIG::dS::DELTA_PIPE_BUFFER_SIZE) : "memory");

          // issue delta cp.async.bulk
          const uint32_t delta_buf_addr = delta_pipe_addr + (((bitfield >> 3) & 0x1) * CONFIG::dS::DELTA_PIPE_BUFFER_SIZE);
          const uint64_t delta_addr = delta_base_addr + ((task_start_n + 2) * CONFIG::dS::DELTA_PIPE_BUFFER_SIZE);
          asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
                      :: "r"(delta_buf_addr), "l"(delta_addr), "n"(CONFIG::dS::DELTA_PIPE_BUFFER_SIZE), "r"(delta_load_mbar_addr), "l"(cache_policy) : "memory");

          // flip lse + delta drain phase when cycle through lse + delta pipe buffers
          bitfield ^= (0x1 << 3);
          if (!((bitfield >> 3) & 0x1)) {
            bitfield ^= (0x1 << 16);
          }
        }

        // second s.t tile
        float s[CONFIG::S::BN >> 1] = {0};
        {
          // wait on lse load mbarrier
          const uint32_t lse_load_mbar_addr = lse_pipe_mbar_addr + (((bitfield >> 4) & 0x1) * 16);
          mbarrier_try_wait(lse_load_mbar_addr, (bitfield >> 5) & 0x1);

          uint32_t p_bf16[CONFIG::S::BN >> 2] = {0};
          if (cta_rank == 0) {
            // load lse (smem -> rmem)
            float lse[CONFIG::S::BN >> 1];
            const uint32_t lse_buf_addr = lse_pipe_addr + (((bitfield >> 4) & 0x1) * CONFIG::P::LSE_PIPE_BUFFER_SIZE);
            #pragma unroll
            for (int i = 0; i < CONFIG::S::BN >> 1; i += 4) {
              const uint32_t lse_addr = lse_buf_addr + (i * sizeof(float));
              asm volatile("ld.shared::cta.v4.b32 {%0, %1, %2, %3}, [%4];\n"
                          : "=f"(lse[i]), "=f"(lse[i+1]), "=f"(lse[i+2]), "=f"(lse[i+3]) : "r"(lse_addr) : "memory");
            }

            // wait on s.t compute mbarrier
            const uint32_t s_compute_mbar_addr = s_pipe_mbar_addr;
            mbarrier_try_wait(s_compute_mbar_addr, bitfield & 0x1);

            // guarantee all subsequent tcgen05.ld operations are ordered after all prior tcgen05.mma operations
            asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

            // load s.t (tmem -> rmem)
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

            // guarantee all prior tcgen05.ld operations are ordered before all subsequent tcgen05.st operations
            asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");

            // guarantee all prior tcgen05.ld operations have been executed by the other softmax wg
            asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(CONFIG::P::P_WARPGROUP_BARRIER), "r"(2 * WARPGROUP_SIZE));

            // guarantee all subsequent tcgen05.st operations are ordered after all prior tcgen05.ld operations
            asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

            // cta 0 and cta 1 execute arrive operation on cta 0 s.t drain mbarrier
            if (softmax_warpgroup_id == 0 && softmax_warp_id == 0 && elect_thread()) {
              const uint32_t s_drain_mbar_addr = (s_compute_mbar_addr + 8) & 0xFEFFFFFF;
              asm volatile("mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [%0];\n" :: "r"(s_drain_mbar_addr) : "memory");
            }

            // scale + shift exponents + subtract lse
            #pragma unroll
            for (int i = 0; i < CONFIG::S::BN >> 1; i += 2) {
              fma2(s[i], s[i+1], s[i], s[i+1], CONFIG::P::LAMBDA, CONFIG::P::LAMBDA, lse[i], lse[i+1]);
            }

            // exponentiate
            #pragma unroll
            for (int i = 0; i < CONFIG::S::BN >> 1; i++) {
              s[i] = ex2_mufu(s[i]);
            }

            // f32 -> bf16
            #pragma unroll
            for (int i = 0; i < CONFIG::S::BN >> 2; i++) {
              nv_bfloat162 packed = __float22bfloat162_rn({s[i*2], s[i*2+1]});
              p_bf16[i] = *reinterpret_cast<uint32_t*>(&packed);
            }
          } else {
            if (softmax_warpgroup_id == 0) {
              if (softmax_warp_id == 0) {
                // load lse (smem -> rmem)
                float lse[CONFIG::S::BN >> 1];
                const uint32_t lse_buf_addr = lse_pipe_addr + (((bitfield >> 4) & 0x1) * CONFIG::P::LSE_PIPE_BUFFER_SIZE);
                #pragma unroll
                for (int i = 0; i < CONFIG::S::BN >> 1; i += 4) {
                  const uint32_t lse_addr = lse_buf_addr + (i * sizeof(float));
                  asm volatile("ld.shared::cta.v4.b32 {%0, %1, %2, %3}, [%4];\n"
                              : "=f"(lse[i]), "=f"(lse[i+1]), "=f"(lse[i+2]), "=f"(lse[i+3]) : "r"(lse_addr) : "memory");
                }

                // wait on s.t compute mbarrier
                const uint32_t s_compute_mbar_addr = s_pipe_mbar_addr;
                mbarrier_try_wait(s_compute_mbar_addr, bitfield & 0x1);

                // guarantee all subsequent tcgen05.ld operations are ordered after all prior tcgen05.mma operations
                asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

                // load s.t (tmem -> rmem)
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

                // guarantee all prior tcgen05.ld operations are ordered before all subsequent tcgen05.st operations
                asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");

                // guarantee all prior tcgen05.ld operations have been executed by the other softmax wg
                asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(CONFIG::P::P_WARPGROUP_BARRIER), "r"(2 * WARPGROUP_SIZE));

                // guarantee all subsequent tcgen05.st operations are ordered after all prior tcgen05.ld operations
                asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

                // cta 0 and cta 1 execute arrive operation on cta 0 s.t drain mbarrier
                if (elect_thread()) {
                  const uint32_t s_drain_mbar_addr = (s_compute_mbar_addr + 8) & 0xFEFFFFFF;
                  asm volatile("mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [%0];\n" :: "r"(s_drain_mbar_addr) : "memory");
                }

                // scale + shift exponents + subtract lse
                #pragma unroll
                for (int i = 0; i < CONFIG::S::BN >> 1; i += 2) {
                  fma2(s[i], s[i+1], s[i], s[i+1], CONFIG::P::LAMBDA, CONFIG::P::LAMBDA, lse[i], lse[i+1]);
                }

                // exponentiate
                #pragma unroll
                for (int i = 0; i < CONFIG::S::BN >> 1; i++) {
                  s[i] = ex2_mufu(s[i]);
                }

                // apply causal mask
                #pragma unroll
                for (int i = 0; i < CONFIG::S::BN >> 2; i++) {
                  if (i < softmax_lane_id) {
                    s[i] = 0.0f;
                  }
                }

                // f32 -> bf16
                #pragma unroll
                for (int i = 0; i < CONFIG::S::BN >> 2; i++) {
                  nv_bfloat162 packed = __float22bfloat162_rn({s[i*2], s[i*2+1]});
                  p_bf16[i] = *reinterpret_cast<uint32_t*>(&packed);
                }
              } else if (softmax_warp_id == 1) {
                // load lse (smem -> rmem)
                float lse[CONFIG::S::BN >> 2];
                const uint32_t lse_buf_addr = lse_pipe_addr + (((bitfield >> 4) & 0x1) * CONFIG::P::LSE_PIPE_BUFFER_SIZE) + (CONFIG::P::LSE_PIPE_BUFFER_SIZE >> 2);
                #pragma unroll
                for (int i = 0; i < CONFIG::S::BN >> 2; i += 4) {
                  const uint32_t lse_addr = lse_buf_addr + (i * sizeof(float));
                  asm volatile("ld.shared::cta.v4.b32 {%0, %1, %2, %3}, [%4];\n"
                              : "=f"(lse[i]), "=f"(lse[i+1]), "=f"(lse[i+2]), "=f"(lse[i+3]) : "r"(lse_addr) : "memory");
                }

                // wait on s.t compute mbarrier
                const uint32_t s_compute_mbar_addr = s_pipe_mbar_addr;
                mbarrier_try_wait(s_compute_mbar_addr, bitfield & 0x1);

                // guarantee all subsequent tcgen05.ld operations are ordered after all prior tcgen05.mma operations
                asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

                // load s.t (tmem -> rmem)
                const uint32_t offset = CONFIG::S::BN >> 2;
                asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];\n"
                            : "=f"(s[32]),   "=f"(s[33]),   "=f"(s[34]),   "=f"(s[35]),
                              "=f"(s[36]),   "=f"(s[37]),   "=f"(s[38]),   "=f"(s[39]),
                              "=f"(s[40]),   "=f"(s[41]),   "=f"(s[42]),   "=f"(s[43]),
                              "=f"(s[44]),   "=f"(s[45]),   "=f"(s[46]),   "=f"(s[47]),
                              "=f"(s[48]),   "=f"(s[49]),   "=f"(s[50]),   "=f"(s[51]),
                              "=f"(s[52]),   "=f"(s[53]),   "=f"(s[54]),   "=f"(s[55]),
                              "=f"(s[56]),   "=f"(s[57]),   "=f"(s[58]),   "=f"(s[59]),
                              "=f"(s[60]),   "=f"(s[61]),   "=f"(s[62]),   "=f"(s[63])
                            : "r"(s_pipe_addr + offset));

                // guarantee tcgen05.ld operations have been executed
                asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");

                // guarantee all prior tcgen05.ld operations are ordered before all subsequent tcgen05.st operations
                asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");

                // guarantee all prior tcgen05.ld operations have been executed by the other softmax wg
                asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(CONFIG::P::P_WARPGROUP_BARRIER), "r"(2 * WARPGROUP_SIZE));

                // guarantee all subsequent tcgen05.st operations are ordered after all prior tcgen05.ld operations
                asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

                // scale + shift exponents + subtract lse
                #pragma unroll
                for (int i = 0; i < CONFIG::S::BN >> 2; i += 2) {
                  fma2(s[offset + i], s[offset + i+1], s[offset + i], s[offset + i+1], CONFIG::P::LAMBDA, CONFIG::P::LAMBDA, lse[i], lse[i+1]);
                }

                // exponentiate
                #pragma unroll
                for (int i = 0; i < CONFIG::S::BN >> 2; i++) {
                  s[offset + i] = ex2_mufu(s[offset + i]);
                }

                // apply causal mask
                #pragma unroll
                for (int i = 0; i < CONFIG::S::BN >> 2; i++) {
                  if (offset + i < softmax_lane_id) {
                    s[offset + i] = 0.0f;
                  }
                }

                // f32 -> bf16
                #pragma unroll
                for (int i = 0; i < CONFIG::S::BN >> 3; i++) {
                  nv_bfloat162 packed = __float22bfloat162_rn({s[offset + i*2], s[offset + i*2+1]});
                  p_bf16[(offset >> 1) + i] = *reinterpret_cast<uint32_t*>(&packed);
                }
              } else {
                // wait on s.t compute mbarrier
                const uint32_t s_compute_mbar_addr = s_pipe_mbar_addr;
                mbarrier_try_wait(s_compute_mbar_addr, bitfield & 0x1);

                // guarantee all subsequent tcgen05.st operations are ordered after all prior tcgen05.mma operations
                asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

                // guarantee all prior tcgen05.ld operations have been executed by the other softmax wg
                asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(CONFIG::P::P_WARPGROUP_BARRIER), "r"(2 * WARPGROUP_SIZE));
              }
            } else {
              if (softmax_warp_id == 0 || softmax_warp_id == 1) {
                // load lse (smem -> rmem)
                float lse[CONFIG::S::BN >> 1];
                const uint32_t lse_buf_addr = lse_pipe_addr + (((bitfield >> 4) & 0x1) * CONFIG::P::LSE_PIPE_BUFFER_SIZE);
                #pragma unroll
                for (int i = 0; i < CONFIG::S::BN >> 1; i += 4) {
                  const uint32_t lse_addr = lse_buf_addr + (i * sizeof(float));
                  asm volatile("ld.shared::cta.v4.b32 {%0, %1, %2, %3}, [%4];\n"
                              : "=f"(lse[i]), "=f"(lse[i+1]), "=f"(lse[i+2]), "=f"(lse[i+3]) : "r"(lse_addr) : "memory");
                }

                // wait on s.t compute mbarrier
                const uint32_t s_compute_mbar_addr = s_pipe_mbar_addr;
                mbarrier_try_wait(s_compute_mbar_addr, bitfield & 0x1);

                // guarantee all subsequent tcgen05.ld operations are ordered after all prior tcgen05.mma operations
                asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

                // load s.t (tmem -> rmem)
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

                // guarantee all prior tcgen05.ld operations are ordered before all subsequent tcgen05.st operations
                asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");

                // guarantee all prior tcgen05.ld operations have been executed by the other softmax wg
                asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(CONFIG::P::P_WARPGROUP_BARRIER), "r"(2 * WARPGROUP_SIZE));

                // guarantee all subsequent tcgen05.st operations are ordered after all prior tcgen05.ld operations
                asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

                // scale + shift exponents + subtract lse
                #pragma unroll
                for (int i = 0; i < CONFIG::S::BN >> 1; i += 2) {
                  fma2(s[i], s[i+1], s[i], s[i+1], CONFIG::P::LAMBDA, CONFIG::P::LAMBDA, lse[i], lse[i+1]);
                }

                // exponentiate
                #pragma unroll
                for (int i = 0; i < CONFIG::S::BN >> 1; i++) {
                  s[i] = ex2_mufu(s[i]);
                }

                // f32 -> bf16
                #pragma unroll
                for (int i = 0; i < CONFIG::S::BN >> 2; i++) {
                  nv_bfloat162 packed = __float22bfloat162_rn({s[i*2], s[i*2+1]});
                  p_bf16[i] = *reinterpret_cast<uint32_t*>(&packed);
                }
              } else if (softmax_warp_id == 2) {
                // load lse (smem -> rmem)
                float lse[CONFIG::S::BN >> 1];
                const uint32_t lse_buf_addr = lse_pipe_addr + (((bitfield >> 4) & 0x1) * CONFIG::P::LSE_PIPE_BUFFER_SIZE);
                #pragma unroll
                for (int i = 0; i < CONFIG::S::BN >> 1; i += 4) {
                  const uint32_t lse_addr = lse_buf_addr + (i * sizeof(float));
                  asm volatile("ld.shared::cta.v4.b32 {%0, %1, %2, %3}, [%4];\n"
                              : "=f"(lse[i]), "=f"(lse[i+1]), "=f"(lse[i+2]), "=f"(lse[i+3]) : "r"(lse_addr) : "memory");
                }

                // wait on s.t compute mbarrier
                const uint32_t s_compute_mbar_addr = s_pipe_mbar_addr;
                mbarrier_try_wait(s_compute_mbar_addr, bitfield & 0x1);

                // guarantee all subsequent tcgen05.ld operations are ordered after all prior tcgen05.mma operations
                asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

                // load s.t (tmem -> rmem)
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

                // guarantee all prior tcgen05.ld operations are ordered before all subsequent tcgen05.st operations
                asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");

                // guarantee all prior tcgen05.ld operations have been executed by the other softmax wg
                asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(CONFIG::P::P_WARPGROUP_BARRIER), "r"(2 * WARPGROUP_SIZE));

                // guarantee all subsequent tcgen05.st operations are ordered after all prior tcgen05.ld operations
                asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

                // scale + shift exponents + subtract lse
                #pragma unroll
                for (int i = 0; i < CONFIG::S::BN >> 1; i += 2) {
                  fma2(s[i], s[i+1], s[i], s[i+1], CONFIG::P::LAMBDA, CONFIG::P::LAMBDA, lse[i], lse[i+1]);
                }

                // exponentiate
                #pragma unroll
                for (int i = 0; i < CONFIG::S::BN >> 1; i++) {
                  s[i] = ex2_mufu(s[i]);
                }

                // apply causal mask
                #pragma unroll
                for (int i = 0; i < CONFIG::S::BN >> 2; i++) {
                  if ((CONFIG::S::BN >> 1) + i < softmax_lane_id) {
                    s[i] = 0.0f;
                  }
                }

                // f32 -> bf16
                #pragma unroll
                for (int i = 0; i < CONFIG::S::BN >> 2; i++) {
                  nv_bfloat162 packed = __float22bfloat162_rn({s[i*2], s[i*2+1]});
                  p_bf16[i] = *reinterpret_cast<uint32_t*>(&packed);
                }
              } else {
                // load lse (smem -> rmem)
                float lse[CONFIG::S::BN >> 2];
                const uint32_t lse_buf_addr = lse_pipe_addr + (((bitfield >> 4) & 0x1) * CONFIG::P::LSE_PIPE_BUFFER_SIZE) + (CONFIG::P::LSE_PIPE_BUFFER_SIZE >> 2);
                #pragma unroll
                for (int i = 0; i < CONFIG::S::BN >> 2; i += 4) {
                  const uint32_t lse_addr = lse_buf_addr + (i * sizeof(float));
                  asm volatile("ld.shared::cta.v4.b32 {%0, %1, %2, %3}, [%4];\n"
                              : "=f"(lse[i]), "=f"(lse[i+1]), "=f"(lse[i+2]), "=f"(lse[i+3]) : "r"(lse_addr) : "memory");
                }

                // wait on s.t compute mbarrier
                const uint32_t s_compute_mbar_addr = s_pipe_mbar_addr;
                mbarrier_try_wait(s_compute_mbar_addr, bitfield & 0x1);

                // guarantee all subsequent tcgen05.ld operations are ordered after all prior tcgen05.mma operations
                asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

                // load s.t (tmem -> rmem)
                const uint32_t offset = CONFIG::S::BN >> 2;
                asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];\n"
                            : "=f"(s[32]),   "=f"(s[33]),   "=f"(s[34]),   "=f"(s[35]),
                              "=f"(s[36]),   "=f"(s[37]),   "=f"(s[38]),   "=f"(s[39]),
                              "=f"(s[40]),   "=f"(s[41]),   "=f"(s[42]),   "=f"(s[43]),
                              "=f"(s[44]),   "=f"(s[45]),   "=f"(s[46]),   "=f"(s[47]),
                              "=f"(s[48]),   "=f"(s[49]),   "=f"(s[50]),   "=f"(s[51]),
                              "=f"(s[52]),   "=f"(s[53]),   "=f"(s[54]),   "=f"(s[55]),
                              "=f"(s[56]),   "=f"(s[57]),   "=f"(s[58]),   "=f"(s[59]),
                              "=f"(s[60]),   "=f"(s[61]),   "=f"(s[62]),   "=f"(s[63])
                            : "r"(s_pipe_addr + offset));

                // guarantee tcgen05.ld operations have been executed
                asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");

                // guarantee all prior tcgen05.ld operations are ordered before all subsequent tcgen05.st operations
                asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");

                // guarantee all prior tcgen05.ld operations have been executed by the other softmax wg
                asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(CONFIG::P::P_WARPGROUP_BARRIER), "r"(2 * WARPGROUP_SIZE));

                // guarantee all subsequent tcgen05.st operations are ordered after all prior tcgen05.ld operations
                asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

                // scale + shift exponents + subtract lse
                #pragma unroll
                for (int i = 0; i < CONFIG::S::BN >> 2; i += 2) {
                  fma2(s[offset + i], s[offset + i+1], s[offset + i], s[offset + i+1], CONFIG::P::LAMBDA, CONFIG::P::LAMBDA, lse[i], lse[i+1]);
                }

                // exponentiate
                #pragma unroll
                for (int i = 0; i < CONFIG::S::BN >> 2; i++) {
                  s[offset + i] = ex2_mufu(s[offset + i]);
                }

                // apply causal mask
                #pragma unroll
                for (int i = 0; i < CONFIG::S::BN >> 2; i++) {
                  if ((CONFIG::S::BN >> 1) + offset + i < softmax_lane_id) {
                    s[offset + i] = 0.0f;
                  }
                }

                // f32 -> bf16
                #pragma unroll
                for (int i = 0; i < CONFIG::S::BN >> 3; i++) {
                  nv_bfloat162 packed = __float22bfloat162_rn({s[offset + i*2], s[offset + i*2+1]});
                  p_bf16[(offset >> 1) + i] = *reinterpret_cast<uint32_t*>(&packed);
                }
              }
            }
          }

          // store p.t (rmem -> tmem)
          asm volatile("tcgen05.st.sync.aligned.32x32b.x32.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32};\n"
                      :: "r"(p_pipe_addr),
                         "r"(p_bf16[0]),  "r"(p_bf16[1]),  "r"(p_bf16[2]),  "r"(p_bf16[3]),
                         "r"(p_bf16[4]),  "r"(p_bf16[5]),  "r"(p_bf16[6]),  "r"(p_bf16[7]),
                         "r"(p_bf16[8]),  "r"(p_bf16[9]),  "r"(p_bf16[10]), "r"(p_bf16[11]),
                         "r"(p_bf16[12]), "r"(p_bf16[13]), "r"(p_bf16[14]), "r"(p_bf16[15]),
                         "r"(p_bf16[16]), "r"(p_bf16[17]), "r"(p_bf16[18]), "r"(p_bf16[19]),
                         "r"(p_bf16[20]), "r"(p_bf16[21]), "r"(p_bf16[22]), "r"(p_bf16[23]),
                         "r"(p_bf16[24]), "r"(p_bf16[25]), "r"(p_bf16[26]), "r"(p_bf16[27]),
                         "r"(p_bf16[28]), "r"(p_bf16[29]), "r"(p_bf16[30]), "r"(p_bf16[31]));

          // guarantee tcgen05.st operations have been executed
          asm volatile("tcgen05.wait::st.sync.aligned;\n" ::: "memory");

          // guarantee all prior tcgen05.st operations are ordered before all subsequent tcgen05.mma operations
          asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");

          // cta 0 and cta 1 execute arrive operation on cta 0 p.t softmax mbarrier
          if (elect_thread()) {
            const uint32_t p_softmax_mbar_addr = p_pipe_mbar_addr & 0xFEFFFFFF;
            asm volatile("mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [%0];\n" :: "r"(p_softmax_mbar_addr) : "memory");
          }
        }

        // second dP.t tile
        {
          uint32_t dS_bf16[CONFIG::dP::BN >> 2] = {0};
          if (cta_rank == 0) {
            // multiply p.t by softmax scale
            #pragma unroll
            for (int i = 0; i < CONFIG::S::BN >> 1; i += 2) {
              mul2(s[i], s[i+1], s[i], s[i+1], CONFIG::dS::LAMBDA, CONFIG::dS::LAMBDA);
            }

            // wait on dP.t compute mbarrier
            const uint32_t dP_compute_mbar_addr = dP_pipe_mbar_addr;
            mbarrier_try_wait(dP_compute_mbar_addr, (bitfield >> 1) & 0x1);

            // guarantee all subsequent tcgen05.ld operations are ordered after all prior tcgen05.mma operations
            asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

            // load dP.t (tmem -> rmem)
            float dP[CONFIG::dP::BN >> 1];
            asm volatile("tcgen05.ld.sync.aligned.32x32b.x64.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, [%64];\n"
                        : "=f"(dP[0]),    "=f"(dP[1]),    "=f"(dP[2]),    "=f"(dP[3]),
                          "=f"(dP[4]),    "=f"(dP[5]),    "=f"(dP[6]),    "=f"(dP[7]),
                          "=f"(dP[8]),    "=f"(dP[9]),    "=f"(dP[10]),   "=f"(dP[11]),
                          "=f"(dP[12]),   "=f"(dP[13]),   "=f"(dP[14]),   "=f"(dP[15]),
                          "=f"(dP[16]),   "=f"(dP[17]),   "=f"(dP[18]),   "=f"(dP[19]),
                          "=f"(dP[20]),   "=f"(dP[21]),   "=f"(dP[22]),   "=f"(dP[23]),
                          "=f"(dP[24]),   "=f"(dP[25]),   "=f"(dP[26]),   "=f"(dP[27]),
                          "=f"(dP[28]),   "=f"(dP[29]),   "=f"(dP[30]),   "=f"(dP[31]),
                          "=f"(dP[32]),   "=f"(dP[33]),   "=f"(dP[34]),   "=f"(dP[35]),
                          "=f"(dP[36]),   "=f"(dP[37]),   "=f"(dP[38]),   "=f"(dP[39]),
                          "=f"(dP[40]),   "=f"(dP[41]),   "=f"(dP[42]),   "=f"(dP[43]),
                          "=f"(dP[44]),   "=f"(dP[45]),   "=f"(dP[46]),   "=f"(dP[47]),
                          "=f"(dP[48]),   "=f"(dP[49]),   "=f"(dP[50]),   "=f"(dP[51]),
                          "=f"(dP[52]),   "=f"(dP[53]),   "=f"(dP[54]),   "=f"(dP[55]),
                          "=f"(dP[56]),   "=f"(dP[57]),   "=f"(dP[58]),   "=f"(dP[59]),
                          "=f"(dP[60]),   "=f"(dP[61]),   "=f"(dP[62]),   "=f"(dP[63])
                        : "r"(dP_pipe_addr));

            // guarantee tcgen05.ld operations have been executed
            asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");

            // guarantee all prior tcgen05.ld operations are ordered before all subsequent tcgen05.st operations
            asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");

            // guarantee all prior tcgen05.ld operations have been executed by the other softmax wg
            asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(CONFIG::dS::dS_WARPGROUP_BARRIER), "r"(2 * WARPGROUP_SIZE));

            // guarantee all subsequent tcgen05.st operations are ordered after all prior tcgen05.ld operations
            asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

            // wait on delta load mbarrier
            const uint32_t delta_load_mbar_addr = delta_pipe_mbar_addr + (((bitfield >> 4) & 0x1) * 16);
            mbarrier_try_wait(delta_load_mbar_addr, (bitfield >> 5) & 0x1);

            // compute dS.t
            #pragma unroll
            for (int iter_stage = 0; iter_stage < CONFIG::dS::STAGES; iter_stage++) {
              const uint32_t stage_offset = iter_stage * CONFIG::dS::STAGE_K;

              // load delta (smem -> rmem)
              float delta[CONFIG::dS::STAGE_K];
              const uint32_t delta_buf_addr = delta_pipe_addr + (((bitfield >> 4) & 0x1) * CONFIG::dS::DELTA_PIPE_BUFFER_SIZE);
              #pragma unroll
              for (int i = 0; i < CONFIG::dS::STAGE_K; i += 4) {
                const uint32_t delta_addr = delta_buf_addr + ((stage_offset + i) * sizeof(float));
                asm volatile("ld.shared::cta.v4.b32 {%0, %1, %2, %3}, [%4];\n"
                            : "=f"(delta[i]), "=f"(delta[i+1]), "=f"(delta[i+2]), "=f"(delta[i+3]) : "r"(delta_addr) : "memory");
              }
              // subtract delta
              #pragma unroll
              for (int i = 0; i < CONFIG::dS::STAGE_K; i += 2) {
                sub2(dP[stage_offset + i], dP[stage_offset + i+1], dP[stage_offset + i], dP[stage_offset + i+1], delta[i], delta[i+1]);
              }

              // multiply by p.t
              #pragma unroll
              for (int i = 0; i < CONFIG::dS::STAGE_K; i += 2) {
                mul2(dP[stage_offset + i], dP[stage_offset + i+1], dP[stage_offset + i], dP[stage_offset + i+1], s[stage_offset + i], s[stage_offset + i+1]);
              }

              // f32 -> bf16
              #pragma unroll
              for (int i = 0; i < CONFIG::dS::STAGE_K >> 1; i++) {
                nv_bfloat162 packed = __float22bfloat162_rn({dP[stage_offset + i*2], dP[stage_offset + i*2+1]});
                dS_bf16[(iter_stage * (CONFIG::dS::STAGE_K >> 1)) + i] = *reinterpret_cast<uint32_t*>(&packed);
              }
            }
          } else {
            if (softmax_warpgroup_id == 0) {
              if (softmax_warp_id == 0) {
                // multiply p.t by softmax scale
                #pragma unroll
                for (int i = 0; i < CONFIG::S::BN >> 1; i += 2) {
                  mul2(s[i], s[i+1], s[i], s[i+1], CONFIG::dS::LAMBDA, CONFIG::dS::LAMBDA);
                }

                // wait on dP.t compute mbarrier
                const uint32_t dP_compute_mbar_addr = dP_pipe_mbar_addr;
                mbarrier_try_wait(dP_compute_mbar_addr, (bitfield >> 1) & 0x1);

                // guarantee all subsequent tcgen05.ld operations are ordered after all prior tcgen05.mma operations
                asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

                // load dP.t (tmem -> rmem)
                float dP[CONFIG::dP::BN >> 1];
                asm volatile("tcgen05.ld.sync.aligned.32x32b.x64.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, [%64];\n"
                            : "=f"(dP[0]),    "=f"(dP[1]),    "=f"(dP[2]),    "=f"(dP[3]),
                              "=f"(dP[4]),    "=f"(dP[5]),    "=f"(dP[6]),    "=f"(dP[7]),
                              "=f"(dP[8]),    "=f"(dP[9]),    "=f"(dP[10]),   "=f"(dP[11]),
                              "=f"(dP[12]),   "=f"(dP[13]),   "=f"(dP[14]),   "=f"(dP[15]),
                              "=f"(dP[16]),   "=f"(dP[17]),   "=f"(dP[18]),   "=f"(dP[19]),
                              "=f"(dP[20]),   "=f"(dP[21]),   "=f"(dP[22]),   "=f"(dP[23]),
                              "=f"(dP[24]),   "=f"(dP[25]),   "=f"(dP[26]),   "=f"(dP[27]),
                              "=f"(dP[28]),   "=f"(dP[29]),   "=f"(dP[30]),   "=f"(dP[31]),
                              "=f"(dP[32]),   "=f"(dP[33]),   "=f"(dP[34]),   "=f"(dP[35]),
                              "=f"(dP[36]),   "=f"(dP[37]),   "=f"(dP[38]),   "=f"(dP[39]),
                              "=f"(dP[40]),   "=f"(dP[41]),   "=f"(dP[42]),   "=f"(dP[43]),
                              "=f"(dP[44]),   "=f"(dP[45]),   "=f"(dP[46]),   "=f"(dP[47]),
                              "=f"(dP[48]),   "=f"(dP[49]),   "=f"(dP[50]),   "=f"(dP[51]),
                              "=f"(dP[52]),   "=f"(dP[53]),   "=f"(dP[54]),   "=f"(dP[55]),
                              "=f"(dP[56]),   "=f"(dP[57]),   "=f"(dP[58]),   "=f"(dP[59]),
                              "=f"(dP[60]),   "=f"(dP[61]),   "=f"(dP[62]),   "=f"(dP[63])
                            : "r"(dP_pipe_addr));

                // guarantee tcgen05.ld operations have been executed
                asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");

                // guarantee all prior tcgen05.ld operations are ordered before all subsequent tcgen05.st operations
                asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");

                // guarantee all prior tcgen05.ld operations have been executed by the other softmax wg
                asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(CONFIG::dS::dS_WARPGROUP_BARRIER), "r"(2 * WARPGROUP_SIZE));

                // guarantee all subsequent tcgen05.st operations are ordered after all prior tcgen05.ld operations
                asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

                // wait on delta load mbarrier
                const uint32_t delta_load_mbar_addr = delta_pipe_mbar_addr + (((bitfield >> 4) & 0x1) * 16);
                mbarrier_try_wait(delta_load_mbar_addr, (bitfield >> 5) & 0x1);

                // compute dS.t
                #pragma unroll
                for (int iter_stage = 0; iter_stage < CONFIG::dS::STAGES; iter_stage++) {
                  const uint32_t stage_offset = iter_stage * CONFIG::dS::STAGE_K;

                  // load delta (smem -> rmem)
                  float delta[CONFIG::dS::STAGE_K];
                  const uint32_t delta_buf_addr = delta_pipe_addr + (((bitfield >> 4) & 0x1) * CONFIG::dS::DELTA_PIPE_BUFFER_SIZE);
                  #pragma unroll
                  for (int i = 0; i < CONFIG::dS::STAGE_K; i += 4) {
                    const uint32_t delta_addr = delta_buf_addr + ((stage_offset + i) * sizeof(float));
                    asm volatile("ld.shared::cta.v4.b32 {%0, %1, %2, %3}, [%4];\n"
                                : "=f"(delta[i]), "=f"(delta[i+1]), "=f"(delta[i+2]), "=f"(delta[i+3]) : "r"(delta_addr) : "memory");
                  }
                  // subtract delta
                  #pragma unroll
                  for (int i = 0; i < CONFIG::dS::STAGE_K; i += 2) {
                    sub2(dP[stage_offset + i], dP[stage_offset + i+1], dP[stage_offset + i], dP[stage_offset + i+1], delta[i], delta[i+1]);
                  }

                  // multiply by p.t
                  #pragma unroll
                  for (int i = 0; i < CONFIG::dS::STAGE_K; i += 2) {
                    mul2(dP[stage_offset + i], dP[stage_offset + i+1], dP[stage_offset + i], dP[stage_offset + i+1], s[stage_offset + i], s[stage_offset + i+1]);
                  }

                  // f32 -> bf16
                  #pragma unroll
                  for (int i = 0; i < CONFIG::dS::STAGE_K >> 1; i++) {
                    nv_bfloat162 packed = __float22bfloat162_rn({dP[stage_offset + i*2], dP[stage_offset + i*2+1]});
                    dS_bf16[(iter_stage * (CONFIG::dS::STAGE_K >> 1)) + i] = *reinterpret_cast<uint32_t*>(&packed);
                  }
                }
              } else if (softmax_warp_id == 1) {
                // multiply p.t by softmax scale
                const uint32_t s_offset = CONFIG::S::BN >> 2;
                #pragma unroll
                for (int i = 0; i < CONFIG::S::BN >> 2; i += 2) {
                  mul2(s[s_offset + i], s[s_offset + i+1], s[s_offset + i], s[s_offset + i+1], CONFIG::dS::LAMBDA, CONFIG::dS::LAMBDA);
                }

                // wait on dP.t compute mbarrier
                const uint32_t dP_compute_mbar_addr = dP_pipe_mbar_addr;
                mbarrier_try_wait(dP_compute_mbar_addr, (bitfield >> 1) & 0x1);

                // guarantee all subsequent tcgen05.ld operations are ordered after all prior tcgen05.mma operations
                asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

                // load dP.t (tmem -> rmem)
                const uint32_t offset = CONFIG::dP::BN >> 2;
                float dP[CONFIG::dP::BN >> 2];
                asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];\n"
                            : "=f"(dP[0]),    "=f"(dP[1]),    "=f"(dP[2]),    "=f"(dP[3]),
                              "=f"(dP[4]),    "=f"(dP[5]),    "=f"(dP[6]),    "=f"(dP[7]),
                              "=f"(dP[8]),    "=f"(dP[9]),    "=f"(dP[10]),   "=f"(dP[11]),
                              "=f"(dP[12]),   "=f"(dP[13]),   "=f"(dP[14]),   "=f"(dP[15]),
                              "=f"(dP[16]),   "=f"(dP[17]),   "=f"(dP[18]),   "=f"(dP[19]),
                              "=f"(dP[20]),   "=f"(dP[21]),   "=f"(dP[22]),   "=f"(dP[23]),
                              "=f"(dP[24]),   "=f"(dP[25]),   "=f"(dP[26]),   "=f"(dP[27]),
                              "=f"(dP[28]),   "=f"(dP[29]),   "=f"(dP[30]),   "=f"(dP[31])
                            : "r"(dP_pipe_addr + offset));

                // guarantee tcgen05.ld operations have been executed
                asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");

                // guarantee all prior tcgen05.ld operations are ordered before all subsequent tcgen05.st operations
                asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");

                // guarantee all prior tcgen05.ld operations have been executed by the other softmax wg
                asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(CONFIG::dS::dS_WARPGROUP_BARRIER), "r"(2 * WARPGROUP_SIZE));

                // guarantee all subsequent tcgen05.st operations are ordered after all prior tcgen05.ld operations
                asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

                // wait on delta load mbarrier
                const uint32_t delta_load_mbar_addr = delta_pipe_mbar_addr + (((bitfield >> 4) & 0x1) * 16);
                mbarrier_try_wait(delta_load_mbar_addr, (bitfield >> 5) & 0x1);

                // compute dS.t
                #pragma unroll
                for (int iter_stage = 0; iter_stage < CONFIG::dS::STAGES >> 1; iter_stage++) {
                  const uint32_t stage_offset = iter_stage * CONFIG::dS::STAGE_K;

                  // load delta (smem -> rmem)
                  float delta[CONFIG::dS::STAGE_K];
                  const uint32_t delta_buf_addr = delta_pipe_addr + (((bitfield >> 4) & 0x1) * CONFIG::dS::DELTA_PIPE_BUFFER_SIZE);
                  #pragma unroll
                  for (int i = 0; i < CONFIG::dS::STAGE_K; i += 4) {
                    const uint32_t delta_addr = delta_buf_addr + ((offset + stage_offset + i) * sizeof(float));
                    asm volatile("ld.shared::cta.v4.b32 {%0, %1, %2, %3}, [%4];\n"
                                : "=f"(delta[i]), "=f"(delta[i+1]), "=f"(delta[i+2]), "=f"(delta[i+3]) : "r"(delta_addr) : "memory");
                  }
                  // subtract delta
                  #pragma unroll
                  for (int i = 0; i < CONFIG::dS::STAGE_K; i += 2) {
                    sub2(dP[stage_offset + i], dP[stage_offset + i+1], dP[stage_offset + i], dP[stage_offset + i+1], delta[i], delta[i+1]);
                  }

                  // multiply by p.t
                  #pragma unroll
                  for (int i = 0; i < CONFIG::dS::STAGE_K; i += 2) {
                    mul2(dP[stage_offset + i], dP[stage_offset + i+1], dP[stage_offset + i], dP[stage_offset + i+1], s[s_offset + stage_offset + i], s[s_offset + stage_offset + i+1]);
                  }

                  // f32 -> bf16
                  #pragma unroll
                  for (int i = 0; i < CONFIG::dS::STAGE_K >> 1; i++) {
                    nv_bfloat162 packed = __float22bfloat162_rn({dP[stage_offset + i*2], dP[stage_offset + i*2+1]});
                    dS_bf16[(offset >> 1) + (iter_stage * (CONFIG::dS::STAGE_K >> 1)) + i] = *reinterpret_cast<uint32_t*>(&packed);
                  }
                }
              } else {
                // wait on dP.t compute mbarrier
                const uint32_t dP_compute_mbar_addr = dP_pipe_mbar_addr;
                mbarrier_try_wait(dP_compute_mbar_addr, (bitfield >> 1) & 0x1);

                // guarantee all subsequent tcgen05.st operations are ordered after all prior tcgen05.mma operations
                asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

                // guarantee all prior tcgen05.ld operations have been executed by the other softmax wg
                asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(CONFIG::dS::dS_WARPGROUP_BARRIER), "r"(2 * WARPGROUP_SIZE));

                // wait on delta load mbarrier
                const uint32_t delta_load_mbar_addr = delta_pipe_mbar_addr + (((bitfield >> 4) & 0x1) * 16);
                mbarrier_try_wait(delta_load_mbar_addr, (bitfield >> 5) & 0x1);              }
            } else {
              if (softmax_warp_id == 0 || softmax_warp_id == 1) {
                // multiply p.t by softmax scale
                #pragma unroll
                for (int i = 0; i < CONFIG::S::BN >> 1; i += 2) {
                  mul2(s[i], s[i+1], s[i], s[i+1], CONFIG::dS::LAMBDA, CONFIG::dS::LAMBDA);
                }

                // wait on dP.t compute mbarrier
                const uint32_t dP_compute_mbar_addr = dP_pipe_mbar_addr;
                mbarrier_try_wait(dP_compute_mbar_addr, (bitfield >> 1) & 0x1);

                // guarantee all subsequent tcgen05.ld operations are ordered after all prior tcgen05.mma operations
                asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

                // load dP.t (tmem -> rmem)
                float dP[CONFIG::dP::BN >> 1];
                asm volatile("tcgen05.ld.sync.aligned.32x32b.x64.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, [%64];\n"
                            : "=f"(dP[0]),    "=f"(dP[1]),    "=f"(dP[2]),    "=f"(dP[3]),
                              "=f"(dP[4]),    "=f"(dP[5]),    "=f"(dP[6]),    "=f"(dP[7]),
                              "=f"(dP[8]),    "=f"(dP[9]),    "=f"(dP[10]),   "=f"(dP[11]),
                              "=f"(dP[12]),   "=f"(dP[13]),   "=f"(dP[14]),   "=f"(dP[15]),
                              "=f"(dP[16]),   "=f"(dP[17]),   "=f"(dP[18]),   "=f"(dP[19]),
                              "=f"(dP[20]),   "=f"(dP[21]),   "=f"(dP[22]),   "=f"(dP[23]),
                              "=f"(dP[24]),   "=f"(dP[25]),   "=f"(dP[26]),   "=f"(dP[27]),
                              "=f"(dP[28]),   "=f"(dP[29]),   "=f"(dP[30]),   "=f"(dP[31]),
                              "=f"(dP[32]),   "=f"(dP[33]),   "=f"(dP[34]),   "=f"(dP[35]),
                              "=f"(dP[36]),   "=f"(dP[37]),   "=f"(dP[38]),   "=f"(dP[39]),
                              "=f"(dP[40]),   "=f"(dP[41]),   "=f"(dP[42]),   "=f"(dP[43]),
                              "=f"(dP[44]),   "=f"(dP[45]),   "=f"(dP[46]),   "=f"(dP[47]),
                              "=f"(dP[48]),   "=f"(dP[49]),   "=f"(dP[50]),   "=f"(dP[51]),
                              "=f"(dP[52]),   "=f"(dP[53]),   "=f"(dP[54]),   "=f"(dP[55]),
                              "=f"(dP[56]),   "=f"(dP[57]),   "=f"(dP[58]),   "=f"(dP[59]),
                              "=f"(dP[60]),   "=f"(dP[61]),   "=f"(dP[62]),   "=f"(dP[63])
                            : "r"(dP_pipe_addr));

                // guarantee tcgen05.ld operations have been executed
                asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");

                // guarantee all prior tcgen05.ld operations are ordered before all subsequent tcgen05.st operations
                asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");

                // guarantee all prior tcgen05.ld operations have been executed by the other softmax wg
                asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(CONFIG::dS::dS_WARPGROUP_BARRIER), "r"(2 * WARPGROUP_SIZE));

                // guarantee all subsequent tcgen05.st operations are ordered after all prior tcgen05.ld operations
                asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

                // wait on delta load mbarrier
                const uint32_t delta_load_mbar_addr = delta_pipe_mbar_addr + (((bitfield >> 4) & 0x1) * 16);
                mbarrier_try_wait(delta_load_mbar_addr, (bitfield >> 5) & 0x1);

                // compute dS.t
                #pragma unroll
                for (int iter_stage = 0; iter_stage < CONFIG::dS::STAGES; iter_stage++) {
                  const uint32_t stage_offset = iter_stage * CONFIG::dS::STAGE_K;

                  // load delta (smem -> rmem)
                  float delta[CONFIG::dS::STAGE_K];
                  const uint32_t delta_buf_addr = delta_pipe_addr + (((bitfield >> 4) & 0x1) * CONFIG::dS::DELTA_PIPE_BUFFER_SIZE);
                  #pragma unroll
                  for (int i = 0; i < CONFIG::dS::STAGE_K; i += 4) {
                    const uint32_t delta_addr = delta_buf_addr + ((stage_offset + i) * sizeof(float));
                    asm volatile("ld.shared::cta.v4.b32 {%0, %1, %2, %3}, [%4];\n"
                                : "=f"(delta[i]), "=f"(delta[i+1]), "=f"(delta[i+2]), "=f"(delta[i+3]) : "r"(delta_addr) : "memory");
                  }
                  // subtract delta
                  #pragma unroll
                  for (int i = 0; i < CONFIG::dS::STAGE_K; i += 2) {
                    sub2(dP[stage_offset + i], dP[stage_offset + i+1], dP[stage_offset + i], dP[stage_offset + i+1], delta[i], delta[i+1]);
                  }

                  // multiply by p.t
                  #pragma unroll
                  for (int i = 0; i < CONFIG::dS::STAGE_K; i += 2) {
                    mul2(dP[stage_offset + i], dP[stage_offset + i+1], dP[stage_offset + i], dP[stage_offset + i+1], s[stage_offset + i], s[stage_offset + i+1]);
                  }

                  // f32 -> bf16
                  #pragma unroll
                  for (int i = 0; i < CONFIG::dS::STAGE_K >> 1; i++) {
                    nv_bfloat162 packed = __float22bfloat162_rn({dP[stage_offset + i*2], dP[stage_offset + i*2+1]});
                    dS_bf16[(iter_stage * (CONFIG::dS::STAGE_K >> 1)) + i] = *reinterpret_cast<uint32_t*>(&packed);
                  }
                }
              } else if (softmax_warp_id == 2) {
                // multiply p.t by softmax scale
                #pragma unroll
                for (int i = 0; i < CONFIG::S::BN >> 1; i += 2) {
                  mul2(s[i], s[i+1], s[i], s[i+1], CONFIG::dS::LAMBDA, CONFIG::dS::LAMBDA);
                }

                // wait on dP.t compute mbarrier
                const uint32_t dP_compute_mbar_addr = dP_pipe_mbar_addr;
                mbarrier_try_wait(dP_compute_mbar_addr, (bitfield >> 1) & 0x1);

                // guarantee all subsequent tcgen05.ld operations are ordered after all prior tcgen05.mma operations
                asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

                // load dP.t (tmem -> rmem)
                float dP[CONFIG::dP::BN >> 1];
                asm volatile("tcgen05.ld.sync.aligned.32x32b.x64.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, [%64];\n"
                            : "=f"(dP[0]),    "=f"(dP[1]),    "=f"(dP[2]),    "=f"(dP[3]),
                              "=f"(dP[4]),    "=f"(dP[5]),    "=f"(dP[6]),    "=f"(dP[7]),
                              "=f"(dP[8]),    "=f"(dP[9]),    "=f"(dP[10]),   "=f"(dP[11]),
                              "=f"(dP[12]),   "=f"(dP[13]),   "=f"(dP[14]),   "=f"(dP[15]),
                              "=f"(dP[16]),   "=f"(dP[17]),   "=f"(dP[18]),   "=f"(dP[19]),
                              "=f"(dP[20]),   "=f"(dP[21]),   "=f"(dP[22]),   "=f"(dP[23]),
                              "=f"(dP[24]),   "=f"(dP[25]),   "=f"(dP[26]),   "=f"(dP[27]),
                              "=f"(dP[28]),   "=f"(dP[29]),   "=f"(dP[30]),   "=f"(dP[31]),
                              "=f"(dP[32]),   "=f"(dP[33]),   "=f"(dP[34]),   "=f"(dP[35]),
                              "=f"(dP[36]),   "=f"(dP[37]),   "=f"(dP[38]),   "=f"(dP[39]),
                              "=f"(dP[40]),   "=f"(dP[41]),   "=f"(dP[42]),   "=f"(dP[43]),
                              "=f"(dP[44]),   "=f"(dP[45]),   "=f"(dP[46]),   "=f"(dP[47]),
                              "=f"(dP[48]),   "=f"(dP[49]),   "=f"(dP[50]),   "=f"(dP[51]),
                              "=f"(dP[52]),   "=f"(dP[53]),   "=f"(dP[54]),   "=f"(dP[55]),
                              "=f"(dP[56]),   "=f"(dP[57]),   "=f"(dP[58]),   "=f"(dP[59]),
                              "=f"(dP[60]),   "=f"(dP[61]),   "=f"(dP[62]),   "=f"(dP[63])
                            : "r"(dP_pipe_addr));

                // guarantee tcgen05.ld operations have been executed
                asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");

                // guarantee all prior tcgen05.ld operations are ordered before all subsequent tcgen05.st operations
                asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");

                // guarantee all prior tcgen05.ld operations have been executed by the other softmax wg
                asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(CONFIG::dS::dS_WARPGROUP_BARRIER), "r"(2 * WARPGROUP_SIZE));

                // guarantee all subsequent tcgen05.st operations are ordered after all prior tcgen05.ld operations
                asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

                // wait on delta load mbarrier
                const uint32_t delta_load_mbar_addr = delta_pipe_mbar_addr + (((bitfield >> 4) & 0x1) * 16);
                mbarrier_try_wait(delta_load_mbar_addr, (bitfield >> 5) & 0x1);

                // compute dS.t
                #pragma unroll
                for (int iter_stage = 0; iter_stage < CONFIG::dS::STAGES; iter_stage++) {
                  const uint32_t stage_offset = iter_stage * CONFIG::dS::STAGE_K;

                  // load delta (smem -> rmem)
                  float delta[CONFIG::dS::STAGE_K];
                  const uint32_t delta_buf_addr = delta_pipe_addr + (((bitfield >> 4) & 0x1) * CONFIG::dS::DELTA_PIPE_BUFFER_SIZE);
                  #pragma unroll
                  for (int i = 0; i < CONFIG::dS::STAGE_K; i += 4) {
                    const uint32_t delta_addr = delta_buf_addr + ((stage_offset + i) * sizeof(float));
                    asm volatile("ld.shared::cta.v4.b32 {%0, %1, %2, %3}, [%4];\n"
                                : "=f"(delta[i]), "=f"(delta[i+1]), "=f"(delta[i+2]), "=f"(delta[i+3]) : "r"(delta_addr) : "memory");
                  }
                  // subtract delta
                  #pragma unroll
                  for (int i = 0; i < CONFIG::dS::STAGE_K; i += 2) {
                    sub2(dP[stage_offset + i], dP[stage_offset + i+1], dP[stage_offset + i], dP[stage_offset + i+1], delta[i], delta[i+1]);
                  }

                  // multiply by p.t
                  #pragma unroll
                  for (int i = 0; i < CONFIG::dS::STAGE_K; i += 2) {
                    mul2(dP[stage_offset + i], dP[stage_offset + i+1], dP[stage_offset + i], dP[stage_offset + i+1], s[stage_offset + i], s[stage_offset + i+1]);
                  }

                  // f32 -> bf16
                  #pragma unroll
                  for (int i = 0; i < CONFIG::dS::STAGE_K >> 1; i++) {
                    nv_bfloat162 packed = __float22bfloat162_rn({dP[stage_offset + i*2], dP[stage_offset + i*2+1]});
                    dS_bf16[(iter_stage * (CONFIG::dS::STAGE_K >> 1)) + i] = *reinterpret_cast<uint32_t*>(&packed);
                  }
                }
              } else {
                // multiply p.t by softmax scale
                const uint32_t s_offset = CONFIG::S::BN >> 2;
                #pragma unroll
                for (int i = 0; i < CONFIG::S::BN >> 2; i += 2) {
                  mul2(s[s_offset + i], s[s_offset + i+1], s[s_offset + i], s[s_offset + i+1], CONFIG::dS::LAMBDA, CONFIG::dS::LAMBDA);
                }

                // wait on dP.t compute mbarrier
                const uint32_t dP_compute_mbar_addr = dP_pipe_mbar_addr;
                mbarrier_try_wait(dP_compute_mbar_addr, (bitfield >> 1) & 0x1);

                // guarantee all subsequent tcgen05.ld operations are ordered after all prior tcgen05.mma operations
                asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

                // load dP.t (tmem -> rmem)
                const uint32_t offset = CONFIG::dP::BN >> 2;
                float dP[CONFIG::dP::BN >> 2];
                asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];\n"
                            : "=f"(dP[0]),    "=f"(dP[1]),    "=f"(dP[2]),    "=f"(dP[3]),
                              "=f"(dP[4]),    "=f"(dP[5]),    "=f"(dP[6]),    "=f"(dP[7]),
                              "=f"(dP[8]),    "=f"(dP[9]),    "=f"(dP[10]),   "=f"(dP[11]),
                              "=f"(dP[12]),   "=f"(dP[13]),   "=f"(dP[14]),   "=f"(dP[15]),
                              "=f"(dP[16]),   "=f"(dP[17]),   "=f"(dP[18]),   "=f"(dP[19]),
                              "=f"(dP[20]),   "=f"(dP[21]),   "=f"(dP[22]),   "=f"(dP[23]),
                              "=f"(dP[24]),   "=f"(dP[25]),   "=f"(dP[26]),   "=f"(dP[27]),
                              "=f"(dP[28]),   "=f"(dP[29]),   "=f"(dP[30]),   "=f"(dP[31])
                            : "r"(dP_pipe_addr + offset));

                // guarantee tcgen05.ld operations have been executed
                asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");

                // guarantee all prior tcgen05.ld operations are ordered before all subsequent tcgen05.st operations
                asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");

                // guarantee all prior tcgen05.ld operations have been executed by the other softmax wg
                asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(CONFIG::dS::dS_WARPGROUP_BARRIER), "r"(2 * WARPGROUP_SIZE));

                // guarantee all subsequent tcgen05.st operations are ordered after all prior tcgen05.ld operations
                asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

                // wait on delta load mbarrier
                const uint32_t delta_load_mbar_addr = delta_pipe_mbar_addr + (((bitfield >> 4) & 0x1) * 16);
                mbarrier_try_wait(delta_load_mbar_addr, (bitfield >> 5) & 0x1);

                // compute dS.t
                #pragma unroll
                for (int iter_stage = 0; iter_stage < CONFIG::dS::STAGES >> 1; iter_stage++) {
                  const uint32_t stage_offset = iter_stage * CONFIG::dS::STAGE_K;

                  // load delta (smem -> rmem)
                  float delta[CONFIG::dS::STAGE_K];
                  const uint32_t delta_buf_addr = delta_pipe_addr + (((bitfield >> 4) & 0x1) * CONFIG::dS::DELTA_PIPE_BUFFER_SIZE);
                  #pragma unroll
                  for (int i = 0; i < CONFIG::dS::STAGE_K; i += 4) {
                    const uint32_t delta_addr = delta_buf_addr + ((offset + stage_offset + i) * sizeof(float));
                    asm volatile("ld.shared::cta.v4.b32 {%0, %1, %2, %3}, [%4];\n"
                                : "=f"(delta[i]), "=f"(delta[i+1]), "=f"(delta[i+2]), "=f"(delta[i+3]) : "r"(delta_addr) : "memory");
                  }
                  // subtract delta
                  #pragma unroll
                  for (int i = 0; i < CONFIG::dS::STAGE_K; i += 2) {
                    sub2(dP[stage_offset + i], dP[stage_offset + i+1], dP[stage_offset + i], dP[stage_offset + i+1], delta[i], delta[i+1]);
                  }

                  // multiply by p.t
                  #pragma unroll
                  for (int i = 0; i < CONFIG::dS::STAGE_K; i += 2) {
                    mul2(dP[stage_offset + i], dP[stage_offset + i+1], dP[stage_offset + i], dP[stage_offset + i+1], s[s_offset + stage_offset + i], s[s_offset + stage_offset + i+1]);
                  }

                  // f32 -> bf16
                  #pragma unroll
                  for (int i = 0; i < CONFIG::dS::STAGE_K >> 1; i++) {
                    nv_bfloat162 packed = __float22bfloat162_rn({dP[stage_offset + i*2], dP[stage_offset + i*2+1]});
                    dS_bf16[(offset >> 1) + (iter_stage * (CONFIG::dS::STAGE_K >> 1)) + i] = *reinterpret_cast<uint32_t*>(&packed);
                  }
                }
              }
            }
          }

          // store dS.t (rmem -> tmem)
          asm volatile("tcgen05.st.sync.aligned.32x32b.x32.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32};\n"
                      :: "r"(dS_pipe_addr),
                         "r"(dS_bf16[0]),   "r"(dS_bf16[1]),   "r"(dS_bf16[2]),   "r"(dS_bf16[3]),
                         "r"(dS_bf16[4]),   "r"(dS_bf16[5]),   "r"(dS_bf16[6]),   "r"(dS_bf16[7]),
                         "r"(dS_bf16[8]),   "r"(dS_bf16[9]),   "r"(dS_bf16[10]),  "r"(dS_bf16[11]),
                         "r"(dS_bf16[12]),  "r"(dS_bf16[13]),  "r"(dS_bf16[14]),  "r"(dS_bf16[15]),
                         "r"(dS_bf16[16]),  "r"(dS_bf16[17]),  "r"(dS_bf16[18]),  "r"(dS_bf16[19]),
                         "r"(dS_bf16[20]),  "r"(dS_bf16[21]),  "r"(dS_bf16[22]),  "r"(dS_bf16[23]),
                         "r"(dS_bf16[24]),  "r"(dS_bf16[25]),  "r"(dS_bf16[26]),  "r"(dS_bf16[27]),
                         "r"(dS_bf16[28]),  "r"(dS_bf16[29]),  "r"(dS_bf16[30]),  "r"(dS_bf16[31]));

          // guarantee tcgen05.st operations have been executed
          asm volatile("tcgen05.wait::st.sync.aligned;\n" ::: "memory");

          // guarantee all prior tcgen05.st operations are ordered before all subsequent tcgen05.mma operations
          asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");

          // cta 0 and cta 1 execute arrive operation on cta 0 dS.t compute mbarrier
          if (elect_thread()) {
            const uint32_t dS_compute_mbar_addr = dS_pipe_mbar_addr & 0xFEFFFFFF;
            asm volatile("mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [%0];\n" :: "r"(dS_compute_mbar_addr) : "memory");
          }

          // wait on dS mma mbarrier
          const uint32_t dS_mma_mbar_addr = dS_pipe_mbar_addr_dQ + (cta_rank * 16) + 8;
          mbarrier_try_wait(dS_mma_mbar_addr, (bitfield >> 17) & 0x1);

          // store dS
          if (cta_rank == softmax_warpgroup_id) {
            const uint32_t dS_buf_addr = dS_pipe_addr_dQ + (cta_rank * CONFIG::dQ::dS_PIPE_BUFFER_SIZE);
            const uint32_t warp_base_addr = dS_buf_addr + (softmax_warp_id * 32 * CONFIG::dQ::dS_PIPE_BUFFER_WIDTH);
            const uint32_t swizzle_base_addr = warp_base_addr + ((lane_id >> 3) * 8 * CONFIG::dQ::dS_PIPE_BUFFER_WIDTH);

            const uint32_t row = lane_id & 0x7;
            const uint32_t row_offset = row * CONFIG::dQ::dS_PIPE_BUFFER_WIDTH;

            // store dS (rmem -> smem)
            #pragma unroll
            for (int i = 0; i < CONFIG::dP::BN >> 4; i++) {
              const uint32_t swizzle_col = i ^ row;
              const uint32_t swizzle_offset = row_offset + (swizzle_col * 16);

              const uint32_t swizzle_addr = swizzle_base_addr + swizzle_offset;
              const uint32_t idx = i * 4;
              asm volatile("st.shared::cta.v4.b32 [%0], {%1, %2, %3, %4};\n"
                          :: "r"(swizzle_addr), "r"(dS_bf16[idx]), "r"(dS_bf16[idx+1]), "r"(dS_bf16[idx+2]), "r"(dS_bf16[idx+3]) : "memory");
            }

            // order all prior generic proxy writes (dS) and reads (lse + delta) before all subsequent async proxy writes (lse + delta) and reads (dS)
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");

            // order all prior generic proxy writes before all subsequent generic proxy writes
            asm volatile("bar.warp.sync %0;\n" :: "n"(0xFFFFFFFF) : "memory");

            if (elect_thread()) {
              // order all prior generic proxy writes (dS) and reads (lse + delta) before all subsequent generic proxy writes
              asm volatile("fence.release.cta;\n" ::: "memory");

              // cta 0 executes arrive operation on cta 0 dS store mbarrier
              // cta 1 executes arrive operation on cta 1 ds relay mbarrier
              const uint32_t dS_mbar_addr = (cta_rank == 0) ? dS_pipe_mbar_addr_dQ : dS_relay_mbar_addr;
              asm volatile("mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0];\n" :: "r"(dS_mbar_addr) : "memory");

              // cta 0 / cta 1 executes arrive operation on cta 0 / cta 1 lse drain mbarrier
              const uint32_t lse_drain_mbar_addr = lse_pipe_mbar_addr + (((bitfield >> 4) & 0x1) * 16) + 8;
              asm volatile("mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0];\n" :: "r"(lse_drain_mbar_addr) : "memory");

              // cta 0 / cta 1 executes arrive operation on cta 0 / cta 1 delta drain mbarrier
              const uint32_t delta_drain_mbar_addr = delta_pipe_mbar_addr + (((bitfield >> 4) & 0x1) * 16) + 8;
              asm volatile("mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0];\n" :: "r"(delta_drain_mbar_addr) : "memory");
            }
          } else {
            const uint32_t dS_buf_addr = dS_pipe_addr_dQ + (cta_rank * CONFIG::dQ::dS_PIPE_BUFFER_SIZE);
            const uint32_t warp_base_addr_peer = (dS_buf_addr + (softmax_warp_id * 32 * CONFIG::dQ::dS_PIPE_BUFFER_WIDTH)) ^ (0x1 << 24);

            const uint32_t warp_base_addr = dS_stage_addr + (softmax_warp_id * CONFIG::dQ::dS_STAGE_WARP_SIZE);
            const uint32_t swizzle_base_addr = warp_base_addr + ((lane_id >> 3) * 8 * CONFIG::dQ::dS_PIPE_BUFFER_WIDTH);

            const uint32_t row = lane_id & 0x7;
            const uint32_t row_offset = row * CONFIG::dQ::dS_PIPE_BUFFER_WIDTH;

            // stage dS (rmem -> smem)
            #pragma unroll
            for (int i = 0; i < CONFIG::dP::BN >> 4; i++) {
              const uint32_t swizzle_col = i ^ row;
              const uint32_t swizzle_offset = row_offset + (swizzle_col * 16);

              const uint32_t swizzle_addr = swizzle_base_addr + swizzle_offset;
              const uint32_t idx = i * 4;
              asm volatile("st.shared::cta.v4.b32 [%0], {%1, %2, %3, %4};\n"
                          :: "r"(swizzle_addr), "r"(dS_bf16[idx]), "r"(dS_bf16[idx+1]), "r"(dS_bf16[idx+2]), "r"(dS_bf16[idx+3]) : "memory");
            }

            // order all prior generic proxy writes (dS) and reads (lse + delta) before all subsequent async proxy writes (lse + delta) and reads (dS)
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");

            // order all prior generic proxy writes before all subsequent generic proxy writes
            asm volatile("bar.warp.sync %0;\n" :: "n"(0xFFFFFFFF) : "memory");

            if (elect_thread()) {
              // cta 0 executes arrive / expect-tx operation on cta 1 dS relay mbarrier
              // cta 1 executes arrive / expect-tx operation on cta 0 dS store mbarrier
              const uint32_t dS_mbar_addr = (cta_rank == 0) ? (dS_relay_mbar_addr | (0x1 << 24)) : ((dS_pipe_mbar_addr_dQ + 16) & 0xFEFFFFFF);
              asm volatile("mbarrier.arrive.expect_tx.relaxed.cluster.shared::cluster.b64 _, [%0], %1;\n"
                          :: "r"(dS_mbar_addr), "n"(CONFIG::dQ::dS_STAGE_WARP_SIZE) : "memory");

              // store dS (smem -> dsmem)
              asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                          :: "r"(warp_base_addr_peer), "r"(warp_base_addr), "n"(CONFIG::dQ::dS_STAGE_WARP_SIZE), "r"(dS_mbar_addr) : "memory");

              // order all prior generic proxy writes (dS) and reads (lse + delta) before all subsequent generic proxy writes
              asm volatile("fence.release.cta;\n" ::: "memory");

              // cta 0 / cta 1 executes arrive operation on cta 0 / cta 1 lse drain mbarrier
              const uint32_t lse_drain_mbar_addr = lse_pipe_mbar_addr + (((bitfield >> 4) & 0x1) * 16) + 8;
              asm volatile("mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0];\n" :: "r"(lse_drain_mbar_addr) : "memory");

              // cta 0 / cta 1 executes arrive operation on cta 0 / cta 1 delta drain mbarrier
              const uint32_t delta_drain_mbar_addr = delta_pipe_mbar_addr + (((bitfield >> 4) & 0x1) * 16) + 8;
              asm volatile("mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0];\n" :: "r"(delta_drain_mbar_addr) : "memory");
            }
          }
        }

        // flip s.t compute phase when cycle through s.t compute pipe buffers
        bitfield ^= 0x1;

        // flip dP.t compute phase when cycle through dP.t compute pipe buffers
        bitfield ^= (0x1 << 1);

        // flip lse + delta load phase when cycle through lse + delta pipe buffers
        bitfield ^= (0x1 << 4);
        if (!((bitfield >> 4) & 0x1)) {
          bitfield ^= (0x1 << 5);
        }

        // flip dS mma phase when cycle through dS pipe buffers
        bitfield ^= (0x1 << 17);
      }

      for (int iter_n = task_start_n + 2; iter_n < grid_n; iter_n++) {
        // prefetch lse + delta for next s.t / dP.t tile (gmem -> smem)
        if (iter_n + 1 < grid_n && softmax_warpgroup_id == 0 && softmax_warp_id == 0 && elect_thread()) {
          // create cache policy
          uint64_t cache_policy;
          constexpr float fraction = 1.0f;
          asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, %1;\n" : "=l"(cache_policy) : "f"(fraction));

          // wait on lse drain mbarrier
          const uint32_t lse_drain_mbar_addr = lse_pipe_mbar_addr + (((bitfield >> 3) & 0x1) * 16) + 8;
          mbarrier_try_wait(lse_drain_mbar_addr, (bitfield >> 16) & 0x1);

          // cta 0 / cta 1 executes arrive / expect-tx operation on cta 0 / cta 1 lse load mbarrier
          const uint32_t lse_load_mbar_addr = lse_drain_mbar_addr - 8;
          asm volatile("mbarrier.arrive.expect_tx.relaxed.cta.shared::cta.b64 _, [%0], %1;\n"
                      :: "r"(lse_load_mbar_addr), "n"(CONFIG::P::LSE_PIPE_BUFFER_SIZE) : "memory");

          // issue lse cp.async.bulk
          const uint32_t lse_buf_addr = lse_pipe_addr + (((bitfield >> 3) & 0x1) * CONFIG::P::LSE_PIPE_BUFFER_SIZE);
          const uint64_t lse_addr = lse_base_addr + ((iter_n + 1) * CONFIG::P::LSE_PIPE_BUFFER_SIZE);
          asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
                      :: "r"(lse_buf_addr), "l"(lse_addr), "n"(CONFIG::P::LSE_PIPE_BUFFER_SIZE), "r"(lse_load_mbar_addr), "l"(cache_policy) : "memory");

          // wait on delta drain mbarrier
          const uint32_t delta_drain_mbar_addr = delta_pipe_mbar_addr + (((bitfield >> 3) & 0x1) * 16) + 8;
          mbarrier_try_wait(delta_drain_mbar_addr, (bitfield >> 16) & 0x1);

          // cta 0 / cta 1 executes arrive / expect-tx operation on cta 0 / cta 1 delta load mbarrier
          const uint32_t delta_load_mbar_addr = delta_drain_mbar_addr - 8;
          asm volatile("mbarrier.arrive.expect_tx.relaxed.cta.shared::cta.b64 _, [%0], %1;\n"
                      :: "r"(delta_load_mbar_addr), "n"(CONFIG::dS::DELTA_PIPE_BUFFER_SIZE) : "memory");

          // issue delta cp.async.bulk
          const uint32_t delta_buf_addr = delta_pipe_addr + (((bitfield >> 3) & 0x1) * CONFIG::dS::DELTA_PIPE_BUFFER_SIZE);
          const uint64_t delta_addr = delta_base_addr + ((iter_n + 1) * CONFIG::dS::DELTA_PIPE_BUFFER_SIZE);
          asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
                      :: "r"(delta_buf_addr), "l"(delta_addr), "n"(CONFIG::dS::DELTA_PIPE_BUFFER_SIZE), "r"(delta_load_mbar_addr), "l"(cache_policy) : "memory");

          // flip lse + delta drain phase when cycle through lse + delta pipe buffers
          bitfield ^= (0x1 << 3);
          if (!((bitfield >> 3) & 0x1)) {
            bitfield ^= (0x1 << 16);
          }
        }

        // wait on lse load mbarrier
        const uint32_t lse_load_mbar_addr = lse_pipe_mbar_addr + (((bitfield >> 4) & 0x1) * 16);
        mbarrier_try_wait(lse_load_mbar_addr, (bitfield >> 5) & 0x1);

        // load lse (smem -> rmem)
        float lse[CONFIG::S::BN >> 1];
        const uint32_t lse_buf_addr = lse_pipe_addr + (((bitfield >> 4) & 0x1) * CONFIG::P::LSE_PIPE_BUFFER_SIZE);
        #pragma unroll
        for (int i = 0; i < CONFIG::S::BN >> 1; i += 4) {
          const uint32_t lse_addr = lse_buf_addr + (i * sizeof(float));
          asm volatile("ld.shared::cta.v4.b32 {%0, %1, %2, %3}, [%4];\n"
                      : "=f"(lse[i]), "=f"(lse[i+1]), "=f"(lse[i+2]), "=f"(lse[i+3]) : "r"(lse_addr) : "memory");
        }

        // wait on s.t compute mbarrier
        const uint32_t s_compute_mbar_addr = s_pipe_mbar_addr;
        mbarrier_try_wait(s_compute_mbar_addr, bitfield & 0x1);

        // guarantee all subsequent tcgen05.ld operations are ordered after all prior tcgen05.mma operations
        asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

        // load s.t (tmem -> rmem)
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

        // guarantee all prior tcgen05.ld operations are ordered before all subsequent tcgen05.st operations
        asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");

        // guarantee all prior tcgen05.ld operations have been executed by the other softmax wg
        asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(CONFIG::P::P_WARPGROUP_BARRIER), "r"(2 * WARPGROUP_SIZE));

        // guarantee all subsequent tcgen05.st operations are ordered after all prior tcgen05.ld operations
        asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

        // cta 0 and cta 1 execute arrive operation on cta 0 s.t drain mbarrier
        if (softmax_warpgroup_id == 0 && softmax_warp_id == 0 && elect_thread()) {
          const uint32_t s_drain_mbar_addr = (s_compute_mbar_addr + 8) & 0xFEFFFFFF;
          asm volatile("mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [%0];\n" :: "r"(s_drain_mbar_addr) : "memory");
        }

        // scale + shift exponents + subtract lse
        #pragma unroll
        for (int i = 0; i < CONFIG::S::BN >> 1; i += 2) {
          fma2(s[i], s[i+1], s[i], s[i+1], CONFIG::P::LAMBDA, CONFIG::P::LAMBDA, lse[i], lse[i+1]);
        }

        // exponentiate
        #pragma unroll
        for (int i = 0; i < CONFIG::S::BN >> 1; i++) {
          s[i] = ex2_mufu(s[i]);
        }

        // f32 -> bf16
        uint32_t p_bf16[CONFIG::S::BN >> 2];
        #pragma unroll
        for (int i = 0; i < CONFIG::S::BN >> 2; i++) {
          nv_bfloat162 packed = __float22bfloat162_rn({s[i*2], s[i*2+1]});
          p_bf16[i] = *reinterpret_cast<uint32_t*>(&packed);
        }

        // store p.t (rmem -> tmem)
        asm volatile("tcgen05.st.sync.aligned.32x32b.x32.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32};\n"
                    :: "r"(p_pipe_addr),
                       "r"(p_bf16[0]),  "r"(p_bf16[1]),  "r"(p_bf16[2]),  "r"(p_bf16[3]),
                       "r"(p_bf16[4]),  "r"(p_bf16[5]),  "r"(p_bf16[6]),  "r"(p_bf16[7]),
                       "r"(p_bf16[8]),  "r"(p_bf16[9]),  "r"(p_bf16[10]), "r"(p_bf16[11]),
                       "r"(p_bf16[12]), "r"(p_bf16[13]), "r"(p_bf16[14]), "r"(p_bf16[15]),
                       "r"(p_bf16[16]), "r"(p_bf16[17]), "r"(p_bf16[18]), "r"(p_bf16[19]),
                       "r"(p_bf16[20]), "r"(p_bf16[21]), "r"(p_bf16[22]), "r"(p_bf16[23]),
                       "r"(p_bf16[24]), "r"(p_bf16[25]), "r"(p_bf16[26]), "r"(p_bf16[27]),
                       "r"(p_bf16[28]), "r"(p_bf16[29]), "r"(p_bf16[30]), "r"(p_bf16[31]));

        // guarantee tcgen05.st operations have been executed
        asm volatile("tcgen05.wait::st.sync.aligned;\n" ::: "memory");

        // guarantee all prior tcgen05.st operations are ordered before all subsequent tcgen05.mma operations
        asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");

        // cta 0 and cta 1 execute arrive operation on cta 0 p.t softmax mbarrier
        if (elect_thread()) {
          const uint32_t p_softmax_mbar_addr = p_pipe_mbar_addr & 0xFEFFFFFF;
          asm volatile("mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [%0];\n" :: "r"(p_softmax_mbar_addr) : "memory");
        }

        // multiply p.t by softmax scale
        #pragma unroll
        for (int i = 0; i < CONFIG::S::BN >> 1; i += 2) {
          mul2(s[i], s[i+1], s[i], s[i+1], CONFIG::dS::LAMBDA, CONFIG::dS::LAMBDA);
        }

        // wait on dP.t compute mbarrier
        const uint32_t dP_compute_mbar_addr = dP_pipe_mbar_addr;
        mbarrier_try_wait(dP_compute_mbar_addr, (bitfield >> 1) & 0x1);

        // guarantee all subsequent tcgen05.ld operations are ordered after all prior tcgen05.mma operations
        asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

        // load dP.t (tmem -> rmem)
        float dP[CONFIG::dP::BN >> 1];
        asm volatile("tcgen05.ld.sync.aligned.32x32b.x64.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, [%64];\n"
                    : "=f"(dP[0]),    "=f"(dP[1]),    "=f"(dP[2]),    "=f"(dP[3]),
                      "=f"(dP[4]),    "=f"(dP[5]),    "=f"(dP[6]),    "=f"(dP[7]),
                      "=f"(dP[8]),    "=f"(dP[9]),    "=f"(dP[10]),   "=f"(dP[11]),
                      "=f"(dP[12]),   "=f"(dP[13]),   "=f"(dP[14]),   "=f"(dP[15]),
                      "=f"(dP[16]),   "=f"(dP[17]),   "=f"(dP[18]),   "=f"(dP[19]),
                      "=f"(dP[20]),   "=f"(dP[21]),   "=f"(dP[22]),   "=f"(dP[23]),
                      "=f"(dP[24]),   "=f"(dP[25]),   "=f"(dP[26]),   "=f"(dP[27]),
                      "=f"(dP[28]),   "=f"(dP[29]),   "=f"(dP[30]),   "=f"(dP[31]),
                      "=f"(dP[32]),   "=f"(dP[33]),   "=f"(dP[34]),   "=f"(dP[35]),
                      "=f"(dP[36]),   "=f"(dP[37]),   "=f"(dP[38]),   "=f"(dP[39]),
                      "=f"(dP[40]),   "=f"(dP[41]),   "=f"(dP[42]),   "=f"(dP[43]),
                      "=f"(dP[44]),   "=f"(dP[45]),   "=f"(dP[46]),   "=f"(dP[47]),
                      "=f"(dP[48]),   "=f"(dP[49]),   "=f"(dP[50]),   "=f"(dP[51]),
                      "=f"(dP[52]),   "=f"(dP[53]),   "=f"(dP[54]),   "=f"(dP[55]),
                      "=f"(dP[56]),   "=f"(dP[57]),   "=f"(dP[58]),   "=f"(dP[59]),
                      "=f"(dP[60]),   "=f"(dP[61]),   "=f"(dP[62]),   "=f"(dP[63])
                    : "r"(dP_pipe_addr));

        // guarantee tcgen05.ld operations have been executed
        asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");

        // guarantee all prior tcgen05.ld operations are ordered before all subsequent tcgen05.st operations
        asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");

        // guarantee all prior tcgen05.ld operations have been executed by the other softmax wg
        asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(CONFIG::dS::dS_WARPGROUP_BARRIER), "r"(2 * WARPGROUP_SIZE));

        // guarantee all subsequent tcgen05.st operations are ordered after all prior tcgen05.ld operations
        asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

        // wait on delta load mbarrier
        const uint32_t delta_load_mbar_addr = delta_pipe_mbar_addr + (((bitfield >> 4) & 0x1) * 16);
        mbarrier_try_wait(delta_load_mbar_addr, (bitfield >> 5) & 0x1);

        // compute dS.t
        uint32_t dS_bf16[CONFIG::dP::BN >> 2];
        #pragma unroll
        for (int iter_stage = 0; iter_stage < CONFIG::dS::STAGES; iter_stage++) {
          const uint32_t stage_offset = iter_stage * CONFIG::dS::STAGE_K;

          // load delta (smem -> rmem)
          float delta[CONFIG::dS::STAGE_K];
          const uint32_t delta_buf_addr = delta_pipe_addr + (((bitfield >> 4) & 0x1) * CONFIG::dS::DELTA_PIPE_BUFFER_SIZE);
          #pragma unroll
          for (int i = 0; i < CONFIG::dS::STAGE_K; i += 4) {
            const uint32_t delta_addr = delta_buf_addr + ((stage_offset + i) * sizeof(float));
            asm volatile("ld.shared::cta.v4.b32 {%0, %1, %2, %3}, [%4];\n"
                        : "=f"(delta[i]), "=f"(delta[i+1]), "=f"(delta[i+2]), "=f"(delta[i+3]) : "r"(delta_addr) : "memory");
          }

          // subtract delta
          #pragma unroll
          for (int i = 0; i < CONFIG::dS::STAGE_K; i += 2) {
            sub2(dP[stage_offset + i], dP[stage_offset + i+1], dP[stage_offset + i], dP[stage_offset + i+1], delta[i], delta[i+1]);
          }

          // multiply by p.t
          #pragma unroll
          for (int i = 0; i < CONFIG::dS::STAGE_K; i += 2) {
            mul2(dP[stage_offset + i], dP[stage_offset + i+1], dP[stage_offset + i], dP[stage_offset + i+1], s[stage_offset + i], s[stage_offset + i+1]);
          }

          // f32 -> bf16
          #pragma unroll
          for (int i = 0; i < CONFIG::dS::STAGE_K >> 1; i++) {
            nv_bfloat162 packed = __float22bfloat162_rn({dP[stage_offset + i*2], dP[stage_offset + i*2+1]});
            dS_bf16[(iter_stage * (CONFIG::dS::STAGE_K >> 1)) + i] = *reinterpret_cast<uint32_t*>(&packed);
          }
        }

        // store dS.t (rmem -> tmem)
        asm volatile("tcgen05.st.sync.aligned.32x32b.x32.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32};\n"
                    :: "r"(dS_pipe_addr),
                       "r"(dS_bf16[0]),   "r"(dS_bf16[1]),   "r"(dS_bf16[2]),   "r"(dS_bf16[3]),
                       "r"(dS_bf16[4]),   "r"(dS_bf16[5]),   "r"(dS_bf16[6]),   "r"(dS_bf16[7]),
                       "r"(dS_bf16[8]),   "r"(dS_bf16[9]),   "r"(dS_bf16[10]),  "r"(dS_bf16[11]),
                       "r"(dS_bf16[12]),  "r"(dS_bf16[13]),  "r"(dS_bf16[14]),  "r"(dS_bf16[15]),
                       "r"(dS_bf16[16]),  "r"(dS_bf16[17]),  "r"(dS_bf16[18]),  "r"(dS_bf16[19]),
                       "r"(dS_bf16[20]),  "r"(dS_bf16[21]),  "r"(dS_bf16[22]),  "r"(dS_bf16[23]),
                       "r"(dS_bf16[24]),  "r"(dS_bf16[25]),  "r"(dS_bf16[26]),  "r"(dS_bf16[27]),
                       "r"(dS_bf16[28]),  "r"(dS_bf16[29]),  "r"(dS_bf16[30]),  "r"(dS_bf16[31]));

        // guarantee tcgen05.st operations have been executed
        asm volatile("tcgen05.wait::st.sync.aligned;\n" ::: "memory");

        // guarantee all prior tcgen05.st operations are ordered before all subsequent tcgen05.mma operations
        asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");

        // cta 0 and cta 1 execute arrive operation on cta 0 dS.t compute mbarrier
        if (elect_thread()) {
          const uint32_t dS_compute_mbar_addr = dS_pipe_mbar_addr & 0xFEFFFFFF;
          asm volatile("mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [%0];\n" :: "r"(dS_compute_mbar_addr) : "memory");
        }

        // wait on dS mma mbarrier
        const uint32_t dS_mma_mbar_addr = dS_pipe_mbar_addr_dQ + (cta_rank * 16) + 8;
        mbarrier_try_wait(dS_mma_mbar_addr, (bitfield >> 17) & 0x1);

        // store dS
        if (cta_rank == softmax_warpgroup_id) {
          const uint32_t dS_buf_addr = dS_pipe_addr_dQ + (cta_rank * CONFIG::dQ::dS_PIPE_BUFFER_SIZE);
          const uint32_t warp_base_addr = dS_buf_addr + (softmax_warp_id * 32 * CONFIG::dQ::dS_PIPE_BUFFER_WIDTH);
          const uint32_t swizzle_base_addr = warp_base_addr + ((lane_id >> 3) * 8 * CONFIG::dQ::dS_PIPE_BUFFER_WIDTH);

          const uint32_t row = lane_id & 0x7;
          const uint32_t row_offset = row * CONFIG::dQ::dS_PIPE_BUFFER_WIDTH;

          // store dS (rmem -> smem)
          #pragma unroll
          for (int i = 0; i < CONFIG::dP::BN >> 4; i++) {
            const uint32_t swizzle_col = i ^ row;
            const uint32_t swizzle_offset = row_offset + (swizzle_col * 16);

            const uint32_t swizzle_addr = swizzle_base_addr + swizzle_offset;
            const uint32_t idx = i * 4;
            asm volatile("st.shared::cta.v4.b32 [%0], {%1, %2, %3, %4};\n"
                        :: "r"(swizzle_addr), "r"(dS_bf16[idx]), "r"(dS_bf16[idx+1]), "r"(dS_bf16[idx+2]), "r"(dS_bf16[idx+3]) : "memory");
          }

          // order all prior generic proxy writes (dS) and reads (lse + delta) before all subsequent async proxy writes (lse + delta) and reads (dS)
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");

          // order all prior generic proxy writes before all subsequent generic proxy writes
          asm volatile("bar.warp.sync %0;\n" :: "n"(0xFFFFFFFF) : "memory");

          if (elect_thread()) {
            // order all prior generic proxy writes (dS) and reads (lse + delta) before all subsequent generic proxy writes
            asm volatile("fence.release.cta;\n" ::: "memory");

            // cta 0 executes arrive operation on cta 0 dS store mbarrier
            // cta 1 executes arrive operation on cta 1 ds relay mbarrier
            const uint32_t dS_mbar_addr = (cta_rank == 0) ? dS_pipe_mbar_addr_dQ : dS_relay_mbar_addr;
            asm volatile("mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0];\n" :: "r"(dS_mbar_addr) : "memory");

            // cta 0 / cta 1 executes arrive operation on cta 0 / cta 1 lse drain mbarrier
            const uint32_t lse_drain_mbar_addr = lse_pipe_mbar_addr + (((bitfield >> 4) & 0x1) * 16) + 8;
            asm volatile("mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0];\n" :: "r"(lse_drain_mbar_addr) : "memory");

            // cta 0 / cta 1 executes arrive operation on cta 0 / cta 1 delta drain mbarrier
            const uint32_t delta_drain_mbar_addr = delta_pipe_mbar_addr + (((bitfield >> 4) & 0x1) * 16) + 8;
            asm volatile("mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0];\n" :: "r"(delta_drain_mbar_addr) : "memory");
          }
        } else {
          const uint32_t dS_buf_addr = dS_pipe_addr_dQ + (cta_rank * CONFIG::dQ::dS_PIPE_BUFFER_SIZE);
          const uint32_t warp_base_addr_peer = (dS_buf_addr + (softmax_warp_id * 32 * CONFIG::dQ::dS_PIPE_BUFFER_WIDTH)) ^ (0x1 << 24);

          const uint32_t warp_base_addr = dS_stage_addr + (softmax_warp_id * CONFIG::dQ::dS_STAGE_WARP_SIZE);
          const uint32_t swizzle_base_addr = warp_base_addr + ((lane_id >> 3) * 8 * CONFIG::dQ::dS_PIPE_BUFFER_WIDTH);

          const uint32_t row = lane_id & 0x7;
          const uint32_t row_offset = row * CONFIG::dQ::dS_PIPE_BUFFER_WIDTH;

          // stage dS (rmem -> smem)
          #pragma unroll
          for (int i = 0; i < CONFIG::dP::BN >> 4; i++) {
            const uint32_t swizzle_col = i ^ row;
            const uint32_t swizzle_offset = row_offset + (swizzle_col * 16);

            const uint32_t swizzle_addr = swizzle_base_addr + swizzle_offset;
            const uint32_t idx = i * 4;
            asm volatile("st.shared::cta.v4.b32 [%0], {%1, %2, %3, %4};\n"
                        :: "r"(swizzle_addr), "r"(dS_bf16[idx]), "r"(dS_bf16[idx+1]), "r"(dS_bf16[idx+2]), "r"(dS_bf16[idx+3]) : "memory");
          }

          // order all prior generic proxy writes (dS) and reads (lse + delta) before all subsequent async proxy writes (lse + delta) and reads (dS)
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");

          // order all prior generic proxy writes before all subsequent generic proxy writes
          asm volatile("bar.warp.sync %0;\n" :: "n"(0xFFFFFFFF) : "memory");

          if (elect_thread()) {
            // cta 0 executes arrive / expect-tx operation on cta 1 dS relay mbarrier
            // cta 1 executes arrive / expect-tx operation on cta 0 dS store mbarrier
            const uint32_t dS_mbar_addr = (cta_rank == 0) ? (dS_relay_mbar_addr | (0x1 << 24)) : ((dS_pipe_mbar_addr_dQ + 16) & 0xFEFFFFFF);
            asm volatile("mbarrier.arrive.expect_tx.relaxed.cluster.shared::cluster.b64 _, [%0], %1;\n"
                        :: "r"(dS_mbar_addr), "n"(CONFIG::dQ::dS_STAGE_WARP_SIZE) : "memory");

            // store dS (smem -> dsmem)
            asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                        :: "r"(warp_base_addr_peer), "r"(warp_base_addr), "n"(CONFIG::dQ::dS_STAGE_WARP_SIZE), "r"(dS_mbar_addr) : "memory");

            // order all prior generic proxy writes (dS) and reads (lse + delta) before all subsequent generic proxy writes
            asm volatile("fence.release.cta;\n" ::: "memory");

            // cta 0 / cta 1 executes arrive operation on cta 0 / cta 1 lse drain mbarrier
            const uint32_t lse_drain_mbar_addr = lse_pipe_mbar_addr + (((bitfield >> 4) & 0x1) * 16) + 8;
            asm volatile("mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0];\n" :: "r"(lse_drain_mbar_addr) : "memory");

            // cta 0 / cta 1 executes arrive operation on cta 0 / cta 1 delta drain mbarrier
            const uint32_t delta_drain_mbar_addr = delta_pipe_mbar_addr + (((bitfield >> 4) & 0x1) * 16) + 8;
            asm volatile("mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0];\n" :: "r"(delta_drain_mbar_addr) : "memory");
          }
        }

        // flip s.t compute phase when cycle through s.t compute pipe buffers
        bitfield ^= 0x1;

        // flip dP.t compute phase when cycle through dP.t compute pipe buffers
        bitfield ^= (0x1 << 1);

        // flip lse + delta load phase when cycle through lse + delta pipe buffers
        bitfield ^= (0x1 << 4);
        if (!((bitfield >> 4) & 0x1)) {
          bitfield ^= (0x1 << 5);
        }

        // flip dS mma phase when cycle through dS pipe buffers
        bitfield ^= (0x1 << 17);
      }

      // wait on task full mbarrier
      const uint32_t task_full_mbar_addr = task_pipe_mbar_addr + (((bitfield >> 6) & 0x1) * 16);
      if (cta_rank == 0) {
        mbarrier_try_wait(task_full_mbar_addr, (bitfield >> 7) & 0x1);
      } else {
        mbarrier_try_wait_cluster(task_full_mbar_addr, (bitfield >> 7) & 0x1);
      }

      // load next task (smem -> rmem)
      const uint32_t task_buf_addr = __task_pipe_base_addr + (((bitfield >> 6) & 0x1) * sizeof(uint32_t));
      asm volatile("ld.shared::cta.u32 %0, [%1];\n" : "=r"(task_id) : "r"(task_buf_addr) : "memory");

      // order all prior generic proxy reads before all subsequent generic proxy writes
      asm volatile("bar.warp.sync %0;\n" :: "n"(0xFFFFFFFF) : "memory");

      // cta 0 / cta 1 execute arrive operation on cta 0 / cta 1 task empty mbarrier
      if (elect_thread()) {
        const uint32_t task_empty_mbar_addr = task_full_mbar_addr + 8;
        asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];\n" :: "r"(task_empty_mbar_addr) : "memory");
      }

      // flip task parity
      bitfield ^= (0x1 << 6);

      // flip task full phase when cycle through task pipe buffers
      if (!((bitfield >> 6) & 0x1)) {
        bitfield ^= (0x1 << 7);
      }
    }

    {
      const uint32_t num_cvt_tasks = g.B * (g.d_model / CONFIG::D) * (g.T / CONFIG::CVT::BM);

      const uint32_t row = lane_id & 0x7;
      const uint32_t load_lane_offset = ((lane_id >> 3) * 8 * CONFIG::CVT::LOAD_PIPE_BUFFER_WIDTH) + (row * CONFIG::CVT::LOAD_PIPE_BUFFER_WIDTH);
      const uint32_t store_lane_offset = ((lane_id >> 3) * 8 * CONFIG::CVT::STORE_PIPE_BUFFER_WIDTH) + (row * CONFIG::CVT::STORE_PIPE_BUFFER_WIDTH);

      const uint32_t task_pipe_mbar_addr = __mbar_base_addr + CONFIG::CVT::TASK_PIPE_MBAR_OFFSET;
      const uint32_t __load_pipe_mbar_addr = __mbar_base_addr + CONFIG::CVT::LOAD_PIPE_MBAR_OFFSET;
      const uint32_t __store_pipe_mbar_addr = __mbar_base_addr + CONFIG::CVT::STORE_PIPE_MBAR_OFFSET;

      const uint32_t buf_idx_0 = (softmax_warpgroup_id * CONFIG::CVT::STAGES) + softmax_warp_id;
      const uint32_t buf_idx_1 = buf_idx_0 + (2 * CONFIG::CVT::STAGES);

      uint32_t buf_offset_0 = 0;
      uint32_t buf_offset_1 = 0;
      #pragma unroll
      for (int i = 0; i < CONFIG::CVT::LOAD_PIPE_DEPTH; i++) {
        if (i == buf_idx_0) {
          buf_offset_0 = CONFIG::CVT::PIPE_BUFFER_OFFSET(i);
        }
        if (i == buf_idx_1) {
          buf_offset_1 = CONFIG::CVT::PIPE_BUFFER_OFFSET(i);
        } 
      }

      const uint32_t buf_addr_0 = __smem_base_addr + buf_offset_0;
      const uint32_t buf_addr_1 = __smem_base_addr + buf_offset_1;

      const uint32_t full_mbar_addr_0 = __load_pipe_mbar_addr + (buf_idx_0 * 16);
      const uint32_t full_mbar_addr_1 = __load_pipe_mbar_addr + (buf_idx_1 * 16);

      const uint32_t store_full_mbar_addr_0 = __store_pipe_mbar_addr + (buf_idx_0 * 8);
      const uint32_t store_full_mbar_addr_1 = __store_pipe_mbar_addr + (buf_idx_1 * 8);

      uint32_t task_id = (cluster_id * CLUSTER_SIZE) + cta_rank;

      #pragma unroll 1
      for (int task_idx = 0; task_id < num_cvt_tasks; task_idx++) {
        const uint32_t slot = task_idx % CONFIG::CVT::SLOTS;

        if (((bitfield >> 10) & 0x1) == softmax_warpgroup_id) {
          const bool second_slot = (slot >> 1) & 0x1;
          const uint32_t buf_base_addr = second_slot ? buf_addr_1 : buf_addr_0;

          // wait on cvt full mbarrier
          const uint32_t full_mbar_addr = second_slot ? full_mbar_addr_1 : full_mbar_addr_0;
          mbarrier_try_wait(full_mbar_addr, (bitfield >> 12) & 0x1);

          // load dQ (smem -> rmem)
          float dQ[CONFIG::CVT::BM / WARP_SIZE][CONFIG::CVT::TMA_K];
          #pragma unroll
          for (int m = 0; m < CONFIG::CVT::BM / WARP_SIZE; m++) {
            const uint32_t load_swizzle_base_addr = buf_base_addr + (m * 32 * CONFIG::CVT::LOAD_PIPE_BUFFER_WIDTH) + load_lane_offset;

            #pragma unroll
            for (int n = 0; n < CONFIG::CVT::TMA_K >> 2; n++) {
              const uint32_t swizzle_col = n ^ row;
              const uint32_t swizzle_addr = load_swizzle_base_addr + (swizzle_col * 16);
              const uint32_t idx = n * 4;
              asm volatile("ld.shared::cta.v4.b32 {%0, %1, %2, %3}, [%4];\n"
                          : "=f"(dQ[m][idx]), "=f"(dQ[m][idx+1]), "=f"(dQ[m][idx+2]), "=f"(dQ[m][idx+3]) : "r"(swizzle_addr) : "memory");
            }
          }

          // f32 -> bf16
          uint32_t dQ_bf16[CONFIG::CVT::BM / WARP_SIZE][CONFIG::CVT::TMA_K >> 1];
          #pragma unroll
          for (int m = 0; m < CONFIG::CVT::BM / WARP_SIZE; m++) {
            #pragma unroll
            for (int i = 0; i < CONFIG::CVT::TMA_K >> 1; i++) {
              asm volatile("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(dQ_bf16[m][i]) : "f"(dQ[m][i*2+1]), "f"(dQ[m][i*2]));
            }
          }

          // order all prior generic proxy reads before all subsequent generic proxy writes
          asm volatile("bar.warp.sync %0;\n" :: "n"(0xFFFFFFFF) : "memory");

          // store dQ (rmem -> smem)
          #pragma unroll
          for (int m = 0; m < CONFIG::CVT::BM / WARP_SIZE; m++) {
            const uint32_t store_swizzle_base_addr = buf_base_addr + (m * 32 * CONFIG::CVT::STORE_PIPE_BUFFER_WIDTH) + store_lane_offset;

            #pragma unroll
            for (int n = 0; n < CONFIG::CVT::TMA_K >> 3; n++) {
              const uint32_t swizzle_col = n ^ (row >> 1);
              const uint32_t swizzle_addr = store_swizzle_base_addr + (swizzle_col * 16);
              const uint32_t idx = n * 4;
              asm volatile("st.shared::cta.v4.b32 [%0], {%1, %2, %3, %4};\n"
                          :: "r"(swizzle_addr), "r"(dQ_bf16[m][idx]), "r"(dQ_bf16[m][idx+1]), "r"(dQ_bf16[m][idx+2]), "r"(dQ_bf16[m][idx+3]) : "memory");
            }
          }

          // order all prior generic proxy writes before all subsequent async proxy reads
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");

          // order all prior generic proxy writes before all subsequent generic proxy writes
          asm volatile("bar.warp.sync %0;\n" :: "n"(0xFFFFFFFF) : "memory");

          if (elect_thread()) {
            // cta 0 / cta 1 executes arrive operation on cta 0 / cta 1 store full mbarrier
            const uint32_t store_full_mbar_addr = second_slot ? store_full_mbar_addr_1 : store_full_mbar_addr_0;
            asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];\n" :: "r"(store_full_mbar_addr) : "memory");
          }
        }

        // wait on task full mbarrier
        const uint32_t task_full_mbar_addr = task_pipe_mbar_addr + (((bitfield >> 10) & 0x1) * 16);
        mbarrier_try_wait(task_full_mbar_addr, (bitfield >> 11) & 0x1);

        // load task id (smem -> rmem)
        const uint32_t task_buf_addr = __cvt_task_pipe_base_addr + (((bitfield >> 10) & 0x1) * sizeof(uint32_t));
        asm volatile("ld.shared::cta.u32 %0, [%1];\n" : "=r"(task_id) : "r"(task_buf_addr) : "memory");

        // cta 0 / cta 1 executes arrive operation on cta 0 / cta 1 task empty mbarrier
        if (elect_thread()) {
          const uint32_t task_empty_mbar_addr = task_full_mbar_addr + 8;
          asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];\n" :: "r"(task_empty_mbar_addr) : "memory");
        }

        // flip cvt task parity
        bitfield ^= (0x1 << 10);

        // flip cvt task full phase when cycle through cvt task pipe buffers
        if (!((bitfield >> 10) & 0x1)) {
          bitfield ^= (0x1 << 11);
        }

        // flip cvt full phase when cycle through cvt store pipe slots
        if (slot + 1 == CONFIG::CVT::SLOTS) {
          bitfield ^= (0x1 << 12);
        }
      }
    }
  } else {
    // relinquish registers
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(104));

    uint32_t cluster_id;
    asm volatile("mov.u32 %0, %%clusterid.x;\n" : "=r"(cluster_id));

    uint32_t cta_rank;
    asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(cta_rank));

    uint32_t lane_id;
    asm volatile("mov.u32 %0, %%laneid;\n" : "=r"(lane_id));

    const uint32_t grid_n = g.T / CONFIG::S::BN;

    const uint32_t num_tasks = g.B * (g.d_model / CONFIG::D) * (g.T / CONFIG::TASK_HEIGHT);

    const uint32_t reduction_warp_id = warp_id % 4;

    const uint32_t dQ_pipe_addr = __tmem_base_addr + CONFIG::dQ::dQ_PIPE_OFFSET + (((cta_rank * 128) + (reduction_warp_id * 32)) << 16);
    const uint32_t dK_pipe_addr = __tmem_base_addr + CONFIG::dK::dK_PIPE_OFFSET + (((cta_rank * 128) + (reduction_warp_id * 32)) << 16);
    const uint32_t dV_pipe_addr = __tmem_base_addr + CONFIG::dV::dV_PIPE_OFFSET + (((cta_rank * 128) + (reduction_warp_id * 32)) << 16);
    
    const uint32_t dQ_pipe_mbar_addr = __mbar_base_addr + CONFIG::dQ::dQ_PIPE_MBAR_OFFSET;
    const uint32_t dK_pipe_mbar_addr = __mbar_base_addr + CONFIG::dK::dK_PIPE_MBAR_OFFSET;
    const uint32_t dV_pipe_mbar_addr = __mbar_base_addr + CONFIG::dV::dV_PIPE_MBAR_OFFSET;

    const uint32_t store_pipe_addr = __smem_base_addr + CONFIG::_STORE_PIPE_OFFSET;
    const uint32_t dQ_store_pipe_mbar_addr = __mbar_base_addr + CONFIG::dQ::STORE_PIPE_MBAR_OFFSET;
    const uint32_t dKV_store_pipe_mbar_addr = __mbar_base_addr + CONFIG::dKV::STORE_PIPE_MBAR_OFFSET;

    const uint32_t dQ_store_pipe_k_addr = __smem_base_addr + CONFIG::dQ::STORE_PIPE_K_OFFSET + ((reduction_warp_id >> 1) * CONFIG::dQ::STORE_STAGES * CONFIG::dQ::STORE_PIPE_K_BUFFER_SIZE);
    const uint32_t dQ_store_pipe_k_mbar_addr = __mbar_base_addr + CONFIG::dQ::STORE_PIPE_K_FULL_MBAR_OFFSET + ((reduction_warp_id >> 1) * CONFIG::dQ::STORE_STAGES * 8);

    const uint32_t task_pipe_mbar_addr = __mbar_base_addr + CONFIG::TASK_PIPE_MBAR_OFFSET;

    uint32_t bitfield = 0xFFFF0000;

    uint64_t cache_policy;
    constexpr float fraction = 1.0f;
    asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, %1;\n" : "=l"(cache_policy) : "f"(fraction));

    for (uint32_t task_id = cluster_id; task_id < num_tasks;) {
      const task t = decode_task<CONFIG>(task_id, g.T, g.d_model);
      const uint32_t task_start_m = t.m_blk * CONFIG::TASK_HEIGHT;
      const uint32_t task_start_n = task_start_m / CONFIG::S::BN;

      for (int iter_n = task_start_n; iter_n + 1 < grid_n; iter_n++) {
        // wait on dQ compute mbarrier
        const uint32_t dQ_compute_mbar_addr = dQ_pipe_mbar_addr;
        mbarrier_try_wait(dQ_compute_mbar_addr, bitfield & 0x1);

        // guarantee all subsequent tcgen05.ld operations are ordered after all prior tcgen05.mma operations
        asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

        // load dQ (tmem -> rmem)
        float dQ[CONFIG::dQ::STORE_STAGES][CONFIG::dQ::STORE_TMA_K];
        #pragma unroll
        for (int iter_stage = 0; iter_stage < CONFIG::dQ::STORE_STAGES; iter_stage++) {
          asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];\n"
                      : "=f"(dQ[iter_stage][0]),    "=f"(dQ[iter_stage][1]),    "=f"(dQ[iter_stage][2]),    "=f"(dQ[iter_stage][3]),
                        "=f"(dQ[iter_stage][4]),    "=f"(dQ[iter_stage][5]),    "=f"(dQ[iter_stage][6]),    "=f"(dQ[iter_stage][7]),
                        "=f"(dQ[iter_stage][8]),    "=f"(dQ[iter_stage][9]),    "=f"(dQ[iter_stage][10]),   "=f"(dQ[iter_stage][11]),
                        "=f"(dQ[iter_stage][12]),   "=f"(dQ[iter_stage][13]),   "=f"(dQ[iter_stage][14]),   "=f"(dQ[iter_stage][15]),
                        "=f"(dQ[iter_stage][16]),   "=f"(dQ[iter_stage][17]),   "=f"(dQ[iter_stage][18]),   "=f"(dQ[iter_stage][19]),
                        "=f"(dQ[iter_stage][20]),   "=f"(dQ[iter_stage][21]),   "=f"(dQ[iter_stage][22]),   "=f"(dQ[iter_stage][23]),
                        "=f"(dQ[iter_stage][24]),   "=f"(dQ[iter_stage][25]),   "=f"(dQ[iter_stage][26]),   "=f"(dQ[iter_stage][27]),
                        "=f"(dQ[iter_stage][28]),   "=f"(dQ[iter_stage][29]),   "=f"(dQ[iter_stage][30]),   "=f"(dQ[iter_stage][31])
                      : "r"(dQ_pipe_addr + (iter_stage * 32)));
        }

        // guarantee tcgen05.ld operations have been executed
        asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");

        // guarantee all prior tcgen05.ld operations are ordered before all subsequent tcgen05.mma operations
        asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");

        // cta 0 and cta 1 execute arrive operation on cta 0 dQ drain mbarrier
        if (elect_thread()) {
          const uint32_t dQ_drain_mbar_addr = (dQ_pipe_mbar_addr + 8) & 0xFEFFFFFF;
          asm volatile("mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [%0];\n" :: "r"(dQ_drain_mbar_addr) : "memory");
        }

        // stage dQ (rmem -> smem)
        #pragma unroll
        for (int iter_stage = 0; iter_stage < CONFIG::dQ::STORE_STAGES; iter_stage++) {
          // wait on dQ store empty mbarrier
          const uint32_t dQ_store_empty_mbar_addr = dQ_store_pipe_mbar_addr + ((reduction_warp_id >> 1) * 16) + 8;
          mbarrier_try_wait(dQ_store_empty_mbar_addr, (bitfield >> 16) & 0x1);

          // wait on dKV store empty mbarriers
          if (iter_stage == 0 && iter_n == task_start_n) {
            #pragma unroll
            for (int i = 0; i < CONFIG::dKV::STORE_PIPE_DEPTH; i++) {
              const uint32_t dKV_store_empty_mbar_addr = dKV_store_pipe_mbar_addr + (i * 8);
              mbarrier_try_wait(dKV_store_empty_mbar_addr, (bitfield >> 17) & 0x1);
            }
          }

          const uint32_t store_buf_base_addr = store_pipe_addr + ((reduction_warp_id >> 1) * CONFIG::dQ::STORE_PIPE_BUFFER_SIZE);
          const uint32_t warp_base_addr = store_buf_base_addr + ((reduction_warp_id & 0x1) * 32 * CONFIG::dQ::STORE_PIPE_BUFFER_WIDTH);
          const uint32_t swizzle_base_addr = warp_base_addr + ((lane_id >> 3) * 8 * CONFIG::dQ::STORE_PIPE_BUFFER_WIDTH);

          // store dQ (rmem -> smem)
          const uint32_t row = lane_id & 0x7;
          const uint32_t row_offset = row * CONFIG::dQ::STORE_PIPE_BUFFER_WIDTH;
          #pragma unroll
          for (int n = 0; n < CONFIG::dQ::STORE_TMA_K >> 2; n++) {
            const uint32_t swizzle_col = n ^ row;
            const uint32_t swizzle_offset = row_offset + (swizzle_col * 16);

            const uint32_t swizzle_addr = swizzle_base_addr + swizzle_offset;
            const uint32_t idx = n * 4;
            asm volatile("st.shared::cta.v4.b32 [%0], {%1, %2, %3, %4};\n"
                        :: "r"(swizzle_addr), "f"(dQ[iter_stage][idx]), "f"(dQ[iter_stage][idx+1]), "f"(dQ[iter_stage][idx+2]), "f"(dQ[iter_stage][idx+3]) : "memory");
          }

          // order all prior generic proxy writes before all subsequent async proxy reads
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");

          // order all prior generic proxy writes before all subsequent generic proxy writes
          asm volatile("bar.warp.sync %0;\n" :: "n"(0xFFFFFFFF) : "memory");

          // cta 0 / cta 1 execute arrive operation on cta 0 / cta 1 dQ store full mbarrier
          if (elect_thread()) {
            const uint32_t dQ_store_full_mbar_addr = dQ_store_empty_mbar_addr - 8;
            asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];\n" :: "r"(dQ_store_full_mbar_addr) : "memory");
          }

          // flip dQ store empty phase when cycle through dQ store pipe buffers
          bitfield ^= (0x1 << 16);
        }

        // flip dQ compute phase when cycle through dQ compute pipe buffers
        bitfield ^= 0x1;
      }

      {
        // wait on dQ compute mbarrier
        const uint32_t dQ_compute_mbar_addr = dQ_pipe_mbar_addr;
        mbarrier_try_wait(dQ_compute_mbar_addr, bitfield & 0x1);

        // guarantee all subsequent tcgen05.ld operations are ordered after all prior tcgen05.mma operations
        asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

        // load dQ (tmem -> rmem)
        float dQ[CONFIG::dQ::STORE_STAGES][CONFIG::dQ::STORE_TMA_K];
        #pragma unroll
        for (int iter_stage = 0; iter_stage < CONFIG::dQ::STORE_STAGES; iter_stage++) {
          asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];\n"
                      : "=f"(dQ[iter_stage][0]),    "=f"(dQ[iter_stage][1]),    "=f"(dQ[iter_stage][2]),    "=f"(dQ[iter_stage][3]),
                        "=f"(dQ[iter_stage][4]),    "=f"(dQ[iter_stage][5]),    "=f"(dQ[iter_stage][6]),    "=f"(dQ[iter_stage][7]),
                        "=f"(dQ[iter_stage][8]),    "=f"(dQ[iter_stage][9]),    "=f"(dQ[iter_stage][10]),   "=f"(dQ[iter_stage][11]),
                        "=f"(dQ[iter_stage][12]),   "=f"(dQ[iter_stage][13]),   "=f"(dQ[iter_stage][14]),   "=f"(dQ[iter_stage][15]),
                        "=f"(dQ[iter_stage][16]),   "=f"(dQ[iter_stage][17]),   "=f"(dQ[iter_stage][18]),   "=f"(dQ[iter_stage][19]),
                        "=f"(dQ[iter_stage][20]),   "=f"(dQ[iter_stage][21]),   "=f"(dQ[iter_stage][22]),   "=f"(dQ[iter_stage][23]),
                        "=f"(dQ[iter_stage][24]),   "=f"(dQ[iter_stage][25]),   "=f"(dQ[iter_stage][26]),   "=f"(dQ[iter_stage][27]),
                        "=f"(dQ[iter_stage][28]),   "=f"(dQ[iter_stage][29]),   "=f"(dQ[iter_stage][30]),   "=f"(dQ[iter_stage][31])
                      : "r"(dQ_pipe_addr + (iter_stage * 32)));
        }

        // guarantee tcgen05.ld operations have been executed
        asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");

        // guarantee all prior tcgen05.ld operations are ordered before all subsequent tcgen05.mma operations
        asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");

        // cta 0 and cta 1 execute arrive operation on cta 0 dQ drain mbarrier
        if (elect_thread()) {
          const uint32_t dQ_drain_mbar_addr = (dQ_pipe_mbar_addr + 8) & 0xFEFFFFFF;
          asm volatile("mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [%0];\n" :: "r"(dQ_drain_mbar_addr) : "memory");
        }

        // stage dQ (rmem -> smem)
        #pragma unroll
        for (int iter_stage = 0; iter_stage < CONFIG::dQ::STORE_STAGES; iter_stage++) {
          const uint32_t store_buf_base_addr = dQ_store_pipe_k_addr + (iter_stage * CONFIG::dQ::STORE_PIPE_K_BUFFER_SIZE);
          const uint32_t warp_base_addr = store_buf_base_addr + ((reduction_warp_id & 0x1) * 32 * CONFIG::dQ::STORE_PIPE_K_BUFFER_WIDTH);
          const uint32_t swizzle_base_addr = warp_base_addr + ((lane_id >> 3) * 8 * CONFIG::dQ::STORE_PIPE_K_BUFFER_WIDTH);

          // store dQ (rmem -> smem)
          const uint32_t row = lane_id & 0x7;
          const uint32_t row_offset = row * CONFIG::dQ::STORE_PIPE_K_BUFFER_WIDTH;
          #pragma unroll
          for (int n = 0; n < CONFIG::dQ::STORE_TMA_K >> 2; n++) {
            const uint32_t swizzle_col = n ^ row;
            const uint32_t swizzle_offset = row_offset + (swizzle_col * 16);

            const uint32_t swizzle_addr = swizzle_base_addr + swizzle_offset;
            const uint32_t idx = n * 4;
            asm volatile("st.shared::cta.v4.b32 [%0], {%1, %2, %3, %4};\n"
                        :: "r"(swizzle_addr), "f"(dQ[iter_stage][idx]), "f"(dQ[iter_stage][idx+1]), "f"(dQ[iter_stage][idx+2]), "f"(dQ[iter_stage][idx+3]) : "memory");
          }

          // order all prior generic proxy writes before all subsequent async proxy reads
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");

          // order all prior generic proxy writes before all subsequent generic proxy writes
          asm volatile("bar.warp.sync %0;\n" :: "n"(0xFFFFFFFF) : "memory");

          // cta 0 / cta 1 execute arrive operation on cta 0 / cta 1 dQ store full mbarrier
          if (elect_thread()) {
            const uint32_t dQ_store_full_mbar_addr = dQ_store_pipe_k_mbar_addr + (iter_stage * 8);
            asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];\n" :: "r"(dQ_store_full_mbar_addr) : "memory");
          }
        }

        // flip dQ compute phase when cycle through dQ compute pipe buffers
        bitfield ^= 0x1;
      }

      {
        const uint32_t offset_m = t.row + task_start_m + (cta_rank * CONFIG::dV::BM);
        const uint32_t dKV_ticket_mbar_addr = __mbar_base_addr + CONFIG::dKV::TICKET_MBAR_OFFSET;

        // wait on dV compute mbarrier
        const uint32_t dV_compute_mbar_addr = dV_pipe_mbar_addr;
        mbarrier_try_wait(dV_compute_mbar_addr, (bitfield >> 1) & 0x1);

        // guarantee all subsequent tcgen05.ld operations are ordered after all prior tcgen05.mma operations
        asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

        // store dV tiles 0 and 1 (tmem -> rmem -> gmem)
        #pragma unroll
        for (int iter_buf = 0; iter_buf < CONFIG::dKV::STORE_PIPE_DEPTH; iter_buf++) {
          // load dV (tmem -> rmem)
          float dV[CONFIG::dKV::STORE_TMA_K];
          asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];\n"
                      : "=f"(dV[0]),    "=f"(dV[1]),    "=f"(dV[2]),    "=f"(dV[3]),
                        "=f"(dV[4]),    "=f"(dV[5]),    "=f"(dV[6]),    "=f"(dV[7]),
                        "=f"(dV[8]),    "=f"(dV[9]),    "=f"(dV[10]),   "=f"(dV[11]),
                        "=f"(dV[12]),   "=f"(dV[13]),   "=f"(dV[14]),   "=f"(dV[15]),
                        "=f"(dV[16]),   "=f"(dV[17]),   "=f"(dV[18]),   "=f"(dV[19]),
                        "=f"(dV[20]),   "=f"(dV[21]),   "=f"(dV[22]),   "=f"(dV[23]),
                        "=f"(dV[24]),   "=f"(dV[25]),   "=f"(dV[26]),   "=f"(dV[27]),
                        "=f"(dV[28]),   "=f"(dV[29]),   "=f"(dV[30]),   "=f"(dV[31])
                      : "r"(dV_pipe_addr + (iter_buf * 32)));

          // f32 -> bf16
          uint32_t dV_bf16[CONFIG::dKV::STORE_TMA_K >> 1];
          #pragma unroll
          for (int i = 0; i < CONFIG::dKV::STORE_TMA_K >> 1; i++) {
            asm volatile("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(dV_bf16[i]) : "f"(dV[i*2+1]), "f"(dV[i*2]));
          }

          // wait on dQ store empty mbarriers
          if (iter_buf == 0) {
            #pragma unroll
            for (int i = 0; i < CONFIG::dQ::STORE_PIPE_DEPTH; i++) {
              const uint32_t dQ_store_empty_mbar_addr = dQ_store_pipe_mbar_addr + (i * 16) + 8;
              mbarrier_try_wait(dQ_store_empty_mbar_addr, (bitfield >> 16) & 0x1);
            }
          }

          const uint32_t store_buf_base_addr = store_pipe_addr + (iter_buf * CONFIG::dKV::STORE_PIPE_BUFFER_SIZE);
          const uint32_t warp_base_addr = store_buf_base_addr + (reduction_warp_id * 32 * CONFIG::dKV::STORE_PIPE_BUFFER_WIDTH);
          const uint32_t swizzle_base_addr = warp_base_addr + ((lane_id >> 3) * 8 * CONFIG::dKV::STORE_PIPE_BUFFER_WIDTH);

          // stage dV (rmem -> smem)
          const uint32_t row = lane_id & 0x7;
          const uint32_t row_offset = row * CONFIG::dKV::STORE_PIPE_BUFFER_WIDTH;
          #pragma unroll
          for (int n = 0; n < CONFIG::dKV::STORE_TMA_K >> 3; n++) {
            const uint32_t swizzle_col = n ^ (row >> 1);
            const uint32_t swizzle_offset = row_offset + (swizzle_col * 16);

            const uint32_t swizzle_addr = swizzle_base_addr + swizzle_offset;
            const uint32_t idx = n * 4;
            asm volatile("st.shared::cta.v4.b32 [%0], {%1, %2, %3, %4};\n"
                        :: "r"(swizzle_addr), "r"(dV_bf16[idx]), "r"(dV_bf16[idx+1]), "r"(dV_bf16[idx+2]), "r"(dV_bf16[idx+3]) : "memory");
          }

          // order all prior generic proxy writes before all subsequent async proxy reads
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");

          // store dV (smem -> gmem)
          if (reduction_warp_id == 0) {
            // guarantee all prior generic proxy writes have been executed
            asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(CONFIG::dKV::FULL_BARRIER + iter_buf), "n"(WARPGROUP_SIZE) : "memory");

            if (elect_thread()) {
              if constexpr (CONFIG::GQA_RATIO > 1) {
                if (iter_buf == 0) {
                  // wait on dKV ticket acquire mbarrier
                  const uint32_t dKV_ticket_acquire_mbar_addr = dKV_ticket_mbar_addr;
                  mbarrier_try_wait(dKV_ticket_acquire_mbar_addr, (bitfield >> 5) & 0x1);

                  // order all prior generic proxy reads before all subsequent async proxy writes
                  asm volatile("fence.proxy.async.global;\n" ::: "memory");
                }
              }

              // issue tma store
              if (t.q_head % CONFIG::GQA_RATIO == 0) {
                asm volatile("cp.async.bulk.tensor.4d.global.shared::cta.bulk_group.L2::cache_hint [%0, {%1, %2, %3, %4}], [%5], %6;\n"
                            :: "l"((const void*)&g.dV_tmap), "r"(0), "r"(iter_buf), "r"(t.kv_head), "r"(offset_m), "r"(store_buf_base_addr), "l"(cache_policy) : "memory");
              } else {
                asm volatile("cp.reduce.async.bulk.tensor.4d.global.shared::cta.add.bulk_group.L2::cache_hint [%0, {%1, %2, %3, %4}], [%5], %6;\n"
                            :: "l"((const void*)&g.dV_tmap), "r"(0), "r"(iter_buf), "r"(t.kv_head), "r"(offset_m), "r"(store_buf_base_addr), "l"(cache_policy) : "memory");
              }

              // commit tma store
              asm volatile("cp.async.bulk.commit_group;\n");
            }
          } else {
            // guarantee all prior generic proxy writes have been executed
            asm volatile("barrier.cta.arrive %0, %1;\n" :: "r"(CONFIG::dKV::FULL_BARRIER + iter_buf), "n"(WARPGROUP_SIZE) : "memory");
          }
        }

        // load dV tiles 2 and 3 (tmem -> rmem)
        uint32_t dV_bf16[CONFIG::dKV::STORE_PIPE_DEPTH][CONFIG::dKV::STORE_TMA_K >> 1];
        #pragma unroll
        for (int iter_buf = 0; iter_buf < CONFIG::dKV::STORE_PIPE_DEPTH; iter_buf++) {
          float dV[CONFIG::dKV::STORE_TMA_K];
          asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];\n"
                      : "=f"(dV[0]),    "=f"(dV[1]),    "=f"(dV[2]),    "=f"(dV[3]),
                        "=f"(dV[4]),    "=f"(dV[5]),    "=f"(dV[6]),    "=f"(dV[7]),
                        "=f"(dV[8]),    "=f"(dV[9]),    "=f"(dV[10]),   "=f"(dV[11]),
                        "=f"(dV[12]),   "=f"(dV[13]),   "=f"(dV[14]),   "=f"(dV[15]),
                        "=f"(dV[16]),   "=f"(dV[17]),   "=f"(dV[18]),   "=f"(dV[19]),
                        "=f"(dV[20]),   "=f"(dV[21]),   "=f"(dV[22]),   "=f"(dV[23]),
                        "=f"(dV[24]),   "=f"(dV[25]),   "=f"(dV[26]),   "=f"(dV[27]),
                        "=f"(dV[28]),   "=f"(dV[29]),   "=f"(dV[30]),   "=f"(dV[31])
                      : "r"(dV_pipe_addr + ((CONFIG::dKV::STORE_PIPE_DEPTH + iter_buf) * CONFIG::dKV::STORE_TMA_K)));

          // f32 -> bf16
          #pragma unroll
          for (int i = 0; i < CONFIG::dKV::STORE_TMA_K >> 1; i++) {
            asm volatile("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(dV_bf16[iter_buf][i]) : "f"(dV[i*2+1]), "f"(dV[i*2]));
          }
        }

        // guarantee tcgen05.ld operations have been executed
        asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");

        // guarantee all prior tcgen05.ld operations are ordered before all subsequent tcgen05.mma operations
        asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");

        // cta 0 and cta 1 execute arrive operation on cta 0 dV drain mbarrier
        if (elect_thread()) {
          const uint32_t dV_drain_mbar_addr = (dV_pipe_mbar_addr + 8) & 0xFEFFFFFF;
          asm volatile("mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [%0];\n" :: "r"(dV_drain_mbar_addr) : "memory");
        }

        // store dV tiles 2 and 3 (rmem -> gmem)
        #pragma unroll
        for (int iter_buf = 0; iter_buf < CONFIG::dKV::STORE_PIPE_DEPTH; iter_buf++) {
          // guarantee previous tma store has finished reading smem
          asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory");
          asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(CONFIG::dKV::EMPTY_BARRIER + iter_buf), "n"(WARPGROUP_SIZE) : "memory");

          const uint32_t store_buf_base_addr = store_pipe_addr + (iter_buf * CONFIG::dKV::STORE_PIPE_BUFFER_SIZE);
          const uint32_t warp_base_addr = store_buf_base_addr + (reduction_warp_id * 32 * CONFIG::dKV::STORE_PIPE_BUFFER_WIDTH);
          const uint32_t swizzle_base_addr = warp_base_addr + ((lane_id >> 3) * 8 * CONFIG::dKV::STORE_PIPE_BUFFER_WIDTH);

          // stage dV (rmem -> smem)
          const uint32_t row = lane_id & 0x7;
          const uint32_t row_offset = row * CONFIG::dKV::STORE_PIPE_BUFFER_WIDTH;
          #pragma unroll
          for (int n = 0; n < CONFIG::dKV::STORE_TMA_K >> 3; n++) {
            const uint32_t swizzle_col = n ^ (row >> 1);
            const uint32_t swizzle_offset = row_offset + (swizzle_col * 16);

            const uint32_t swizzle_addr = swizzle_base_addr + swizzle_offset;
            const uint32_t idx = n * 4;
            asm volatile("st.shared::cta.v4.b32 [%0], {%1, %2, %3, %4};\n"
                        :: "r"(swizzle_addr), "r"(dV_bf16[iter_buf][idx]), "r"(dV_bf16[iter_buf][idx+1]), "r"(dV_bf16[iter_buf][idx+2]), "r"(dV_bf16[iter_buf][idx+3]) : "memory");
          }

          // order all prior generic proxy writes before all subsequent async proxy reads
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");

          // store dV (smem -> gmem)
          if (reduction_warp_id == 0) {
            // guarantee all prior generic proxy writes have been executed
            asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(CONFIG::dKV::FULL_BARRIER + iter_buf), "n"(WARPGROUP_SIZE) : "memory");

            // issue tma store
            if (elect_thread()) {
              const uint32_t offset_n = CONFIG::dKV::STORE_PIPE_DEPTH + iter_buf;
              if (t.q_head % CONFIG::GQA_RATIO == 0) {
                asm volatile("cp.async.bulk.tensor.4d.global.shared::cta.bulk_group.L2::cache_hint [%0, {%1, %2, %3, %4}], [%5], %6;\n"
                            :: "l"((const void*)&g.dV_tmap), "r"(0), "r"(offset_n), "r"(t.kv_head), "r"(offset_m), "r"(store_buf_base_addr), "l"(cache_policy) : "memory");
              } else {
                asm volatile("cp.reduce.async.bulk.tensor.4d.global.shared::cta.add.bulk_group.L2::cache_hint [%0, {%1, %2, %3, %4}], [%5], %6;\n"
                            :: "l"((const void*)&g.dV_tmap), "r"(0), "r"(offset_n), "r"(t.kv_head), "r"(offset_m), "r"(store_buf_base_addr), "l"(cache_policy) : "memory");
              }

              // commit tma store
              asm volatile("cp.async.bulk.commit_group;\n");
            }
          } else {
            // guarantee all prior generic proxy writes have been executed
            asm volatile("barrier.cta.arrive %0, %1;\n" :: "r"(CONFIG::dKV::FULL_BARRIER + iter_buf), "n"(WARPGROUP_SIZE) : "memory");
          }
        }

        if constexpr (CONFIG::GQA_RATIO > 1) {
          // flip dKV ticket acquire phase
          bitfield ^= (0x1 << 5);
        }

        // flip dV compute phase when cycle through dV compute pipe buffers
        bitfield ^= (0x1 << 1);
      }

      {
        const uint32_t offset_m = t.row + task_start_m + (cta_rank * CONFIG::dK::BM);
        const uint32_t dKV_ticket_mbar_addr = __mbar_base_addr + CONFIG::dKV::TICKET_MBAR_OFFSET;

        // wait on dK compute mbarrier
        const uint32_t dK_compute_mbar_addr = dK_pipe_mbar_addr;
        mbarrier_try_wait(dK_compute_mbar_addr, (bitfield >> 2) & 0x1);

        // guarantee all subsequent tcgen05.ld operations are ordered after all prior tcgen05.mma operations
        asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

        // store dK tiles 0 and 1 (tmem -> rmem -> smem)
        #pragma unroll
        for (int iter_buf = 0; iter_buf < CONFIG::dKV::STORE_PIPE_DEPTH; iter_buf++) {
          // load dK (tmem -> rmem)
          float dK[CONFIG::dKV::STORE_TMA_K];
          asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];\n"
                      : "=f"(dK[0]),    "=f"(dK[1]),    "=f"(dK[2]),    "=f"(dK[3]),
                        "=f"(dK[4]),    "=f"(dK[5]),    "=f"(dK[6]),    "=f"(dK[7]),
                        "=f"(dK[8]),    "=f"(dK[9]),    "=f"(dK[10]),   "=f"(dK[11]),
                        "=f"(dK[12]),   "=f"(dK[13]),   "=f"(dK[14]),   "=f"(dK[15]),
                        "=f"(dK[16]),   "=f"(dK[17]),   "=f"(dK[18]),   "=f"(dK[19]),
                        "=f"(dK[20]),   "=f"(dK[21]),   "=f"(dK[22]),   "=f"(dK[23]),
                        "=f"(dK[24]),   "=f"(dK[25]),   "=f"(dK[26]),   "=f"(dK[27]),
                        "=f"(dK[28]),   "=f"(dK[29]),   "=f"(dK[30]),   "=f"(dK[31])
                      : "r"(dK_pipe_addr + (iter_buf * 32)));

          // f32 -> bf16
          uint32_t dK_bf16[CONFIG::dKV::STORE_TMA_K >> 1];
          #pragma unroll
          for (int i = 0; i < CONFIG::dKV::STORE_TMA_K >> 1; i++) {
            asm volatile("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(dK_bf16[i]) : "f"(dK[i*2+1]), "f"(dK[i*2]));
          }

          // guarantee previous tma store has finished reading smem
          asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory");
          asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(CONFIG::dKV::EMPTY_BARRIER + iter_buf), "n"(WARPGROUP_SIZE) : "memory");

          const uint32_t store_buf_base_addr = store_pipe_addr + (iter_buf * CONFIG::dKV::STORE_PIPE_BUFFER_SIZE);
          const uint32_t warp_base_addr = store_buf_base_addr + (reduction_warp_id * 32 * CONFIG::dKV::STORE_PIPE_BUFFER_WIDTH);
          const uint32_t swizzle_base_addr = warp_base_addr + ((lane_id >> 3) * 8 * CONFIG::dKV::STORE_PIPE_BUFFER_WIDTH);

          // stage dK (rmem -> smem)
          const uint32_t row = lane_id & 0x7;
          const uint32_t row_offset = row * CONFIG::dKV::STORE_PIPE_BUFFER_WIDTH;
          #pragma unroll
          for (int n = 0; n < CONFIG::dKV::STORE_TMA_K >> 3; n++) {
            const uint32_t swizzle_col = n ^ (row >> 1);
            const uint32_t swizzle_offset = row_offset + (swizzle_col * 16);

            const uint32_t swizzle_addr = swizzle_base_addr + swizzle_offset;
            const uint32_t idx = n * 4;
            asm volatile("st.shared::cta.v4.b32 [%0], {%1, %2, %3, %4};\n"
                        :: "r"(swizzle_addr), "r"(dK_bf16[idx]), "r"(dK_bf16[idx+1]), "r"(dK_bf16[idx+2]), "r"(dK_bf16[idx+3]) : "memory");
          }

          // order all prior generic proxy writes before all subsequent async proxy reads
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");

          // store dK (smem -> gmem)
          if (reduction_warp_id == 0) {
            // guarantee all prior generic proxy writes have been executed
            asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(CONFIG::dKV::FULL_BARRIER + iter_buf), "n"(WARPGROUP_SIZE) : "memory");

            if (elect_thread()) {
              // issue tma store
              if (t.q_head % CONFIG::GQA_RATIO == 0) {
                asm volatile("cp.async.bulk.tensor.4d.global.shared::cta.bulk_group.L2::cache_hint [%0, {%1, %2, %3, %4}], [%5], %6;\n"
                            :: "l"((const void*)&g.dK_tmap), "r"(0), "r"(iter_buf), "r"(t.kv_head), "r"(offset_m), "r"(store_buf_base_addr), "l"(cache_policy) : "memory");
              } else {
                asm volatile("cp.reduce.async.bulk.tensor.4d.global.shared::cta.add.bulk_group.L2::cache_hint [%0, {%1, %2, %3, %4}], [%5], %6;\n"
                            :: "l"((const void*)&g.dK_tmap), "r"(0), "r"(iter_buf), "r"(t.kv_head), "r"(offset_m), "r"(store_buf_base_addr), "l"(cache_policy) : "memory");
              }

              // commit tma store
              asm volatile("cp.async.bulk.commit_group;\n");
            }
          } else {
            // guarantee all prior generic proxy writes have been executed
            asm volatile("barrier.cta.arrive %0, %1;\n" :: "r"(CONFIG::dKV::FULL_BARRIER + iter_buf), "n"(WARPGROUP_SIZE) : "memory");
          }
        }

        // load dK tiles 2 and 3 (tmem -> rmem)
        uint32_t dK_bf16[CONFIG::dKV::STORE_PIPE_DEPTH][CONFIG::dKV::STORE_TMA_K >> 1];
        #pragma unroll
        for (int iter_buf = 0; iter_buf < CONFIG::dKV::STORE_PIPE_DEPTH; iter_buf++) {
          float dK[CONFIG::dKV::STORE_TMA_K];
          asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];\n"
                      : "=f"(dK[0]),    "=f"(dK[1]),    "=f"(dK[2]),    "=f"(dK[3]),
                        "=f"(dK[4]),    "=f"(dK[5]),    "=f"(dK[6]),    "=f"(dK[7]),
                        "=f"(dK[8]),    "=f"(dK[9]),    "=f"(dK[10]),   "=f"(dK[11]),
                        "=f"(dK[12]),   "=f"(dK[13]),   "=f"(dK[14]),   "=f"(dK[15]),
                        "=f"(dK[16]),   "=f"(dK[17]),   "=f"(dK[18]),   "=f"(dK[19]),
                        "=f"(dK[20]),   "=f"(dK[21]),   "=f"(dK[22]),   "=f"(dK[23]),
                        "=f"(dK[24]),   "=f"(dK[25]),   "=f"(dK[26]),   "=f"(dK[27]),
                        "=f"(dK[28]),   "=f"(dK[29]),   "=f"(dK[30]),   "=f"(dK[31])
                      : "r"(dK_pipe_addr + ((CONFIG::dKV::STORE_PIPE_DEPTH + iter_buf) * CONFIG::dKV::STORE_TMA_K)));

          // f32 -> bf16
          #pragma unroll
          for (int i = 0; i < CONFIG::dKV::STORE_TMA_K >> 1; i++) {
            asm volatile("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(dK_bf16[iter_buf][i]) : "f"(dK[i*2+1]), "f"(dK[i*2]));
          }
        }

        // guarantee tcgen05.ld operations have been executed
        asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");

        // guarantee all prior tcgen05.ld operations are ordered before all subsequent tcgen05.mma operations
        asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");

        // cta 0 and cta 1 execute arrive operation on cta 0 dK drain mbarrier
        if (elect_thread()) {
          const uint32_t dK_drain_mbar_addr = (dK_pipe_mbar_addr + 8) & 0xFEFFFFFF;
          asm volatile("mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [%0];\n" :: "r"(dK_drain_mbar_addr) : "memory");
        }

        // store dK tiles 2 and 3 (rmem -> gmem)
        #pragma unroll
        for (int iter_buf = 0; iter_buf < CONFIG::dKV::STORE_PIPE_DEPTH; iter_buf++) {
          // guarantee previous tma store has finished reading smem
          asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory");
          asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(CONFIG::dKV::EMPTY_BARRIER + iter_buf), "n"(WARPGROUP_SIZE) : "memory");

          const uint32_t store_buf_base_addr = store_pipe_addr + (iter_buf * CONFIG::dKV::STORE_PIPE_BUFFER_SIZE);
          const uint32_t warp_base_addr = store_buf_base_addr + (reduction_warp_id * 32 * CONFIG::dKV::STORE_PIPE_BUFFER_WIDTH);
          const uint32_t swizzle_base_addr = warp_base_addr + ((lane_id >> 3) * 8 * CONFIG::dKV::STORE_PIPE_BUFFER_WIDTH);

          // stage dK (rmem -> smem)
          const uint32_t row = lane_id & 0x7;
          const uint32_t row_offset = row * CONFIG::dKV::STORE_PIPE_BUFFER_WIDTH;
          #pragma unroll
          for (int n = 0; n < CONFIG::dKV::STORE_TMA_K >> 3; n++) {
            const uint32_t swizzle_col = n ^ (row >> 1);
            const uint32_t swizzle_offset = row_offset + (swizzle_col * 16);

            const uint32_t swizzle_addr = swizzle_base_addr + swizzle_offset;
            const uint32_t idx = n * 4;
            asm volatile("st.shared::cta.v4.b32 [%0], {%1, %2, %3, %4};\n"
                        :: "r"(swizzle_addr), "r"(dK_bf16[iter_buf][idx]), "r"(dK_bf16[iter_buf][idx+1]), "r"(dK_bf16[iter_buf][idx+2]), "r"(dK_bf16[iter_buf][idx+3]) : "memory");
          }

          // order all prior generic proxy writes before all subsequent async proxy reads
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");

          // store dK (smem -> gmem)
          if (reduction_warp_id == 0) {
            // guarantee all prior generic proxy writes have been executed
            asm volatile("barrier.cta.sync %0, %1;\n" :: "r"(CONFIG::dKV::FULL_BARRIER + iter_buf), "n"(WARPGROUP_SIZE) : "memory");

            // issue tma store
            if (elect_thread()) {
              const uint32_t offset_n = CONFIG::dKV::STORE_PIPE_DEPTH + iter_buf;
              if (t.q_head % CONFIG::GQA_RATIO == 0) {
                asm volatile("cp.async.bulk.tensor.4d.global.shared::cta.bulk_group.L2::cache_hint [%0, {%1, %2, %3, %4}], [%5], %6;\n"
                            :: "l"((const void*)&g.dK_tmap), "r"(0), "r"(offset_n), "r"(t.kv_head), "r"(offset_m), "r"(store_buf_base_addr), "l"(cache_policy) : "memory");
              } else {
                asm volatile("cp.reduce.async.bulk.tensor.4d.global.shared::cta.add.bulk_group.L2::cache_hint [%0, {%1, %2, %3, %4}], [%5], %6;\n"
                            :: "l"((const void*)&g.dK_tmap), "r"(0), "r"(offset_n), "r"(t.kv_head), "r"(offset_m), "r"(store_buf_base_addr), "l"(cache_policy) : "memory");
              }

              // commit tma store
              asm volatile("cp.async.bulk.commit_group;\n");
            }
          } else {
            // guarantee all prior generic proxy writes have been executed
            asm volatile("barrier.cta.arrive %0, %1;\n" :: "r"(CONFIG::dKV::FULL_BARRIER + iter_buf), "n"(WARPGROUP_SIZE) : "memory");
          }
        }

        if (reduction_warp_id == 0 && elect_thread()) {
          // guarantee previous tma stores have finished reading smem
          asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");

          // cta 0 / cta 1 execute arrive operation on cta 0 / cta 1 dKV store empty mbarriers
          #pragma unroll
          for (int i = 0; i < CONFIG::dKV::STORE_PIPE_DEPTH; i++) {
            const uint32_t dKV_store_empty_mbar_addr = dKV_store_pipe_mbar_addr + (i * 8);
            asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];\n" :: "r"(dKV_store_empty_mbar_addr) : "memory");
          }

          if constexpr (CONFIG::GQA_RATIO > 1) {
            // guarantee previous tma stores have been executed
            asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");

            // order all prior async proxy writes before all subsequent generic proxy writes
            asm volatile("fence.proxy.async.global;\n" ::: "memory");

            // cta 0 / cta 1 execute arrive operation on cta 0 / cta 1 dKV ticket release mbarrier
            const uint32_t dKV_ticket_release_mbar_addr = dKV_ticket_mbar_addr + 8;
            asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];\n" :: "r"(dKV_ticket_release_mbar_addr) : "memory");
          }
        }

        // flip dKV store empty phase
        bitfield ^= (0x1 << 17);

        // flip dK compute phase when cycle through dK compute pipe buffers
        bitfield ^= (0x1 << 2);
      }

      // wait on task full mbarrier
      const uint32_t task_full_mbar_addr = task_pipe_mbar_addr + (((bitfield >> 6) & 0x1) * 16);
      if (cta_rank == 0) {
        mbarrier_try_wait(task_full_mbar_addr, (bitfield >> 7) & 0x1);
      } else {
        mbarrier_try_wait_cluster(task_full_mbar_addr, (bitfield >> 7) & 0x1);
      }

      // load next task (smem -> rmem)
      const uint32_t task_buf_addr = __task_pipe_base_addr + (((bitfield >> 6) & 0x1) * sizeof(uint32_t));
      asm volatile("ld.shared::cta.u32 %0, [%1];\n" : "=r"(task_id) : "r"(task_buf_addr) : "memory");

      // order all prior generic proxy reads before all subsequent generic proxy writes
      asm volatile("bar.warp.sync %0;\n" :: "n"(0xFFFFFFFF) : "memory");

      // cta 0 / cta 1 execute arrive operation on cta 0 / cta 1 task empty mbarrier
      if (elect_thread()) {
        const uint32_t task_empty_mbar_addr = task_full_mbar_addr + 8;
        asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];\n" :: "r"(task_empty_mbar_addr) : "memory");
      }

      // flip task parity
      bitfield ^= (0x1 << 6);

      // flip task full phase when cycle through taks pipe buffers
      if (!((bitfield >> 6) & 0x1)) {
        bitfield ^= (0x1 << 7);
      }
    }

    // deallocate tmem
    if (reduction_warp_id == 0) {
      // cta 0 and cta 1 execute arrive operation on peer tmem dealloc mbarrier
      const uint32_t tmem_dealloc_mbar_addr = __mbar_base_addr + CONFIG::TMEM_DEALLOC_MBAR_OFFSET;
      if (elect_thread()) {
        asm volatile("mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [%0];\n" :: "r"(tmem_dealloc_mbar_addr ^ (1 << 24)) : "memory");
      }

      // wait on tmem dealloc mbarrier
      mbarrier_try_wait_cluster(tmem_dealloc_mbar_addr, 0);

      // order all subsequent tcgen05.dealloc operations after all prior tcgen05.ld operations
      asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

      // deallocate tmem
      asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, %1;\n" :: "r"(__tmem_base_addr), "n"(CONFIG::TMEM_COLS));
    }
  }
}

namespace preprocess {

static constexpr uint32_t CTA_SIZE = WARPGROUP_SIZE * 2;
static constexpr uint32_t CLUSTER_SIZE = 1;
static constexpr uint32_t NUM_CLUSTERS = 148;

struct config {
  // head dim
  static constexpr uint32_t D = 128;

  // tma swizzle dim
  static constexpr uint32_t LOAD_TMA_K = 64;

  // tma stages
  static constexpr uint32_t LOAD_STAGES = D / LOAD_TMA_K;

  // task dim
  static constexpr uint32_t TASK_HEIGHT = 128;

  // load pipe
  static constexpr uint32_t LOAD_PIPE_DEPTH = 3;
  static constexpr uint32_t LOAD_PIPE_OFFSET = 0;

  static constexpr uint32_t O_PARTITION_SIZE = TASK_HEIGHT * D * sizeof(__nv_bfloat16);
  static constexpr uint32_t dO_PARTITION_SIZE = TASK_HEIGHT * D * sizeof(__nv_bfloat16);
  static constexpr uint32_t LOAD_PIPE_BUFFER_SIZE = O_PARTITION_SIZE + dO_PARTITION_SIZE;

  static constexpr uint32_t STAGE_SIZE = TASK_HEIGHT * LOAD_TMA_K * sizeof(__nv_bfloat16);
  static constexpr uint32_t STAGE_WIDTH = LOAD_TMA_K * sizeof(__nv_bfloat16);

  static constexpr uint32_t LOAD_PIPE_MBARS = LOAD_PIPE_DEPTH * 2;
  static constexpr uint32_t LOAD_PIPE_MBAR_OFFSET = 0;

  // lse -> -log2(e) * lse
  static constexpr float NEG_LOG2E = -1.4426950408889634f;

  // totals
  static constexpr uint32_t MBARS = LOAD_PIPE_MBARS;
  static constexpr uint32_t SMEM_SIZE = LOAD_PIPE_DEPTH * LOAD_PIPE_BUFFER_SIZE;

  // assert dynamic smem
  static_assert(SMEM_SIZE <= 226 * 1024);

  // assert static smem
  static_assert(MBARS * 8 <= 1024);

  // one consumer warpgroup thread per tile row
  static_assert(TASK_HEIGHT == WARPGROUP_SIZE);
};

struct globals {
  const CUtensorMap o_tmap;
  const CUtensorMap dO_tmap;

  const float* lse_ptr;
  float* lse_neg_log2_ptr;
  float* delta_ptr;

  const uint32_t B;
  const uint32_t T;
  const uint32_t d_model;
};

template<typename CONFIG>
__cluster_dims__(1, 1, 1)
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

  if (warp_id == 0 && elect_thread()) {
    const uint32_t load_pipe_mbar_addr = __mbar_base_addr + CONFIG::LOAD_PIPE_MBAR_OFFSET;

    // initialize load pipe mbarriers
    #pragma unroll
    for (int i = 0; i < CONFIG::LOAD_PIPE_DEPTH; i++) {
      // load warp executes arrive / expect-tx operation, o and dO tmas complete the tx
      const uint32_t full_mbar_addr = load_pipe_mbar_addr + (i * 16);
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(full_mbar_addr), "n"(1));

      // consumer warpgroup warps send empty signal
      const uint32_t empty_mbar_addr = full_mbar_addr + 8;
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(empty_mbar_addr), "n"(4));
    }

    // guarantee mbarrier init visible to rest of threads in cluster via generic proxy
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");

    // guarantee mbarrier init visible to async proxy
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  }

  // cta sync
  asm volatile("bar.sync 0;\n" ::: "memory");

  if (warpgroup_id == 0) {
    if (warp_id == 0 && elect_thread()) {
      const uint32_t heads_per_sequence = g.d_model / CONFIG::D;
      const uint32_t tasks_per_head = g.T / CONFIG::TASK_HEIGHT;
      const uint32_t num_tasks = g.B * heads_per_sequence * tasks_per_head;

      const uint32_t load_pipe_addr = __smem_base_addr + CONFIG::LOAD_PIPE_OFFSET;
      const uint32_t load_pipe_mbar_addr = __mbar_base_addr + CONFIG::LOAD_PIPE_MBAR_OFFSET;

      // create o cache policy
      uint64_t evict_first_cache_policy;
      constexpr float evict_first_fraction = 1.0f;
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, %1;\n" : "=l"(evict_first_cache_policy) : "f"(evict_first_fraction));

      // create dO cache policy
      uint64_t evict_last_cache_policy;
      constexpr float evict_last_fraction = 1.0f;
      asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, %1;\n" : "=l"(evict_last_cache_policy) : "f"(evict_last_fraction));

      uint32_t buf_idx = 0;
      uint32_t empty_phase = 1;

      #pragma unroll 1
      for (uint32_t task_id = blockIdx.x; task_id < num_tasks; task_id += gridDim.x) {
        // iterate across heads in reverse order
        const uint32_t tile_id = num_tasks - 1 - task_id;
        const uint32_t head_id = tile_id / tasks_per_head;
        const uint32_t m_blk = tile_id % tasks_per_head;
        const uint32_t b = head_id / heads_per_sequence;
        const uint32_t h = head_id % heads_per_sequence;
        const uint32_t offset_m = (b * g.T) + (m_blk * CONFIG::TASK_HEIGHT);

        // wait on load empty mbarrier
        const uint32_t empty_mbar_addr = load_pipe_mbar_addr + (buf_idx * 16) + 8;
        mbarrier_try_wait(empty_mbar_addr, empty_phase);

        // execute arrive / expect-tx operation on load full mbarrier
        const uint32_t full_mbar_addr = empty_mbar_addr - 8;
        asm volatile("mbarrier.arrive.expect_tx.relaxed.cta.shared::cta.b64 _, [%0], %1;\n"
                    :: "r"(full_mbar_addr), "n"(CONFIG::LOAD_PIPE_BUFFER_SIZE) : "memory");

        // issue tmas
        const uint32_t o_buf_addr = load_pipe_addr + (buf_idx * CONFIG::LOAD_PIPE_BUFFER_SIZE);
        const uint32_t dO_buf_addr = o_buf_addr + CONFIG::O_PARTITION_SIZE;

        #pragma unroll
        for (int iter_stage = 0; iter_stage < CONFIG::LOAD_STAGES; iter_stage++) {
          // execute complete-tx operation on load full mbarrier
          const uint32_t o_stage_addr = o_buf_addr + (iter_stage * CONFIG::STAGE_SIZE);
          asm volatile("cp.async.bulk.tensor.4d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3, %4, %5}], [%6], %7;\n"
                      :: "r"(o_stage_addr), "l"((const void*)&g.o_tmap), "r"(0), "r"(iter_stage), "r"(h), "r"(offset_m), "r"(full_mbar_addr), "l"(evict_first_cache_policy) : "memory");
        }

        #pragma unroll
        for (int iter_stage = 0; iter_stage < CONFIG::LOAD_STAGES; iter_stage++) {
          // execute complete-tx operation on load full mbarrier
          const uint32_t dO_stage_addr = dO_buf_addr + (iter_stage * CONFIG::STAGE_SIZE);
          asm volatile("cp.async.bulk.tensor.4d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3, %4, %5}], [%6], %7;\n"
                      :: "r"(dO_stage_addr), "l"((const void*)&g.dO_tmap), "r"(0), "r"(iter_stage), "r"(h), "r"(offset_m), "r"(full_mbar_addr), "l"(evict_last_cache_policy) : "memory");
        }

        // flip load empty phase when cycle through load pipe buffers
        buf_idx++;
        if (buf_idx == CONFIG::LOAD_PIPE_DEPTH) {
          buf_idx = 0;
          empty_phase ^= 0x1;
        }
      }
    }
  } else {
    const uint32_t row = threadIdx.x - WARPGROUP_SIZE;
    const uint32_t swizzle_row = row & 0x7;

    const uint32_t heads_per_sequence = g.d_model / CONFIG::D;
    const uint32_t tasks_per_head = g.T / CONFIG::TASK_HEIGHT;
    const uint32_t num_tasks = g.B * heads_per_sequence * tasks_per_head;

    const uint32_t load_pipe_addr = __smem_base_addr + CONFIG::LOAD_PIPE_OFFSET;
    const uint32_t load_pipe_mbar_addr = __mbar_base_addr + CONFIG::LOAD_PIPE_MBAR_OFFSET;

    uint32_t buf_idx = 0;
    uint32_t full_phase = 0;

    #pragma unroll 1
    for (uint32_t task_id = blockIdx.x; task_id < num_tasks; task_id += gridDim.x) {
      // iterate across heads in reverse order
      const uint32_t tile_id = num_tasks - 1 - task_id;
      const uint32_t head_id = tile_id / tasks_per_head;
      const uint32_t m_blk = tile_id % tasks_per_head;

      // wait on load full mbarrier
      const uint32_t full_mbar_addr = load_pipe_mbar_addr + (buf_idx * 16);
      mbarrier_try_wait(full_mbar_addr, full_phase);

      // compute delta
      const uint32_t o_buf_addr = load_pipe_addr + (buf_idx * CONFIG::LOAD_PIPE_BUFFER_SIZE);
      const uint32_t dO_buf_addr = o_buf_addr + CONFIG::O_PARTITION_SIZE;

      float delta_lo = 0.0f;
      float delta_hi = 0.0f;

      #pragma unroll
      for (int iter_stage = 0; iter_stage < CONFIG::LOAD_STAGES; iter_stage++) {
        const uint32_t row_offset = (iter_stage * CONFIG::STAGE_SIZE) + (row * CONFIG::STAGE_WIDTH);

        #pragma unroll
        for (int n = 0; n < CONFIG::LOAD_TMA_K >> 3; n++) {
          const uint32_t swizzle_offset = row_offset + ((n ^ swizzle_row) * 16);

          // load o (smem -> rmem)
          uint32_t o[4];
          asm volatile("ld.shared::cta.v4.b32 {%0, %1, %2, %3}, [%4];\n"
                      : "=r"(o[0]), "=r"(o[1]), "=r"(o[2]), "=r"(o[3]) : "r"(o_buf_addr + swizzle_offset) : "memory");

          // load dO (smem -> rmem)
          uint32_t dO[4];
          asm volatile("ld.shared::cta.v4.b32 {%0, %1, %2, %3}, [%4];\n"
                      : "=r"(dO[0]), "=r"(dO[1]), "=r"(dO[2]), "=r"(dO[3]) : "r"(dO_buf_addr + swizzle_offset) : "memory");

          // unpack + accumulate
          #pragma unroll
          for (int i = 0; i < 4; i++) {
            delta_lo = fmaf(__uint_as_float(o[i] << 16), __uint_as_float(dO[i] << 16), delta_lo);
            delta_hi = fmaf(__uint_as_float(o[i] & 0xFFFF0000), __uint_as_float(dO[i] & 0xFFFF0000), delta_hi);
          }
        }
      }

      const float delta = delta_lo + delta_hi;

      // order all prior generic proxy reads before all subsequent async proxy writes
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");

      // order all prior generic proxy reads before all subsequent generic proxy writes
      asm volatile("bar.warp.sync %0;\n" :: "n"(0xFFFFFFFF) : "memory");

      if (elect_thread()) {
        // execute arrive operation on load empty mbarrier
        const uint32_t empty_mbar_addr = full_mbar_addr + 8;
        asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];\n" :: "r"(empty_mbar_addr) : "memory");
      }

      // lse and delta are [B][h][T]
      const uint32_t idx = (head_id * g.T) + (m_blk * CONFIG::TASK_HEIGHT) + row;

      // lse -> -log2(e) * lse
      float lse;
      asm volatile("ld.global.nc.f32 %0, [%1];\n" : "=f"(lse) : "l"(g.lse_ptr + idx));
      asm volatile("st.global.f32 [%0], %1;\n" :: "l"(g.lse_neg_log2_ptr + idx), "f"(lse * CONFIG::NEG_LOG2E) : "memory");

      // store delta (rmem -> gmem)
      asm volatile("st.global.f32 [%0], %1;\n" :: "l"(g.delta_ptr + idx), "f"(delta) : "memory");

      // flip load full phase when cycle through load pipe buffers
      buf_idx++;
      if (buf_idx == CONFIG::LOAD_PIPE_DEPTH) {
        buf_idx = 0;
        full_phase ^= 0x1;
      }
    }
  }
}
}

template<typename T, uint32_t BOX_HEIGHT, uint32_t BOX_WIDTH, CUtensorMapSwizzle SWIZZLE, CUtensorMapDataType DTYPE>
__host__ void init_mha_tensor_map(CUtensorMap* tmap, T* ptr, uint64_t global_height, uint64_t heads, uint64_t head_dim) {
  constexpr uint32_t tensor_rank = 4;

  const uint64_t global_dim[tensor_rank] = {uint64_t(BOX_WIDTH), head_dim / uint64_t(BOX_WIDTH), heads, global_height};
  const uint64_t global_strides[tensor_rank-1] = {uint64_t(BOX_WIDTH) * sizeof(T),
                                                  head_dim * sizeof(T),
                                                  heads * head_dim * sizeof(T)};

  const uint32_t box_dim[tensor_rank] = {BOX_WIDTH, 1, 1, BOX_HEIGHT};
  const uint32_t element_strides[tensor_rank] = {1, 1, 1, 1};

  CHECK_CU(cuTensorMapEncodeTiled(
    tmap,
    DTYPE,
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
__host__ void benchmark(uint32_t B, uint32_t T, uint32_t d_model, uint32_t d_kv) {
  const uint32_t h = d_model / CONFIG::D;
  const uint32_t h_kv = d_kv / CONFIG::D;
  assert(h == CONFIG::GQA_RATIO * h_kv);
  assert(T % CONFIG::TASK_HEIGHT == 0);

  std::cout << "Batch Size: " << B << ", Sequence Length: " << T << ", Model Dimension: " << d_model << ", Head Dimension: " << CONFIG::D
            << ", Q Heads: " << h << ", KV Heads: " << h_kv  << std::endl;

  // cooldown between benchmarks
  std::this_thread::sleep_for(std::chrono::milliseconds(1000));

  int l2_cache_size;
  CHECK_CUDA(cudaDeviceGetAttribute(&l2_cache_size, cudaDevAttrL2CacheSize, 0));
  const size_t size_qo = size_t(B) * T * d_model;
  const size_t size_kv = size_t(B) * T * d_kv;
  const size_t size_lse = size_t(B) * T * h;
  const size_t size_delta = size_t(B) * T * h;
  const size_t size_dQ_ticket = size_t(B) * h * (T / CONFIG::S::BN) * 2 * CONFIG::TICKET_STRIDE;
  const size_t size_dKV_ticket = size_t(B) * h_kv * (T / CONFIG::S::BN) * CONFIG::TICKET_STRIDE;
  const size_t cache_footprint = (3 * size_qo * sizeof(__nv_bfloat16)) + (size_qo * sizeof(float)) + (size_qo * sizeof(__nv_bfloat16)) + (2 * size_kv * sizeof(__nv_bfloat16))
                               + (2 * size_kv * sizeof(__nv_bfloat16)) + (2 * size_lse * sizeof(float)) + (size_delta * sizeof(float));
  const size_t min_cache_footprint = size_t(l2_cache_size) * 3;
  const size_t buf_count = (cache_footprint > min_cache_footprint) ? 2 : (min_cache_footprint / cache_footprint) + 1;

  // allocate device memory
  std::vector<__nv_bfloat16*> q_ptrs(buf_count);
  std::vector<__nv_bfloat16*> k_ptrs(buf_count);
  std::vector<__nv_bfloat16*> v_ptrs(buf_count);
  std::vector<__nv_bfloat16*> o_ptrs(buf_count);

  std::vector<float*> dQ_ptrs(buf_count);
  std::vector<__nv_bfloat16*> dQ_bf16_ptrs(buf_count);
  std::vector<__nv_bfloat16*> dK_ptrs(buf_count);
  std::vector<__nv_bfloat16*> dV_ptrs(buf_count);
  std::vector<__nv_bfloat16*> dO_ptrs(buf_count);

  std::vector<float*> lse_ptrs(buf_count);
  std::vector<float*> lse_neg_log2_ptrs(buf_count);
  std::vector<float*> delta_ptrs(buf_count);

  std::vector<uint32_t*> dQ_ticket_ptrs(buf_count);
  std::vector<uint32_t*> dKV_ticket_ptrs(buf_count);
  std::vector<uint32_t*> task_counter_ptrs(buf_count);
  std::vector<uint32_t*> cvt_task_counter_ptrs(buf_count);

  for (size_t i = 0; i < buf_count; i++) {
    CHECK_CUDA(cudaMalloc(&q_ptrs[i], size_qo * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&k_ptrs[i], size_kv * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&v_ptrs[i], size_kv * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&o_ptrs[i], size_qo * sizeof(__nv_bfloat16)));

    CHECK_CUDA(cudaMalloc(&dQ_ptrs[i], size_qo * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&dQ_bf16_ptrs[i], size_qo * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&dK_ptrs[i], size_kv * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&dV_ptrs[i], size_kv * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&dO_ptrs[i], size_qo * sizeof(__nv_bfloat16)));

    CHECK_CUDA(cudaMalloc(&lse_ptrs[i], size_lse * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&lse_neg_log2_ptrs[i], size_lse * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&delta_ptrs[i], size_delta * sizeof(float)));

    CHECK_CUDA(cudaMalloc(&dQ_ticket_ptrs[i], size_dQ_ticket * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&dKV_ticket_ptrs[i], size_dKV_ticket * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&task_counter_ptrs[i], sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&cvt_task_counter_ptrs[i], sizeof(uint32_t)));
  }
  std::cout << "Allocated device memory" << std::endl;

  // initialize device memory with random values
  constexpr uint64_t seed = 2024;
  for (size_t i = 0; i < buf_count; i++) {
    util::fill<__nv_bfloat16, util::FillMode::UNIFORM>(q_ptrs[i], size_qo, seed + i * 100, -1.0f, 1.0f);
    util::fill<__nv_bfloat16, util::FillMode::UNIFORM>(k_ptrs[i], size_kv, seed + i * 100 + 1, -1.0f, 1.0f);
    util::fill<__nv_bfloat16, util::FillMode::UNIFORM>(v_ptrs[i], size_kv, seed + i * 100 + 2, -1.0f, 1.0f);
    util::fill<__nv_bfloat16, util::FillMode::UNIFORM>(o_ptrs[i], size_qo, seed + i * 100 + 6, -1.0f, 1.0f);

    util::fill<float, util::FillMode::CONSTANT>(dQ_ptrs[i], size_qo, 0.0f);
    util::fill<__nv_bfloat16, util::FillMode::CONSTANT>(dQ_bf16_ptrs[i], size_qo, 0.0f);
    util::fill<__nv_bfloat16, util::FillMode::CONSTANT>(dK_ptrs[i], size_kv, 0.0f);
    util::fill<__nv_bfloat16, util::FillMode::CONSTANT>(dV_ptrs[i], size_kv, 0.0f);
    util::fill<__nv_bfloat16, util::FillMode::UNIFORM>(dO_ptrs[i], size_qo, seed + i * 100 + 3, -1.0f, 1.0f);

    util::fill<float, util::FillMode::UNIFORM>(lse_ptrs[i], size_lse, seed + i * 100 + 4, 0.08f / preprocess::config::NEG_LOG2E, 0.02f / preprocess::config::NEG_LOG2E);

    util::fill<uint32_t, util::FillMode::CONSTANT>(dQ_ticket_ptrs[i], size_dQ_ticket, 0.0f);
    util::fill<uint32_t, util::FillMode::CONSTANT>(dKV_ticket_ptrs[i], size_dKV_ticket, 0.0f);
    util::fill<uint32_t, util::FillMode::CONSTANT>(task_counter_ptrs[i], 1, 0.0f);
    util::fill<uint32_t, util::FillMode::CONSTANT>(cvt_task_counter_ptrs[i], 1, 0.0f);
  }
  CHECK_CUDA(cudaDeviceSynchronize());
  std::cout << "Initialized device memory" << std::endl;

  // prepare preprocess kernel inputs
  std::vector<CUtensorMap> o_tmaps_pre(buf_count);
  std::vector<CUtensorMap> dO_tmaps_pre(buf_count);
  for (size_t i = 0; i < buf_count; i++) {
    init_mha_tensor_map<__nv_bfloat16, preprocess::config::TASK_HEIGHT, preprocess::config::LOAD_TMA_K, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B, CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_BFLOAT16>(&o_tmaps_pre[i], o_ptrs[i], size_t(B) * T, h, CONFIG::D);
    init_mha_tensor_map<__nv_bfloat16, preprocess::config::TASK_HEIGHT, preprocess::config::LOAD_TMA_K, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B, CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_BFLOAT16>(&dO_tmaps_pre[i], dO_ptrs[i], size_t(B) * T, h, CONFIG::D);
  }

  std::vector<preprocess::globals> g_pre;
  for (size_t i = 0; i < buf_count; i++) {
    g_pre.push_back(preprocess::globals{o_tmaps_pre[i], dO_tmaps_pre[i], lse_ptrs[i], lse_neg_log2_ptrs[i], delta_ptrs[i], B, T, d_model});
  }

  // prepare kernel inputs
  constexpr uint32_t Q_BOX_HEIGHT_S = CONFIG::S::BN >> 1;
  constexpr uint32_t dO_BOX_HEIGHT_dP = CONFIG::dP::BN >> 1;

  std::vector<CUtensorMap> q_tmaps_s(buf_count);
  std::vector<CUtensorMap> q_tmaps_dK(buf_count);
  std::vector<CUtensorMap> k_tmaps(buf_count);
  std::vector<CUtensorMap> v_tmaps(buf_count);

  std::vector<CUtensorMap> dQ_tmaps(buf_count);
  std::vector<CUtensorMap> dQ_tmaps_bf16(buf_count);
  std::vector<CUtensorMap> dK_tmaps(buf_count);
  std::vector<CUtensorMap> dV_tmaps(buf_count);
  std::vector<CUtensorMap> dO_tmaps_dP(buf_count);
  std::vector<CUtensorMap> dO_tmaps_dV(buf_count);
  for (size_t i = 0; i < buf_count; i++) {
    init_mha_tensor_map<__nv_bfloat16, Q_BOX_HEIGHT_S, CONFIG::LOAD_TMA_K, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B, CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_BFLOAT16>(&q_tmaps_s[i], q_ptrs[i], size_t(B) * T, h, CONFIG::D);
    init_mha_tensor_map<__nv_bfloat16, CONFIG::dK::BK, CONFIG::LOAD_TMA_K, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B, CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_BFLOAT16>(&q_tmaps_dK[i], q_ptrs[i], size_t(B) * T, h, CONFIG::D);
    init_mha_tensor_map<__nv_bfloat16, CONFIG::S::BM, CONFIG::LOAD_TMA_K, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B, CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_BFLOAT16>(&k_tmaps[i], k_ptrs[i], size_t(B) * T, h_kv, CONFIG::D);
    init_mha_tensor_map<__nv_bfloat16, CONFIG::dP::BM, CONFIG::LOAD_TMA_K, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B, CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_BFLOAT16>(&v_tmaps[i], v_ptrs[i], size_t(B) * T, h_kv, CONFIG::D);

    init_mha_tensor_map<float, CONFIG::dQ::BM, CONFIG::dQ::STORE_TMA_K, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B, CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_FLOAT32>(&dQ_tmaps[i], dQ_ptrs[i], size_t(B) * T, h, CONFIG::D);
    init_mha_tensor_map<__nv_bfloat16, CONFIG::CVT::BM, CONFIG::CVT::TMA_K, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_64B, CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_BFLOAT16>(&dQ_tmaps_bf16[i], dQ_bf16_ptrs[i], size_t(B) * T, h, CONFIG::D);
    init_mha_tensor_map<__nv_bfloat16, CONFIG::dKV::BM, CONFIG::dKV::STORE_TMA_K, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_64B, CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_BFLOAT16>(&dK_tmaps[i], dK_ptrs[i], size_t(B) * T, h_kv, CONFIG::D);
    init_mha_tensor_map<__nv_bfloat16, CONFIG::dKV::BM, CONFIG::dKV::STORE_TMA_K, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_64B, CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_BFLOAT16>(&dV_tmaps[i], dV_ptrs[i], size_t(B) * T, h_kv, CONFIG::D);

    init_mha_tensor_map<__nv_bfloat16, dO_BOX_HEIGHT_dP, CONFIG::LOAD_TMA_K, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B, CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_BFLOAT16>(&dO_tmaps_dP[i], dO_ptrs[i], size_t(B) * T, h, CONFIG::D);
    init_mha_tensor_map<__nv_bfloat16, CONFIG::dV::BK, CONFIG::LOAD_TMA_K, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B, CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_BFLOAT16>(&dO_tmaps_dV[i], dO_ptrs[i], size_t(B) * T, h, CONFIG::D);
  }

  std::vector<globals> g;
  for (size_t i = 0; i < buf_count; i++) {
    g.push_back(globals{q_tmaps_s[i], q_tmaps_dK[i], k_tmaps[i], v_tmaps[i], dQ_tmaps[i], dQ_tmaps_bf16[i], dK_tmaps[i], dV_tmaps[i], dO_tmaps_dP[i], dO_tmaps_dV[i], lse_neg_log2_ptrs[i], delta_ptrs[i], B, T, d_model, d_kv, dQ_ticket_ptrs[i], dKV_ticket_ptrs[i], task_counter_ptrs[i], cvt_task_counter_ptrs[i], 0});
  }

  // set preprocess kernel attributes
  constexpr int smem_size_pre = preprocess::config::SMEM_SIZE;
  CHECK_CUDA(cudaFuncSetAttribute(preprocess::kernel<preprocess::config>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size_pre));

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

  // prepare preprocess kernel launch config
  const size_t num_tasks_pre = size_t(B) * h * (T / preprocess::config::TASK_HEIGHT);
  const uint32_t num_clusters_pre = std::min(uint32_t(num_tasks_pre), preprocess::NUM_CLUSTERS);
  dim3 grid_pre(num_clusters_pre);
  dim3 block_pre(preprocess::CTA_SIZE);
  util::LaunchConfig launch_config_pre(grid_pre, block_pre, smem_size_pre, stream, preprocess::CLUSTER_SIZE, preprocess::CLUSTER_SIZE);

  // prepare kernel launch config
  const size_t num_tasks = size_t(B) * h * (T / CONFIG::TASK_HEIGHT);
  const uint32_t num_clusters = std::min(uint32_t(num_tasks), NUM_CLUSTERS);
  dim3 grid(num_clusters);
  dim3 block(CTA_SIZE);
  util::LaunchConfig launch_config(grid, block, smem_size, stream, CLUSTER_SIZE, CLUSTER_SIZE);

  // capture warmup graph
  CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
  for (size_t i = 0; i < WARMUP_ITERS; i++) {
    CHECK_CUDA(cudaLaunchKernelEx(launch_config_pre, preprocess::kernel<preprocess::config>, g_pre[i % buf_count]));

    globals launch_g = g[i % buf_count];
    launch_g.epoch = i / buf_count;
    CHECK_CUDA(cudaLaunchKernelEx(launch_config, kernel<CONFIG>, launch_g));
  }
  CHECK_CUDA(cudaStreamEndCapture(stream, &warmup_graph));
  CHECK_CUDA(cudaGraphInstantiate(&warmup_exec, warmup_graph, 0));

  // capture benchmark graph
  CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
  for (size_t i = 0; i < BENCHMARK_ITERS; i++) {
    const size_t idx = WARMUP_ITERS + i;
    CHECK_CUDA(cudaLaunchKernelEx(launch_config_pre, preprocess::kernel<preprocess::config>, g_pre[idx % buf_count]));

    globals launch_g = g[idx % buf_count];
    launch_g.epoch = idx / buf_count;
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
  const uint64_t flops = uint64_t(5) * B * h * T * T * CONFIG::D;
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
    CHECK_CUDA(cudaFree(q_ptrs[i]));
    CHECK_CUDA(cudaFree(k_ptrs[i]));
    CHECK_CUDA(cudaFree(v_ptrs[i]));
    CHECK_CUDA(cudaFree(o_ptrs[i]));

    CHECK_CUDA(cudaFree(dQ_ptrs[i]));
    CHECK_CUDA(cudaFree(dQ_bf16_ptrs[i]));
    CHECK_CUDA(cudaFree(dK_ptrs[i]));
    CHECK_CUDA(cudaFree(dV_ptrs[i]));
    CHECK_CUDA(cudaFree(dO_ptrs[i]));

    CHECK_CUDA(cudaFree(lse_ptrs[i]));
    CHECK_CUDA(cudaFree(lse_neg_log2_ptrs[i]));
    CHECK_CUDA(cudaFree(delta_ptrs[i]));

    CHECK_CUDA(cudaFree(dQ_ticket_ptrs[i]));
    CHECK_CUDA(cudaFree(dKV_ticket_ptrs[i]));
    CHECK_CUDA(cudaFree(task_counter_ptrs[i]));
    CHECK_CUDA(cudaFree(cvt_task_counter_ptrs[i]));
  }
}

__host__
int main() {
  benchmark<config<4>, 1024, 512>(2, 8192, 4096, 1024);
  benchmark<config<4>, 268, 134>(2, 16384, 4096, 1024);
  benchmark<config<4>, 70, 35>(2, 32768, 4096, 1024);
  benchmark<config<4>, 18, 9>(2, 65536, 4096, 1024);

  benchmark<config<1>, 1024, 512>(2, 8192, 4096, 4096);
  benchmark<config<1>, 268, 134>(2, 16384, 4096, 4096);
  benchmark<config<1>, 70, 35>(2, 32768, 4096, 4096);
  benchmark<config<1>, 18, 9>(2, 65536, 4096, 4096);
}

#else

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

template<typename CONFIG>
__host__ void test(__nv_bfloat16* q_ptr, __nv_bfloat16* k_ptr, __nv_bfloat16* v_ptr, __nv_bfloat16* o_ptr,
                   __nv_bfloat16* dO_ptr, float* lse_ptr,
                   __nv_bfloat16* dQ_bf16_ptr, __nv_bfloat16* dK_ptr, __nv_bfloat16* dV_ptr,
                   uint32_t B, uint32_t T, uint32_t d_model, uint32_t d_kv, cudaStream_t stream) {
  const uint32_t h = d_model / CONFIG::D;
  const uint32_t h_kv = d_kv / CONFIG::D;
  TORCH_CHECK(h == CONFIG::GQA_RATIO * h_kv, "GQA ratio mismatch: config GQA_RATIO = ", CONFIG::GQA_RATIO,
              ", but d_model / d_kv give ", h, " q heads / ", h_kv, " kv heads");
  TORCH_CHECK(T % CONFIG::TASK_HEIGHT == 0, "T must be a multiple of TASK_HEIGHT = ", CONFIG::TASK_HEIGHT);

  // allocate preprocess outputs
  const size_t size_lse = size_t(B) * T * h;
  float* lse_neg_log2_ptr;
  float* delta_ptr;
  CHECK_CUDA(cudaMallocAsync(&lse_neg_log2_ptr, size_lse * sizeof(float), stream));
  CHECK_CUDA(cudaMallocAsync(&delta_ptr, size_lse * sizeof(float), stream));

  // allocate + zero tickets
  const size_t size_dQ_ticket = size_t(B) * h * (T / CONFIG::S::BN) * 2 * CONFIG::TICKET_STRIDE;
  const size_t size_dKV_ticket = size_t(B) * h_kv * (T / CONFIG::S::BN) * CONFIG::TICKET_STRIDE;
  uint32_t* dQ_ticket_ptr;
  uint32_t* dKV_ticket_ptr;
  CHECK_CUDA(cudaMallocAsync(&dQ_ticket_ptr, size_dQ_ticket * sizeof(uint32_t), stream));
  CHECK_CUDA(cudaMallocAsync(&dKV_ticket_ptr, size_dKV_ticket * sizeof(uint32_t), stream));
  CHECK_CUDA(cudaMemsetAsync(dQ_ticket_ptr, 0, size_dQ_ticket * sizeof(uint32_t), stream));
  CHECK_CUDA(cudaMemsetAsync(dKV_ticket_ptr, 0, size_dKV_ticket * sizeof(uint32_t), stream));

  // allocate + zero task counter
  uint32_t* task_counter_ptr;
  CHECK_CUDA(cudaMallocAsync(&task_counter_ptr, sizeof(uint32_t), stream));
  CHECK_CUDA(cudaMemsetAsync(task_counter_ptr, 0, sizeof(uint32_t), stream));

  // allocate + zero cvt task counter
  uint32_t* cvt_task_counter_ptr;
  CHECK_CUDA(cudaMallocAsync(&cvt_task_counter_ptr, sizeof(uint32_t), stream));
  CHECK_CUDA(cudaMemsetAsync(cvt_task_counter_ptr, 0, sizeof(uint32_t), stream));

  // allocate fp32 dQ accumulator
  const size_t size_qo = size_t(B) * T * d_model;
  float* dQ_ptr;
  CHECK_CUDA(cudaMallocAsync(&dQ_ptr, size_qo * sizeof(float), stream));

  // prepare preprocess kernel inputs
  CUtensorMap o_tmap_pre;
  CUtensorMap dO_tmap_pre;

  init_mha_tensor_map<__nv_bfloat16, preprocess::config::TASK_HEIGHT, preprocess::config::LOAD_TMA_K, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B, CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_BFLOAT16>(&o_tmap_pre, o_ptr, size_t(B) * T, h, CONFIG::D);
  init_mha_tensor_map<__nv_bfloat16, preprocess::config::TASK_HEIGHT, preprocess::config::LOAD_TMA_K, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B, CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_BFLOAT16>(&dO_tmap_pre, dO_ptr, size_t(B) * T, h, CONFIG::D);

  preprocess::globals g_pre{o_tmap_pre, dO_tmap_pre, lse_ptr, lse_neg_log2_ptr, delta_ptr, B, T, d_model};

  // prepare kernel inputs
  constexpr uint32_t Q_BOX_HEIGHT_S = CONFIG::S::BN >> 1;
  constexpr uint32_t dO_BOX_HEIGHT_dP = CONFIG::dP::BN >> 1;

  CUtensorMap q_tmap_s;
  CUtensorMap q_tmap_dK;
  CUtensorMap k_tmap;
  CUtensorMap v_tmap;

  CUtensorMap dQ_tmap;
  CUtensorMap dQ_tmap_bf16;
  CUtensorMap dK_tmap;
  CUtensorMap dV_tmap;
  CUtensorMap dO_tmap_dP;
  CUtensorMap dO_tmap_dV;

  init_mha_tensor_map<__nv_bfloat16, Q_BOX_HEIGHT_S, CONFIG::LOAD_TMA_K, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B, CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_BFLOAT16>(&q_tmap_s, q_ptr, size_t(B) * T, h, CONFIG::D);
  init_mha_tensor_map<__nv_bfloat16, CONFIG::dK::BK, CONFIG::LOAD_TMA_K, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B, CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_BFLOAT16>(&q_tmap_dK, q_ptr, size_t(B) * T, h, CONFIG::D);
  init_mha_tensor_map<__nv_bfloat16, CONFIG::S::BM, CONFIG::LOAD_TMA_K, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B, CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_BFLOAT16>(&k_tmap, k_ptr, size_t(B) * T, h_kv, CONFIG::D);
  init_mha_tensor_map<__nv_bfloat16, CONFIG::dP::BM, CONFIG::LOAD_TMA_K, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B, CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_BFLOAT16>(&v_tmap, v_ptr, size_t(B) * T, h_kv, CONFIG::D);

  init_mha_tensor_map<float, CONFIG::dQ::BM, CONFIG::dQ::STORE_TMA_K, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B, CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_FLOAT32>(&dQ_tmap, dQ_ptr, size_t(B) * T, h, CONFIG::D);
  init_mha_tensor_map<__nv_bfloat16, CONFIG::CVT::BM, CONFIG::CVT::TMA_K, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_64B, CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_BFLOAT16>(&dQ_tmap_bf16, dQ_bf16_ptr, size_t(B) * T, h, CONFIG::D);
  init_mha_tensor_map<__nv_bfloat16, CONFIG::dKV::BM, CONFIG::dKV::STORE_TMA_K, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_64B, CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_BFLOAT16>(&dK_tmap, dK_ptr, size_t(B) * T, h_kv, CONFIG::D);
  init_mha_tensor_map<__nv_bfloat16, CONFIG::dKV::BM, CONFIG::dKV::STORE_TMA_K, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_64B, CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_BFLOAT16>(&dV_tmap, dV_ptr, size_t(B) * T, h_kv, CONFIG::D);

  init_mha_tensor_map<__nv_bfloat16, dO_BOX_HEIGHT_dP, CONFIG::LOAD_TMA_K, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B, CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_BFLOAT16>(&dO_tmap_dP, dO_ptr, size_t(B) * T, h, CONFIG::D);
  init_mha_tensor_map<__nv_bfloat16, CONFIG::dV::BK, CONFIG::LOAD_TMA_K, CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B, CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_BFLOAT16>(&dO_tmap_dV, dO_ptr, size_t(B) * T, h, CONFIG::D);

  globals g{q_tmap_s, q_tmap_dK, k_tmap, v_tmap, dQ_tmap, dQ_tmap_bf16, dK_tmap, dV_tmap, dO_tmap_dP, dO_tmap_dV, lse_neg_log2_ptr, delta_ptr, B, T, d_model, d_kv, dQ_ticket_ptr, dKV_ticket_ptr, task_counter_ptr, cvt_task_counter_ptr, 0};

  // set preprocess kernel attributes
  constexpr int smem_size_pre = preprocess::config::SMEM_SIZE;
  CHECK_CUDA(cudaFuncSetAttribute(preprocess::kernel<preprocess::config>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size_pre));

  // set kernel attributes
  constexpr int smem_size = CONFIG::SMEM_SIZE;
  CHECK_CUDA(cudaFuncSetAttribute(kernel<CONFIG>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size));

  // prepare preprocess kernel launch config
  const size_t num_tasks_pre = size_t(B) * h * (T / preprocess::config::TASK_HEIGHT);
  const uint32_t num_clusters_pre = std::min(uint32_t(num_tasks_pre), preprocess::NUM_CLUSTERS);
  dim3 grid_pre(num_clusters_pre);
  dim3 block_pre(preprocess::CTA_SIZE);
  util::LaunchConfig launch_config_pre(grid_pre, block_pre, smem_size_pre, stream, preprocess::CLUSTER_SIZE, preprocess::CLUSTER_SIZE);

  // prepare kernel launch config
  const size_t num_tasks = size_t(B) * h * (T / CONFIG::TASK_HEIGHT);
  const uint32_t num_clusters = std::min(uint32_t(num_tasks), NUM_CLUSTERS);
  dim3 grid(num_clusters);
  dim3 block(CTA_SIZE);
  util::LaunchConfig launch_config(grid, block, smem_size, stream, CLUSTER_SIZE, CLUSTER_SIZE);

  // launch preprocess kernel
  CHECK_CUDA(cudaLaunchKernelEx(launch_config_pre, preprocess::kernel<preprocess::config>, g_pre));
  CHECK_CUDA(cudaGetLastError());

  // launch kernel
  CHECK_CUDA(cudaLaunchKernelEx(launch_config, kernel<CONFIG>, g));
  CHECK_CUDA(cudaGetLastError());
  CHECK_CUDA(cudaFreeAsync(dQ_ticket_ptr, stream));
  CHECK_CUDA(cudaFreeAsync(dKV_ticket_ptr, stream));
  CHECK_CUDA(cudaFreeAsync(task_counter_ptr, stream));
  CHECK_CUDA(cudaFreeAsync(cvt_task_counter_ptr, stream));
  CHECK_CUDA(cudaFreeAsync(dQ_ptr, stream));
  CHECK_CUDA(cudaFreeAsync(lse_neg_log2_ptr, stream));
  CHECK_CUDA(cudaFreeAsync(delta_ptr, stream));
  CHECK_CUDA(cudaStreamSynchronize(stream));
}

__host__
void test_entrypoint(const at::Tensor& Q, const at::Tensor& K, const at::Tensor& V, const at::Tensor& O,
                     const at::Tensor& dO, const at::Tensor& lse,
                     at::Tensor& dQ, at::Tensor& dK, at::Tensor& dV,
                     uint32_t B, uint32_t T, uint32_t d_model, uint32_t d_kv) {
  auto run = [&](auto test_fn) {
    test_fn(reinterpret_cast<__nv_bfloat16*>(Q.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(K.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(V.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(O.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(dO.data_ptr<at::BFloat16>()),
            lse.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(dQ.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(dK.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(dV.data_ptr<at::BFloat16>()),
            B, T, d_model, d_kv,
            at::cuda::getCurrentCUDAStream());
  };

  // dispatch on gqa ratio
  const uint32_t gqa_ratio = d_model / d_kv;
  if (gqa_ratio == 1) {
    run(test<config<1>>);
  } else if (gqa_ratio == 4) {
    run(test<config<4>>);
  } else {
    TORCH_CHECK(false, "unsupported GQA ratio ", gqa_ratio, " (supported: 1, 4)");
  }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("test_entrypoint", &test_entrypoint,
        pybind11::arg("Q"), pybind11::arg("K"), pybind11::arg("V"), pybind11::arg("O"),
        pybind11::arg("dO"), pybind11::arg("lse"),
        pybind11::arg("dQ"), pybind11::arg("dK"), pybind11::arg("dV"),
        pybind11::arg("B"), pybind11::arg("T"), pybind11::arg("d_model"), pybind11::arg("d_kv"));
}

#endif
