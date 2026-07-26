#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include "macros.cuh"
#include "quantize.cuh"
#include "util.cuh"

namespace bench::linalg {
  using bench::util::from_float;
  using bench::util::to_float;

  template<typename T_in, typename T_out>
  __global__ void matmul_kernel(T_in const* A, T_in const* B, T_out* D, uint32_t M, uint32_t N, uint32_t K) {
    const uint32_t row = blockIdx.y * blockDim.y + threadIdx.y;
    const uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < M && col < N) {
      float acc = 0.0f;
      for (int iter_k = 0; iter_k < K; iter_k++) {
        const float a = to_float<T_in>(A[row * K + iter_k]);
        const float b = to_float<T_in>(B[col * K + iter_k]);
        acc += a * b;
      }
      D[row * N + col] = from_float<T_out>(acc);
    }
  }

  template<typename T_in, typename T_out>
  __host__ void matmul(T_in const* A, T_in const* B, T_out* D, uint32_t M, uint32_t N, uint32_t K) {
    static_assert(std::is_same_v<T_in, __nv_bfloat16> || std::is_same_v<T_in, float>);
    static_assert(std::is_same_v<T_out, __nv_bfloat16> || std::is_same_v<T_out, float>);

    dim3 block(16, 16);
    dim3 grid((N + block.x - 1) / block.x, (M + block.y - 1) / block.y);
    matmul_kernel<T_in, T_out><<<grid, block>>>(A, B, D, M, N, K);
    CHECK_CUDA(cudaGetLastError());
  }

  template<typename T_a, typename T_b, typename T_out>
  __global__ void ewise_add_kernel(T_a const* A, T_b const* B, T_out* D, uint32_t M, uint32_t N) {
    const uint32_t row = blockIdx.y * blockDim.y + threadIdx.y;
    const uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < M && col < N) {
      const float a = to_float<T_a>(A[row * N + col]);
      const float b = to_float<T_b>(B[row * N + col]);
      D[row * N + col] = from_float<T_out>(a + b);
    }
  }

  template<typename T_a, typename T_b, typename T_out>
  __host__ void ewise_add(T_a const* A, T_b const* B, T_out* D, uint32_t M, uint32_t N) {
    static_assert(std::is_same_v<T_a, __nv_bfloat16> || std::is_same_v<T_a, float>);
    static_assert(std::is_same_v<T_b, __nv_bfloat16> || std::is_same_v<T_b, float>);
    static_assert(std::is_same_v<T_out, __nv_bfloat16> || std::is_same_v<T_out, float>);

    dim3 block(16, 16);
    dim3 grid((N + block.x - 1) / block.x, (M + block.y - 1) / block.y);
    ewise_add_kernel<T_a, T_b, T_out><<<grid, block>>>(A, B, D, M, N);
    CHECK_CUDA(cudaGetLastError());
  }

    template<typename T_a, typename T_b, typename T_out>
  __global__ void ewise_mul_kernel(T_a const* A, T_b const* B, T_out* D, uint32_t M, uint32_t N) {
    const uint32_t row = blockIdx.y * blockDim.y + threadIdx.y;
    const uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < M && col < N) {
      const float a = to_float<T_a>(A[row * N + col]);
      const float b = to_float<T_b>(B[row * N + col]);
      D[row * N + col] = from_float<T_out>(a * b);
    }
  }

  template<typename T_a, typename T_b, typename T_out>
  __host__ void ewise_mul(T_a const* A, T_b const* B, T_out* D, uint32_t M, uint32_t N) {
    static_assert(std::is_same_v<T_a, __nv_bfloat16> || std::is_same_v<T_a, float>);
    static_assert(std::is_same_v<T_b, __nv_bfloat16> || std::is_same_v<T_b, float>);
    static_assert(std::is_same_v<T_out, __nv_bfloat16> || std::is_same_v<T_out, float>);

    dim3 block(16, 16);
    dim3 grid((N + block.x - 1) / block.x, (M + block.y - 1) / block.y);
    ewise_mul_kernel<T_a, T_b, T_out><<<grid, block>>>(A, B, D, M, N);
    CHECK_CUDA(cudaGetLastError());
  }

  template<typename T_in, typename T_out>
  __global__ void row_scale_kernel(T_in const* A, T_out* D, float const* scale, uint32_t M, uint32_t N) {
    const uint32_t row = blockIdx.y * blockDim.y + threadIdx.y;
    const uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < M && col < N) {
      const float a = to_float<T_in>(A[row * N + col]);
      const float s = scale[row];
      D[row * N + col] = from_float<T_out>(a * s);
    }
  }

  template<typename T_in, typename T_out>
  __host__ void row_scale(T_in const* A, T_out* D, float const* scale, uint32_t M, uint32_t N) {
    static_assert(std::is_same_v<T_in, __nv_bfloat16> || std::is_same_v<T_in, float>);
    static_assert(std::is_same_v<T_out, __nv_bfloat16> || std::is_same_v<T_out, float>);

    dim3 block(16, 16);
    dim3 grid((N + block.x - 1) / block.x, (M + block.y - 1) / block.y);
    row_scale_kernel<T_in, T_out><<<grid, block>>>(A, D, scale, M, N);
    CHECK_CUDA(cudaGetLastError());
  }

  template<typename T_in, typename T_out>
  __global__ void swiglu_kernel(T_in const* A, T_out* D, uint32_t M, uint32_t N_in, uint32_t N_out) {
    const uint32_t row = blockIdx.y * blockDim.y + threadIdx.y;
    const uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < M && col < N_out) {
      const float a = to_float<T_in>(A[row * N_in + (col * 2)]);
      const float b = to_float<T_in>(A[row * N_in + (col * 2 + 1)]);
      const float c = a / (1.0f + __expf(-a));

      D[row * N_out + col] = from_float<T_out>(b * c);
    }
  }

  template<typename T_in, typename T_out>
  __host__ void swiglu(T_in const* A, T_out* D, uint32_t M, uint32_t N_in, uint32_t N_out) {
    static_assert(std::is_same_v<T_in, __nv_bfloat16> || std::is_same_v<T_in, float>);
    static_assert(std::is_same_v<T_out, __nv_bfloat16> || std::is_same_v<T_out, float>);
    assert(N_in % 2 == 0);
    assert(N_in / 2 == N_out);

    dim3 block(16, 16);
    dim3 grid((N_out + block.x - 1) / block.x, (M + block.y - 1) / block.y);
    swiglu_kernel<<<grid, block>>>(A, D, M, N_in, N_out);
    CHECK_CUDA(cudaGetLastError());
  }

  template<typename T_in, typename T_out, uint32_t HEAD_DIM>
  __global__ void rope_kernel(T_in const* A, T_out* D, float const* theta, uint32_t M, uint32_t N) {
    const uint32_t row = blockIdx.y * blockDim.y + threadIdx.y;
    const uint32_t col = blockIdx.x * blockDim.x * 2 + threadIdx.x * 2;

    if (row < M && col < N) {
      const uint32_t theta_idx = (col % HEAD_DIM) >> 1;
      const float a = to_float<T_in>(A[row * N + col]);
      const float b = to_float<T_in>(A[row * N + col + 1]);
      float s, c;
      __sincosf(theta[theta_idx] * row, &s, &c);
      D[row * N + col] = from_float<T_out>(a * c - b * s);
      D[row * N + col + 1] = from_float<T_out>(a * s + b * c);
    }
  }

  template<typename T_in, typename T_out, uint32_t HEAD_DIM>
  __host__ void rope(T_in const* A, T_out* D, float const* theta, uint32_t M, uint32_t N) {
    static_assert(std::is_same_v<T_in, __nv_bfloat16> || std::is_same_v<T_in, float>);
    static_assert(std::is_same_v<T_out, __nv_bfloat16> || std::is_same_v<T_out, float>);

    dim3 block(16, 16);
    dim3 grid((N + (2 * block.x) - 1) / (2 * block.x), (M + block.y - 1) / block.y);
    rope_kernel<T_in, T_out, HEAD_DIM><<<grid, block>>>(A, D, theta, M, N);
    CHECK_CUDA(cudaGetLastError());
  }

  template<typename T_in, typename T_out, uint32_t BM, uint32_t BN>
  __global__ void partial_rms_norm_kernel(T_in const* A, T_out* D, uint32_t M, uint32_t N, float const* gamma, float* rms) {
    assert(N % BN == 0);
    assert(BN % blockDim.x == 0);

    const uint32_t row = blockIdx.y * blockDim.y + threadIdx.y;
    const uint32_t tile_row = row / BM;

    const uint32_t tiles_per_row = N / BN;
    const uint32_t lds_per_tile = BN / blockDim.x;

    if (row < M) {
      for (int iter_tile = 0; iter_tile < tiles_per_row; iter_tile++) {
        const uint32_t tile_offset = iter_tile * BN;
        float tile_row_ss = 0.0f;

        for (int iter_ld = 0; iter_ld < lds_per_tile; iter_ld++) {
          const uint32_t ld_offset = iter_ld * blockDim.x;
          const uint32_t col = tile_offset + ld_offset + threadIdx.x;

          const float a = to_float<T_in>(A[row * N + col]);

          // compute tile-local, row-wise, squared sum
          tile_row_ss += a * a;

          // scale by rms weight gamma
          const float g = gamma[col];
          D[row * N + col] = from_float<T_out>(a * g);
        }

        // row-wise reduction
        for (int r = 8; r > 0; r >>= 1) {
          tile_row_ss += __shfl_down_sync(0xffffffffu, tile_row_ss, r, 16);
        }

        // store tile-local, row-wise, squared sum
        if (threadIdx.x == 0) {
          const uint32_t tile_row_offset = tile_row * tiles_per_row * BM;
          const uint32_t tile_offset = iter_tile * BM;
          const uint32_t row_offset = row % BM;
          rms[tile_row_offset + tile_offset + row_offset] = tile_row_ss;
        }
      }
    }
  }

  template<typename T_in, typename T_out, uint32_t BM, uint32_t BN>
  __host__ void partial_rms_norm(T_in const* A, T_out* D, uint32_t M, uint32_t N, float const* gamma, float* rms) {
    static_assert(std::is_same_v<T_in, __nv_bfloat16> || std::is_same_v<T_in, float>);
    static_assert(std::is_same_v<T_out, __nv_bfloat16> || std::is_same_v<T_out, float>);

    dim3 block(16, 16);
    dim3 grid(1, (M + block.y - 1) / block.y);
    partial_rms_norm_kernel<T_in, T_out, BM, BN><<<grid, block>>>(A, D, M, N, gamma, rms);
    CHECK_CUDA(cudaGetLastError());
  }

  template<float BASE, uint32_t HEAD_DIM>
  __host__ void compute_rope_theta(float* theta) {
    for (int i = 0; i < HEAD_DIM >> 1; i++) {
      theta[i] = powf(BASE, -2.0f * float(i) / float(HEAD_DIM));
    }
  }

  namespace nvfp4 {
    using bench::quantize::nvfp4::compute_sf_idx;

    __global__
    void reference_gemm_kernel(__nv_fp4x2_e2m1 const* __restrict__ A, __nv_fp4x2_e2m1 const* __restrict__ B,
                               __nv_fp8_e4m3 const* __restrict__ SFA, __nv_fp8_e4m3 const* __restrict__ SFB,
                               __nv_bfloat16* __restrict__ D,
                               int M, int N, int K,
                               float gs_a, float gs_b) {
      int row = blockIdx.y * blockDim.y + threadIdx.y;
      int col = blockIdx.x * blockDim.x + threadIdx.x;

      if (row < M && col < N) {
        float acc = 0.0f;
        for (int k = 0; k < K; k++) {
          __nv_fp4x2_e2m1 a_packed = A[(row * K + k) >> 1];
          __nv_fp4x2_e2m1 b_packed = B[(col * K + k) >> 1];

          __half2 a_half2 = __half2(__nv_cvt_fp4x2_to_halfraw2(a_packed.__x, __NV_E2M1));
          __half2 b_half2 = __half2(__nv_cvt_fp4x2_to_halfraw2(b_packed.__x, __NV_E2M1));

          float a = ((k % 2) == 0) ? __half2float(a_half2.x) : __half2float(a_half2.y);
          float b = ((k % 2) == 0) ? __half2float(b_half2.x) : __half2float(b_half2.y);

          __nv_fp8_e4m3 sfa = SFA[compute_sf_idx(row, k, K)];
          __nv_fp8_e4m3 sfb = SFB[compute_sf_idx(col, k, K)];

          acc += a * float(sfa) * b * float(sfb);
        }
        D[row * N + col] = __float2bfloat16_rn(acc * gs_a * gs_b);
      }
    }

    __host__
    void reference_gemm(__nv_fp4x2_e2m1 const* __restrict__ A, __nv_fp4x2_e2m1 const* __restrict__ B,
                        __nv_fp8_e4m3 const* __restrict__ SFA, __nv_fp8_e4m3 const* __restrict__ SFB,
                        __nv_bfloat16* __restrict__ D,
                        int M, int N, int K,
                        float gs_a, float gs_b) {
      dim3 block(16, 16);
      dim3 grid((N + block.x - 1) / block.x, (M + block.y - 1) / block.y);
      reference_gemm_kernel<<<grid, block>>>(A, B, SFA, SFB, D, M, N, K, gs_a, gs_b);
      CHECK_CUDA(cudaGetLastError());
    }
  }
}
