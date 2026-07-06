#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include "macros.cuh"
#include "quantize.cuh"

namespace bench::linalg {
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

  namespace bf16 {
    __global__
    void reference_gemm_kernel(__nv_bfloat16 const* __restrict__ A, __nv_bfloat16 const* __restrict__ B,
                               __nv_bfloat16* __restrict__ D,
                               int M, int N, int K) {
        int row = blockIdx.y * blockDim.y + threadIdx.y;
        int col = blockIdx.x * blockDim.x + threadIdx.x;

        if (row < M && col < N) {
            float acc = 0.0f;
            for (int k = 0; k < K; k++) {
                float a = __bfloat162float(A[row * K + k]);
                float b = __bfloat162float(B[col * K + k]);
                acc += a * b;
            }
            D[row * N + col] = __float2bfloat16_rn(acc);
        }
    }

    __host__
    void reference_gemm(__nv_bfloat16 const*  __restrict__ A, __nv_bfloat16 const* __restrict__ B,
                        __nv_bfloat16* __restrict__ D,
                        int M, int N, int K) {
        dim3 block(16, 16);
        dim3 grid((N + block.x - 1) / block.x, (M + block.y - 1) / block.y);
        reference_gemm_kernel<<<grid, block>>>(A, B, D, M, N, K);
        CHECK_CUDA(cudaGetLastError());
    }
  }
}
