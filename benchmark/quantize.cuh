#pragma once

#include <cassert>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include "macros.cuh"

namespace bench::quantize {
  namespace nvfp4 {
    constexpr float E2M1_MAX = 6.0f;
    constexpr float E4M3_MAX = 448.0f;
    constexpr int   BLOCK    = 16;

    __device__ __forceinline__
    int compute_sf_idx(int row, int col, int K) {
      int sf_row = row / 128;
      int sf_row_stride = 128 * (K / nvfp4::BLOCK);
      int sf_atom_group = (col / (nvfp4::BLOCK * 16));
      int sf_atom_group_stride = 128 * 16;
      int sf_atom = (((col / nvfp4::BLOCK) % 16 ) / 4);
      int sf_atom_stride = 128 * 4;
      int sf_atom_row = row % 128;
      int sf_interleaved_atom_row = sf_atom_row % 32;
      int sf_interleaved_atom_row_stride = 16;
      int sf_atom_col = (((col / nvfp4::BLOCK) % 16 ) % 4);
      int sf_interleaved_atom_col = ((sf_atom_row / 32) * 4) + sf_atom_col;
      int sf_interleaved_atom_col_stride = 1;

      return sf_row * sf_row_stride
          + sf_atom_group * sf_atom_group_stride
          + sf_atom * sf_atom_stride
          + sf_interleaved_atom_row * sf_interleaved_atom_row_stride
          + sf_interleaved_atom_col * sf_interleaved_atom_col_stride;
    }
    __global__
    void amax_kernel(float const* __restrict__ in, size_t count, float* __restrict__ global_amax) {
      size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
      size_t stride = (size_t)gridDim.x * blockDim.x;

      // thread-local amax
      float local = 0.0f;
      for (size_t i = idx; i < count; i += stride)
          local = fmaxf(local, fabsf(in[i]));

      // warp-local amax
      #pragma unroll
      for (int o = 16; o > 0; o >>= 1)
          local = fmaxf(local, __shfl_down_sync(0xffffffffu, local, o));

      // stage warp-local amax in smem
      __shared__ float smem[32];
      int lane = threadIdx.x & 31;
      int warp = threadIdx.x >> 5;
      if (lane == 0) smem[warp] = local;
      __syncthreads();

      // tensor amax
      if (warp == 0) {
          float v = (lane < (int)((blockDim.x + 31) / 32)) ? smem[lane] : 0.0f;
          #pragma unroll
          for (int o = 16; o > 0; o >>= 1)
              v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, o));
          if (lane == 0)
              atomicMax((int*)global_amax, __float_as_int(v));
      }
    }
    __global__
    void quantize_kernel(float const* __restrict__ in,
                         int M, int K,
                         __nv_fp4x2_e2m1* __restrict__ out, __nv_fp8_e4m3* __restrict__ out_sf,
                         float s_global) {
      int kblocks = K / nvfp4::BLOCK;
      int blk_id = blockIdx.x * blockDim.x + threadIdx.x;
      if (blk_id >= M * kblocks) return;

      int row = blk_id / kblocks;
      int col = blk_id % kblocks;
      size_t base = (size_t)row * K + (size_t)col * nvfp4::BLOCK;

      // block amax
      float amax = 0.0f;
      #pragma unroll
      for (int i = 0; i < nvfp4::BLOCK; i++)
          amax = fmaxf(amax, fabsf(in[base + i]));

      // E4M3 block scale
      float block_scale = (amax / nvfp4::E2M1_MAX) / s_global;
      __nv_fp8_e4m3 sf_e4m3 = __nv_fp8_e4m3(block_scale);
      float dq  = float(sf_e4m3) * s_global;
      float inv = (dq > 0.0f) ? (1.0f / dq) : 0.0f;

      // quantize 16 f32 -> 8 packed E2M1
      size_t out_base = (size_t)row * (K / 2) + (size_t)col * (nvfp4::BLOCK / 2);
      #pragma unroll
      for (int i = 0; i < nvfp4::BLOCK; i += 2) {
          float2 v = make_float2(in[base + i] * inv, in[base + i + 1] * inv);
          out[out_base + i / 2] = __nv_fp4x2_e2m1(v);
      }

      // write the block scale
      out_sf[compute_sf_idx(row, col * nvfp4::BLOCK, K)] = sf_e4m3;
    }

    __host__
    float quantize(float const* __restrict__ d_in,
                   int M, int K,
                   __nv_fp4x2_e2m1* __restrict__ d_out, __nv_fp8_e4m3* __restrict__ d_sf) {
      assert(K % 256 == 0);
      assert(M % 128 == 0);
      size_t count = (size_t)M * K;

      // global amax
      float* d_amax;
      CHECK_CUDA(cudaMalloc(&d_amax, sizeof(float)));
      CHECK_CUDA(cudaMemset(d_amax, 0, sizeof(float)));
      {
          int block = 256;
          int grid  = (count + block - 1) / block;
          if (grid > 1024) grid = 1024;
          amax_kernel<<<grid, block>>>(d_in, count, d_amax);
          CHECK_CUDA(cudaGetLastError());
          CHECK_CUDA(cudaDeviceSynchronize());
      }
      float h_amax;
      CHECK_CUDA(cudaMemcpy(&h_amax, d_amax, sizeof(float), cudaMemcpyDeviceToHost));
      CHECK_CUDA(cudaFree(d_amax));

      // global scale
      float s_global = h_amax / (nvfp4::E4M3_MAX * nvfp4::E2M1_MAX);
      if (s_global == 0.0f) s_global = 1.0f;

      // quantize
      {
          size_t sf_count = (size_t)M * (K / nvfp4::BLOCK);
          int block = 256;
          int grid  = (sf_count + block - 1) / block;
          quantize_kernel<<<grid, block>>>(d_in, M, K, d_out, d_sf, s_global);
          CHECK_CUDA(cudaGetLastError());
      }
      return s_global;
    }
  }
}
