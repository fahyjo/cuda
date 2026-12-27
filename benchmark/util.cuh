#pragma once

#include <cstdint>
#include <vector>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <iomanip>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include "macros.cuh"

namespace bench::util {
  // float -> T conversion
  template <typename T>
  __host__ __device__ __forceinline__ T from_float(float v) { return static_cast<T>(v); }
  template <>
  __host__ __device__ __forceinline__ float from_float<float>(float v) { return v; }
  template <>
  __host__ __device__ __forceinline__ __nv_bfloat16 from_float<__nv_bfloat16>(float v) { return __float2bfloat16_rn(v); }
  template <>
  __host__ __device__ __forceinline__ __nv_fp4x2_e2m1 from_float<__nv_fp4x2_e2m1>(float v) { return __nv_fp4x2_e2m1(make_float2(v, v)); }

  // T -> float conversion
  template <typename T>
  __host__ __device__ __forceinline__ float to_float(T v) { return static_cast<float>(v); }
  template <>
  __host__ __device__ __forceinline__ float to_float<float>(float v) { return v; }
  template <>
  __host__ __device__ __forceinline__ float to_float<__nv_bfloat16>(__nv_bfloat16 v) { return __bfloat162float(v); }
  
  enum class FillMode { CONSTANT, UNIFORM, NORMAL };

  // canonical splitmix64 - tiny generator seeded per element from its index
  struct SplitMix64 {
    uint64_t state;

    __device__
    explicit SplitMix64(uint64_t seed) : state(seed) {}

    __device__
    uint64_t next() {
      state += 0x9E3779B97F4A7C15ULL;
      uint64_t z = state;
      z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
      z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
      return z ^ (z >> 31);
    }
    
    __device__
    float uniform01() {
      // top 24 bits -> [0, 1)
      return (next() >> 40) * (1.0f / 16777216.0f);
    }
  };

  template <typename T, FillMode MODE>
  __global__ void fill_kernel(T* data, size_t count, uint64_t seed, float a, float b) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;

    float val;
    if constexpr (MODE == FillMode::CONSTANT) {
      // CONSTANT: a = val
      val = a;
    } else {
      SplitMix64 rng(seed + idx * 0x9E3779B97F4A7C15ULL);
      if constexpr (MODE == FillMode::UNIFORM) {
        // UNIFORM: a = min, b = max
        val = rng.uniform01() * (b - a) + a;
      } else {
        // NORMAL: a = mean, b = stddev
        float u1 = fmaxf(rng.uniform01(), 1.0e-7f);
        float u2 = rng.uniform01();
        float z0 = sqrtf(-2.0f * logf(u1)) * cospif(2.0f * u2);
        val = a + b * z0;
      }
    }
    data[idx] = from_float<T>(val);
  }

  template <typename T, FillMode MODE>
  __host__ void fill(T* data, size_t count, float value) {
    static_assert(MODE == FillMode::CONSTANT, "fill(data, count, value) requires FillMode::CONSTANT");
    dim3 block(256);
    dim3 grid((count + block.x - 1) / block.x);
    fill_kernel<T, MODE><<<grid, block>>>(data, count, 0, value, 0.0f);
    CHECK_CUDA(cudaGetLastError());
  }

  template <typename T, FillMode MODE>
  __host__ void fill(T* data, size_t count, uint64_t seed, float a, float b) {
    static_assert(MODE == FillMode::UNIFORM || MODE == FillMode::NORMAL,
                "fill(data, count, seed, a, b) requires FillMode::UNIFORM or FillMode::NORMAL");
    dim3 block(256);
    dim3 grid((count + block.x - 1) / block.x);
    fill_kernel<T, MODE><<<grid, block>>>(data, count, seed, a, b);
    CHECK_CUDA(cudaGetLastError());
  }

  __global__ void fill_bytes_kernel(uint8_t* data, size_t count, uint64_t seed, uint32_t lo, uint32_t hi) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    SplitMix64 rng(seed + idx * 0x9E3779B97F4A7C15ULL);
    data[idx] = static_cast<uint8_t>(lo + rng.next() % (hi - lo + 1));
  }

  __host__ void fill_bytes(uint8_t* data, size_t count, uint64_t seed, uint32_t lo, uint32_t hi) {
    dim3 block(256);
    dim3 grid((count + block.x - 1) / block.x);
    fill_bytes_kernel<<<grid, block>>>(data, count, seed, lo, hi);
    CHECK_CUDA(cudaGetLastError());
  }

  __global__
  void cast_kernel(float const* x, __nv_bfloat16* y, size_t count) {
    for (size_t i = (size_t(blockIdx.x) * blockDim.x) + threadIdx.x; i < count; i += size_t(gridDim.x) * blockDim.x) {
      y[i] = __float2bfloat16_rn(x[i]);
    }
  }

  __host__
  void cast(float const* x, __nv_bfloat16* y, size_t count) {
    dim3 block(256);
    dim3 grid(1024);
    cast_kernel<<<grid, block>>>(x, y, count);
    CHECK_CUDA(cudaGetLastError());
  }

  struct LaunchConfig {
    static constexpr uint32_t num_attributes = 2;
    cudaLaunchAttribute attributes[num_attributes];

    cudaLaunchConfig_t config = {0};

    __host__
    LaunchConfig(dim3 grid, dim3 block, size_t smem_size, cudaStream_t stream, dim3 cluster_preferred, dim3 cluster_minimum, bool set_preferred = true) {
      unsigned n = 0;
      if (set_preferred) {
        attributes[n].id = cudaLaunchAttributePreferredClusterDimension;
        attributes[n].val.preferredClusterDim.x = cluster_preferred.x;
        attributes[n].val.preferredClusterDim.y = cluster_preferred.y;
        attributes[n].val.preferredClusterDim.z = cluster_preferred.z;
        ++n;
      }
      
      attributes[n].id = cudaLaunchAttributeClusterDimension;
      attributes[n].val.clusterDim.x = cluster_minimum.x;
      attributes[n].val.clusterDim.y = cluster_minimum.y;
      attributes[n].val.clusterDim.z = cluster_minimum.z;
      ++n;

      config.attrs = attributes;
      config.numAttrs = n;
      config.gridDim = grid;
      config.blockDim = block;
      config.dynamicSmemBytes = smem_size;
      config.stream = stream;
    }

    __host__
    operator const cudaLaunchConfig_t*() const noexcept {
      return &config;
    }
  };
}
