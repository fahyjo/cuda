#pragma once

#include "macros.cuh"

static constexpr uint32_t WARP_SIZE = 32;
static constexpr uint32_t WARPGROUP_SIZE = WARP_SIZE * 4;
static constexpr uint32_t CTA_SIZE = WARPGROUP_SIZE * 4;
static constexpr uint32_t CLUSTER_SIZE = 2;
static constexpr uint32_t NUM_CLUSTERS = 74;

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
void task_row_try_wait(uint64_t addr, uint32_t task_row_count, uint32_t interval) {
    uint32_t count;
    do {
      asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\n" : "=r"(count) : "l"(addr) : "memory"); 
      if (count < task_row_count) __nanosleep(interval);
    } while (count < task_row_count);

    asm volatile("fence.proxy.async.global;\n" ::: "memory");
}

__device__ __forceinline__
void grid_sync(uint32_t* grid_sync_ptr, const uint32_t target, const uint32_t warp_id, const uint32_t cta_rank) {
  // cluster sync
  asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory");
  asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");

  // every cluster has finished the previous task
  if (cta_rank == 0 && warp_id == 0 && elect_thread()) {
    const uint64_t grid_sync_addr = static_cast<uint64_t>(__cvta_generic_to_global(grid_sync_ptr));
    asm volatile("red.release.gpu.global.add.u32 [%0], %1;\n" :: "l"(grid_sync_addr), "n"(1u) : "memory");
    task_row_try_wait(grid_sync_addr, target, 64);
  }

  // cluster sync
  asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory");
  asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");

  // order the previous task's global writes before this thread's subsequent async proxy reads
  asm volatile("fence.proxy.async.global;\n" ::: "memory");
}

__device__ __forceinline__
void grid_sync_thread(uint32_t* grid_sync_ptr, const uint32_t target, const uint32_t warp_id, const uint32_t cta_rank) {
  // cluster sync
  asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory");
  asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");

  // every cluster has finished the previous task
  if (cta_rank == 0 && warp_id == 0) {
    const uint64_t grid_sync_addr = static_cast<uint64_t>(__cvta_generic_to_global(grid_sync_ptr));
    asm volatile("red.release.gpu.global.add.u32 [%0], %1;\n" :: "l"(grid_sync_addr), "n"(1u) : "memory");
    task_row_try_wait(grid_sync_addr, target, 64);
  }

  // cluster sync
  asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory");
  asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");

  // order the previous task's global writes before this thread's subsequent async proxy reads
  asm volatile("fence.proxy.async.global;\n" ::: "memory");
}

__device__ __forceinline__
float tanhh(const float x) {
  float y;
  asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__
float ex2_mufu(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__
float max2(float a, float b) {
  float d;
  asm("max.ftz.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
  return d;
}

__device__ __forceinline__
float max3(float a, float b, float c) {
  float d;
  asm("max.ftz.f32 %0, %1, %2, %3;" : "=f"(d) : "f"(a), "f"(b), "f"(c));
  return d;
}

__device__ __forceinline__
void add2(float &d0, float &d1, float a0, float a1, const float b0, const float b1) {
  asm(
    "{\n\t"
    ".reg .b64 a, b, d;\n\t"
    "mov.b64 a, {%2, %3};\n\t"
    "mov.b64 b, {%4, %5};\n\t"
    "add.rn.ftz.f32x2 d, a, b;\n\t"
    "mov.b64 {%0, %1}, d;\n\t"
    "}"
    : "=f"(d0), "=f"(d1)
    : "f"(a0), "f"(a1), "f"(b0), "f"(b1)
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
void block_break(uint32_t v) {
  asm volatile("mov.u32 %0, %0;\n" : "+r"(v));
  while (__builtin_expect(v == 0xFFFFFFFFU, false)) {
    asm volatile("nanosleep.u32 1000;");
  }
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
void ex2_polynomial2(float &y0, float &y1, float x0, float x1) {
  constexpr float MAGIC = 12582912.0f;
  constexpr float FLOOR = -100.0f;

  x0 = fmaxf(x0, FLOOR);
  x1 = fmaxf(x1, FLOOR);

  float t0, t1, n0, n1, f0, f1;
  add2(t0, t1, x0, x1, MAGIC, MAGIC);
  sub2(n0, n1, t0, t1, MAGIC, MAGIC);
  sub2(f0, f1, x0, x1, n0, n1);

  float r0, r1;
  fma2(r0, r1, f0, f1, 0.05500893f, 0.05500893f, 0.24221096f, 0.24221096f);
  fma2(r0, r1, r0, r1, f0, f1, 0.69328293f, 0.69328293f);
  fma2(r0, r1, r0, r1, f0, f1, 1.0f, 1.0f);

  y0 = __uint_as_float(__float_as_uint(r0) + (__float_as_uint(t0) << 23));
  y1 = __uint_as_float(__float_as_uint(r1) + (__float_as_uint(t1) << 23));
}

__device__ __forceinline__
std::pair<uint32_t, uint32_t> compute_task_coords_raster_order(uint32_t task_id, uint32_t task_grid_n) {
  const uint32_t shift  = __ffs(task_grid_n) - 1;
  const uint32_t task_m = task_id >> shift;
  const uint32_t task_n = task_id & (task_grid_n - 1);
  return {task_m, task_n};
}

template<uint32_t GROUP_SIZE>
__device__ __forceinline__
std::pair<uint32_t, uint32_t> compute_task_coords_cta_swizzle(uint32_t task_id, uint32_t task_grid_m, uint32_t task_grid_n) {
  const uint32_t tasks_per_group = task_grid_m * GROUP_SIZE;
  const uint32_t group_idx = task_id / tasks_per_group;
  const uint32_t local_group_idx = task_id % tasks_per_group;
  const uint32_t local_group_size = std::min(GROUP_SIZE, task_grid_n - (group_idx * GROUP_SIZE));
  const uint32_t task_row = local_group_idx / local_group_size;
  const uint32_t task_col = (group_idx * GROUP_SIZE) + (local_group_idx % local_group_size);
  const uint32_t task_m = group_idx % 2 == 0 ? task_row : task_grid_m - 1 - task_row;
  return {task_m, task_col};
}

template<uint32_t GROUP_SIZE>
__device__ __forceinline__
std::pair<uint32_t, uint32_t> compute_task_coords_cta_swizzle_horizontal(uint32_t task_id, uint32_t task_grid_m, uint32_t task_grid_n) {
  const uint32_t tasks_per_group = task_grid_n * GROUP_SIZE;
  const uint32_t group_idx = task_id / tasks_per_group;
  const uint32_t local_group_idx = task_id % tasks_per_group;
  const uint32_t local_group_size = std::min(GROUP_SIZE, task_grid_m - (group_idx * GROUP_SIZE));
  const uint32_t task_col = local_group_idx / local_group_size;
  const uint32_t task_row = (group_idx * GROUP_SIZE) + (local_group_idx % local_group_size);
  const uint32_t task_n = group_idx % 2 == 0 ? task_col : task_grid_n - 1 - task_col;
  return {task_row, task_n};
}

template<typename CONFIG>
__device__ __forceinline__
std::pair<uint32_t, uint32_t> compute_task_coords(uint32_t task_id, uint32_t task_grid_m, uint32_t task_grid_n) {
  if constexpr (CONFIG::TASK_MODE == 0) {
    return compute_task_coords_raster_order(task_id, task_grid_n);
  } else if constexpr (CONFIG::TASK_MODE == 1) {
    return compute_task_coords_cta_swizzle<CONFIG::GROUP_SIZE>(task_id, task_grid_m, task_grid_n);
  } else {
    static_assert(CONFIG::TASK_MODE == 2, "TASK_MODE must be 0 (raster), 1 (vertical cta swizzle) or 2 (horizontal cta swizzle)");
    return compute_task_coords_cta_swizzle_horizontal<CONFIG::GROUP_SIZE>(task_id, task_grid_m, task_grid_n);
  }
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

template<uint32_t BOX_HEIGHT, uint32_t BOX_WIDTH, CUtensorMapSwizzle SWIZZLE>
__host__ void init_mha_tensor_map(CUtensorMap* tmap, __nv_bfloat16* ptr, uint64_t global_height, uint64_t heads, uint64_t head_dim, uint64_t row_stride) {
  constexpr uint32_t tensor_rank = 4;
  
  const uint64_t global_dim[tensor_rank] = {uint64_t(BOX_WIDTH), head_dim / uint64_t(BOX_WIDTH), heads, global_height};
  const uint64_t global_strides[tensor_rank-1] = {uint64_t(BOX_WIDTH) * sizeof(__nv_bfloat16),
                                                  head_dim * sizeof(__nv_bfloat16),
                                                  row_stride * sizeof(__nv_bfloat16)};

  const uint32_t box_dim[tensor_rank] = {BOX_WIDTH, 1, 1, BOX_HEIGHT};
  const uint32_t element_strides[tensor_rank] = {1, 1, 1, 1};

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

template<typename T, uint32_t BOX_HEIGHT, uint32_t BOX_WIDTH, CUtensorMapDataType DTYPE, CUtensorMapSwizzle SWIZZLE>
__host__ void init_3d_tensor_map2(CUtensorMap* tmap, T* ptr, uint64_t global_height, uint64_t global_width) {
  constexpr uint32_t tensor_rank = 3;

  const uint64_t global_dim[tensor_rank] = {uint64_t(BOX_WIDTH), global_height, global_width / uint64_t(BOX_WIDTH)};
  const uint64_t global_strides[tensor_rank-1] = {global_width * sizeof(T), uint64_t(BOX_WIDTH) * sizeof(T)};

  const uint32_t box_dim[tensor_rank] = {BOX_WIDTH, BOX_HEIGHT, 1};
  const uint32_t element_strides[tensor_rank] = {1, 1, 1};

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