#pragma once

#include <cassert>
#include <cstdint>
#include <vector>

enum ProfilerTag {
    Prologue = 0,
    MMAWait,
    TMAIssue,
    NextTaskWait,
    StoreWait,
    TMAWait,
    MMAIssue,
    CurrTaskWait,
    ComputeWait,
    TmemToRmem,
    RmemToGmem
};

__host__ inline
const char* profiler_tag_name(ProfilerTag tag) {
    static const char* names[] = {
        "Prologue",
        "MMAWait",
        "TMAIssue",
        "NextTaskWait",
        "StoreWait",
        "TMAWait",
        "MMAIssue",
        "CurrTaskWait",
        "ComputeWait",
        "TmemToRmem",
        "RmemToGmem"
    };
    return names[tag];
}

struct Span {
    ProfilerTag tag;
    uint64_t clock_start;
    uint64_t clock_stop;
};

struct WarpProfile {
    std::vector<Span> spans;
};

struct CTAProfile {
    uint64_t cta_id;
    uint64_t sm_id;
    std::vector<WarpProfile> warp_profiles;
};

struct ClusterProfile {
    std::vector<CTAProfile> cta_profiles;
};

struct Profile {
    std::vector<ClusterProfile> cluster_profiles;

    template<typename PROFILER>
    __host__
    static Profile from_buffer(const uint64_t* data, int num_clusters, int num_ctas, int num_warps) {
        Profile profile;

        for (int cluster_idx = 0; cluster_idx < num_clusters; cluster_idx++) {
            profile.cluster_profiles.push_back(ClusterProfile{});
            ClusterProfile& cluster_profile = profile.cluster_profiles.back();

            for (int cta_idx = 0; cta_idx < num_ctas; cta_idx++) {
                cluster_profile.cta_profiles.push_back(CTAProfile{});
                CTAProfile& cta_profile = cluster_profile.cta_profiles.back();

                for (int warp_idx = 0; warp_idx < num_warps; warp_idx++) {
                    cta_profile.warp_profiles.push_back(WarpProfile{});
                    WarpProfile& warp_profile = cta_profile.warp_profiles.back();

                    size_t base = (size_t)cluster_idx * PROFILER::CLUSTER_PROFILE_SIZE
                                + (size_t)cta_idx     * PROFILER::CTA_PROFILE_SIZE
                                + (size_t)warp_idx    * PROFILER::WARP_PROFILE_SIZE;

                    uint64_t num_spans = data[base + 0];
                    uint64_t cluster_id = data[base + 1];
                    assert((uint64_t)cluster_idx == cluster_id);

                    uint64_t cta_rank = data[base + 2];
                    assert((uint64_t)cta_idx == cta_rank);

                    cta_profile.cta_id = data[base + 3];
                    cta_profile.sm_id  = data[base + 4];

                    uint64_t warp_id = data[base + 5];
                    assert((uint64_t)warp_idx == warp_id);

                    base += 6;
                    for (uint64_t span_idx = 0; span_idx < num_spans; span_idx++) {
                        warp_profile.spans.push_back(Span{});
                        Span& span = warp_profile.spans.back();

                        size_t offset = span_idx * 3;
                        span.tag = (ProfilerTag)data[base + offset + 0];
                        span.clock_start = data[base + offset + 1];
                        span.clock_stop = data[base + offset + 2];
                    }
                }
            }
        }

        // normalize span timestamps to the earliest start
        uint64_t min_clock = UINT64_MAX;
        for (auto& cluster : profile.cluster_profiles) {
            for (auto& cta : cluster.cta_profiles) {
                for (auto& warp : cta.warp_profiles) {
                    for (auto& span : warp.spans) {
                        if (span.clock_start < min_clock) min_clock = span.clock_start;
                    }
                }
            }
        }
        for (auto& cluster : profile.cluster_profiles) {
            for (auto& cta : cluster.cta_profiles) {
                for (auto& warp : cta.warp_profiles) {
                    for (auto& span : warp.spans) {
                        span.clock_start -= min_clock;
                        span.clock_stop  -= min_clock;
                    }
                }
            }
        }

        return profile;
    }
};

template<int WARP_SIZE>
struct Profiler {
    static constexpr uint32_t HEADER_SIZE = 6;
    static constexpr uint32_t SPAN_SIZE = 3;
    static constexpr uint32_t WARP_SPANS = 500;

    static constexpr uint32_t WARP_PROFILE_SIZE = HEADER_SIZE + WARP_SPANS * SPAN_SIZE;
    static constexpr uint32_t CTA_PROFILE_SIZE = 12 * WARP_PROFILE_SIZE;
    static constexpr uint32_t CLUSTER_PROFILE_SIZE = 2 * CTA_PROFILE_SIZE;

    uint64_t *data;
    uint32_t start_idx;
    uint32_t curr_idx;
    uint32_t num_spans;

    __device__ __forceinline__
    void init(uint64_t* data_ptr) {
        uint32_t cluster_id;
        asm volatile("mov.u32 %0, %%clusterid.x;\n" : "=r"(cluster_id));

        uint32_t cta_rank;
        asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(cta_rank));

        uint32_t cta_id = blockIdx.x;

        uint32_t sm_id;
        asm volatile("mov.u32 %0, %%smid;\n" : "=r"(sm_id));

        uint32_t warp_id = threadIdx.x / WARP_SIZE;

        data = data_ptr;
        start_idx = cluster_id * CLUSTER_PROFILE_SIZE + cta_rank * CTA_PROFILE_SIZE + warp_id * WARP_PROFILE_SIZE;

        data[start_idx + 1] = cluster_id;
        data[start_idx + 2] = cta_rank;
        data[start_idx + 3] = cta_id;
        data[start_idx + 4] = sm_id;
        data[start_idx + 5] = warp_id;

        curr_idx = start_idx + 6;
        num_spans = 0;
    }

    __device__ __forceinline__
    void start(ProfilerTag tag) {
        uint64_t clock;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(clock));

        data[curr_idx + 0] = tag;
        data[curr_idx + 1] = clock;
    }

    __device__ __forceinline__
    void stop() {
        uint64_t clock;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(clock));

        data[curr_idx + 2] = clock;
        curr_idx += 3;
        num_spans += 1;
    }

    __device__ __forceinline__
    void flush() {
        data[start_idx] = num_spans;
    }
};
