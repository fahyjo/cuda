#pragma once

#include <cstdint>
#include <fstream>
#include <map>
#include <string>
#include <type_traits>
#include <variant>
#include <vector>

#include "profiler.h"

struct TraceEvent {
    enum class Phase { Complete, Metadata };

    Phase ph;
    std::string name;
    int pid;
    int tid;
    uint64_t ts;
    uint64_t dur;
    std::map<std::string, std::variant<std::string, uint64_t>> args;
};

struct ChromeTrace {
    std::vector<TraceEvent> trace_events;

    __host__
    static ChromeTrace from_profile(Profile profile) {
        static const char* warp_id_to_name[] = {
            "store0", "store1", "store2", "store3",
            "store4", "store5", "store6", "store7",
            "load", "compute0", "compute1",
            "scheduler"
        };

        ChromeTrace chrome_trace;

        for (size_t cluster_idx = 0; cluster_idx < profile.cluster_profiles.size(); cluster_idx++) {
            ClusterProfile cluster_profile = profile.cluster_profiles[cluster_idx];

            for (size_t cta_idx = 0; cta_idx < cluster_profile.cta_profiles.size(); cta_idx++) {
                CTAProfile cta_profile = cluster_profile.cta_profiles[cta_idx];

                TraceEvent process_event = {
                    .ph   = TraceEvent::Phase::Metadata,
                    .name = "process_name",
                    .pid  = (int)cta_profile.cta_id,
                    .args = {{"name", "SM" + std::to_string(cta_profile.sm_id) + " / CTA" + std::to_string(cta_profile.cta_id)}}
                };
                TraceEvent process_sort_event = {
                    .ph   = TraceEvent::Phase::Metadata,
                    .name = "process_sort_index",
                    .pid  = (int)cta_profile.cta_id,
                    .args = {{"sort_index", cta_profile.cta_id}}
                };
                chrome_trace.trace_events.push_back(process_event);
                chrome_trace.trace_events.push_back(process_sort_event);

                for (size_t warp_idx = 0; warp_idx < cta_profile.warp_profiles.size(); warp_idx++) {
                    WarpProfile warp_profile = cta_profile.warp_profiles[warp_idx];

                    TraceEvent thread_event = {
                        .ph   = TraceEvent::Phase::Metadata,
                        .name = "thread_name",
                        .pid  = (int)cta_profile.cta_id,
                        .tid  = (int)warp_idx,
                        .args = {{"name", "warp" + std::to_string(warp_idx) + " - " + warp_id_to_name[warp_idx]}}
                    };
                    TraceEvent thread_sort_event = {
                        .ph   = TraceEvent::Phase::Metadata,
                        .name = "thread_sort_index",
                        .pid  = (int)cta_profile.cta_id,
                        .tid  = (int)warp_idx,
                        .args = {{"sort_index", (uint64_t)warp_idx}}
                    };
                    chrome_trace.trace_events.push_back(thread_event);
                    chrome_trace.trace_events.push_back(thread_sort_event);

                    for (size_t span_idx = 0; span_idx < warp_profile.spans.size(); span_idx++) {
                        Span span = warp_profile.spans[span_idx];

                        TraceEvent event = {
                            .ph   = TraceEvent::Phase::Complete,
                            .name = profiler_tag_name(span.tag),
                            .pid  = (int)cta_profile.cta_id,
                            .tid  = (int)warp_idx,
                            .ts   = span.clock_start,
                            .dur  = span.clock_stop - span.clock_start
                        };
                        chrome_trace.trace_events.push_back(event);
                    }
                }
            }
        }

        return chrome_trace;
    }

    __host__
    void to_json(const std::string& filename) const {
        auto escape = [](const std::string& s) {
            std::string out;
            for (char c : s) {
                if (c == '"')  out += "\\\"";
                else if (c == '\\') out += "\\\\";
                else out += c;
            }
            return out;
        };

        std::ofstream f(filename);
        f << "{\"traceEvents\": [\n";

        for (size_t i = 0; i < trace_events.size(); i++) {
            const TraceEvent& e = trace_events[i];
            const char* ph = (e.ph == TraceEvent::Phase::Complete) ? "X" : "M";

            f << "  {\"ph\": \"" << ph << "\""
              << ", \"name\": \"" << escape(e.name) << "\""
              << ", \"pid\": " << e.pid
              << ", \"tid\": " << e.tid;

            if (e.ph == TraceEvent::Phase::Complete) {
                f << ", \"ts\": " << e.ts
                  << ", \"dur\": " << e.dur;
            }

            if (!e.args.empty()) {
                f << ", \"args\": {";
                bool first = true;
                for (const auto& [key, val] : e.args) {
                    if (!first) f << ", ";
                    f << "\"" << escape(key) << "\": ";
                    std::visit([&](const auto& v) {
                        if constexpr (std::is_same_v<std::decay_t<decltype(v)>, std::string>)
                            f << "\"" << escape(v) << "\"";
                        else
                            f << v;
                    }, val);
                    first = false;
                }
                f << "}";
            }

            f << "}";
            if (i + 1 < trace_events.size()) f << ",";
            f << "\n";
        }

        f << "]}\n";
    }
};
