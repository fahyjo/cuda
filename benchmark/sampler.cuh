#pragma once

#include <cuda_runtime.h>
#include <nvml.h>
#include <atomic>
#include <thread>
#include <chrono>
#include <vector>
#include <algorithm>
#include <iostream>
#include <iomanip>
#include <sstream>
#include <string>
#include <cmath>
#include "macros.cuh"

struct Sampler {
    nvmlDevice_t device;

    // one row per polling tick; t_ns is an offset from the window start
    struct Sample {
        long long t_ns;
        unsigned int sm_mhz;
        unsigned int power_mw;
        unsigned int temp_c;
        unsigned long long events;
    };

    // worker thread
    std::atomic<bool> running{false};
    std::thread worker;
    std::chrono::microseconds interval;

    // per-window samples
    std::vector<Sample> samples;
    unsigned long long throttle_seen;

    // per-window capture
    std::chrono::steady_clock::time_point t_start;
    long long window_ns;
    nvmlPstates_t pstate;
    unsigned int power_limit_mw;
    unsigned long long energy_start_mj;
    unsigned long long energy_end_mj;
    unsigned long long energy_j;

    explicit Sampler(int cuda_ordinal, std::chrono::microseconds interval) : interval(interval) {
        CHECK_NVML(nvmlInit_v2());

        char pci[64];
        CHECK_CUDA(cudaDeviceGetPCIBusId(pci, sizeof(pci), cuda_ordinal));
        CHECK_NVML(nvmlDeviceGetHandleByPciBusId_v2(pci, &device));
    }

    ~Sampler() {
        running.store(false, std::memory_order_release);
        if (worker.joinable()) worker.join();
        nvmlShutdown();
    }

    long long elapsed_ns() const {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(
                   std::chrono::steady_clock::now() - t_start).count();
    }

    void start() {
        // reserve up front so no allocation lands inside the sampling loop
        samples.clear();
        samples.reserve(8192);
        throttle_seen = 0ULL;

        // per-window capture
        window_ns = 0LL;
        pstate = NVML_PSTATE_UNKNOWN;
        nvmlDeviceGetPerformanceState(device, &pstate);
        power_limit_mw = 0u;
        nvmlDeviceGetEnforcedPowerLimit(device, &power_limit_mw);
        energy_start_mj = 0ULL;
        nvmlDeviceGetTotalEnergyConsumption(device, &energy_start_mj);

        // start worker thread
        t_start = std::chrono::steady_clock::now();
        running.store(true, std::memory_order_release);
        worker = std::thread([this]() {
            // per-window samples
            while (running.load(std::memory_order_acquire)) {
                Sample s{elapsed_ns(), 0u, 0u, 0u, 0ULL};

                nvmlDeviceGetClockInfo(device, NVML_CLOCK_SM, &s.sm_mhz);
                nvmlDeviceGetPowerUsage(device, &s.power_mw);

                nvmlTemperature_t temp{};
                temp.version = nvmlTemperature_v1;
                temp.sensorType = NVML_TEMPERATURE_GPU;
                if (nvmlDeviceGetTemperatureV(device, &temp) == NVML_SUCCESS) s.temp_c = temp.temperature;

                nvmlDeviceGetCurrentClocksEventReasons(device, &s.events);
                throttle_seen |= s.events;

                samples.push_back(s);
                std::this_thread::sleep_for(interval);
            }
        });
    }

    void stop() {
        // stop worker thread
        running.store(false, std::memory_order_release);
        if (worker.joinable()) worker.join();

        // per-window capture
        window_ns = elapsed_ns();
        energy_end_mj = 0ULL;
        nvmlDeviceGetTotalEnergyConsumption(device, &energy_end_mj);
        energy_j = (energy_end_mj - energy_start_mj) / 1000ULL;
    }

    static std::string events_str(unsigned long long r) {
        if (r == 0ULL || r == nvmlClocksEventReasonNone) return "none";

        struct { unsigned long long bit; const char* name; } reasons[] = {
            {nvmlClocksEventReasonGpuIdle,                  "GpuIdle"},
            {nvmlClocksEventReasonApplicationsClocksSetting,"AppClocksSetting"},
            {nvmlClocksEventReasonSwPowerCap,               "SwPowerCap"},
            {nvmlClocksThrottleReasonHwSlowdown,            "HwSlowdown"},
            {nvmlClocksEventReasonSyncBoost,                "SyncBoost"},
            {nvmlClocksEventReasonSwThermalSlowdown,        "SwThermal"},
            {nvmlClocksThrottleReasonHwThermalSlowdown,     "HwThermal"},
            {nvmlClocksThrottleReasonHwPowerBrakeSlowdown,  "HwPowerBrake"},
        };

        std::string out;
        for (auto& e : reasons) {
            if (r & e.bit) { if (!out.empty()) out += ","; out += e.name; }
        }
        return out.empty() ? "unknown" : out;
    }

    void report(const char* label = "", bool dump = true) const {
        // format locally so we never leave sticky flags on std::cout
        auto fixed = [](double x, int p) {
            std::ostringstream ss; ss << std::fixed << std::setprecision(p) << x; return ss.str();
        };

        struct Stats { double n, mean, sd, min, max; };
        auto stats = [this](auto proj) {
            Stats r{0, 0, 0, 0, 0};
            double sum = 0, sumsq = 0, mn = 0, mx = 0;
            for (const auto& s : samples) {
                double x = double(proj(s));
                if (r.n == 0) { mn = x; mx = x; }
                r.n++; sum += x; sumsq += x * x;
                mn = std::min(mn, x); mx = std::max(mx, x);
            }
            if (r.n > 0) {
                r.mean = sum / r.n;
                r.sd = std::sqrt(std::max(0.0, sumsq / r.n - r.mean * r.mean));
                r.min = mn; r.max = mx;
            }
            return r;
        };

        auto sm = stats([](const Sample& s) { return s.sm_mhz; });
        auto pw = stats([](const Sample& s) { return s.power_mw; });
        auto tp = stats([](const Sample& s) { return s.temp_c; });

        if (label[0] != '\0') std::cout << label << std::endl;

        std::cout << "Window: " << fixed(window_ns * 1e-6, 3) << " ms"
                  << " (" << samples.size() << " samples @ " << fixed(interval.count() * 1e-3, 3) << " ms)" << std::endl;
        std::cout << "Pstate: P" << static_cast<int>(pstate) << std::endl;
        std::cout << "Power Limit: " << power_limit_mw * 1e-3 << " W" << std::endl;
        std::cout << "Energy Draw: " << energy_j << " J";
        if (window_ns > 0) {
            // mJ / ms == W; derived from the counter delta, not the averaged power samples
            double avg_w = double(energy_end_mj - energy_start_mj) / (window_ns * 1e-6);
            std::cout << " (avg " << fixed(avg_w, 1) << " W over window)";
        }
        std::cout << std::endl;

        std::cout << "SM Clock: avg " << fixed(sm.mean, 1) << " MHz sd " << fixed(sm.sd, 1)
                  << " MHz min " << sm.min << " MHz max " << sm.max << " MHz" << std::endl;
        std::cout << "Power: avg " << fixed(pw.mean * 1e-3, 1) << " W min " << pw.min * 1e-3
                  << " W max " << pw.max * 1e-3 << " W" << std::endl;
        std::cout << "Temp: avg " << fixed(tp.mean, 1) << " C min " << tp.min << " C max " << tp.max << " C" << std::endl;
        std::cout << "Throttle: " << events_str(throttle_seen) << std::endl;

        if (!dump) return;

        // trace: one row per tick, with an SM clock bar scaled from 0 to the observed max
        std::cout << std::endl << "Trace (" << samples.size() << " samples):" << std::endl;
        if (samples.empty()) { std::cout << "  (no samples)" << std::endl; return; }

        std::cout << "        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - "
                  << sm.max << " MHz)" << std::endl;

        constexpr int bar_w = 32;
        for (const auto& s : samples) {
            int fill = (sm.max > 0) ? int(bar_w * (double(s.sm_mhz) / sm.max) + 0.5) : 0;
            fill = std::clamp(fill, 0, bar_w);

            std::cout << "  " << std::setw(10) << fixed(s.t_ns * 1e-6, 3)
                      << "  " << std::setw(7) << s.sm_mhz
                      << "  " << std::setw(8) << fixed(s.power_mw * 1e-3, 1)
                      << "  " << std::setw(7) << s.temp_c
                      << "  " << std::setw(12) << events_str(s.events).substr(0, 12)
                      << "   |" << std::string(fill, '=') << std::string(bar_w - fill, ' ') << "|"
                      << std::endl;
        }
    }
};
