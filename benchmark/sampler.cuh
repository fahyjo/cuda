#pragma once

#include <cuda_runtime.h>
#include <nvml.h>
#include <atomic>
#include <thread>
#include <chrono>
#include <vector>
#include <algorithm>
#include <iostream>
#include "macros.cuh"

struct Sampler {
    nvmlDevice_t device;

    // worker thread
    std::atomic<bool> running{false};
    std::thread worker;
    std::chrono::microseconds interval;

    // per-window samples
    std::vector<unsigned int> sm_clock_mhz;
    std::vector<unsigned int> mem_clock_mhz;
    std::vector<unsigned int> power_mw;
    std::vector<unsigned int> temp_c;
    unsigned long long throttle_seen;

    // per-window capture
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

    void start() {
        sm_clock_mhz.clear();
        mem_clock_mhz.clear();
        power_mw.clear();
        temp_c.clear();
        throttle_seen = 0ULL;

        // per-window capture
        pstate = NVML_PSTATE_UNKNOWN;
        nvmlDeviceGetPerformanceState(device, &pstate);
        power_limit_mw = 0u;
        nvmlDeviceGetEnforcedPowerLimit(device, &power_limit_mw);
        energy_start_mj = 0ULL;
        nvmlDeviceGetTotalEnergyConsumption(device, &energy_start_mj);

        // start worker thread
        running.store(true, std::memory_order_release);
        worker = std::thread([this]() {
            // per-window samples
            while (running.load(std::memory_order_acquire)) {
                unsigned int v = 0;
                unsigned long long r = 0;
                if (nvmlDeviceGetClockInfo(device, NVML_CLOCK_SM, &v) == NVML_SUCCESS) sm_clock_mhz.push_back(v);
                if (nvmlDeviceGetClockInfo(device, NVML_CLOCK_MEM, &v) == NVML_SUCCESS) mem_clock_mhz.push_back(v);
                if (nvmlDeviceGetPowerUsage(device, &v) == NVML_SUCCESS) power_mw.push_back(v);

                nvmlTemperature_t temp{};
                temp.version = nvmlTemperature_v1;
                temp.sensorType = NVML_TEMPERATURE_GPU;
                if (nvmlDeviceGetTemperatureV(device, &temp) == NVML_SUCCESS) temp_c.push_back(temp.temperature);

                if (nvmlDeviceGetCurrentClocksEventReasons(device, &r) == NVML_SUCCESS) throttle_seen |= r;
                std::this_thread::sleep_for(interval);
            }
        });
    }

    void stop() {
        // stop worker thread
        running.store(false, std::memory_order_release);
        if (worker.joinable()) worker.join();

        // per-window capture
        energy_end_mj = 0ULL;
        nvmlDeviceGetTotalEnergyConsumption(device, &energy_end_mj);
        energy_j = (energy_end_mj - energy_start_mj) / 1000ULL;
    }

    void report(const char* tag) const {
        auto report_samples = [tag](const char* label, const std::vector<unsigned int>& v, double scale, const char* unit) {
            std::cout << tag << " " << label << ":";
            if (v.empty()) { std::cout << " (no samples)" << std::endl; return; }

            unsigned int min = *std::min_element(v.begin(), v.end());
            unsigned int max = *std::max_element(v.begin(), v.end());
            double sum = 0; for (unsigned int x : v) sum += x;
            std::cout << " avg " << (sum / v.size()) * scale << " " << unit
                      << " min " << min * scale << " " << unit
                      << " max " << max * scale << " " << unit
                      << " (" << v.size() << " samples)" << std::endl;
        };

        auto report_throttle = [tag](unsigned long long r) {
            std::cout << tag << " Throttle:";
            if (r == 0ULL || r == nvmlClocksEventReasonNone) { std::cout << " none" << std::endl; return; }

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

            bool first = true;
            for (auto& e : reasons) {
                if (r & e.bit) {
                    std::cout << (first ? " " : ", ") << e.name;
                    first = false;
                }
            }
            std::cout << std::endl;
        };

        std::cout << tag << " Pstate: P" << static_cast<int>(pstate) << std::endl;
        std::cout << tag << " Power Limit: " << power_limit_mw * 1e-3 << " W" << std::endl;
        std::cout << tag << " Energy Draw: " << energy_j << " J" << std::endl;

        report_samples("SM Clock", sm_clock_mhz, 1.0, "MHz");
        report_samples("Mem Clock", mem_clock_mhz, 1.0, "MHz");
        report_samples("Power", power_mw, 1e-3, "W");
        report_samples("Temp", temp_c, 1.0, "C");

        report_throttle(throttle_seen);
    }
};
