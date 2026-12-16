import threading
import time

import pynvml
import torch

# python mirror of sampler.cuh: same nvml readings, same report format

# nvml clock event reason bits
EVENT_REASONS = (
    (0x0000000000000001, "GpuIdle"),
    (0x0000000000000002, "AppClocksSetting"),
    (0x0000000000000004, "SwPowerCap"),
    (0x0000000000000008, "HwSlowdown"),
    (0x0000000000000010, "SyncBoost"),
    (0x0000000000000020, "SwThermal"),
    (0x0000000000000040, "HwThermal"),
    (0x0000000000000080, "HwPowerBrake"),
)


def events_str(r: int) -> str:
    if r == 0:
        return "none"
    names = [name for bit, name in EVENT_REASONS if r & bit]
    return ",".join(names) if names else "unknown"


def g6(x: float) -> str:
    # std::cout default formatting (6 significant digits)
    return f"{x:.6g}"


class Sampler:
    def __init__(self, cuda_ordinal: int, interval_ms: float):
        pynvml.nvmlInit()
        props = torch.cuda.get_device_properties(cuda_ordinal)
        pci = f"{props.pci_domain_id:08x}:{props.pci_bus_id:02x}:{props.pci_device_id:02x}.0"
        self.device = pynvml.nvmlDeviceGetHandleByPciBusId(pci)
        self.interval_s = interval_ms * 1e-3
        self.samples = []
        self.throttle_seen = 0
        self.running = False
        self.worker = None

    def __del__(self):
        self.running = False
        if self.worker is not None:
            self.worker.join()
        pynvml.nvmlShutdown()

    def elapsed_ns(self) -> int:
        return time.perf_counter_ns() - self.t_start

    def _events(self) -> int:
        if hasattr(pynvml, "nvmlDeviceGetCurrentClocksEventReasons"):
            return pynvml.nvmlDeviceGetCurrentClocksEventReasons(self.device)
        return pynvml.nvmlDeviceGetCurrentClocksThrottleReasons(self.device)

    def _loop(self):
        while self.running:
            t_ns = self.elapsed_ns()
            sm_mhz = pynvml.nvmlDeviceGetClockInfo(self.device, pynvml.NVML_CLOCK_SM)
            power_mw = pynvml.nvmlDeviceGetPowerUsage(self.device)
            temp_c = pynvml.nvmlDeviceGetTemperature(self.device, pynvml.NVML_TEMPERATURE_GPU)
            events = self._events()
            self.throttle_seen |= events
            self.samples.append((t_ns, sm_mhz, power_mw, temp_c, events))
            time.sleep(self.interval_s)

    def start(self):
        self.samples = []
        self.throttle_seen = 0

        # per-window capture
        self.window_ns = 0
        self.pstate = pynvml.nvmlDeviceGetPerformanceState(self.device)
        self.power_limit_mw = pynvml.nvmlDeviceGetEnforcedPowerLimit(self.device)
        self.energy_start_mj = pynvml.nvmlDeviceGetTotalEnergyConsumption(self.device)

        # start worker thread
        self.t_start = time.perf_counter_ns()
        self.running = True
        self.worker = threading.Thread(target=self._loop, daemon=True)
        self.worker.start()

    def stop(self):
        # stop worker thread
        self.running = False
        self.worker.join()
        self.worker = None

        # per-window capture
        self.window_ns = self.elapsed_ns()
        self.energy_end_mj = pynvml.nvmlDeviceGetTotalEnergyConsumption(self.device)
        self.energy_j = (self.energy_end_mj - self.energy_start_mj) // 1000

    def report(self, label: str = "", dump: bool = True):
        def stats(i):
            xs = [s[i] for s in self.samples]
            if not xs:
                return 0.0, 0.0, 0, 0
            mean = sum(xs) / len(xs)
            sd = max(0.0, sum(x * x for x in xs) / len(xs) - mean * mean) ** 0.5
            return mean, sd, min(xs), max(xs)

        sm_mean, sm_sd, sm_min, sm_max = stats(1)
        pw_mean, _, pw_min, pw_max = stats(2)
        tp_mean, _, tp_min, tp_max = stats(3)

        if label:
            print(label)

        print(f"Window: {self.window_ns * 1e-6:.3f} ms ({len(self.samples)} samples @ {self.interval_s * 1e3:.3f} ms)")
        print(f"Pstate: P{self.pstate}")
        print(f"Power Limit: {g6(self.power_limit_mw * 1e-3)} W")
        energy = f"Energy Draw: {self.energy_j} J"
        if self.window_ns > 0:
            # mJ / ms == W; derived from the counter delta, not the averaged power samples
            energy += f" (avg {(self.energy_end_mj - self.energy_start_mj) / (self.window_ns * 1e-6):.1f} W over window)"
        print(energy)

        print(f"SM Clock: avg {sm_mean:.1f} MHz sd {sm_sd:.1f} MHz min {sm_min} MHz max {sm_max} MHz")
        print(f"Power: avg {pw_mean * 1e-3:.1f} W min {g6(pw_min * 1e-3)} W max {g6(pw_max * 1e-3)} W")
        print(f"Temp: avg {tp_mean:.1f} C min {tp_min} C max {tp_max} C")
        print(f"Throttle: {events_str(self.throttle_seen)}")

        if not dump:
            return

        # trace: one row per tick, with an SM clock bar scaled from 0 to the observed max
        print()
        print(f"Trace ({len(self.samples)} samples):")
        if not self.samples:
            print("  (no samples)")
            return

        print(f"        t_ms   SM MHz   Power W   Temp C        Events   SM clock (0 - {sm_max} MHz)")

        bar_w = 32
        for t_ns, sm_mhz, power_mw, temp_c, events in self.samples:
            fill = int(bar_w * (sm_mhz / sm_max) + 0.5) if sm_max > 0 else 0
            fill = min(max(fill, 0), bar_w)
            print(f"  {t_ns * 1e-6:>10.3f}  {sm_mhz:>7}  {power_mw * 1e-3:>8.1f}  {temp_c:>7}  {events_str(events)[:12]:>12}   |{'=' * fill}{' ' * (bar_w - fill)}|")
