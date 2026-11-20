"""GPU memory and power through NVML, the library nvidia-smi itself reads.

A background thread samples used memory, power draw, SM clock and utilisation every 100 ms. Clock and
utilisation tell a busy GPU from one waiting on the CPU, which power alone cannot. Energy over a window comes from the
board's own energy counter where the GPU has one (Volta and newer, so the RTX 3060 Ti does), and from
integrating the power samples otherwise. Without an NVIDIA GPU every reading is None, so the harness
still runs against a remote endpoint.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Any


@dataclass
class Sample:
    t: float  # perf_counter seconds
    mem_used_mib: float
    power_w: float | None
    sm_clock_mhz: float | None = None
    util_pct: float | None = None


@dataclass
class Mark:
    t: float
    energy_mj: int | None  # board energy counter, millijoules since driver load


def integrate_energy_j(samples: list[Sample], t0: float, t1: float) -> float | None:
    """Trapezoid integral of power over [t0, t1], holding the edge samples flat to the window edges."""
    pts = [(s.t, s.power_w) for s in samples if s.power_w is not None]
    if not pts or t1 <= t0:
        return None
    inside = [(t, p) for t, p in pts if t0 <= t <= t1]
    before = [(t, p) for t, p in pts if t < t0]
    after = [(t, p) for t, p in pts if t > t1]
    left = before[-1][1] if before else (inside[0][1] if inside else after[0][1])
    right = after[0][1] if after else (inside[-1][1] if inside else before[-1][1])
    curve = [(t0, left), *inside, (t1, right)]
    return sum((tb - ta) * (pa + pb) / 2 for (ta, pa), (tb, pb) in zip(curve, curve[1:], strict=False))


class GpuMonitor:
    def __init__(self, index: int = 0, interval_s: float = 0.1):
        self.interval_s = interval_s
        self.samples: list[Sample] = []
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._nvml: Any = None
        self._handle: Any = None
        self.has_energy_counter = False
        try:
            import pynvml

            pynvml.nvmlInit()
            self._nvml = pynvml
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(index)
            try:
                pynvml.nvmlDeviceGetTotalEnergyConsumption(self._handle)
                self.has_energy_counter = True
            except pynvml.NVMLError:
                pass
        except Exception:  # no driver, no GPU, or no NVML on this machine
            self._nvml = None

    @property
    def available(self) -> bool:
        return self._nvml is not None

    def info(self) -> dict[str, Any]:
        if not self.available:
            return {"available": False}
        n, h = self._nvml, self._handle
        name = n.nvmlDeviceGetName(h)
        info: dict[str, Any] = {
            "available": True,
            "name": name.decode() if isinstance(name, bytes) else name,
            "driver": _str(n.nvmlSystemGetDriverVersion()),
            "memory_total_mib": n.nvmlDeviceGetMemoryInfo(h).total / 2**20,
            "energy_counter": self.has_energy_counter,
        }
        try:
            info["power_limit_w"] = n.nvmlDeviceGetEnforcedPowerLimit(h) / 1000
        except n.NVMLError:
            info["power_limit_w"] = None
        return info

    def read(self) -> Sample:
        n, h = self._nvml, self._handle
        mem = n.nvmlDeviceGetMemoryInfo(h).used / 2**20
        try:
            power = n.nvmlDeviceGetPowerUsage(h) / 1000
        except n.NVMLError:
            power = None
        try:
            clock = float(n.nvmlDeviceGetClockInfo(h, n.NVML_CLOCK_SM))
            util = float(n.nvmlDeviceGetUtilizationRates(h).gpu)
        except n.NVMLError:
            clock = util = None
        return Sample(time.perf_counter(), mem, power, clock, util)

    def used_mib(self) -> float | None:
        return self.read().mem_used_mib if self.available else None

    def mark(self) -> Mark:
        energy = None
        if self.available and self.has_energy_counter:
            energy = self._nvml.nvmlDeviceGetTotalEnergyConsumption(self._handle)
        return Mark(time.perf_counter(), energy)

    def window(self, start: Mark, end: Mark) -> dict[str, Any]:
        """Peak memory, mean power and energy between two marks."""
        with self._lock:
            inside = [s for s in self.samples if start.t <= s.t <= end.t]
            samples = list(self.samples)
        powers = [s.power_w for s in inside if s.power_w is not None]
        clocks = [s.sm_clock_mhz for s in inside if s.sm_clock_mhz is not None]
        utils = [s.util_pct for s in inside if s.util_pct is not None]
        if start.energy_mj is not None and end.energy_mj is not None:
            energy_j, source = (end.energy_mj - start.energy_mj) / 1000, "nvml_energy_counter"
        else:
            energy_j, source = integrate_energy_j(samples, start.t, end.t), "power_samples"
        return {
            "duration_s": end.t - start.t,
            "n_samples": len(inside),
            "peak_mem_used_mib": max((s.mem_used_mib for s in inside), default=None),
            "mean_power_w": sum(powers) / len(powers) if powers else None,
            "max_power_w": max(powers, default=None),
            "mean_sm_clock_mhz": sum(clocks) / len(clocks) if clocks else None,
            "mean_gpu_util_pct": sum(utils) / len(utils) if utils else None,
            "energy_j": energy_j if self.available else None,
            "energy_source": source if self.available else None,
        }

    def _run(self) -> None:
        while not self._stop.is_set():
            sample = self.read()
            with self._lock:
                self.samples.append(sample)
            self._stop.wait(self.interval_s)

    def start(self) -> GpuMonitor:
        if self.available and self._thread is None:
            self._stop.clear()
            self._thread = threading.Thread(target=self._run, name="gpu-monitor", daemon=True)
            self._thread.start()
        return self

    def stop(self) -> None:
        if self._thread is not None:
            self._stop.set()
            self._thread.join(timeout=2)
            self._thread = None

    def __enter__(self) -> GpuMonitor:
        return self.start()

    def __exit__(self, *exc: object) -> None:
        self.stop()


def _str(value: str | bytes) -> str:
    return value.decode() if isinstance(value, bytes) else value
