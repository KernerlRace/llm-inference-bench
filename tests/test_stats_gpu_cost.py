from pathlib import Path

import pytest

from llm_bench.cost import (
    cost_rows,
    electricity_gbp_per_million,
    g5_break_even_tps,
    instance_usd_per_million,
    load_prices,
)
from llm_bench.gpu import GpuMonitor, Mark, Sample, integrate_energy_j
from llm_bench.stats import percentile, summarize, wilson_interval

ROOT = Path(__file__).resolve().parent.parent


def test_summarize_drops_none_and_gives_spread():
    s = summarize([1, 2, 3, None, 4])
    assert s["n"] == 4 and s["mean"] == 2.5 and s["min"] == 1 and s["max"] == 4
    assert s["std"] == pytest.approx(1.2909944)
    assert summarize([None])["mean"] is None
    assert summarize([5])["std"] == 0.0


def test_percentile_matches_numpy_linear():
    assert percentile([1, 2, 3, 4], 50) == 2.5
    assert percentile([10, 20, 30, 40, 50], 95) == pytest.approx(48)


def test_wilson_interval():
    lo, hi = wilson_interval(50, 100)
    assert lo == pytest.approx(0.4038, abs=1e-3) and hi == pytest.approx(0.5962, abs=1e-3)
    assert wilson_interval(0, 10)[0] == 0.0
    assert wilson_interval(0, 0) == (0.0, 1.0)


def test_energy_integration_of_constant_and_ramp():
    flat = [Sample(t, 0, 100.0) for t in (0.0, 0.5, 1.0, 1.5, 2.0)]
    assert integrate_energy_j(flat, 0.25, 1.75) == pytest.approx(150)
    ramp = [Sample(0.0, 0, 0.0), Sample(1.0, 0, 100.0)]
    assert integrate_energy_j(ramp, 0.0, 1.0) == pytest.approx(50)
    assert integrate_energy_j([], 0, 1) is None


def test_monitor_without_samples_still_answers():
    monitor = GpuMonitor()
    w = monitor.window(Mark(0.0, None), Mark(1.0, None))
    assert w["duration_s"] == 1.0
    if not monitor.available:  # CI runners have no GPU
        assert w["energy_j"] is None and monitor.info() == {"available": False}


def test_cost_formulas():
    # 1 J/token -> 1e6 J per 1M tokens = 0.2778 kWh
    assert electricity_gbp_per_million(1.0, 0.36) == pytest.approx(0.1)
    # $3.60/h at 1000 tok/s = 3.6M tokens/h -> $1 per 1M
    assert instance_usd_per_million(3.6, 1000) == pytest.approx(1.0)
    prices = {"aws_g5_xlarge": {"usd_per_hour_us_east_1": 1.0}}
    assert g5_break_even_tps(prices, 0.1) == pytest.approx(1 / 0.1e-6 / 3600)


def test_cost_rows_use_tracked_prices():
    prices = load_prices(ROOT / "data" / "prices.toml")
    cells = [
        {
            "label": "3b Q4_K_M",
            "size": "3b",
            "concurrency": 8,
            "throughput_tps": 400.0,
            "energy_j_per_token": 0.5,
            "mean_power_w": 200.0,
        },
        {
            "label": "x",
            "size": "3b",
            "concurrency": 1,
            "throughput_tps": None,
            "energy_j_per_token": None,
            "mean_power_w": None,
        },
    ]
    rows = cost_rows(cells, prices)
    assert len(rows) == 1
    r = rows[0]
    assert r["local_gpu_gbp"] < r["local_system_gbp"]  # the rest of the PC adds energy per token
    assert r["g5_bandwidth_scaled_gbp"] < r["g5_measured_gbp"]
    assert r["g5_london_measured_gbp"] > r["g5_measured_gbp"]
    assert [b["model"] for b in r["bedrock"]] == ["Ministral 3B 3.0"]


def test_window_reports_mean_clock_and_utilisation():
    from llm_bench.gpu import GpuMonitor, Mark

    mon = GpuMonitor.__new__(GpuMonitor)
    mon._lock, mon._nvml = __import__("threading").Lock(), None
    mon.samples = [Sample(t, 1000, 100.0, clock, util) for t, clock, util in [(0.0, 1500, 50), (1.0, 1900, 100)]]
    w = mon.window(Mark(0.0, None), Mark(1.0, None))
    assert w["mean_sm_clock_mhz"] == 1700 and w["mean_gpu_util_pct"] == 75
    assert w["energy_j"] is None  # no NVML: no energy, but the samples still summarise
