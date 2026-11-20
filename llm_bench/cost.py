"""Cost per 1M output tokens: this PC's electricity, a rented AWS g5.xlarge, and Amazon Bedrock's list price.

Local: measured GPU energy per output token times the UK unit price, optionally plus an assumed draw for the
rest of the PC. The GPU itself is treated as already paid for, which is the honest case for a student's PC
and the dishonest one for a business; the README says so.

g5.xlarge: on-demand price over tokens per hour, at the throughput measured here (no A10G was available), and
scaled by memory bandwidth, because single-stream decode is bound by reading the weights once per token.
It assumes the instance is busy 100% of the hours you pay for.
"""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any

JOULES_PER_KWH = 3.6e6


def load_prices(path: Path) -> dict[str, Any]:
    return tomllib.loads(path.read_text(encoding="utf-8"))


def electricity_gbp_per_million(joules_per_token: float, gbp_per_kwh: float) -> float:
    return joules_per_token * 1e6 / JOULES_PER_KWH * gbp_per_kwh


def instance_usd_per_million(usd_per_hour: float, tokens_per_s: float) -> float:
    return usd_per_hour / (tokens_per_s * 3600) * 1e6


def cost_rows(cells: list[dict[str, Any]], prices: dict[str, Any]) -> list[dict[str, Any]]:
    """One row per (model, concurrency) with every price in GBP per 1M output tokens.

    Each input cell needs: label, size, concurrency, throughput_tps, energy_j_per_token, mean_power_w.
    """
    fx = prices["usd_per_gbp"]
    kwh = prices["electricity"]["gbp_per_kwh"]
    extra_w = prices["electricity"].get("rest_of_system_w", 0)
    g5 = prices["aws_g5_xlarge"]
    scale = g5["a10g_bandwidth_gbs"] / g5["local_bandwidth_gbs"]
    rows = []
    for c in cells:
        tps = c["throughput_tps"]
        jpt = c["energy_j_per_token"]
        if not tps or jpt is None:
            continue
        system_jpt = jpt + extra_w / tps
        bedrock = [b for b in prices.get("bedrock", []) if b["compare_size"] == c["size"]]
        rows.append(
            {
                "label": c["label"],
                "size": c["size"],
                "concurrency": c["concurrency"],
                "throughput_tps": tps,
                "energy_j_per_token": jpt,
                "local_gpu_gbp": electricity_gbp_per_million(jpt, kwh),
                "local_system_gbp": electricity_gbp_per_million(system_jpt, kwh),
                "g5_measured_gbp": instance_usd_per_million(g5["usd_per_hour_us_east_1"], tps) / fx,
                "g5_bandwidth_scaled_gbp": instance_usd_per_million(g5["usd_per_hour_us_east_1"], tps * scale) / fx,
                "g5_london_measured_gbp": instance_usd_per_million(g5["usd_per_hour_eu_west_2"], tps) / fx,
                "bedrock": [{"model": b["model"], "gbp": b["usd_per_m_output"] / fx} for b in bedrock],
            }
        )
    return rows


def g5_break_even_tps(prices: dict[str, Any], bedrock_usd_per_m: float) -> float:
    """Sustained tokens/s a g5.xlarge needs before it is cheaper per token than Bedrock."""
    return prices["aws_g5_xlarge"]["usd_per_hour_us_east_1"] / (bedrock_usd_per_m / 1e6) / 3600
