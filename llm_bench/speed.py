"""Speed: time to first token and prefill on a long prompt, decode speed, and throughput under concurrency.

Every request starts with a unique nonce in the system message. Ollama and llama.cpp reuse the KV cache
of a matching prompt prefix, so repeating one prompt would measure the cache, not prefill.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from collections.abc import Callable
from typing import Any

import httpx

from .client import RequestRecord, stream_chat
from .gpu import GpuMonitor
from .stats import summarize

TOPICS = [
    "how a hash map handles collisions",
    "why the sky is blue",
    "how vaccines train the immune system",
    "the causes of the French Revolution",
    "how a CPU cache works",
    "how compound interest works",
    "what photosynthesis does",
    "how TCP recovers from packet loss",
    "how gradient descent trains a neural network",
    "why the seasons change",
    "how a bill becomes law in the United Kingdom",
    "how public-key cryptography works",
    "how plate tectonics shapes continents",
    "how a database index speeds up queries",
    "how the heart pumps blood",
    "how inflation affects savings",
]


def system_message(nonce: str) -> dict[str, str]:
    return {"role": "system", "content": f"Request {nonce}. You are a helpful assistant."}


def new_nonce() -> str:
    return uuid.uuid4().hex[:12]


def long_prompt(source: str, n_chars: int, nonce: str) -> list[dict[str, str]]:
    """About 1k tokens of fixed text and a request for a long summary."""
    passage = source[:n_chars]
    user = f"Read the text below, then write a long and detailed summary of it.\n\n{passage}"
    return [system_message(nonce), {"role": "user", "content": user}]


def short_prompt(i: int, nonce: str) -> list[dict[str, str]]:
    topic = TOPICS[i % len(TOPICS)]
    user = f"Write a detailed, multi-paragraph explanation of {topic} for a first-year university student."
    return [system_message(nonce), {"role": "user", "content": user}]


def batch_summary(records: list[RequestRecord], wall_s: float) -> dict[str, Any]:
    """Aggregate throughput of requests that ran together: all output tokens over the batch's wall time."""
    ok = [r for r in records if r.error is None]
    tokens = sum(r.completion_tokens or 0 for r in ok)
    return {
        "n_requests": len(records),
        "n_ok": len(ok),
        "wall_s": wall_s,
        "completion_tokens": tokens,
        "throughput_tps": tokens / wall_s if wall_s > 0 else None,
        "ttft_s": summarize(r.ttft_s for r in ok),
        "decode_tps_per_stream": summarize(r.decode_tps for r in ok),
        "errors": [r.error for r in records if r.error][:3],
    }


async def run_batch(
    client: httpx.AsyncClient, base_url: str, model: str, prompts: list[list[dict[str, str]]], max_tokens: int
) -> tuple[list[RequestRecord], float]:
    t0 = time.perf_counter()
    records = await asyncio.gather(*(stream_chat(client, base_url, model, p, max_tokens=max_tokens) for p in prompts))
    return list(records), time.perf_counter() - t0


def _energy_per_token(window: dict[str, Any], tokens: int) -> float | None:
    if window.get("energy_j") is None or not tokens:
        return None
    return window["energy_j"] / tokens


async def run_speed(
    base_url: str,
    model: str,
    settings: dict[str, Any],
    source_text: str,
    monitor: GpuMonitor,
    log: Callable[[str], None] = print,
    transport: httpx.AsyncBaseTransport | None = None,
) -> dict[str, Any]:
    limits = httpx.Limits(max_connections=64, max_keepalive_connections=64)
    async with httpx.AsyncClient(limits=limits, transport=transport) as client:
        # one batch at the highest concurrency: opens every connection the sweep will reuse and brings the GPU
        # out of its idle clocks, so neither lands in the first measured request
        width = max(settings["concurrency"])
        for _ in range(settings.get("warmup_requests", 1)):
            await run_batch(client, base_url, model, [short_prompt(i, new_nonce()) for i in range(width)], 32)

        single: list[dict[str, Any]] = []
        for rep in range(settings["single_repeats"]):
            start = monitor.mark()
            rec = await stream_chat(
                client,
                base_url,
                model,
                long_prompt(source_text, settings["long_prompt_chars"], new_nonce()),
                max_tokens=settings["single_max_tokens"],
            )
            window = monitor.window(start, monitor.mark())
            row = rec.to_dict() | {"repeat": rep, "gpu": window}
            row["energy_j_per_token"] = _energy_per_token(window, rec.completion_tokens or 0)
            single.append(row)
            log(
                f"    single #{rep}: ttft {_fmt(rec.ttft_s, 3)} s, prefill {_fmt(rec.prefill_tps, 0)} tok/s, "
                f"decode {_fmt(rec.decode_tps, 1)} tok/s ({rec.completion_tokens} tokens){_err(rec.error)}"
            )

        sweep: list[dict[str, Any]] = []
        for level in settings["concurrency"]:
            for rep in range(settings["concurrency_repeats"]):
                prompts = [short_prompt(rep * level + i, new_nonce()) for i in range(level)]
                start = monitor.mark()
                records, wall = await run_batch(client, base_url, model, prompts, settings["concurrency_max_tokens"])
                window = monitor.window(start, monitor.mark())
                row = {"concurrency": level, "repeat": rep, **batch_summary(records, wall), "gpu": window}
                row["energy_j_per_token"] = _energy_per_token(window, row["completion_tokens"])
                sweep.append(row)
                log(
                    f"    c={level} #{rep}: {_fmt(row['throughput_tps'], 1)} tok/s total, "
                    f"{row['n_ok']}/{level} ok, {_fmt(window.get('mean_power_w'), 0)} W, "
                    f"{_fmt(window.get('mean_sm_clock_mhz'), 0)} MHz, {_fmt(window.get('mean_gpu_util_pct'), 0)}% busy"
                )

    return {"single_stream": single, "concurrency": sweep, "summary": summarize_speed(single, sweep)}


def summarize_speed(single: list[dict[str, Any]], sweep: list[dict[str, Any]]) -> dict[str, Any]:
    ok = [r for r in single if r["ok"]]
    out: dict[str, Any] = {
        "ttft_s": summarize(r["ttft_s"] for r in ok),
        "prefill_tps": summarize(r["prefill_tps"] for r in ok),
        "decode_tps": summarize(r["decode_tps"] for r in ok),
        "prompt_tokens": summarize(r["prompt_tokens"] for r in ok),
        "energy_j_per_token_single": summarize(r["energy_j_per_token"] for r in ok),
        "peak_mem_used_mib": max((r["gpu"]["peak_mem_used_mib"] or 0 for r in single), default=None) or None,
        "concurrency": {},
    }
    for level in sorted({r["concurrency"] for r in sweep}):
        rows = [r for r in sweep if r["concurrency"] == level]
        out["concurrency"][str(level)] = {
            "throughput_tps": summarize(r["throughput_tps"] for r in rows),
            "ttft_p50_s": summarize(r["ttft_s"]["p50"] for r in rows),
            "decode_tps_per_stream": summarize(r["decode_tps_per_stream"]["mean"] for r in rows),
            "mean_power_w": summarize(r["gpu"].get("mean_power_w") for r in rows),
            "mean_sm_clock_mhz": summarize(r["gpu"].get("mean_sm_clock_mhz") for r in rows),
            "mean_gpu_util_pct": summarize(r["gpu"].get("mean_gpu_util_pct") for r in rows),
            "energy_j_per_token": summarize(r["energy_j_per_token"] for r in rows),
            "peak_mem_used_mib": max((r["gpu"].get("peak_mem_used_mib") or 0 for r in rows), default=0) or None,
            "failed_requests": sum(r["n_requests"] - r["n_ok"] for r in rows),
        }
    peaks = [v["peak_mem_used_mib"] for v in out["concurrency"].values() if v["peak_mem_used_mib"]]
    if peaks:
        out["peak_mem_used_mib"] = max([out["peak_mem_used_mib"] or 0, *peaks])
    return out


def _fmt(value: float | None, digits: int) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def _err(error: str | None) -> str:
    return f" ERROR {error}" if error else ""
