import time

import pytest

from llm_bench.client import RequestRecord
from llm_bench.gpu import Mark
from llm_bench.speed import batch_summary, long_prompt, run_speed, short_prompt
from tests.fake_server import fake_transport

SETTINGS = {
    "warmup_requests": 1,
    "single_repeats": 2,
    "single_max_tokens": 8,
    "long_prompt_chars": 200,
    "concurrency": [1, 4],
    "concurrency_repeats": 2,
    "concurrency_max_tokens": 8,
}


class FakeMonitor:
    """Pretends the GPU drew a constant 100 W, so energy is 100 J per second of window."""

    def mark(self):
        return Mark(time.perf_counter(), None)

    def window(self, start, end):
        d = end.t - start.t
        return {"duration_s": d, "peak_mem_used_mib": 4000.0, "mean_power_w": 100.0, "energy_j": 100.0 * d}


def test_prompts_carry_unique_nonce_and_fixed_text():
    a, b = long_prompt("x" * 1000, 300, "n1"), long_prompt("x" * 1000, 300, "n2")
    assert a[0]["content"] != b[0]["content"]  # different system prefix defeats KV prefix caching
    assert a[1] == b[1]
    assert a[1]["content"].endswith("x" * 300)
    assert short_prompt(0, "n")[1] != short_prompt(1, "n")[1]


def test_batch_summary_aggregates_throughput():
    recs = [
        RequestRecord(model="m", t_send=0, t_first_token=0.1, t_last_token=1.0, completion_tokens=100),
        RequestRecord(model="m", t_send=0, t_first_token=0.2, t_last_token=1.9, completion_tokens=100),
        RequestRecord(model="m", error="boom"),
    ]
    s = batch_summary(recs, wall_s=2.0)
    assert s["n_ok"] == 2 and s["completion_tokens"] == 200
    assert s["throughput_tps"] == pytest.approx(100)
    assert s["errors"] == ["boom"]


async def test_run_speed_end_to_end_against_fake_server():
    transport = fake_transport(n_tokens=8, first_delay=0.02, token_delay=0.005)
    result = await run_speed(
        "http://fake/v1", "m", SETTINGS, "source text " * 100, FakeMonitor(), log=lambda _: None, transport=transport
    )
    # warm-up batch at the highest concurrency (4) + 2 single + concurrency (1 + 4) x 2 repeats
    assert len(transport.seen) == 4 + 2 + (1 + 4) * 2
    assert len(result["single_stream"]) == 2
    summary = result["summary"]
    assert summary["decode_tps"]["n"] == 2
    assert set(summary["concurrency"]) == {"1", "4"}
    c4 = summary["concurrency"]["4"]
    assert c4["failed_requests"] == 0
    # four streams in parallel finish in about the time of one, so aggregate throughput is higher
    assert c4["throughput_tps"]["mean"] > summary["concurrency"]["1"]["throughput_tps"]["mean"] * 2
    assert c4["energy_j_per_token"]["mean"] > 0
    assert summary["peak_mem_used_mib"] == 4000.0
    nonces = {body["messages"][0]["content"] for body in transport.seen}
    assert len(nonces) == len(transport.seen)
