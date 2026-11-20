import httpx
import pytest

from llm_bench.client import DONE, RequestRecord, complete_chat, parse_sse_line, stream_chat
from tests.fake_server import fake_transport

URL = "http://fake/v1"
MSG = [{"role": "user", "content": "hi"}]


def test_parse_sse_line():
    assert parse_sse_line("") is None
    assert parse_sse_line(": keep-alive") is None
    assert parse_sse_line("data: [DONE]") is DONE
    assert parse_sse_line('data: {"a": 1}') == {"a": 1}


async def test_stream_records_timings_and_usage():
    transport = fake_transport(n_tokens=11, first_delay=0.1, token_delay=0.05)
    async with httpx.AsyncClient(transport=transport) as client:
        rec = await stream_chat(client, URL, "m", MSG, max_tokens=16)
    assert rec.error is None
    assert rec.completion_tokens == 11 and rec.prompt_tokens == 100
    assert rec.usage_from_server
    assert rec.n_chunks == 11  # the empty role-only chunk is not a token
    assert 0.1 <= rec.ttft_s < 0.25
    # 10 gaps of >= 50 ms between 11 tokens: at most 20 tok/s. Windows timers overshoot short sleeps
    # by up to ~16 ms, so only an upper bound is exact; counting 11 gaps instead of 10 would break it.
    assert 10 < rec.decode_tps <= 20.5
    assert rec.prefill_tps == pytest.approx(100 / rec.ttft_s)
    assert rec.text.startswith("t0 t1")


async def test_stream_falls_back_to_chunk_count_without_usage():
    async with httpx.AsyncClient(transport=fake_transport(n_tokens=5, usage=False)) as client:
        rec = await stream_chat(client, URL, "m", MSG, max_tokens=16)
    assert rec.completion_tokens == 5
    assert not rec.usage_from_server
    assert rec.prefill_tps is None  # no prompt token count, so no prefill speed


async def test_stream_sends_include_usage_and_seed():
    transport = fake_transport()
    async with httpx.AsyncClient(transport=transport) as client:
        await stream_chat(client, URL, "m", MSG, max_tokens=7, seed=3)
    body = transport.seen[0]
    assert body["stream_options"] == {"include_usage": True}
    assert body["max_tokens"] == 7 and body["seed"] == 3 and body["temperature"] == 0.0


async def test_http_error_is_recorded_not_raised():
    async with httpx.AsyncClient(transport=fake_transport(status=404)) as client:
        rec = await stream_chat(client, URL, "m", MSG, max_tokens=4)
    assert rec.error.startswith("HTTP 404")
    assert rec.ttft_s is None and rec.decode_tps is None


async def test_complete_chat_returns_text():
    async with httpx.AsyncClient(transport=fake_transport(reply="C")) as client:
        assert await complete_chat(client, URL, "m", MSG, max_tokens=2) == "C"


def test_record_metrics_edge_cases():
    rec = RequestRecord(model="m", t_send=0, t_first_token=1.0, t_last_token=1.0, completion_tokens=1)
    assert rec.decode_tps is None  # one token has no inter-token interval
    rec = RequestRecord(
        model="m", t_send=0, t_first_token=0.5, t_last_token=2.5, completion_tokens=21, prompt_tokens=50
    )
    assert rec.decode_tps == pytest.approx(10)
    assert rec.prefill_tps == pytest.approx(100)
    assert rec.to_dict()["ok"]
