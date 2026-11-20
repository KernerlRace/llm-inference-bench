"""Client for any OpenAI-compatible chat endpoint (Ollama, llama.cpp server, vLLM).

Timing is measured on the client, so the same numbers come out whichever server is behind the URL.
That includes HTTP and SSE overhead, which is a few milliseconds on localhost and is part of what a
caller actually waits for.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any

import httpx

DONE = object()


def parse_sse_line(line: str) -> dict[str, Any] | object | None:
    """One line of a server-sent event stream: a JSON event, DONE, or None for blanks and comments."""
    line = line.strip()
    if not line.startswith("data:"):
        return None
    data = line[len("data:") :].strip()
    if data == "[DONE]":
        return DONE
    if not data:
        return None
    return json.loads(data)


@dataclass
class RequestRecord:
    """Timings of one streamed request; times are time.perf_counter() seconds."""

    model: str
    t_send: float = 0.0
    t_first_token: float | None = None
    t_last_token: float | None = None
    t_done: float = 0.0
    n_chunks: int = 0
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    usage_from_server: bool = False
    error: str | None = None
    text: str = ""

    @property
    def ttft_s(self) -> float | None:
        """Time to first token: send to the first non-empty content chunk."""
        if self.t_first_token is None:
            return None
        return self.t_first_token - self.t_send

    @property
    def prefill_tps(self) -> float | None:
        """Prompt tokens over time to first token, a lower bound on prefill speed (it includes one decode step)."""
        ttft = self.ttft_s
        if not self.prompt_tokens or not ttft or ttft <= 0:
            return None
        return self.prompt_tokens / ttft

    @property
    def decode_tps(self) -> float | None:
        """Tokens after the first, over the time between the first and the last token."""
        n = self.completion_tokens
        if not n or n < 2 or self.t_first_token is None or self.t_last_token is None:
            return None
        span = self.t_last_token - self.t_first_token
        if span <= 0:
            return None
        return (n - 1) / span

    @property
    def e2e_s(self) -> float:
        return self.t_done - self.t_send

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "ok": self.error is None,
            "error": self.error,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "usage_from_server": self.usage_from_server,
            "n_chunks": self.n_chunks,
            "ttft_s": self.ttft_s,
            "prefill_tps": self.prefill_tps,
            "decode_tps": self.decode_tps,
            "e2e_s": self.e2e_s,
            "t_send": self.t_send,
            "t_done": self.t_done,
            "text_head": self.text[:120],
        }


def chat_payload(
    model: str, messages: list[dict[str, str]], *, max_tokens: int, temperature: float, seed: int | None, stream: bool
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": stream,
    }
    if stream:
        payload["stream_options"] = {"include_usage": True}
    if seed is not None:
        payload["seed"] = seed
    return payload


async def stream_chat(
    client: httpx.AsyncClient,
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    *,
    max_tokens: int,
    temperature: float = 0.0,
    seed: int | None = 0,
    timeout_s: float = 600.0,
) -> RequestRecord:
    """Send one streamed chat request and time every content chunk. Never raises for server errors."""
    payload = chat_payload(model, messages, max_tokens=max_tokens, temperature=temperature, seed=seed, stream=True)
    rec = RequestRecord(model=model)
    parts: list[str] = []
    rec.t_send = time.perf_counter()
    try:
        async with client.stream(
            "POST", f"{base_url.rstrip('/')}/chat/completions", json=payload, timeout=timeout_s
        ) as resp:
            if resp.status_code != 200:
                body = await resp.aread()
                rec.error = f"HTTP {resp.status_code}: {body[:300].decode(errors='replace')}"
            else:
                async for line in resp.aiter_lines():
                    event = parse_sse_line(line)
                    if event is None:
                        continue
                    if event is DONE:
                        break
                    now = time.perf_counter()
                    for choice in event.get("choices") or []:
                        delta = choice.get("delta") or {}
                        content = delta.get("content") or delta.get("reasoning_content")
                        if content:
                            if rec.t_first_token is None:
                                rec.t_first_token = now
                            rec.t_last_token = now
                            rec.n_chunks += 1
                            parts.append(content)
                    usage = event.get("usage")
                    if usage:
                        rec.prompt_tokens = usage.get("prompt_tokens")
                        rec.completion_tokens = usage.get("completion_tokens")
                        rec.usage_from_server = True
    except (httpx.HTTPError, json.JSONDecodeError) as exc:
        rec.error = f"{type(exc).__name__}: {exc}"
    rec.t_done = time.perf_counter()
    rec.text = "".join(parts)
    if rec.completion_tokens is None and rec.n_chunks:
        # Ollama and llama.cpp send one token per chunk, so the chunk count is the token count
        rec.completion_tokens = rec.n_chunks
    return rec


async def complete_chat(
    client: httpx.AsyncClient,
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    *,
    max_tokens: int,
    temperature: float = 0.0,
    seed: int | None = 0,
    timeout_s: float = 600.0,
) -> str:
    """Non-streamed chat request; returns the reply text. Raises on HTTP errors."""
    payload = chat_payload(model, messages, max_tokens=max_tokens, temperature=temperature, seed=seed, stream=False)
    resp = await client.post(f"{base_url.rstrip('/')}/chat/completions", json=payload, timeout=timeout_s)
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"].get("content") or ""
