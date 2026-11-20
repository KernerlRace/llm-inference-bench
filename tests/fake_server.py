"""An in-process OpenAI-compatible server for tests: streams a fixed number of tokens with fixed delays."""

from __future__ import annotations

import asyncio
import json

import httpx


def sse(event: dict | str) -> bytes:
    data = event if isinstance(event, str) else json.dumps(event)
    return f"data: {data}\n\n".encode()


class FakeStream(httpx.AsyncByteStream):
    def __init__(self, tokens: list[str], prompt_tokens: int, first_delay: float, token_delay: float, usage: bool):
        self.tokens = tokens
        self.prompt_tokens = prompt_tokens
        self.first_delay = first_delay
        self.token_delay = token_delay
        self.usage = usage

    async def __aiter__(self):
        yield sse({"choices": [{"delta": {"role": "assistant", "content": ""}}]})
        await asyncio.sleep(self.first_delay)
        for i, tok in enumerate(self.tokens):
            if i:
                await asyncio.sleep(self.token_delay)
            yield sse({"choices": [{"delta": {"content": tok}}]})
        yield sse({"choices": [{"delta": {}, "finish_reason": "stop"}]})
        if self.usage:
            usage = {"prompt_tokens": self.prompt_tokens, "completion_tokens": len(self.tokens)}
            yield sse({"choices": [], "usage": usage})
        yield sse("[DONE]")


def fake_transport(
    *,
    n_tokens: int = 10,
    prompt_tokens: int = 100,
    first_delay: float = 0.05,
    token_delay: float = 0.01,
    usage: bool = True,
    reply: str = "B",
    status: int = 200,
) -> httpx.MockTransport:
    """Streams n_tokens tokens; answers non-streamed requests with `reply`. Records request bodies on .seen."""
    seen: list[dict] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append(body)
        if status != 200:
            return httpx.Response(status, text="model not found")
        if body.get("stream"):
            stream = FakeStream([f"t{i} " for i in range(n_tokens)], prompt_tokens, first_delay, token_delay, usage)
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=stream)
        return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": reply}}]})

    transport = httpx.MockTransport(handler)
    transport.seen = seen  # type: ignore[attr-defined]
    return transport
