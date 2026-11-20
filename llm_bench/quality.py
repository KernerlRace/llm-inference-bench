"""Quality per quantization, so speed is never reported alone.

* Multiple choice: a fixed, stratified subset of MMLU, zero-shot, answered through the same endpoint as
  the speed runs, greedy decoding. Accuracy with a 95% Wilson interval.
* Perplexity: llama.cpp's llama-perplexity on the exact GGUF file Ollama serves, over a fixed WikiText-2
  excerpt. Ollama's API returns no log-probabilities of prompt tokens, so this one step uses llama.cpp.
"""

from __future__ import annotations

import asyncio
import json
import re
import subprocess
import time
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx

from .client import complete_chat
from .stats import wilson_interval

LETTERS = "ABCD"


def load_mmlu(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


SYSTEM = "You answer multiple choice questions. Reply with exactly one letter: A, B, C or D. No explanation."


def mmlu_messages(item: dict[str, Any]) -> list[dict[str, str]]:
    """The instruction sits in the system message: with it only in the user turn, Qwen2.5 1.5B started
    reasoning ("To solve this problem...") on 28 of 285 questions and the 4-token answer was cut off."""
    subject = item["subject"].replace("_", " ")
    options = "\n".join(f"{letter}. {choice}" for letter, choice in zip(LETTERS, item["choices"], strict=True))
    user = f"Subject: {subject}\n\n{item['question']}\n{options}"
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


_CHOICE = re.compile(r"(?<![A-Za-z])([ABCD])(?![A-Za-z])")


def parse_choice(text: str) -> str | None:
    """First standalone A-D in the reply: 'B', 'B.', '(B)', 'Answer: B', '**B**' all give 'B'."""
    text = text.strip()
    text = re.sub(r"^(the )?(correct )?answer( is)?\s*[:\-]?\s*", "", text, flags=re.IGNORECASE)
    match = _CHOICE.search(text)
    return match.group(1) if match else None


def score_mmlu(items: list[dict[str, Any]], replies: list[str]) -> dict[str, Any]:
    correct = 0
    unparsed = 0
    by_subject: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    rows = []
    for item, reply in zip(items, replies, strict=True):
        choice = parse_choice(reply)
        expected = LETTERS[item["answer"]]
        hit = choice == expected
        correct += hit
        unparsed += choice is None
        by_subject[item["subject"]][0] += hit
        by_subject[item["subject"]][1] += 1
        rows.append({"id": item["id"], "expected": expected, "choice": choice, "reply": reply[:40]})
    n = len(items)
    lo, hi = wilson_interval(correct, n)
    return {
        "n": n,
        "correct": correct,
        "accuracy": correct / n if n else None,
        "ci95": [lo, hi],
        "unparsed": unparsed,
        "by_subject": {s: k / t for s, (k, t) in sorted(by_subject.items())},
        "answers": rows,
    }


async def run_mmlu(
    base_url: str,
    model: str,
    items: list[dict[str, Any]],
    *,
    max_tokens: int = 4,
    concurrency: int = 4,
    log: Callable[[str], None] = print,
    transport: httpx.AsyncBaseTransport | None = None,
) -> dict[str, Any]:
    """Greedy answers for every item. Requests run a few at a time; at temperature 0 the answer does not
    depend on the batch, up to rare floating-point ties."""
    sem = asyncio.Semaphore(concurrency)
    t0 = time.perf_counter()

    async with httpx.AsyncClient(transport=transport) as client:

        async def ask(item: dict[str, Any]) -> str:
            async with sem:
                try:
                    return await complete_chat(client, base_url, model, mmlu_messages(item), max_tokens=max_tokens)
                except httpx.HTTPError as exc:
                    return f"ERROR {exc}"

        replies = await asyncio.gather(*(ask(item) for item in items))
    result = score_mmlu(items, list(replies))
    result["duration_s"] = time.perf_counter() - t0
    log(f"    MMLU {result['correct']}/{result['n']} = {result['accuracy']:.3f}, unparsed {result['unparsed']}")
    return result


_PPL = re.compile(r"Final estimate:\s*PPL\s*=\s*([\d.]+)\s*\+/-\s*([\d.]+)")


def parse_perplexity(output: str) -> tuple[float, float] | None:
    """The final line llama-perplexity prints: 'Final estimate: PPL = 9.4321 +/- 0.0712'."""
    match = _PPL.search(output)
    return (float(match.group(1)), float(match.group(2))) if match else None


def perplexity_command(binary: Path, gguf: str, text: Path, *, ctx: int, chunks: int, gpu_layers: int) -> list[str]:
    return [
        str(binary),
        "-m",
        gguf,
        "-f",
        str(text),
        "-c",
        str(ctx),
        "--chunks",
        str(chunks),
        "-ngl",
        str(gpu_layers),
        "-b",
        str(ctx),
    ]


def run_perplexity(
    binary: Path,
    gguf: str,
    text: Path,
    *,
    ctx: int,
    chunks: int,
    gpu_layers_options: tuple[int, ...] = (99, 20, 0),
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Perplexity with every layer on the GPU, or with fewer when that runs out of memory."""
    last_tail = ""
    for ngl in gpu_layers_options:
        cmd = perplexity_command(binary, gguf, text, ctx=ctx, chunks=chunks, gpu_layers=ngl)
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        output = proc.stdout + proc.stderr
        parsed = parse_perplexity(output)
        if proc.returncode == 0 and parsed:
            ppl, err = parsed
            log(f"    perplexity {ppl:.4f} +/- {err:.4f} (ngl={ngl})")
            return {
                "ppl": ppl,
                "ppl_err": err,
                "ctx": ctx,
                "chunks": chunks,
                "gpu_layers": ngl,
                "duration_s": time.perf_counter() - t0,
                "command": cmd,
            }
        last_tail = output[-600:]
        log(f"    perplexity failed with ngl={ngl} (exit {proc.returncode}); trying fewer GPU layers")
    return {"ppl": None, "error": last_tail, "ctx": ctx, "chunks": chunks}
