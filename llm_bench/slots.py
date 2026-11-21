"""Decode speed against KV-slot layout, read from llama-server's own logs.

llama-server prints one timing block per finished request: its slot id, decode time and tokens. Requests of one
concurrent batch finish together with the same decode time, so consecutive blocks with near-equal times and
distinct slots form a batch. With -np set and no -kvu every slot has its own KV buffer; this module shows how a
batch's speed depends on whether its slots are adjacent.

    uv run python -m llm_bench.slots "results/runs/llama-server__*.log"
"""

from __future__ import annotations

import glob
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

_EVAL = re.compile(r"id\s+(\d+) \| task \d+ \|\s+eval time =\s+([\d.]+) ms /\s+(\d+) tokens")


def batches(log: str, *, tolerance: float = 0.01, min_tokens: int = 200) -> list[dict]:
    """Concurrent batches in one llama-server log: slots used and decode milliseconds per token."""
    records = [(int(s), float(ms), int(n)) for s, ms, n in _EVAL.findall(log)]
    groups: list[list[tuple[int, float, int]]] = []
    for rec in records:
        cur = groups[-1] if groups else None
        same = cur and abs(rec[1] - cur[-1][1]) <= tolerance * cur[-1][1] and rec[0] not in {r[0] for r in cur}
        if same:
            cur.append(rec)
        else:
            groups.append([rec])
    out = []
    for g in groups:
        if g[0][2] < min_tokens:
            continue
        slots = sorted(r[0] for r in g)
        out.append({"slots": slots, "contiguous": is_contiguous(slots), "ms_per_token": g[0][1] / g[0][2]})
    return out


def is_contiguous(slots: list[int]) -> bool:
    return slots == list(range(slots[0], slots[0] + len(slots)))


def summarize(all_batches: list[dict]) -> dict[tuple[int, bool], dict]:
    by: dict[tuple[int, bool], list[float]] = defaultdict(list)
    for b in all_batches:
        by[(len(b["slots"]), b["contiguous"])].append(b["ms_per_token"])
    return {k: {"n": len(v), "median_ms": statistics.median(v)} for k, v in sorted(by.items())}


def main(pattern: str) -> None:
    found = []
    for path in sorted(glob.glob(pattern)):
        for b in batches(Path(path).read_text(encoding="utf-8", errors="replace")):
            found.append(b)
            layout = "adjacent" if b["contiguous"] else "gapped"
            print(f"{Path(path).stem:48s} slots={b['slots']!s:26s} {layout:8s} {b['ms_per_token']:6.2f} ms/token")
    print("\n| Streams | Slots | Batches | Median ms/token |\n|---|---|---|---|")
    for (n, contiguous), v in summarize(found).items():
        print(f"| {n} | {'adjacent' if contiguous else 'gapped'} | {v['n']} | {v['median_ms']:.1f} |")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/runs/llama-server__*.log")
