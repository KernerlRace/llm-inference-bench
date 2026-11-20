"""Builds the fixed evaluation inputs that are tracked in data/:

* data/mmlu_subset.jsonl: 5 questions per MMLU subject (57 subjects, 285 items), drawn with seed 0 from the
  test split of cais/mmlu (MIT licence).
* data/wikitext2_test.txt: the WikiText-2 raw test split (CC BY-SA 3.0), lines joined as in llama.cpp's
  perplexity instructions.

Run once: uv run --group data python scripts/prepare_data.py
The downloads go to .cache/ (ignored); only the derived files are committed, so a rerun of the benchmark
needs no network.
"""

from __future__ import annotations

import json
import random
import urllib.request
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / ".cache"
MMLU_URL = "https://huggingface.co/datasets/cais/mmlu/resolve/main/all/test-00000-of-00001.parquet"
WIKITEXT_URL = (
    "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1/test-00000-of-00001.parquet"
)
PER_SUBJECT = 5
SEED = 0


def download(url: str, name: str) -> Path:
    CACHE.mkdir(exist_ok=True)
    path = CACHE / name
    if not path.exists():
        print(f"downloading {url}")
        urllib.request.urlretrieve(url, path)  # noqa: S310 - fixed https URLs above
    return path


def build_mmlu() -> None:
    table = pq.read_table(download(MMLU_URL, "mmlu_test.parquet")).to_pylist()
    by_subject: dict[str, list[tuple[int, dict]]] = defaultdict(list)
    for i, row in enumerate(table):
        by_subject[row["subject"]].append((i, row))
    rng = random.Random(SEED)
    out = []
    for subject in sorted(by_subject):
        for i, row in sorted(rng.sample(by_subject[subject], PER_SUBJECT), key=lambda t: t[0]):
            out.append(
                {
                    "id": f"mmlu-test-{i}",
                    "subject": subject,
                    "question": row["question"],
                    "choices": list(row["choices"]),
                    "answer": int(row["answer"]),
                }
            )
    path = ROOT / "data" / "mmlu_subset.jsonl"
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out), encoding="utf-8")
    print(f"{path}: {len(out)} items from {len(by_subject)} subjects")


def build_wikitext() -> None:
    lines = pq.read_table(download(WIKITEXT_URL, "wikitext2_test.parquet")).column("text").to_pylist()
    path = ROOT / "data" / "wikitext2_test.txt"
    path.write_text("".join(lines), encoding="utf-8")
    print(f"{path}: {path.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    build_mmlu()
    build_wikitext()
