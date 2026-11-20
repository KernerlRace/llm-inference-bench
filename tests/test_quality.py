from pathlib import Path

import pytest

from llm_bench.quality import (
    load_mmlu,
    mmlu_messages,
    parse_choice,
    parse_perplexity,
    perplexity_command,
    run_mmlu,
    score_mmlu,
)
from tests.fake_server import fake_transport

DATA = Path(__file__).resolve().parent.parent / "data"

ITEMS = [
    {"id": "a", "subject": "astronomy", "question": "Q1", "choices": ["w", "x", "y", "z"], "answer": 1},
    {"id": "b", "subject": "astronomy", "question": "Q2", "choices": ["w", "x", "y", "z"], "answer": 0},
    {"id": "c", "subject": "virology", "question": "Q3", "choices": ["w", "x", "y", "z"], "answer": 3},
]


@pytest.mark.parametrize(
    "text, expected",
    [
        ("B", "B"),
        (" B.", "B"),
        ("(C)", "C"),
        ("Answer: D", "D"),
        ("The answer is A", "A"),
        ("**B**", "B"),
        ("B. Paris", "B"),
        ("I think", None),
        ("", None),
        ("Absolutely", None),
    ],
)
def test_parse_choice(text, expected):
    assert parse_choice(text) == expected


def test_prompt_lists_lettered_options():
    system, user = mmlu_messages(ITEMS[0])
    assert system["role"] == "system" and "exactly one letter" in system["content"]
    assert user["content"].startswith("Subject: astronomy")
    assert user["content"].endswith("A. w\nB. x\nC. y\nD. z")


def test_score_counts_unparsed_as_wrong():
    result = score_mmlu(ITEMS, ["B", "nope", "D"])
    assert result["correct"] == 2 and result["unparsed"] == 1
    assert result["accuracy"] == pytest.approx(2 / 3)
    assert result["by_subject"] == {"astronomy": 0.5, "virology": 1.0}
    lo, hi = result["ci95"]
    assert lo < 2 / 3 < hi


async def test_run_mmlu_against_fake_server():
    result = await run_mmlu("http://fake/v1", "m", ITEMS, transport=fake_transport(reply="B"), log=lambda _: None)
    assert result["n"] == 3 and result["correct"] == 1


def test_parse_perplexity_output():
    out = "llama_perplexity: ...\n[1]4.1,[2]5.2\nFinal estimate: PPL = 9.4321 +/- 0.07123\n"
    assert parse_perplexity(out) == (9.4321, 0.07123)
    assert parse_perplexity("CUDA error: out of memory") is None


def test_perplexity_command_is_fixed():
    cmd = perplexity_command(Path("llama-perplexity"), "model.gguf", Path("t.txt"), ctx=512, chunks=64, gpu_layers=99)
    assert cmd[cmd.index("-c") + 1] == "512"
    assert cmd[cmd.index("--chunks") + 1] == "64"
    assert cmd[cmd.index("-ngl") + 1] == "99"


@pytest.mark.skipif(not (DATA / "mmlu_subset.jsonl").exists(), reason="data not prepared")
def test_tracked_mmlu_subset_is_stratified():
    items = load_mmlu(DATA / "mmlu_subset.jsonl")
    subjects = {i["subject"] for i in items}
    assert len(items) == 285 and len(subjects) == 57
    assert all(len(i["choices"]) == 4 and 0 <= i["answer"] <= 3 for i in items)
    assert len({i["id"] for i in items}) == len(items)
