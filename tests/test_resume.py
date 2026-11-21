import json

from llm_bench.config import Cell
from llm_bench.runner import done_phases, save_run

CELL = Cell(family="qwen2.5", size="3b", quant="q4_K_M", tag="qwen2.5:3b-instruct-q4_K_M")
SPEED_OK = {"summary": {"decode_tps": {"n": 5, "mean": 100.0}}}


def test_done_phases_counts_only_good_results(tmp_path):
    assert done_phases(tmp_path, "ollama", CELL.tag) == set()
    save_run(tmp_path, "ollama", CELL, {"speed": SPEED_OK, "mmlu": {"accuracy": None}, "perplexity": {"ppl": None}})
    assert done_phases(tmp_path, "ollama", CELL.tag) == {"speed"}


def test_done_phases_unions_files_and_keeps_backends_apart(tmp_path):
    (tmp_path / "20261120T000000Z__ollama__qwen2.5_3b-instruct-q4_K_M.json").write_text(
        json.dumps({"speed": SPEED_OK, "mmlu": {"accuracy": 0.6}}), encoding="utf-8"
    )
    (tmp_path / "20261120T010000Z__ollama__qwen2.5_3b-instruct-q4_K_M.json").write_text(
        json.dumps({"perplexity": {"ppl": 9.1}}), encoding="utf-8"
    )
    (tmp_path / "20261120T020000Z__ollama__qwen2.5_3b-instruct-q8_0.json").write_text("{truncated", encoding="utf-8")
    assert done_phases(tmp_path, "ollama", CELL.tag) == {"speed", "mmlu", "ppl"}
    assert done_phases(tmp_path, "llamacpp", CELL.tag) == set()
    assert done_phases(tmp_path, "ollama", "qwen2.5:3b-instruct-q8_0") == set()  # unreadable file is not a result
