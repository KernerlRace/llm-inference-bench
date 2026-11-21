import json
from pathlib import Path

from llm_bench.config import QUANT_LABELS, load_config
from llm_bench.cost import load_prices
from llm_bench.llamacpp import server_command
from llm_bench.ollama import blob_path_from_modelfile, native_url
from llm_bench.report import build_report, merge_latest
from llm_bench.runner import safe_name

ROOT = Path(__file__).resolve().parent.parent


def test_grid_skips_what_does_not_fit():
    cfg = load_config(ROOT / "configs" / "grid.toml")
    tags = [c.tag for c in cfg.cells]
    assert "qwen2.5:7b-instruct-fp16" not in tags
    assert "qwen2.5:7b-instruct-fp16" in cfg.skipped
    assert len(tags) == 8
    assert cfg.select(["3b-instruct-q4"])[0].label == "3b Q4_K_M"
    assert cfg.root == ROOT


def test_base_url_override_for_remote_server():
    cfg = load_config(ROOT / "configs" / "grid.toml", base_url="http://gpu-box:8000/v1/")
    assert cfg.base_url == "http://gpu-box:8000/v1"


def test_ollama_helpers():
    assert native_url("http://localhost:11434/v1") == "http://localhost:11434"
    mf = "# Modelfile\nFROM C:\\Users\\x\\.ollama\\models\\blobs\\sha256-abc\nTEMPLATE ..."
    assert blob_path_from_modelfile(mf) == "C:\\Users\\x\\.ollama\\models\\blobs\\sha256-abc"
    assert safe_name("qwen2.5:3b-instruct-q4_K_M") == "qwen2.5_3b-instruct-q4_K_M"


def test_llama_server_context_is_per_slot():
    cmd = server_command(Path("llama-server"), "m.gguf", port=8080, parallel=8, ctx_per_slot=2048, gpu_layers=99)
    assert cmd[cmd.index("-c") + 1] == str(8 * 2048)
    assert cmd[cmd.index("-np") + 1] == "8"
    assert "-kvu" not in cmd  # llama-server's default with -np set: one KV buffer per slot
    tuned = server_command(Path("s"), "m.gguf", port=1, parallel=2, ctx_per_slot=64, gpu_layers=0, extra=("-kvu",))
    assert tuned[-1] == "-kvu"


def _run(stamp: str, size: str, quant: str, decode: float, acc: float, ppl: float | None) -> dict:
    conc = {
        str(c): {
            "throughput_tps": {"mean": decode * c * 0.8, "std": 1.0},
            "ttft_p50_s": {"mean": 0.1},
            "decode_tps_per_stream": {"mean": decode * 0.8},
            "mean_power_w": {"mean": 150.0},
            "energy_j_per_token": {"mean": 150.0 / (decode * c * 0.8)},
            "peak_mem_used_mib": 5000.0,
            "failed_requests": 0,
        }
        for c in (1, 2, 4, 8)
    }
    return {
        "environment": {"backend": "ollama", "gpu": {"memory_total_mib": 8192}},
        "cell": {"family": "qwen2.5", "size": size, "quant": quant, "tag": f"qwen2.5:{size}-instruct-{quant}"},
        "label": f"{size} {QUANT_LABELS[quant]}",
        "load": {"vram_baseline_mib": 1500.0, "placement": {"gpu_fraction": 1.0, "size_bytes": 1}},
        "speed": {
            "summary": {
                "ttft_s": {"mean": 0.2, "std": 0.01},
                "prefill_tps": {"mean": 5000.0, "std": 100.0},
                "decode_tps": {"mean": decode, "std": 2.0},
                "prompt_tokens": {"mean": 1000},
                "peak_mem_used_mib": 5000.0,
                "concurrency": conc,
            }
        },
        "mmlu": {"accuracy": acc, "ci95": [acc - 0.05, acc + 0.05], "n": 285},
        "perplexity": {"ppl": ppl, "ppl_err": 0.05} if ppl else {"ppl": None, "error": "x"},
        "_stamp": stamp,
    }


def test_report_end_to_end(tmp_path):
    runs = tmp_path / "runs"
    runs.mkdir()
    fixtures = [
        _run("20261120T100000Z", "3b", "q4_K_M", 100, 0.62, 10.5),
        _run("20261120T100100Z", "3b", "q8_0", 70, 0.64, 10.1),
        _run("20261120T100200Z", "3b", "fp16", 40, 0.65, 10.0),
        # a later run of the same cell with no perplexity must not erase the earlier perplexity
        _run("20261120T110000Z", "3b", "q4_K_M", 101, 0.62, None),
    ]
    for run in fixtures:
        stamp = run.pop("_stamp")
        (runs / f"{stamp}__ollama__{run['cell']['tag'].replace(':', '_')}.json").write_text(json.dumps(run))
    prices = load_prices(ROOT / "data" / "prices.toml")
    summary = build_report(tmp_path, prices, {"qwen2.5:7b-instruct-fp16": "too big"})
    rows = summary["backends"]["ollama"]["rows"]
    q4 = next(r for r in rows if r["quant"] == "q4_K_M")
    assert q4["decode_tps"] == 101  # newest speed run wins
    assert q4["ppl"] == 10.5  # perplexity kept from the older run
    assert q4["ppl_delta_pct"] == (10.5 / 10.0 - 1) * 100
    assert round(q4["mmlu_delta_pp"], 6) == round((0.62 - 0.65) * 100, 6)
    assert q4["best_concurrency"] == 8
    md = (tmp_path / "summary.md").read_text(encoding="utf-8")
    assert "| 3b Q4_K_M |" in md and "too big" in md and "Bedrock" in md
    for chart in ("decode", "ttft", "concurrency", "vram", "quality_vs_speed", "quality_drop", "cost"):
        assert (tmp_path / "charts" / f"{chart}.png").stat().st_size > 5000


def test_merge_latest_keys_by_backend():
    a = _run("x", "3b", "q4_K_M", 100, 0.6, 10)
    b = _run("y", "3b", "q4_K_M", 50, 0.6, 10)
    b["environment"]["backend"] = "llamacpp"
    merged = merge_latest([a | {"_file": "1.json"}, b | {"_file": "2.json"}])
    assert set(merged) == {("ollama", "qwen2.5:3b-instruct-q4_K_M"), ("llamacpp", "qwen2.5:3b-instruct-q4_K_M")}
