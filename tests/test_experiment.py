import json

from llm_bench.experiment import compare, markdown


def _run(root, arm, name, size, batches):
    runs = root / arm / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    payload = {
        "cell": {"size": size},
        "speed": {"concurrency": [{"concurrency": c, "throughput_tps": t} for c, t in batches]},
    }
    (runs / name).write_text(json.dumps(payload), encoding="utf-8")


def test_compare_pools_batches_across_runs(tmp_path):
    _run(tmp_path, "a", "r1.json", "3b", [(1, 100), (4, 100)])
    _run(tmp_path, "a", "r2.json", "3b", [(1, 102), (4, 300)])
    _run(tmp_path, "b", "r1.json", "3b", [(1, 101), (4, 400)])
    _run(tmp_path, "b", "r2.json", "3b", [(1, 99), (4, 400)])
    result = compare(tmp_path, ["a", "b"])
    a4, b4 = result["a"]["3b"][4], result["b"]["3b"][4]
    assert a4["n"] == 2 and a4["mean"] == 200 and a4["min"] == 100
    assert b4["std"] == 0
    table = markdown(result, ["a", "b"])
    assert "| 3B | 4 | 200 ± 141 | 400 ± 0 | 2.00× |" in table
