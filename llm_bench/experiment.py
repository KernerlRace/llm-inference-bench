"""A/B experiments on llama-server flags: the same grid run into two result folders, compared per concurrency.

    uv run python -m llm_bench.experiment results/kv_unified per_slot unified

Writes <dir>/summary.md and <dir>/throughput.png from <dir>/<arm>/runs/*.json.
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt

from .report import INK, INK_2, SIZE_ORDER, _figure, _style

# baseline in neutral grey, the change under test in the series blue
ARM_COLOR = ["#8a8984", "#2a78d6"]


def collect(arm_dir: Path) -> dict[str, dict[int, list[float]]]:
    """Every batch's throughput, by model size and concurrency, over all runs in one arm."""
    out: dict[str, dict[int, list[float]]] = {}
    for path in sorted((arm_dir / "runs").glob("*.json")):
        run = json.loads(path.read_text(encoding="utf-8"))
        size = run["cell"]["size"]
        for batch in (run.get("speed") or {}).get("concurrency", []):
            out.setdefault(size, {}).setdefault(batch["concurrency"], []).append(batch["throughput_tps"])
    return out


def stats(values: list[float]) -> dict[str, float]:
    return {
        "n": len(values),
        "mean": statistics.mean(values),
        "std": statistics.stdev(values) if len(values) > 1 else 0.0,
        "min": min(values),
    }


def compare(root: Path, arms: list[str]) -> dict[str, dict[str, dict[int, dict[str, float]]]]:
    data = {arm: collect(root / arm) for arm in arms}
    return {arm: {s: {c: stats(v) for c, v in sorted(lv.items())} for s, lv in d.items()} for arm, d in data.items()}


def markdown(result: dict[str, Any], arms: list[str]) -> str:
    base, test = arms
    lines = [
        f"| Model | Streams | {base}, tok/s | {test}, tok/s | Change |",
        "|---|---|---|---|---|",
    ]
    sizes = [s for s in SIZE_ORDER if s in result[base] and s in result[test]]
    for size in sizes:
        for c in sorted(result[base][size]):
            a, b = result[base][size][c], result[test][size].get(c)
            if not b:
                continue
            lines.append(
                f"| {size.upper()} | {c} | {a['mean']:.0f} ± {a['std']:.0f} | {b['mean']:.0f} ± {b['std']:.0f} "
                f"| {b['mean'] / a['mean']:.2f}× |"
            )
    return "\n".join(lines) + "\n"


def chart(result: dict[str, Any], arms: list[str], path: Path, title: str) -> Path:
    sizes = [s for s in SIZE_ORDER if all(s in result[a] for a in arms)]
    fig, axes = _figure(width=4.5 * len(sizes), height=4, ncols=len(sizes))
    axes = [axes] if len(sizes) == 1 else list(axes)
    top = max(v["mean"] + v["std"] for a in arms for s in sizes for v in result[a][s].values())
    for ax, size in zip(axes, sizes, strict=True):
        _style(ax, f"Qwen2.5 {size.upper()} Q4_K_M", "Total output tok/s" if ax is axes[0] else None, "Streams")
        for arm, color in zip(arms, ARM_COLOR, strict=False):
            levels = sorted(result[arm][size])
            means = [result[arm][size][c]["mean"] for c in levels]
            ax.errorbar(
                levels,
                means,
                yerr=[result[arm][size][c]["std"] for c in levels],
                color=color,
                marker="o",
                markersize=6,
                linewidth=2,
                capsize=3,
                label=arm,
            )
            ax.annotate(
                f"{means[-1]:.0f}",
                (levels[-1], means[-1]),
                xytext=(6, -6 if arm == arms[0] else 6),
                textcoords="offset points",
                va="center",
                fontsize=8,
                color=INK_2,
            )
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 2, 4, 8], ["1", "2", "4", "8"])
        ax.set_ylim(0, top * 1.1)
        ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, color=INK)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def main(argv: list[str]) -> None:
    root, arms = Path(argv[0]), argv[1:3]
    result = compare(root, arms)
    table = markdown(result, arms)
    (root / "summary.md").write_text(table, encoding="utf-8")
    (root / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    chart(result, arms, root / "throughput.png", f"llama-server throughput: {arms[0]} vs {arms[1]} (mean ± std)")
    print(table)


if __name__ == "__main__":
    main(sys.argv[1:] or ["results/kv_unified", "per_slot", "unified"])
