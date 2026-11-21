"""Collects results/runs/*.json into tables (results/summary.md, summary.json) and charts (results/charts)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .cost import cost_rows, g5_break_even_tps  # noqa: E402

# Validated categorical order (blue, orange, aqua): one hue per quantization, the same in every chart
QUANT_ORDER = ["q4_K_M", "q8_0", "fp16"]
QUANT_NAME = {"q4_K_M": "Q4_K_M", "q8_0": "Q8_0", "fp16": "F16"}
QUANT_COLOR = {"q4_K_M": "#2a78d6", "q8_0": "#eb6834", "fp16": "#1baf7a"}
SIZE_ORDER = ["0.5b", "1.5b", "3b", "7b", "14b"]
SIZE_MARKER = {"1.5b": "o", "3b": "s", "7b": "D"}
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e4e3df"


def load_runs(runs_dir: Path) -> list[dict[str, Any]]:
    runs = []
    for path in sorted(runs_dir.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        data["_file"] = path.name
        runs.append(data)
    return runs


def merge_latest(runs: list[dict[str, Any]]) -> dict[tuple[str, str], dict[str, Any]]:
    """Per (backend, tag): the newest result of each phase; files sort by their UTC timestamp prefix."""
    merged: dict[tuple[str, str], dict[str, Any]] = {}
    for run in sorted(runs, key=lambda r: r["_file"]):
        key = (run["environment"]["backend"], run["cell"]["tag"])
        cell = merged.setdefault(key, {"cell": run["cell"], "label": run["label"], "files": []})
        cell["files"].append(run["_file"])
        for phase in ("speed", "mmlu", "perplexity"):
            if phase in run and not (phase == "perplexity" and run[phase].get("ppl") is None and phase in cell):
                cell[phase] = run[phase]
        if run.get("load"):
            cell["load"] = run["load"]
            cell["environment"] = run["environment"]
    return merged


def _sort_key(cell: dict[str, Any]) -> tuple[int, int]:
    c = cell["cell"]
    size = SIZE_ORDER.index(c["size"]) if c["size"] in SIZE_ORDER else 99
    return size, QUANT_ORDER.index(c["quant"]) if c["quant"] in QUANT_ORDER else 99


def _get(d: dict[str, Any] | None, *path: str) -> Any:
    for key in path:
        if d is None:
            return None
        d = d.get(key)
    return d


def table_rows(merged: dict[tuple[str, str], dict[str, Any]], backend: str) -> list[dict[str, Any]]:
    cells = sorted((v for (b, _), v in merged.items() if b == backend), key=_sort_key)
    f16_ppl = {c["cell"]["size"]: _get(c, "perplexity", "ppl") for c in cells if c["cell"]["quant"] == "fp16"}
    f16_acc = {c["cell"]["size"]: _get(c, "mmlu", "accuracy") for c in cells if c["cell"]["quant"] == "fp16"}
    rows = []
    for c in cells:
        size, quant = c["cell"]["size"], c["cell"]["quant"]
        s = _get(c, "speed", "summary") or {}
        conc = s.get("concurrency", {})
        best_level = max(conc, key=lambda k: conc[k]["throughput_tps"]["mean"] or 0, default=None)
        ppl = _get(c, "perplexity", "ppl")
        acc = _get(c, "mmlu", "accuracy")
        base_ppl, base_acc = f16_ppl.get(size), f16_acc.get(size)
        placement = _get(c, "load", "placement") or {}
        baseline = _get(c, "load", "vram_baseline_mib")
        peak = s.get("peak_mem_used_mib")
        rows.append(
            {
                "label": c["label"],
                "size": size,
                "quant": quant,
                "tag": c["cell"]["tag"],
                "gpu_fraction": placement.get("gpu_fraction"),
                "model_bytes": placement.get("size_bytes"),
                "load_s": _get(c, "load", "load_s"),
                "ttft_s": _get(s, "ttft_s", "mean"),
                "ttft_s_std": _get(s, "ttft_s", "std"),
                "prefill_tps": _get(s, "prefill_tps", "mean"),
                "prefill_tps_std": _get(s, "prefill_tps", "std"),
                "decode_tps": _get(s, "decode_tps", "mean"),
                "decode_tps_std": _get(s, "decode_tps", "std"),
                "prompt_tokens": _get(s, "prompt_tokens", "mean"),
                "throughput": {int(k): v["throughput_tps"] for k, v in conc.items()},
                "power_w": {int(k): _get(v, "mean_power_w", "mean") for k, v in conc.items()},
                "energy_j_per_token": {int(k): _get(v, "energy_j_per_token", "mean") for k, v in conc.items()},
                "best_concurrency": int(best_level) if best_level else None,
                "peak_mem_used_mib": peak,
                "vram_baseline_mib": baseline,
                "peak_model_mib": peak - baseline if peak and baseline is not None else None,
                "mmlu_accuracy": acc,
                "mmlu_ci95": _get(c, "mmlu", "ci95"),
                "mmlu_n": _get(c, "mmlu", "n"),
                "mmlu_delta_pp": (acc - base_acc) * 100 if acc is not None and base_acc is not None else None,
                "ppl": ppl,
                "ppl_err": _get(c, "perplexity", "ppl_err"),
                "ppl_delta_pct": (ppl / base_ppl - 1) * 100 if ppl and base_ppl else None,
            }
        )
    return rows


def _f(value: float | None, fmt: str, dash: str = "–") -> str:
    return dash if value is None else format(value, fmt)


def _pm(mean: float | None, std: float | None, fmt: str) -> str:
    if mean is None:
        return "–"
    return f"{mean:{fmt}} ± {std:{fmt}}" if std is not None else f"{mean:{fmt}}"


def markdown_tables(rows: list[dict[str, Any]], costs: list[dict[str, Any]], skipped: dict[str, str]) -> str:
    out = ["### Speed (single stream, ~1k-token prompt, 256 output tokens; mean ± std over repeats)", ""]
    out += [
        "| Model | In VRAM | TTFT, s | Prefill, tok/s | Decode, tok/s | Peak VRAM (model), GiB |",
        "|---|---|---|---|---|---|",
    ]
    for r in rows:
        frac = r["gpu_fraction"]
        out.append(
            f"| {r['label']} | {'–' if frac is None else f'{frac * 100:.0f}%'} "
            f"| {_pm(r['ttft_s'], r['ttft_s_std'], '.3f')} | {_pm(r['prefill_tps'], r['prefill_tps_std'], '.0f')} "
            f"| {_pm(r['decode_tps'], r['decode_tps_std'], '.1f')} "
            f"| {_f(r['peak_model_mib'] / 1024 if r['peak_model_mib'] else None, '.2f')} |"
        )
    levels = sorted({k for r in rows for k in r["throughput"]})
    out += ["", "### Throughput under concurrency (all streams' output tokens / wall time, tok/s)", ""]
    out += ["| Model | " + " | ".join(f"c={k}" for k in levels) + " | GPU power at max c, W |"]
    out += ["|---|" + "---|" * len(levels) + "---|"]
    for r in rows:
        cells = [_pm(_get(r["throughput"].get(k), "mean"), _get(r["throughput"].get(k), "std"), ".0f") for k in levels]
        top = max(levels) if levels else None
        out.append(f"| {r['label']} | " + " | ".join(cells) + f" | {_f(r['power_w'].get(top), '.0f')} |")
    out += ["", "### Quality per quantization (drop measured against F16 of the same size)", ""]
    if not any(r["mmlu_accuracy"] is not None or r["ppl"] is not None for r in rows):
        out += ["Not measured on this backend: it serves the same GGUF files, so quality matches the Ollama tables."]
    else:
        out += [
            "| Model | MMLU acc. (95% CI) | Δ vs F16, pp | Perplexity (WikiText-2) | Δ vs F16 |",
            "|---|---|---|---|---|",
        ]
        for r in rows:
            ci = r["mmlu_ci95"]
            acc = "–" if r["mmlu_accuracy"] is None else f"{r['mmlu_accuracy']:.3f} ({ci[0]:.3f}–{ci[1]:.3f})"
            ppl = "–" if r["ppl"] is None else f"{r['ppl']:.3f} ± {r['ppl_err']:.3f}"
            out.append(
                f"| {r['label']} | {acc} | {_f(r['mmlu_delta_pp'], '+.1f')} | {ppl} | "
                f"{_f(r['ppl_delta_pct'], '+.2f')}{'%' if r['ppl_delta_pct'] is not None else ''} |"
            )
    if costs:
        out += ["", "### Cost per 1M output tokens, GBP", ""]
        out += [
            "| Model | Concurrency | tok/s | Local, GPU only | Local, whole PC* | g5.xlarge, same tok/s "
            "| g5.xlarge, bandwidth-scaled | Bedrock, closest model |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for c in costs:
            bedrock = "; ".join(f"{b['model']} £{b['gbp']:.3f}" for b in c["bedrock"]) or "–"
            out.append(
                f"| {c['label']} | {c['concurrency']} | {c['throughput_tps']:.0f} | £{c['local_gpu_gbp']:.3f} "
                f"| £{c['local_system_gbp']:.3f} | £{c['g5_measured_gbp']:.2f} | £{c['g5_bandwidth_scaled_gbp']:.2f} "
                f"| {bedrock} |"
            )
    if skipped:
        out += ["", "### Not run", ""]
        out += [f"- `{tag}`: {why}" for tag, why in skipped.items()]
    return "\n".join(out) + "\n"


def cost_inputs(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Each model at concurrency 1 (one user) and at its best concurrency (a busy service)."""
    out = []
    for r in rows:
        if r["gpu_fraction"] is not None and r["gpu_fraction"] < 0.999:
            continue
        for level in sorted({1, r["best_concurrency"]} - {None}):
            t = r["throughput"].get(level)
            if not t:
                continue
            out.append(
                {
                    "label": r["label"],
                    "size": r["size"],
                    "concurrency": level,
                    "throughput_tps": t["mean"],
                    "energy_j_per_token": r["energy_j_per_token"].get(level),
                    "mean_power_w": r["power_w"].get(level),
                }
            )
    return out


# ---------------------------------------------------------------- charts


def _style(ax: plt.Axes, title: str, ylabel: str | None = None, xlabel: str | None = None) -> None:
    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc="left", fontsize=12, color=INK, pad=10)
    if ylabel:
        ax.set_ylabel(ylabel, color=INK_2)
    if xlabel:
        ax.set_xlabel(xlabel, color=INK_2)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_2)


def _figure(width: float = 8, height: float = 4.5, ncols: int = 1) -> tuple[plt.Figure, Any]:
    fig, ax = plt.subplots(1, ncols, figsize=(width, height), facecolor=SURFACE, layout="constrained")
    return fig, ax


def _grouped_bars(ax: plt.Axes, rows: list[dict[str, Any]], key: str, err_key: str | None, fmt: str) -> None:
    sizes = [s for s in SIZE_ORDER if any(r["size"] == s for r in rows)]
    width = 0.26
    labelled: set[str] = set()
    for qi, quant in enumerate(QUANT_ORDER):
        for si, size in enumerate(sizes):
            row = next((r for r in rows if r["size"] == size and r["quant"] == quant), None)
            if row is None or row[key] is None:
                continue
            x = si + (qi - 1) * width
            offload = row["gpu_fraction"] is not None and row["gpu_fraction"] < 0.999
            ax.bar(
                x,
                row[key],
                width - 0.03,
                color=QUANT_COLOR[quant],
                hatch="///" if offload else None,
                edgecolor=SURFACE if not offload else INK_2,
                linewidth=0.6,
                label=None if quant in labelled else QUANT_NAME[quant],
            )
            labelled.add(quant)
            if err_key and row.get(err_key):
                ax.errorbar(x, row[key], yerr=row[err_key], color=INK, capsize=3, linewidth=1)
            note = f"{row[key]:{fmt}}" + ("\nCPU offload" if offload else "")
            ax.annotate(
                note,
                (x, row[key]),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
                color=INK_2,
            )
    ax.set_xticks(range(len(sizes)), [f"Qwen2.5 {s.upper()}" for s in sizes])
    ax.legend(frameon=False, title="Quantization", title_fontsize=9, fontsize=9)


def chart_bars(
    rows: list[dict[str, Any]], key: str, err_key: str | None, title: str, ylabel: str, fmt: str, path: Path
) -> Path:
    fig, ax = _figure()
    _style(ax, title, ylabel)
    _grouped_bars(ax, rows, key, err_key, fmt)
    ax.margins(y=0.15)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def chart_concurrency(rows: list[dict[str, Any]], path: Path) -> Path:
    sizes = [s for s in SIZE_ORDER if any(r["size"] == s and r["throughput"] for r in rows)]
    fig, axes = _figure(width=4 * len(sizes), height=4, ncols=len(sizes))
    axes = [axes] if len(sizes) == 1 else list(axes)
    top = max((t["mean"] or 0 for r in rows for t in r["throughput"].values()), default=1)
    for ax, size in zip(axes, sizes, strict=True):
        _style(ax, f"Qwen2.5 {size.upper()}", "Total output tok/s" if ax is axes[0] else None, "Concurrent requests")
        placed: list[float] = []  # end labels already drawn on this panel, to keep near-equal values apart
        for quant in QUANT_ORDER:
            row = next((r for r in rows if r["size"] == size and r["quant"] == quant and r["throughput"]), None)
            if row is None:
                continue
            levels = sorted(row["throughput"])
            means = [row["throughput"][k]["mean"] for k in levels]
            stds = [row["throughput"][k]["std"] or 0 for k in levels]
            offload = row["gpu_fraction"] is not None and row["gpu_fraction"] < 0.999
            ax.errorbar(
                levels,
                means,
                yerr=stds,
                color=QUANT_COLOR[quant],
                marker="o",
                markersize=6,
                linewidth=2,
                capsize=3,
                linestyle="--" if offload else "-",
                label=QUANT_NAME[quant] + (" (CPU offload)" if offload else ""),
            )
            nudge = 9 * sum(abs(means[-1] - y) < top * 0.04 for y in placed)
            placed.append(means[-1])
            ax.annotate(
                f"{means[-1]:.0f}",
                (levels[-1], means[-1]),
                xytext=(6, -nudge),
                textcoords="offset points",
                va="center",
                fontsize=8,
                color=INK_2,
            )
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 2, 4, 8], ["1", "2", "4", "8"])
        ax.set_ylim(0, top * 1.12)
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle("Throughput under concurrency (mean ± std)", x=0.01, ha="left", fontsize=12, color=INK)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def chart_quality_speed(rows: list[dict[str, Any]], path: Path) -> Path:
    fig, ax = _figure(8, 5)
    _style(ax, "Speed vs quality: each point is one model file", "MMLU accuracy (95% CI)", "Decode speed, tok/s")
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    for r in rows:
        if r["decode_tps"] is None or r["mmlu_accuracy"] is None:
            continue
        lo, hi = r["mmlu_ci95"]
        acc = r["mmlu_accuracy"]
        ax.errorbar(
            r["decode_tps"],
            acc,
            yerr=[[acc - lo], [hi - acc]],
            color=QUANT_COLOR[r["quant"]],
            marker=SIZE_MARKER.get(r["size"], "o"),
            markersize=9,
            capsize=3,
            linewidth=1,
            markeredgecolor=SURFACE,
            markeredgewidth=1.5,
        )
        ax.annotate(
            r["label"], (r["decode_tps"], acc), xytext=(7, 4), textcoords="offset points", fontsize=8, color=INK_2
        )
    handles = [
        plt.Line2D([], [], color=QUANT_COLOR[q], marker="o", linestyle="", label=QUANT_NAME[q]) for q in QUANT_ORDER
    ]
    handles += [
        plt.Line2D([], [], color=INK_2, marker=m, linestyle="", label=f"{s.upper()}") for s, m in SIZE_MARKER.items()
    ]
    ax.legend(handles=handles, frameon=False, fontsize=8, ncols=2, loc="lower right")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def chart_quality_drop(rows: list[dict[str, Any]], path: Path) -> Path:
    fig, axes = _figure(10, 4, ncols=2)
    quantized = [r for r in rows if r["quant"] != "fp16"]
    _style(axes[0], "Perplexity increase vs F16", "% (lower is better)")
    _grouped_bars(axes[0], quantized, "ppl_delta_pct", None, ".1f")
    _style(axes[1], "MMLU change vs F16", "percentage points")
    _grouped_bars(axes[1], quantized, "mmlu_delta_pp", None, "+.1f")
    axes[1].axhline(0, color=INK_2, linewidth=0.8)
    for ax in axes:
        ax.margins(y=0.2)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def chart_vram(rows: list[dict[str, Any]], vram_total_gib: float, path: Path) -> Path:
    fig, ax = _figure()
    _style(ax, "Peak GPU memory during the run (whole card, includes the desktop)", "GiB")
    rows = [r | {"peak_gib": r["peak_mem_used_mib"] / 1024 if r["peak_mem_used_mib"] else None} for r in rows]
    _grouped_bars(ax, rows, "peak_gib", None, ".1f")
    ax.axhline(vram_total_gib, color=INK, linewidth=1, linestyle="--")
    ax.annotate(
        f"{vram_total_gib:.0f} GiB card",
        (ax.get_xlim()[0], vram_total_gib),
        xytext=(4, 4),
        textcoords="offset points",
        fontsize=8,
        color=INK,
    )
    ax.margins(y=0.15)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def chart_cost(costs: list[dict[str, Any]], path: Path) -> Path:
    """Horizontal bars, log scale: one group per option, so a reader can compare like with like."""
    items: list[tuple[str, float, str]] = []
    for c in costs:
        tag = f"{c['label']} @c={c['concurrency']}"
        items.append((f"Local electricity, {tag}", c["local_system_gbp"], "#2a78d6"))
        items.append((f"g5.xlarge on-demand, {tag}", c["g5_measured_gbp"], "#eb6834"))
    seen = set()
    for c in costs:
        for b in c["bedrock"]:
            if b["model"] not in seen:
                seen.add(b["model"])
                items.append((f"Bedrock {b['model']}", b["gbp"], "#1baf7a"))
    items.sort(key=lambda t: t[1])
    fig, ax = _figure(9, 0.32 * len(items) + 1.4)
    _style(ax, "Cost per 1M output tokens (GBP, log scale)")
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ys = range(len(items))
    ax.barh(list(ys), [v for _, v, _ in items], color=[c for _, _, c in items], height=0.7)
    ax.set_yticks(list(ys), [n for n, _, _ in items], fontsize=8)
    ax.set_xscale("log")
    for y, (_, v, _) in zip(ys, items, strict=True):
        ax.annotate(
            f"£{v:.3f}" if v < 1 else f"£{v:.2f}",
            (v, y),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            fontsize=8,
            color=INK_2,
        )
    ax.margins(x=0.15)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def build_report(results_dir: Path, prices: dict[str, Any], skipped: dict[str, str]) -> dict[str, Any]:
    runs = load_runs(results_dir / "runs")
    merged = merge_latest(runs)
    charts_dir = results_dir / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)
    backends = sorted({b for b, _ in merged})
    summary: dict[str, Any] = {"backends": {}, "prices_retrieved": prices.get("retrieved")}
    md = []
    for backend in backends:
        rows = table_rows(merged, backend)
        costs = cost_rows(cost_inputs(rows), prices)
        summary["backends"][backend] = {"rows": rows, "costs": costs}
        md.append(f"## Backend: {backend}\n")
        md.append(markdown_tables(rows, costs, skipped if backend == "ollama" else {}))
        suffix = "" if backend == "ollama" else f"_{backend}"
        if any(r["decode_tps"] for r in rows):
            chart_bars(
                rows,
                "decode_tps",
                "decode_tps_std",
                "Decode speed, single stream (mean ± std)",
                "tok/s",
                ".0f",
                charts_dir / f"decode{suffix}.png",
            )
            chart_bars(
                rows,
                "ttft_s",
                "ttft_s_std",
                "Time to first token, ~1k-token prompt (mean ± std)",
                "seconds",
                ".2f",
                charts_dir / f"ttft{suffix}.png",
            )
            chart_concurrency(rows, charts_dir / f"concurrency{suffix}.png")
            vram_total = (
                next(
                    (
                        c["environment"]["gpu"].get("memory_total_mib", 8192)
                        for c in merged.values()
                        if c.get("environment")
                    ),
                    8192,
                )
                / 1024
            )
            chart_vram(rows, vram_total, charts_dir / f"vram{suffix}.png")
        if backend == "ollama":
            if any(r["mmlu_accuracy"] is not None for r in rows):
                chart_quality_speed(rows, charts_dir / "quality_vs_speed.png")
            if any(r["ppl_delta_pct"] is not None for r in rows):
                chart_quality_drop(rows, charts_dir / "quality_drop.png")
            if costs:
                chart_cost(costs, charts_dir / "cost.png")
    bedrock = prices.get("bedrock", [])
    if bedrock:
        cheapest = min(bedrock, key=lambda b: b["usd_per_m_output"])
        summary["g5_break_even_tps_vs_cheapest_bedrock"] = {
            "model": cheapest["model"],
            "tps": g5_break_even_tps(prices, cheapest["usd_per_m_output"]),
        }
    (results_dir / "summary.md").write_text("\n".join(md), encoding="utf-8")
    (results_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
