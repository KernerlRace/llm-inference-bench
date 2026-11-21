"""bench check | run | report"""

from __future__ import annotations

import argparse
from pathlib import Path

import httpx

from .config import load_config
from .cost import load_prices
from .gpu import GpuMonitor
from .ollama import OllamaAdmin
from .report import build_report
from .runner import BACKENDS, PHASES, Runner, done_phases


def cmd_check(args: argparse.Namespace) -> int:
    cfg = load_config(args.config, args.base_url)
    gpu = GpuMonitor().info()
    print(f"GPU: {gpu}")
    try:
        models = httpx.get(f"{cfg.base_url}/models", timeout=5).json()
        print(f"endpoint {cfg.base_url}: {len(models.get('data', []))} models")
    except httpx.HTTPError as exc:
        print(f"endpoint {cfg.base_url} not reachable: {exc}")
        return 1
    if cfg.backend_kind == "ollama":
        admin = OllamaAdmin(cfg.base_url)
        have = admin.local_tags()
        print(f"Ollama {admin.version()}")
        for cell in cfg.cells:
            print(f"  {'ok     ' if cell.tag in have else 'missing'} {cell.tag}")
        for tag, why in cfg.skipped.items():
            print(f"  skipped {tag}: {why}")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    cfg = load_config(args.config, args.base_url)
    phases = tuple(p.strip() for p in args.phases.split(","))
    unknown = set(phases) - set(PHASES)
    if unknown:
        raise SystemExit(f"unknown phases {unknown}; choose from {PHASES}")
    runner = Runner(
        cfg,
        args.backend or cfg.backend_kind,
        Path(args.results) / "runs",
        pull=args.pull,
        llama_server=Path(args.llama_server) if args.llama_server else None,
        llama_extra=tuple(args.llama_arg),
    )
    failed = 0
    for cell in cfg.select(args.only):
        todo = phases
        if args.resume:
            done = done_phases(runner.results_dir, runner.backend, cell.tag)
            todo = tuple(p for p in phases if p not in done)
            if not todo:
                print(f"[{cell.tag}] already measured ({', '.join(phases)}); skipping")
                continue
        try:
            if runner.run_cell(cell, todo) is None:
                failed += 1
        except Exception as exc:  # one broken cell must not lose the rest of an hour-long grid
            print(f"  FAILED {cell.tag}: {type(exc).__name__}: {exc}")
            failed += 1
    return 1 if failed else 0


def cmd_report(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    summary = build_report(Path(args.results), load_prices(Path(args.prices)), cfg.skipped)
    print(f"backends: {', '.join(summary['backends']) or 'none'}; wrote {args.results}/summary.md and charts/")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="bench", description="Local LLM inference benchmark")
    parser.add_argument("--config", default="configs/grid.toml")
    parser.add_argument("--results", default="results")
    sub = parser.add_subparsers(dest="command", required=True)

    check = sub.add_parser("check", help="GPU, endpoint and which grid models are present")
    check.add_argument("--base-url")
    check.set_defaults(func=cmd_check)

    run = sub.add_parser("run", help="run the grid (or part of it)")
    run.add_argument("--base-url", help="OpenAI-compatible URL; overrides the config, e.g. a remote server")
    run.add_argument("--backend", choices=BACKENDS)
    run.add_argument("--only", nargs="*", help="substrings of the tags to run, e.g. 3b-instruct-q4")
    run.add_argument("--phases", default="speed,mmlu,ppl", help=f"comma-separated subset of {','.join(PHASES)}")
    run.add_argument("--pull", action="store_true", help="download missing models through Ollama")
    run.add_argument("--resume", action="store_true", help="skip phases that already have a good saved result")
    run.add_argument("--llama-server", default="tools/llama.cpp/llama-server.exe")
    run.add_argument(
        "--llama-arg", action="append", default=[], help="extra llama-server flag, repeatable, e.g. --llama-arg=-kvu"
    )
    run.set_defaults(func=cmd_run)

    report = sub.add_parser("report", help="tables and charts from results/runs")
    report.add_argument("--prices", default="data/prices.toml")
    report.set_defaults(func=cmd_report)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
