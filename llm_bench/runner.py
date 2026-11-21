"""Runs the grid one cell at a time and writes every run to results/runs/*.json."""

from __future__ import annotations

import asyncio
import contextlib
import json
import platform
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .config import Cell, Config
from .gpu import GpuMonitor
from .llamacpp import LlamaServer
from .ollama import OllamaAdmin
from .quality import load_mmlu, run_mmlu, run_perplexity
from .speed import run_speed

PHASES = ("speed", "mmlu", "ppl")
BACKENDS = ("ollama", "llamacpp", "openai")


def git_commit(root: Path) -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=root, capture_output=True, text=True)
        # new result files are expected while the grid runs; only code changes make the run "dirty"
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--", ".", ":!results"], cwd=root, capture_output=True, text=True
        ).stdout
        return out.stdout.strip() + ("-dirty" if dirty.strip() else "") if out.returncode == 0 else None
    except OSError:
        return None


def safe_name(tag: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in tag)


def save_run(results_dir: Path, backend: str, cell: Cell, payload: dict[str, Any]) -> Path:
    results_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    path = results_dir / f"{stamp}__{backend}__{safe_name(cell.tag)}.json"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def _phase_ok(phase: str, payload: dict[str, Any]) -> bool:
    if phase == "speed":
        speed = payload.get("speed") or {}
        return bool((speed.get("summary") or {}).get("decode_tps", {}).get("n"))
    if phase == "mmlu":
        return (payload.get("mmlu") or {}).get("accuracy") is not None
    return (payload.get("perplexity") or {}).get("ppl") is not None


def done_phases(results_dir: Path, backend: str, tag: str) -> set[str]:
    """Phases with a good saved result for this backend and model, so a grid cut short (a Windows Update
    restart ended the first overnight run) continues where it stopped instead of starting over."""
    done: set[str] = set()
    for path in results_dir.glob(f"*__{backend}__{safe_name(tag)}.json"):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        done |= {phase for phase in PHASES if _phase_ok(phase, payload)}
    return done


class Runner:
    def __init__(
        self,
        cfg: Config,
        backend: str,
        results_dir: Path,
        *,
        pull: bool = False,
        llama_server: Path | None = None,
        llama_extra: tuple[str, ...] = (),
        log: Callable[[str], None] = print,
    ):
        if backend not in BACKENDS:
            raise ValueError(f"backend must be one of {BACKENDS}")
        self.cfg = cfg
        self.backend = backend
        self.results_dir = results_dir
        self.pull = pull
        self.llama_server = llama_server
        self.llama_extra = llama_extra
        self.log = log
        self.monitor = GpuMonitor()
        # Ollama's model store is also where llama-server and llama-perplexity find the GGUF files
        self.ollama = OllamaAdmin(cfg.base_url) if backend in ("ollama", "llamacpp") else None

    def environment(self) -> dict[str, Any]:
        env: dict[str, Any] = {
            "timestamp_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "backend": self.backend,
            "base_url": self.cfg.base_url,
            "platform": platform.platform(),
            "python": sys.version.split()[0],
            "harness_commit": git_commit(self.cfg.root),
            "gpu": self.monitor.info(),
        }
        if self.backend == "ollama":
            env["ollama_version"] = self.ollama.version()
            env["server_settings"] = self.cfg.server_settings
        return env

    def ensure_present(self, cell: Cell) -> bool:
        if self.ollama is None:
            return True
        if cell.tag in self.ollama.local_tags():
            return True
        if not self.pull:
            self.log(f"  {cell.tag} is not pulled; run with --pull to download it")
            return False
        self.log(f"  pulling {cell.tag}")
        self.ollama.pull(cell.tag, on_status=lambda s: self.log(f"    {s}"))
        return True

    @contextlib.contextmanager
    def serving(self, cell: Cell, info: dict[str, Any]) -> Iterator[tuple[str, str]]:
        """Load the model on the chosen backend; yields (base_url, model name) and unloads afterwards."""
        if self.backend == "openai":
            yield self.cfg.base_url, cell.tag
            return
        self.ollama.unload_all()
        time.sleep(2)
        info["vram_baseline_mib"] = self.monitor.used_mib()
        if self.backend == "ollama":
            info["load_s"] = self.ollama.load(cell.tag)
            info["placement"] = self.ollama.placement(cell.tag)
            info["vram_after_load_mib"] = self.monitor.used_mib()
            try:
                yield self.cfg.base_url, cell.tag
            finally:
                self.ollama.unload(cell.tag)
                time.sleep(2)
        else:
            gguf = self.ollama.blob_path(cell.tag)
            settings = self.cfg.server_settings
            server = LlamaServer(
                self.llama_server,
                gguf,
                parallel=int(settings.get("OLLAMA_NUM_PARALLEL", 8)),
                ctx_per_slot=int(settings.get("OLLAMA_CONTEXT_LENGTH", 2048)),
                log_path=self.results_dir / f"llama-server__{safe_name(cell.tag)}.log",
                extra=self.llama_extra,
            )
            with server:
                info["load_s"] = server.load_s
                info["vram_after_load_mib"] = self.monitor.used_mib()
                info["server_command"] = server.cmd
                yield server.base_url, cell.tag

    def run_cell(self, cell: Cell, phases: tuple[str, ...]) -> Path | None:
        self.log(f"[{cell.tag}] on {self.backend}")
        if not self.ensure_present(cell):
            return None
        payload: dict[str, Any] = {
            "environment": self.environment(),
            "cell": {"family": cell.family, "size": cell.size, "quant": cell.quant, "tag": cell.tag},
            "label": cell.label,
            "load": {},
        }
        if self.ollama is not None:
            details = self.ollama.show(cell.tag).get("details", {})
            payload["model_details"] = {k: details.get(k) for k in ("parameter_size", "quantization_level", "format")}
        endpoint_phases = [p for p in phases if p in ("speed", "mmlu")]
        if endpoint_phases:
            with self.monitor, self.serving(cell, payload["load"]) as (base_url, model):
                placement = payload["load"].get("placement")
                if placement and placement["gpu_fraction"] is not None and placement["gpu_fraction"] < 0.999:
                    self.log(f"  only {placement['gpu_fraction']:.0%} of the model is in VRAM; the rest runs on CPU")
                if "speed" in phases:
                    source = self.cfg.path(self.cfg.quality["perplexity_text"]).read_text(encoding="utf-8")
                    # the end of the file, so the speed prompt never overlaps the perplexity chunks
                    source = source[-(self.cfg.speed["long_prompt_chars"] + 1000) :]
                    payload["speed"] = asyncio.run(
                        run_speed(base_url, model, self.cfg.speed, source, self.monitor, log=self.log)
                    )
                if "mmlu" in phases:
                    items = load_mmlu(self.cfg.path(self.cfg.quality["mmlu_file"]))
                    payload["mmlu"] = asyncio.run(
                        run_mmlu(base_url, model, items, max_tokens=self.cfg.quality["mmlu_max_tokens"], log=self.log)
                    )
        if "ppl" in phases:
            payload["perplexity"] = self.perplexity(cell)
        path = save_run(self.results_dir, self.backend, cell, payload)
        self.log(f"  saved {path}")
        return path

    def perplexity(self, cell: Cell) -> dict[str, Any]:
        if self.ollama is None:
            return {"ppl": None, "error": "perplexity needs the GGUF file; only available with a local Ollama store"}
        binary = self.cfg.path(self.cfg.quality["llama_perplexity"])
        if not binary.exists():
            return {"ppl": None, "error": f"{binary} not found"}
        q = self.cfg.quality
        return run_perplexity(
            binary,
            self.ollama.blob_path(cell.tag),
            self.cfg.path(q["perplexity_text"]),
            ctx=q["perplexity_ctx"],
            chunks=q["perplexity_chunks"],
            log=self.log,
        )
