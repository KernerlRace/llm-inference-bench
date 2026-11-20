"""Ollama's native API, for the steps the OpenAI-compatible API has no words for: pull, load, unload,
and how much of a loaded model sits in VRAM (the one number that tells you it did not fit)."""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable
from typing import Any

import httpx


def native_url(base_url: str) -> str:
    """http://host:11434/v1 -> http://host:11434"""
    return re.sub(r"/v1/?$", "", base_url.rstrip("/"))


def blob_path_from_modelfile(modelfile: str) -> str | None:
    """The GGUF file behind a model: the first FROM line of `ollama show --modelfile`."""
    for line in modelfile.splitlines():
        if line.startswith("FROM "):
            return line[5:].strip()
    return None


class OllamaAdmin:
    def __init__(self, base_url: str, timeout_s: float = 600.0):
        self.url = native_url(base_url)
        self.http = httpx.Client(timeout=timeout_s)

    def version(self) -> str:
        return self.http.get(f"{self.url}/api/version").json()["version"]

    def local_tags(self) -> set[str]:
        return {m["name"] for m in self.http.get(f"{self.url}/api/tags").json().get("models", [])}

    def pull(self, tag: str, on_status: Callable[[str], None] | None = None) -> None:
        last = None
        with self.http.stream("POST", f"{self.url}/api/pull", json={"model": tag}, timeout=None) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines():
                if not line:
                    continue
                event = json.loads(line)
                if "error" in event:
                    raise RuntimeError(f"pull {tag}: {event['error']}")
                status = event.get("status")
                if on_status and status != last:
                    on_status(status)
                    last = status

    def show(self, tag: str) -> dict[str, Any]:
        resp = self.http.post(f"{self.url}/api/show", json={"model": tag})
        resp.raise_for_status()
        return resp.json()

    def blob_path(self, tag: str) -> str | None:
        return blob_path_from_modelfile(self.show(tag).get("modelfile", ""))

    def loaded(self) -> list[dict[str, Any]]:
        return self.http.get(f"{self.url}/api/ps").json().get("models", [])

    def load(self, tag: str, keep_alive: str = "60m") -> float:
        """Load a model with an empty prompt; returns the wall time in seconds (Ollama reports 0 for this call)."""
        t0 = time.perf_counter()
        resp = self.http.post(f"{self.url}/api/generate", json={"model": tag, "keep_alive": keep_alive})
        resp.raise_for_status()
        return time.perf_counter() - t0

    def unload(self, tag: str) -> None:
        self.http.post(f"{self.url}/api/generate", json={"model": tag, "keep_alive": 0}).raise_for_status()

    def unload_all(self) -> None:
        for m in self.loaded():
            self.unload(m["name"])

    def placement(self, tag: str) -> dict[str, Any] | None:
        """Bytes in VRAM against total bytes for a loaded model; below 100% means layers run on the CPU."""
        for m in self.loaded():
            if m["name"] == tag or m.get("model") == tag:
                size, vram = m.get("size", 0), m.get("size_vram", 0)
                return {
                    "size_bytes": size,
                    "size_vram_bytes": vram,
                    "gpu_fraction": vram / size if size else None,
                    "context_length": m.get("context_length"),
                }
        return None
