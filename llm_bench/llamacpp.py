"""llama.cpp's llama-server as a second backend, started on the same GGUF file Ollama serves.

Same weights, a different runtime: any difference in the numbers is the server, not the model file.
"""

from __future__ import annotations

import subprocess
import time
from pathlib import Path

import httpx


def server_command(
    binary: Path,
    gguf: str,
    *,
    port: int,
    parallel: int,
    ctx_per_slot: int,
    gpu_layers: int,
    extra: tuple[str, ...] = (),
) -> list[str]:
    return [
        str(binary),
        "-m",
        gguf,
        "--port",
        str(port),
        "-np",
        str(parallel),
        # llama-server splits -c across the slots, so each slot gets ctx_per_slot
        "-c",
        str(ctx_per_slot * parallel),
        "-ngl",
        str(gpu_layers),
        "-fa",
        "on",
        *extra,
    ]


class LlamaServer:
    def __init__(
        self,
        binary: Path,
        gguf: str,
        *,
        port: int = 8080,
        parallel: int = 8,
        ctx_per_slot: int = 2048,
        gpu_layers: int = 99,
        log_path: Path | None = None,
        extra: tuple[str, ...] = (),
    ):
        self.cmd = server_command(
            binary,
            gguf,
            port=port,
            parallel=parallel,
            ctx_per_slot=ctx_per_slot,
            gpu_layers=gpu_layers,
            extra=extra,
        )
        self.base = f"http://127.0.0.1:{port}"
        self.log_path = log_path
        self.proc: subprocess.Popen | None = None
        self.load_s: float | None = None

    @property
    def base_url(self) -> str:
        return f"{self.base}/v1"

    def __enter__(self) -> LlamaServer:
        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
        log = open(self.log_path, "w", encoding="utf-8") if self.log_path else subprocess.DEVNULL  # noqa: SIM115
        t0 = time.perf_counter()
        self.proc = subprocess.Popen(self.cmd, stdout=log, stderr=subprocess.STDOUT)
        deadline = t0 + 300
        while time.perf_counter() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"llama-server exited with {self.proc.returncode}; see {self.log_path}")
            try:
                if httpx.get(f"{self.base}/health", timeout=2).status_code == 200:
                    self.load_s = time.perf_counter() - t0
                    return self
            except httpx.HTTPError:
                pass
            time.sleep(0.5)
        self.__exit__()
        raise TimeoutError("llama-server did not become healthy in 300 s")

    def __exit__(self, *exc: object) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        time.sleep(2)  # let the driver release the memory before the next model is measured
