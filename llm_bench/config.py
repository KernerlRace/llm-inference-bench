"""Grid configuration: which backend, which model cells, how many repeats."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Cell:
    """One model in the grid: a size at a quantization, and the name the server knows it by."""

    family: str
    size: str
    quant: str
    tag: str

    @property
    def label(self) -> str:
        return f"{self.size} {QUANT_LABELS.get(self.quant, self.quant)}"


QUANT_LABELS = {"q4_K_M": "Q4_K_M", "q8_0": "Q8_0", "fp16": "F16"}


@dataclass
class Config:
    backend_kind: str
    base_url: str
    server_settings: dict[str, str]
    cells: list[Cell]
    skipped: dict[str, str]
    speed: dict[str, Any]
    quality: dict[str, Any]
    root: Path = field(default_factory=Path.cwd)

    def path(self, rel: str) -> Path:
        return (self.root / rel).resolve()

    def select(self, only: list[str] | None) -> list[Cell]:
        """Cells to run: all of them, or those whose tag or label contains one of the given strings."""
        if not only:
            return self.cells
        return [c for c in self.cells if any(o in c.tag or o == c.label for o in only)]


def load_config(path: str | Path, base_url: str | None = None) -> Config:
    path = Path(path)
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    grid = raw["grid"]
    skipped = dict(grid.get("skip", {}))
    cells = []
    for size in grid["sizes"]:
        for quant in grid["quants"]:
            tag = grid["tag_template"].format(size=size, quant=quant)
            if tag not in skipped:
                cells.append(Cell(grid["family"], size, quant, tag))
    backend = raw["backend"]
    return Config(
        backend_kind=backend.get("kind", "ollama"),
        base_url=(base_url or backend["base_url"]).rstrip("/"),
        server_settings=dict(backend.get("server_settings", {})),
        cells=cells,
        skipped=skipped,
        speed=raw["speed"],
        quality=raw["quality"],
        root=path.resolve().parent.parent,
    )
