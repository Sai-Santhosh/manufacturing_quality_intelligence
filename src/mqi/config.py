from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

import yaml


@dataclass(frozen=True)
class Config:
    raw: Dict[str, Any]
    base_dir: Path

    def get_path(self, *keys: str) -> Path:
        node: Any = self.raw
        for k in keys:
            node = node[k]
        p = Path(str(node))
        return (self.base_dir / p).resolve() if not p.is_absolute() else p.resolve()


def load_config(config_path: str | Path) -> Config:
    p = Path(config_path).resolve()
    with open(p, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return Config(raw=raw, base_dir=p.parent)
