"""Đọc cấu hình YAML và chuẩn hóa đường dẫn về gốc dự án."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "default.yaml"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    path = Path(path) if path else DEFAULT_CONFIG
    with path.open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["_config_path"] = str(path)
    return cfg


def resolve(cfg: dict[str, Any], *parts: str) -> Path:
    """Ghép đường dẫn tương đối trong cấu hình với thư mục gốc của dự án."""
    return ROOT.joinpath(*parts)
