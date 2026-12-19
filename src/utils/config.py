"""Utility helpers for configuration loading and cross-environment path resolution."""

from pathlib import Path
from typing import Any, Dict

import yaml


def get_project_root() -> Path:
    """Return the repository root directory (works both locally and on Google Colab)."""
    return Path(__file__).resolve().parents[2]


def load_yaml(path: Path | str) -> Dict[str, Any]:
    """Load a YAML file into a dictionary."""
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def resolve_path(path_str: str, project_root: Path | None = None) -> Path:
    """Resolve a relative config path against the project root."""
    p = Path(path_str)
    if p.is_absolute():
        return p
    root = project_root if project_root is not None else get_project_root()
    return root / p
