"""Helpers for consistently importing the repository-local MahJax tree."""

from __future__ import annotations

import sys
from pathlib import Path


def ensure_local_mahjax_on_path() -> None:
    """Put ``./mahjax`` ahead of site-packages when running from this repo."""

    repo_root = Path(__file__).resolve().parents[1]
    local_tree = repo_root / "mahjax"
    if local_tree.is_dir():
        path = str(local_tree)
        if path not in sys.path:
            sys.path.insert(0, path)
