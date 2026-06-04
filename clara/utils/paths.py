from __future__ import annotations

from pathlib import Path


def repo_root() -> Path:
    """Return the repository root containing the public CLARA package."""
    return Path(__file__).resolve().parents[2]
