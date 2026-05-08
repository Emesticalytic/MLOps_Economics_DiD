"""Small filesystem helpers for reports and artifacts."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def ensure_parent_dir(path: Path) -> None:
    """Create the parent directory for a file if needed."""

    path.parent.mkdir(parents=True, exist_ok=True)


def save_json(payload: dict[str, Any], path: Path) -> None:
    """Write a dictionary to disk as nicely formatted JSON."""

    ensure_parent_dir(path)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, default=str)


def read_json(path: Path) -> dict[str, Any]:
    """Load a JSON file if it exists, else return an empty dictionary."""

    if not path.exists():
        return {}

    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)
