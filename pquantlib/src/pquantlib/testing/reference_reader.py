"""Load JSON reference values produced by the C++ probe harness.

# C++ parity: none — this is harness, not a port.

Probe outputs live at::

    <repo>/migration-harness/references/<topic>/<class>.json

They are made on macOS. ``references-linux`` holds the ones that C++ gives
differently on Linux. The system math library can round functions such as
``exp`` differently. The native integer width can also change the serials
reported for special dates. On Linux the loader prefers that folder.

Resolution: search upward from the caller's location to find the
``migration-harness/references/`` directory. This makes the loader
work in every worktree, without hard-coding an absolute path.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

_HARNESS_REL: Path = Path("migration-harness") / "references"


def _find_references_root(start: Path) -> Path:
    cur = start.resolve()
    for ancestor in (cur, *cur.parents):
        candidate = ancestor / _HARNESS_REL
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError(f"Could not find {_HARNESS_REL} starting from {start}")


def _read(path: Path) -> dict[str, Any]:
    # C++ streams can print negative floating-point zero as -0. Keep all other integers exact.
    with path.open("r", encoding="utf-8") as f:
        return json.load(f, parse_int=lambda token: -0.0 if token == "-0" else int(token))  # type: ignore[no-any-return]


def load(key: str, *, start: Path | None = None) -> dict[str, Any]:
    """Load ``migration-harness/references/<key>.json`` as a dict.

    ``key`` is the topic/class path without extension, e.g. ``"math/beta"``.
    ``start`` defaults to this file's directory; tests can override to
    pin the search root for isolation.
    """
    root = _find_references_root(start if start is not None else Path(__file__).parent)
    path = root / f"{key}.json"
    if sys.platform == "linux":
        own = root.with_name("references-linux") / f"{key}.json"
        path = own if own.exists() else path
    return _read(path)


def load_every_system(key: str, *, start: Path | None = None) -> list[dict[str, Any]]:
    """The reference of macOS and, where C++ gives other values on Linux, that of Linux too.

    For the entries that say how far C++ itself moves: each system shows only a part of it.
    """
    root = _find_references_root(start if start is not None else Path(__file__).parent)
    paths = [folder / f"{key}.json" for folder in (root, root.with_name("references-linux"))]
    return [_read(path) for path in paths if path.exists()]
