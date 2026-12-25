"""Load JSON reference values produced by the C++ probe harness.

# C++ parity: none — this is harness, not a port.

Probe outputs live at::

    <repo>/migration-harness/references/<topic>/<class>.json

They are made on macOS. ``references-linux`` holds the ones that C++ gives
differently on Linux, because the math library of the system rounds ``exp``,
``log`` and ``pow`` differently in the last bit and the calculation amplifies
that. Python calls the same library, so on Linux the loader prefers that folder.

Resolution: search upward from the caller's location to find the
``migration-harness/references/`` directory. This makes the loader
work both in the main worktree and in cluster worktrees, without
hard-coding an absolute path.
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
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)  # type: ignore[no-any-return]
