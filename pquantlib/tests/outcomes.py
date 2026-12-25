"""Compare results and error messages with those that a probe has stored."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any, cast

import numpy as np

from pquantlib.exceptions import LibraryException


def outcome(f: Callable[[], object]) -> Any:
    """What ``f`` returns, or the text of the ``LibraryException`` that it raises."""
    try:
        return f()
    except LibraryException as e:
        return e.args[0]


def check(actual: object, expected: object, where: str = "", *, rel_tol: float = 1e-12, abs_tol: float = 1e-14) -> None:
    """Compare numbers, texts, and lists and dictionaries of them.

    The reference has ``None`` for a NaN, an infinity and nothing at all.
    """
    if isinstance(expected, dict):
        assert isinstance(actual, Mapping), f"{where}: {actual} is not a mapping"
        numbers = cast("Mapping[str, object]", actual)
        for key, value in cast("dict[str, object]", expected).items():
            check(numbers[key], value, f"{where}/{key}", rel_tol=rel_tol, abs_tol=abs_tol)
    elif isinstance(expected, list):
        assert isinstance(actual, Sequence | np.ndarray), f"{where}: {actual} is not a sequence"
        assert not isinstance(actual, str), f"{where}: {actual}"
        elements = list(cast("Sequence[object]", actual))
        values = cast("list[object]", expected)
        assert len(elements) == len(values), where
        for i, (element, value) in enumerate(zip(elements, values, strict=True)):
            check(element, value, f"{where}/{i}", rel_tol=rel_tol, abs_tol=abs_tol)
    elif expected is None:
        assert actual is None or not math.isfinite(cast("float", actual)), f"{where}: {actual} is finite"
    elif isinstance(expected, str | bool):
        assert actual == expected, f"{where}: {actual!r} != {expected!r}"
    else:
        assert not isinstance(actual, str), f"{where}: {actual!r} != {expected}"
        close = math.isclose(cast("float", actual), cast("float", expected), rel_tol=rel_tol, abs_tol=abs_tol)
        assert close, f"{where}: {actual} != {expected}"
