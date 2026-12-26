"""What the cases of this area repeat: the comparisons of Boost and a list of what went wrong."""

from __future__ import annotations

import numpy as np

from pquantlib.math.array import Array, dot_product
from pquantlib.math.ieee import sqrt
from pquantlib.math.matrix import Matrix


class Failures(list[str]):
    """Collects what went wrong; ``check`` at the end of a case shows all of it."""

    def expect(self, holds: bool, *context: object) -> None:
        if not holds:
            self.append(" ".join(map(str, context)))

    def within(self, calculated: float, expected: float, tolerance: float, *context: object) -> None:
        """The absolute difference is at most ``tolerance``."""
        self.expect(
            abs(calculated - expected) <= tolerance, *context, "calculated", calculated, "expected", expected
        )

    def close(self, actual: float, expected: float, percent: float, *context: object) -> None:
        """``BOOST_CHECK_CLOSE``: the difference is small relative to both, and the tolerance is in percent."""
        limit = percent / 100.0 * min(abs(actual), abs(expected))
        self.expect(abs(actual - expected) <= limit, *context, "calculated", actual, "expected", expected)

    def small(self, value: float, tolerance: float, *context: object) -> None:
        """``BOOST_CHECK_SMALL``."""
        self.expect(abs(value) < tolerance or value == 0.0, *context, "should be small", value)

    def close_arrays(self, actual: Array | Matrix, expected: Array | Matrix, percent: float, *context: object) -> None:
        """``QL_CHECK_CLOSE_ARRAY`` and ``QL_CHECK_CLOSE_MATRIX``."""
        assert actual.shape == expected.shape, context
        for index in np.ndindex(actual.shape):
            self.close(float(actual[index]), float(expected[index]), percent, *context, index)

    def check(self) -> None:
        assert not self, f"{len(self)} failures\n" + "\n".join(self[:50])


def norm(m: Array | Matrix) -> float:
    """The root of the sum of all squares."""
    flat = m.ravel()
    return sqrt(dot_product(flat, flat))
