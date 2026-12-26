"""Interest-rate compounding convention enum.

# C++ parity: ql/compounding.hpp (v1.44.1) — enum Compounding.

Five conventions are supported:

- ``Simple``                → 1 + r*t
- ``Compounded``            → (1 + r/f)^(f*t)
- ``Continuous``            → exp(r*t)
- ``SimpleThenCompounded``  → simple in the first period, compounded after
- ``CompoundedThenSimple``  → compounded, but simple in the last period

The C++ header places this enum at namespace ``QuantLib`` root
(``ql/compounding.hpp``). PQuantLib puts it under ``pquantlib.time``
because it travels alongside ``Frequency`` semantically and Frequency
already lives there; no Python module sits at the ``pquantlib`` root.
"""

from __future__ import annotations

from enum import IntEnum


class Compounding(IntEnum):
    Simple = 0  # 1 + r*t
    Compounded = 1  # (1 + r/f)^(f*t)
    Continuous = 2  # exp(r*t)
    SimpleThenCompounded = 3  # simple in the first period, compounded after
    CompoundedThenSimple = 4  # compounded, but simple in the last period

    def __str__(self) -> str:
        return self.name
