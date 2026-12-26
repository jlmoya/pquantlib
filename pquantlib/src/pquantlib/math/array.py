"""Array — rank-1 dense float64 vector type alias.

# C++ parity: ql/math/array.hpp — ``QuantLib::Array``.

C++ uses a hand-rolled ``Array`` class wrapping a ``std::valarray`` (and
historically ``boost::numeric::ublas::vector``). JQuantLib reimplemented
this as a custom ``Array`` class because the JVM lacked vectorized
primitive arrays at the time of porting.

PQuantLib diverges: ``Array`` is a **type alias** for
``numpy.typing.NDArray[numpy.float64]``. The rationale:

- numpy provides every operation QuantLib needs (elementwise arithmetic,
  dot products, slicing) with BLAS-backed performance for free.
- No need for a wrapper class — pyright can statically narrow ``Array``
  to a 1-D float64 vector everywhere, and runtime is plain numpy.
- The C++ API surface that returned ``Array`` (e.g. ``Curve::data()``)
  becomes a function returning ``Array``; callers use numpy semantics.

The rank-1 invariant is documented but not enforced at type-checker
level — pyright cannot distinguish 1-D from 2-D ``NDArray``. Callers
that mix ranks must validate at runtime via ``array.ndim == 1``.

``dot_product`` and ``norm2`` are the C++ free functions ``DotProduct`` and
``Norm2``, ``total`` is ``std::accumulate``.

Construction helpers (when needed) should use ``numpy.asarray(..., dtype=float64)``
or ``numpy.array(..., dtype=float64)`` at the call site; no factory
class is exported here.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
import numpy.typing as npt

from pquantlib import qassert
from pquantlib.math import ieee

# RANK INVARIANT: 1-D. Pyright cannot enforce this at the type level
# (NDArray has no rank parameter in current numpy stubs); callers MUST
# treat ``Array`` as a rank-1 ``float64`` vector. Use ``Matrix`` for rank-2.
type Array = npt.NDArray[np.float64]


def resize(values: Array, size: int) -> Array:
    """Return the resized vector. Assign the result back to the original name.

    QuantLib v1.44.1 array.hpp:523-532 keeps the prefix on shrink and
    allocates new storage on growth. Initialize the added elements to zero
    as NumPy's former in-place resize did.
    """
    if size < 0:
        raise ValueError("negative dimensions are not allowed")
    if size == values.size:
        return values
    if size < values.size:
        return values[:size]
    result = np.zeros(size, dtype=np.float64)
    result[:values.size] = values
    return result


def dot_product(v1: Array, v2: Array) -> float:
    """C++ ``DotProduct``: a sum from the first element to the last.

    Not ``np.dot``: BLAS adds in blocks and so rounds differently, which is
    visible where an iteration compares the result with a tolerance.
    """
    n1, n2 = v1.shape[0], v2.shape[0]
    qassert.require(n1 == n2, f"arrays with different sizes ({n1}, {n2}) cannot be multiplied")
    if n1 == 0:
        return 0.0
    with np.errstate(all="ignore"):
        return float(np.cumsum(v1 * v2)[-1])


def inner_product(a: Sequence[float], b: Sequence[float]) -> float:
    """C++ ``std::inner_product`` from 0: ``dot_product`` of two lists, which is faster for short ones."""
    result = 0.0
    for x, y in zip(a, b, strict=True):
        result += x * y
    return result


def total(values: Iterable[float]) -> float:
    """C++ ``std::accumulate``: a sum of numbers from the first to the last.

    Python's ``sum`` corrects the rounding errors of floats, and ``numpy.sum`` adds in pairs.
    """
    result = 0.0
    for value in values:
        result += value
    return result


def norm2(v: Array) -> float:
    """C++ ``Norm2``. ``numpy.linalg.norm`` rounds differently."""
    return ieee.sqrt(dot_product(v, v))
