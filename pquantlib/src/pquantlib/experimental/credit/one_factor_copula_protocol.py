"""The one method of a copula that ``GaussianRandomDefaultModel`` calls.

# C++ parity: ql/experimental/credit/onefactorcopula.hpp (v1.42.1).

:class:`~pquantlib.experimental.credit.one_factor_copula.OneFactorCopula` has
it. C++ names that class itself.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable


@runtime_checkable
class OneFactorCopulaProtocol(Protocol):
    """Surface used by ``GaussianRandomDefaultModel``.

    Implementations must expose ``correlation()`` returning the single-
    factor copula correlation parameter (``rho`` in the Hull-White
    notation).
    """

    def correlation(self) -> float:
        """Single-factor copula correlation.

        # C++ parity: ``OneFactorCopula::correlation``.
        """
        ...


__all__ = ["OneFactorCopulaProtocol"]
