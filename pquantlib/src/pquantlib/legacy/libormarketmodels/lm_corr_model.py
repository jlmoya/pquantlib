"""LmCorrelationModel — abstract forward-rate correlation model.

# C++ parity: ql/legacy/libormarketmodels/lmcorrmodel.{hpp,cpp} (v1.43).

Concrete subclasses supply the correlation matrix at a given time; the base
derives a pseudo-square-root from it and provides a (deliberately inefficient)
scalar accessor.

C++ overload split (both named ``correlation``):

- ``Matrix correlation(Time, const Array&)`` -> :meth:`LmCorrelationModel.correlation`
- ``Real correlation(Size, Size, Time, const Array&)`` ->
  :meth:`LmCorrelationModel.correlation_scalar`
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

from pquantlib.math.array import Array
from pquantlib.math.matrix import Matrix
from pquantlib.math.matrixutilities.pseudo_sqrt import SalvagingAlgorithm, pseudo_sqrt
from pquantlib.models.parameter import Parameter


class LmCorrelationModel(ABC):
    """Abstract LIBOR forward correlation model.

    # C++ parity: ``class LmCorrelationModel`` (lmcorrmodel.hpp:35-57).
    """

    def __init__(self, size: int, n_arguments: int) -> None:
        # C++ parity: lmcorrmodel.cpp:25-26.
        self._size: int = size
        self._arguments: list[Parameter] = [Parameter() for _ in range(n_arguments)]

    # --- inspectors -------------------------------------------------------

    def size(self) -> int:
        """# C++ parity: ``LmCorrelationModel::size`` (lmcorrmodel.cpp:28-30)."""
        return self._size

    def factors(self) -> int:
        """Number of driving Brownian factors.

        # C++ parity: ``LmCorrelationModel::factors`` (lmcorrmodel.cpp:32-34)
        # — full rank by default.
        """
        return self._size

    def params(self) -> list[Parameter]:
        """The calibration arguments (live list, as C++ returns a non-const ref).

        # C++ parity: ``LmCorrelationModel::params`` (lmcorrmodel.cpp:53-55).
        """
        return self._arguments

    def set_params(self, arguments: Sequence[Parameter]) -> None:
        """# C++ parity: ``LmCorrelationModel::setParams`` (lmcorrmodel.cpp:57-61)."""
        self._arguments = list(arguments)
        self._generate_arguments()

    def is_time_independent(self) -> bool:
        """Whether ``correlation(t)`` is the same matrix for every ``t``.

        # C++ parity: ``LmCorrelationModel::isTimeIndependent``
        # (lmcorrmodel.cpp:36-38) — ``false`` in the base. The flag is what
        # lets ``LfmCovarianceProxy`` take its analytic integrated-covariance
        # shortcut.
        """
        return False

    def depends_on_rates(self) -> bool:
        """Whether the correlations depend on the rates ``x``. If not, many paths share them. C++ has no such method."""
        return True

    # --- correlation ------------------------------------------------------

    @abstractmethod
    def correlation(self, t: float, x: Array | None = None) -> Matrix:
        """The size x size correlation matrix at time ``t``.

        # C++ parity: pure virtual ``Matrix correlation(Time, const Array&)``
        # (lmcorrmodel.hpp:46).
        """

    def pseudo_sqrt(self, t: float, x: Array | None = None) -> Matrix:
        """A matrix ``B`` with ``B B^T == correlation(t, x)``.

        # C++ parity: ``LmCorrelationModel::pseudoSqrt``
        # (lmcorrmodel.cpp:40-44) — ``QuantLib::pseudoSqrt(correlation(t, x),
        # SalvagingAlgorithm::Spectral)``.
        """
        return pseudo_sqrt(self.correlation(t, x), SalvagingAlgorithm.SPECTRAL)

    def correlation_scalar(
        self, i: int, j: int, t: float, x: Array | None = None
    ) -> float:
        """Single entry of the correlation matrix.

        # C++ parity: ``LmCorrelationModel::correlation(Size, Size, Time,
        # const Array&)`` (lmcorrmodel.cpp:46-50) — "inefficient
        # implementation, please overload in derived classes".
        """
        return float(self.correlation(t, x)[i, j])

    # --- protected --------------------------------------------------------

    @abstractmethod
    def _generate_arguments(self) -> None:
        """Rebuild the cached matrices from ``params()``.

        # C++ parity: protected pure virtual ``generateArguments``
        # (lmcorrmodel.hpp:52).
        """


__all__ = ["LmCorrelationModel"]
