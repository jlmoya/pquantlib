"""CmsMarketCalibration — calibrate the smile of a swaption cube to CMS quotes.

# C++ parity: ql/termstructures/volatility/swaption/cmsmarketcalibration.{hpp,cpp} (v1.43).

The optimizer moves the betas of a :class:`SabrSwaptionVolatilityCube` and, unless it is
fixed, the mean reversion of the pricers, until the CMS swaps of a :class:`CmsMarket` have
their quoted prices. The betas have one of three layouts: one for each swap tenor
(:meth:`CmsMarketCalibration.compute`), one for each swap tenor and swap length
(``compute_by_length``), or a curve ``b + (a - b) exp(-c t)`` for each swap tenor
(``compute_parametric``).
"""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Sequence
from enum import IntEnum

import numpy as np

from pquantlib import qassert
from pquantlib.math.array import Array
from pquantlib.math.ieee import exp, log, sqrt
from pquantlib.math.matrix import Matrix
from pquantlib.math.optimization.constraint import NoConstraint
from pquantlib.math.optimization.cost_function import CostFunction
from pquantlib.math.optimization.end_criteria import EndCriteria, Type
from pquantlib.math.optimization.optimization_method import OptimizationMethod
from pquantlib.math.optimization.problem import Problem
from pquantlib.termstructures.volatility.swaption.cms_market import CmsMarket
from pquantlib.termstructures.volatility.swaption.sabr_swaption_volatility_cube import (
    SabrSwaptionVolatilityCube,
)
from pquantlib.time.period import Period


class CalibrationType(IntEnum):
    """Which errors of the CMS market are made small."""

    OnSpread = 0
    OnPrice = 1
    OnForwardCmsPrice = 2


class CmsMarketCalibration:
    """Calibrate a SABR cube to a CMS market.

    ``weights`` has a row for each swap length of the market and a column for each swap index.
    """

    def __init__(
        self,
        volatility_cube: SabrSwaptionVolatilityCube,
        cms_market: CmsMarket,
        weights: Sequence[Sequence[float]] | Matrix,
        calibration_type: CalibrationType,
    ) -> None:
        self._vol_cube: SabrSwaptionVolatilityCube = volatility_cube
        self._cms_market: CmsMarket = cms_market
        self._weights: Matrix = np.array(weights, dtype=np.float64)
        self._calibration_type: CalibrationType = calibration_type
        self._error: float = float("nan")
        self._end_criteria: Type = Type.None_
        self._sparse_parameters: Matrix = np.zeros((0, 0))
        self._dense_parameters: Matrix = np.zeros((0, 0))
        self._market_table: Matrix = np.zeros((0, 0))
        rows, columns = self._weights.shape
        lengths, tenors = len(cms_market.swap_lengths()), len(cms_market.swap_tenors())
        qassert.require(
            rows == lengths, f"weights number of rows ({rows}) must be equal to number of swap lengths ({lengths})"
        )
        qassert.require(
            columns == tenors,
            f"weights number of columns ({columns}) must be equal to number of swap indexes ({tenors}",
        )

    # --- inspectors -------------------------------------------------------

    @property
    def volatility_cube(self) -> SabrSwaptionVolatilityCube:
        return self._vol_cube

    @property
    def cms_market(self) -> CmsMarket:
        return self._cms_market

    @property
    def weights(self) -> Matrix:
        return self._weights.copy()

    @property
    def calibration_type(self) -> CalibrationType:
        return self._calibration_type

    @property
    def error(self) -> float:
        """The weighted root mean square of the errors after the calibration."""
        return self._error

    @property
    def end_criteria(self) -> Type:
        """Why the optimizer stopped."""
        return self._end_criteria

    @property
    def sparse_sabr_parameters(self) -> Matrix:
        """The parameters of the calibrated cube on its own pillars."""
        return self._sparse_parameters.copy()

    @property
    def dense_sabr_parameters(self) -> Matrix:
        """The parameters of the calibrated cube on the pillars of its volatility at the money too."""
        return self._dense_parameters.copy()

    @property
    def browse_cms_market(self) -> Matrix:
        """The table of the market after the calibration, see :meth:`CmsMarket.browse`."""
        return self._market_table.copy()

    # --- parameter transforms ---------------------------------------------
    # # C++ parity: 4 static helpers at cmsmarketcalibration.hpp:75-89.

    @staticmethod
    def beta_transform_direct(y: float) -> float:
        """Map unconstrained ``y`` → constrained beta ∈ (0, 1).

        # C++ parity: ``betaTransformDirect``.
        """
        beta = exp(-(y * y)) if abs(y) < 10.0 else 0.0
        return max(min(beta, 0.999999), 0.000001)

    @staticmethod
    def beta_transform_inverse(beta: float) -> float:
        """Map constrained ``beta`` → unconstrained ``y``.

        # C++ parity: ``betaTransformInverse``.
        """
        return sqrt(-log(beta))

    @staticmethod
    def reversion_transform_direct(y: float) -> float:
        """Map unconstrained ``y`` → constrained mean reversion ≥ 0.

        # C++ parity: ``reversionTransformDirect``.
        """
        return sqrt(y)

    @staticmethod
    def reversion_transform_inverse(reversion: float) -> float:
        """Map constrained ``reversion`` → unconstrained ``y``.

        # C++ parity: ``reversionTransformInverse``.
        """
        return reversion * reversion

    # --- calibration ------------------------------------------------------

    def compute(
        self,
        end_criteria: EndCriteria,
        method: OptimizationMethod,
        guess: Sequence[float] | Array,
        is_mean_reversion_fixed: bool,
    ) -> Array:
        """One beta for each swap tenor. The last value of the guess can be the mean reversion.

        # C++ parity: ``compute(..., const Array& guess, bool)`` (cmsmarketcalibration.cpp:313-376).
        # If the mean reversion is fixed, the optimizer starts from the betas themselves and not
        # from their transforms.
        """
        start = np.array(guess, dtype=np.float64)
        n = len(self._cms_market.swap_tenors())
        qassert.require(
            is_mean_reversion_fixed or start.size == n + 1,
            "if mean reversion is not fixed, a guess must be provided",
        )
        qassert.require(
            start.size in (n, n + 1),
            f"guess size ({start.size}) must be equal to swap tenors size ({n}) or greater by one if mean "
            "reversion is given as last element",
        )
        reversion = float(start[n]) if start.size == n + 1 else None
        if is_mean_reversion_fixed:
            x = self._minimize(end_criteria, method, _BetaPerTenor(self, False, reversion), start[:n])
        else:
            assert reversion is not None
            x = self._minimize(
                end_criteria,
                method,
                _BetaPerTenor(self, True, None),
                [*map(self.beta_transform_inverse, start[:n]), self.reversion_transform_inverse(reversion)],
            )
            reversion = self.reversion_transform_direct(float(x[n]))
        result = [self.beta_transform_direct(float(y)) for y in x[:n]]
        self._keep_results()
        return np.array(result if reversion is None else [*result, reversion], dtype=np.float64)

    def compute_by_length(
        self,
        end_criteria: EndCriteria,
        method: OptimizationMethod,
        guess: Sequence[Sequence[float]] | Matrix,
        is_mean_reversion_fixed: bool,
        mean_reversion_guess: float | None = None,
    ) -> Matrix:
        """One beta for each swap length (row) and swap tenor (column).

        The result has one more column with the mean reversion, if there is one.

        # C++ parity: ``compute(..., const Matrix& guess, bool, Real)`` (cmsmarketcalibration.cpp:378-466).
        """
        betas = self._checked_guess(guess, is_mean_reversion_fixed, mean_reversion_guess)
        lengths, tenors = len(self._cms_market.swap_lengths()), len(self._cms_market.swap_tenors())
        qassert.require(
            lengths == betas.shape[0],
            f"number of swap lengths ({lengths}) must be equal to number of guess rows ({betas.shape[0]})",
        )
        start = [self.beta_transform_inverse(float(b)) for b in betas.T.flat]
        reversion = mean_reversion_guess
        if is_mean_reversion_fixed:
            x = self._minimize(end_criteria, method, _BetaPerTenorAndLength(self, False, reversion), start)
        else:
            assert reversion is not None
            start.append(self.reversion_transform_inverse(reversion))
            x = self._minimize(end_criteria, method, _BetaPerTenorAndLength(self, True, None), start)
            reversion = self.reversion_transform_direct(float(x[-1]))
        result = np.array([self.beta_transform_direct(float(y)) for y in x[: lengths * tenors]], dtype=np.float64)
        self._keep_results()
        return _with_column(result.reshape(tenors, lengths).T, reversion)

    def compute_parametric(
        self,
        end_criteria: EndCriteria,
        method: OptimizationMethod,
        guess: Sequence[Sequence[float]] | Matrix,
        is_mean_reversion_fixed: bool,
        mean_reversion_guess: float | None = None,
    ) -> Matrix:
        """A curve of betas for each swap tenor (column), with the long beta, the short beta and the decay as rows.

        The result has one more column with the mean reversion, if there is one.

        # C++ parity: ``computeParametric`` (cmsmarketcalibration.cpp:468-570). Its objective function for a free
        # mean reversion does not expect the mean reversion among the parameters and refuses every guess, and so
        # does this one. With more than one swap tenor or other than three swap lengths C++ writes outside of its
        # arrays; the values that it writes inside of them are the ones used here.
        """
        parameters = self._checked_guess(guess, is_mean_reversion_fixed, mean_reversion_guess)
        qassert.require(
            parameters.shape[0] == 3,
            f"number of parameters (3) must be equal to number of guess rows ({parameters.shape[0]})",
        )
        start: list[float] = []
        for long, short, decay in parameters.T:
            start += [self.beta_transform_inverse(float(long)), self.beta_transform_inverse(float(short))]
            start.append(sqrt(float(decay)))
        reversion = mean_reversion_guess
        if not is_mean_reversion_fixed:
            assert reversion is not None
            start.append(self.reversion_transform_inverse(reversion))
        x = self._minimize(end_criteria, method, _BetaCurvePerTenor(self, not is_mean_reversion_fixed, reversion), start)
        result = [
            [self.beta_transform_direct(float(a)), self.beta_transform_direct(float(b)), float(c * c)]
            for a, b, c in x.reshape(-1, 3)
        ]
        self._keep_results()
        return _with_column(np.array(result, dtype=np.float64).T, reversion)

    def _checked_guess(
        self, guess: Sequence[Sequence[float]] | Matrix, is_mean_reversion_fixed: bool, reversion: float | None
    ) -> Matrix:
        qassert.require(
            is_mean_reversion_fixed or reversion is not None,
            "if mean reversion is not fixed, a guess must be provided",
        )
        values: Matrix = np.array(guess, dtype=np.float64)
        tenors = len(self._cms_market.swap_tenors())
        qassert.require(
            tenors == values.shape[1],
            f"number of swap tenors ({tenors}) must be equal to number of guess columns ({values.shape[1]})",
        )
        return values

    def _minimize(
        self,
        end_criteria: EndCriteria,
        method: OptimizationMethod,
        objective: _ObjectiveFunction,
        start: Sequence[float] | Array,
    ) -> Array:
        problem = Problem(objective, NoConstraint(), np.array(start, dtype=np.float64))
        self._end_criteria = method.minimize(problem, end_criteria)
        result = problem.current_value.copy()
        self._error = objective.value(result)
        return result

    def _keep_results(self) -> None:
        self._vol_cube.update_after_recalibration()
        self._sparse_parameters = self._vol_cube.sparse_xabr_parameters()
        self._dense_parameters = self._vol_cube.dense_xabr_parameters()
        self._market_table = self._cms_market.browse()


def _with_column(m: Matrix, value: float | None) -> Matrix:
    return m if value is None else np.column_stack((m, np.full(m.shape[0], value)))


class _ObjectiveFunction(CostFunction):
    """The errors of the CMS market as a function of transformed betas and mean reversion.

    # C++ parity: ``ObjectiveFunction`` and its five subclasses (cmsmarketcalibration.cpp:31-290), a pair for each
    # layout of the betas: with the mean reversion among the parameters (``free``), or with the given one. If that
    # is ``None``, the pricers keep theirs.
    """

    def __init__(self, calibration: CmsMarketCalibration, free: bool, mean_reversion: float | None) -> None:
        self._cube: SabrSwaptionVolatilityCube = calibration.volatility_cube
        self._market: CmsMarket = calibration.cms_market
        self._weights: Matrix = calibration.weights
        self._type: CalibrationType = calibration.calibration_type
        self._tenors: list[Period] = self._market.swap_tenors()
        self._lengths: list[Period] = self._market.swap_lengths()
        self._free: bool = free
        self._mean_reversion: float | None = (
            None
            if mean_reversion is None
            else calibration.reversion_transform_direct(calibration.reversion_transform_inverse(mean_reversion))
        )

    @abstractmethod
    def _recalibrate(self, x: Array) -> None:
        """Give the cube the betas of ``x``."""

    @abstractmethod
    def _index_of_mean_reversion(self) -> int: ...

    def _reprice(self, x: Array) -> None:
        self._recalibrate(x)
        reversion = self._mean_reversion
        if self._free:
            reversion = CmsMarketCalibration.reversion_transform_direct(float(x[self._index_of_mean_reversion()]))
        self._market.reprice(self._cube, reversion)

    def value(self, x: Array) -> float:
        self._reprice(x)
        if self._type == CalibrationType.OnSpread:
            return self._market.weighted_spread_error(self._weights)
        if self._type == CalibrationType.OnPrice:
            return self._market.weighted_spot_npv_error(self._weights)
        return self._market.weighted_fwd_npv_error(self._weights)

    def values(self, x: Array) -> Array:
        self._reprice(x)
        if self._type == CalibrationType.OnSpread:
            return self._market.weighted_spread_errors(self._weights)
        if self._type == CalibrationType.OnPrice:
            return self._market.weighted_spot_npv_errors(self._weights)
        return self._market.weighted_fwd_npv_errors(self._weights)


class _BetaPerTenor(_ObjectiveFunction):
    def _recalibrate(self, x: Array) -> None:
        for i, tenor in enumerate(self._tenors):
            self._cube.recalibration(CmsMarketCalibration.beta_transform_direct(float(x[i])), tenor)

    def _index_of_mean_reversion(self) -> int:
        return len(self._tenors)


class _BetaPerTenorAndLength(_ObjectiveFunction):
    def _recalibrate(self, x: Array) -> None:
        n = len(self._lengths)
        for i, tenor in enumerate(self._tenors):
            betas = [CmsMarketCalibration.beta_transform_direct(float(y)) for y in x[i * n : (i + 1) * n]]
            self._cube.recalibration_from_tenors(self._lengths, betas, tenor)

    def _index_of_mean_reversion(self) -> int:
        """Where C++ reads it: at the sum of the numbers of lengths and tenors.

        It is stored behind the betas, at the product. With more than two of either, C++ takes one of the last
        betas for the mean reversion, and the mean reversion does nothing. With only one of either it reads the
        number behind the parameters; this port then reads the mean reversion.
        """
        return min(len(self._lengths) + len(self._tenors), len(self._lengths) * len(self._tenors))


class _BetaCurvePerTenor(_ObjectiveFunction):
    def _recalibrate(self, x: Array) -> None:
        qassert.require(x.size == 3 * len(self._tenors), "bad calibration guess (3*nSwapTenors) != x.size()")
        times = [self._cube.time_from_reference(self._cube.option_date_from_tenor(p)) for p in self._lengths]
        for i, tenor in enumerate(self._tenors):
            long = CmsMarketCalibration.beta_transform_direct(float(x[3 * i]))
            short = CmsMarketCalibration.beta_transform_direct(float(x[3 * i + 1]))
            decay = float(x[3 * i + 2]) * float(x[3 * i + 2])
            betas = [long + (short - long) * exp(-decay * t) for t in times]
            self._cube.recalibration_from_tenors(self._lengths, betas, tenor)

    def _index_of_mean_reversion(self) -> int:
        return 3 * len(self._tenors)


__all__ = ["CalibrationType", "CmsMarketCalibration"]
