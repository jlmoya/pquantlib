"""CmsMarketCalibration — calibrate a swaption-vol cube to CMS market quotes.

# C++ parity: ql/termstructures/volatility/swaption/cmsmarketcalibration.{hpp,cpp}
# (v1.43).

C++ moves the betas of a :class:`SabrSwaptionVolatilityCube` and the mean
reversion of the pricers until the CMS spreads of a :class:`CmsMarket` match
their quotes. Every step recalibrates the cube and reprices the market.

This port has the four parameter transformations and the run of the optimizer.
It does not have the errors to minimize, because :class:`CmsMarket` cannot
reprice: the caller passes them to :meth:`CmsMarketCalibration.compute` as a
function of the parameters. The three C++ layouts of the parameters (one beta
per swap tenor, one per swap tenor and length, ``computeParametric``) and the
matrices with the calibrated parameters are missing for the same reason.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from enum import IntEnum

import numpy as np

from pquantlib import qassert
from pquantlib.math.array import Array
from pquantlib.math.optimization.constraint import NoConstraint
from pquantlib.math.optimization.cost_function import SimpleCostFunction
from pquantlib.math.optimization.end_criteria import EndCriteria, Type
from pquantlib.math.optimization.optimization_method import OptimizationMethod
from pquantlib.math.optimization.problem import Problem
from pquantlib.pricingengines._ieee_arithmetic import exp, log, sqrt
from pquantlib.termstructures.volatility.swaption.cms_market import CmsMarket
from pquantlib.termstructures.volatility.swaption.swaption_volatility_cube import (
    SwaptionVolatilityCube,
)


class CalibrationType(IntEnum):
    """Which CMS-market residual slice to minimise.

    # C++ parity: ``CmsMarketCalibration::CalibrationType`` enum
    # (cmsmarketcalibration.hpp:41).
    """

    OnSpread = 0
    OnPrice = 1
    OnForwardCmsPrice = 2


class CmsMarketCalibration:
    """Calibrate a swaption vol cube to CMS market quotes.

    Args:
        volatility_cube: a :class:`SwaptionVolatilityCube` whose SABR
            parameters will be calibrated (currently held opaquely by
            the loop; the callable ``residual_fn`` handed to
            :meth:`compute` is the only state-mutator).
        cms_market: the :class:`CmsMarket` providing reference bid/ask
            spreads.
        weights: a 2-D weighting matrix
            (``(n_swap_lengths, n_swap_indexes)``).
        calibration_type: :class:`CalibrationType` selecting the residual
            slice (``OnSpread`` / ``OnPrice`` / ``OnForwardCmsPrice``).

    # C++ parity: ``CmsMarketCalibration``
    # (cmsmarketcalibration.hpp:43-94).
    """

    def __init__(
        self,
        volatility_cube: SwaptionVolatilityCube,
        cms_market: CmsMarket,
        weights: Sequence[Sequence[float]],
        calibration_type: CalibrationType = CalibrationType.OnSpread,
    ) -> None:
        qassert.require(
            len(weights) == cms_market.n_exercise,
            f"CmsMarketCalibration: weights outer ({len(weights)}) "
            f"must match cms_market.n_exercise ({cms_market.n_exercise})",
        )
        for i, row in enumerate(weights):
            qassert.require(
                len(row) == cms_market.n_swap_indexes,
                f"CmsMarketCalibration: weights row {i} length "
                f"({len(row)}) must match cms_market.n_swap_indexes "
                f"({cms_market.n_swap_indexes})",
            )
        self._vol_cube: SwaptionVolatilityCube = volatility_cube
        self._cms_market: CmsMarket = cms_market
        self._weights: np.ndarray = np.asarray(weights, dtype=np.float64)
        self._calibration_type: CalibrationType = calibration_type
        self._error: float = float("nan")
        self._end_criteria: Type = Type.None_

    # --- inspectors -------------------------------------------------------

    @property
    def volatility_cube(self) -> SwaptionVolatilityCube:
        return self._vol_cube

    @property
    def cms_market(self) -> CmsMarket:
        return self._cms_market

    @property
    def weights(self) -> np.ndarray:
        return self._weights.copy()

    @property
    def calibration_type(self) -> CalibrationType:
        return self._calibration_type

    @property
    def error(self) -> float:
        """The root mean square of the errors after :meth:`compute`."""
        return self._error

    @property
    def end_criteria(self) -> Type:
        """Why the optimizer stopped."""
        return self._end_criteria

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

    # --- compute (calibration loop) ---------------------------------------

    def compute(
        self,
        end_criteria: EndCriteria,
        method: OptimizationMethod,
        guess: Sequence[float],
        residual_fn: Callable[[Array], Array],
    ) -> Array:
        """Minimize ``residual_fn`` and keep the error and the reason to stop.

        Args:
            end_criteria: when to stop.
            method: the optimizer, in C++ usually a Levenberg-Marquardt.
            guess: the start, in the parameters of the optimizer (C++ takes the
                betas and the mean reversion and transforms them).
            residual_fn: installs the parameters in the cube and gives the
                weighted errors of the CMS market.

        Returns:
            the solution, in the parameters of the optimizer.

        # C++ parity: the common part of the ``compute`` overloads,
        # cmsmarketcalibration.cpp:331-500.
        """
        qassert.require(len(guess) > 0, "CmsMarketCalibration.compute: empty guess")
        cost_function = SimpleCostFunction(residual_fn)
        problem = Problem(cost_function, NoConstraint(), np.array(guess, dtype=np.float64))
        self._end_criteria = method.minimize(problem, end_criteria)
        result = problem.current_value.copy()
        self._error = cost_function.value(result)
        return result


__all__ = ["CalibrationType", "CmsMarketCalibration"]
