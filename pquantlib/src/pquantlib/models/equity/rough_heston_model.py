"""RoughHestonModel — Heston model with a variance as rough as fractional Brownian motion.

# C++ parity: ql/models/equity/roughhestonmodel.{hpp,cpp} (v1.44.1).
"""

from __future__ import annotations

from pquantlib.math.optimization.constraint import BoundaryConstraint, PositiveConstraint
from pquantlib.models.model import CalibratedModel
from pquantlib.models.parameter import ConstantParameter
from pquantlib.processes.heston_process import HestonProcess


class RoughHestonModel(CalibratedModel):
    """The rough Heston model.

    # C++ parity: ``class RoughHestonModel : public CalibratedModel`` (roughhestonmodel.hpp:43-66).

    The parameters are theta, kappa, sigma, rho, v0 and the Hurst exponent, in this order. The Hurst exponent is in
    ``[0, 0.5]``, and 0.5 is the model of Heston. The process has no exponent, so it does not describe the paths of the model.
    See O. El Euch and M. Rosenbaum, The characteristic function of rough Heston models, Mathematical Finance 29(1),
    3-38 (2019), and J. Gatheral, T. Jaisson and M. Rosenbaum, Volatility is rough, Quantitative Finance 18(6), 933-949
    (2018).
    """

    __slots__ = ("_process",)

    def __init__(self, process: HestonProcess, hurst: float) -> None:
        super().__init__(6)
        self._process: HestonProcess = process
        self._arguments[0] = ConstantParameter(process.theta, PositiveConstraint())
        self._arguments[1] = ConstantParameter(process.kappa, PositiveConstraint())
        self._arguments[2] = ConstantParameter(process.sigma, PositiveConstraint())
        self._arguments[3] = ConstantParameter(process.rho, BoundaryConstraint(-1.0, 1.0))
        self._arguments[4] = ConstantParameter(process.v0, PositiveConstraint())
        self._arguments[5] = ConstantParameter(hurst, BoundaryConstraint(0.0, 0.5))

        process.risk_free_rate().register_with(self)
        if process.has_dividend_yield():
            process.dividend_yield().register_with(self)
        process.s0().register_with(self)

    def theta(self) -> float:
        """The level to which the variance returns."""
        return self._arguments[0](0.0)

    def kappa(self) -> float:
        """The speed at which the variance returns to its level."""
        return self._arguments[1](0.0)

    def sigma(self) -> float:
        """The volatility of the volatility."""
        return self._arguments[2](0.0)

    def rho(self) -> float:
        """The correlation of the asset and its variance."""
        return self._arguments[3](0.0)

    def v0(self) -> float:
        """The variance today."""
        return self._arguments[4](0.0)

    def hurst(self) -> float:
        """The Hurst exponent of the variance."""
        return self._arguments[5](0.0)

    def process(self) -> HestonProcess:
        """A Heston process with the curves, the spot and all parameters but the Hurst exponent."""
        return self._process

    def generate_arguments(self) -> None:
        """# C++ parity: ``RoughHestonModel::generateArguments`` (roughhestonmodel.cpp:39-45)."""
        process = self._process
        self._process = HestonProcess(
            risk_free_rate=process.risk_free_rate(),
            dividend_yield=process.dividend_yield() if process.has_dividend_yield() else None,
            s0=process.s0(),
            v0=self.v0(),
            kappa=self.kappa(),
            theta=self.theta(),
            sigma=self.sigma(),
            rho=self.rho(),
        )


__all__ = ["RoughHestonModel"]
