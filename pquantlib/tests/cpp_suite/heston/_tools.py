"""What the cases of this area repeat: the DAX market of A. Sepp and short names for processes and prices."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exercise import EuropeanExercise
from pquantlib.instruments.vanilla_option import VanillaOption
from pquantlib.models.calibration_helper import CalibrationErrorType
from pquantlib.models.equity.heston_model import HestonModel
from pquantlib.models.equity.heston_model_helper import HestonModelHelper
from pquantlib.payoffs import OptionType, PlainVanillaPayoff
from pquantlib.pricingengines.pricing_engine import PricingEngine
from pquantlib.processes.heston_process import Discretization, HestonProcess
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.yield_.zero_curve import ZeroCurve
from pquantlib.termstructures.yield_term_structure import YieldTermStructure
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date

from ..basics._tools import evaluation_date, weeks
from ..utilities import flat_rate

# fmt: off
_VOLATILITIES: Final = (
    0.6625, 0.4875, 0.4204, 0.3667, 0.3431, 0.3267, 0.3121, 0.3121,
    0.6007, 0.4543, 0.3967, 0.3511, 0.3279, 0.3154, 0.2984, 0.2921,
    0.5084, 0.4221, 0.3718, 0.3327, 0.3155, 0.3027, 0.2919, 0.2889,
    0.4541, 0.3869, 0.3492, 0.3149, 0.2963, 0.2926, 0.2819, 0.2800,
    0.4060, 0.3607, 0.3330, 0.2999, 0.2887, 0.2811, 0.2751, 0.2775,
    0.3726, 0.3396, 0.3108, 0.2781, 0.2788, 0.2722, 0.2661, 0.2686,
    0.3550, 0.3277, 0.3012, 0.2781, 0.2781, 0.2661, 0.2661, 0.2681,
    0.3428, 0.3209, 0.2958, 0.2740, 0.2688, 0.2627, 0.2580, 0.2620,
    0.3302, 0.3062, 0.2799, 0.2631, 0.2573, 0.2533, 0.2504, 0.2544,
    0.3343, 0.2959, 0.2705, 0.2540, 0.2504, 0.2464, 0.2448, 0.2462,
    0.3460, 0.2845, 0.2624, 0.2463, 0.2425, 0.2385, 0.2373, 0.2422,
    0.3857, 0.2860, 0.2578, 0.2399, 0.2357, 0.2327, 0.2312, 0.2351,
    0.3976, 0.2860, 0.2607, 0.2356, 0.2297, 0.2268, 0.2241, 0.2320,
)
_STRIKES: Final = (3400, 3600, 3800, 4000, 4200, 4400, 4500, 4600, 4800, 5000, 5200, 5400, 5600)
# fmt: on
_DAYS: Final = (13, 41, 75, 165, 256, 345, 524, 703)
_RATES: Final = (0.0357, 0.0349, 0.0341, 0.0355, 0.0359, 0.0368, 0.0386, 0.0401)


@dataclass(frozen=True)
class DaxMarket:
    s0: SimpleQuote
    risk_free_ts: YieldTermStructure
    dividend_ts: YieldTermStructure
    options: list[HestonModelHelper]

    def set_pricing_engine(self, engine: PricingEngine) -> None:
        for option in self.options:
            option.set_pricing_engine(engine)

    def squared_errors(self) -> float:
        """The sum of the squares of the calibration errors in percent."""
        sse = 0.0
        for option in self.options:
            diff = option.calibration_error() * 100.0
            sse += diff * diff
        return sse


def dax_market() -> DaxMarket:
    """The example of A. Sepp, "Pricing European-Style Options under Jump Diffusion Processes with Stochstic
    Volatility: Applications of Fourier Transform", http://math.ut.ee/~spartak/papers/stochjumpvols.pdf.
    """
    settlement_date = evaluation_date()
    day_counter = Actual365Fixed()
    risk_free_ts = ZeroCurve(
        [settlement_date, *(settlement_date + t for t in _DAYS)], [0.0357, *_RATES], day_counter
    )
    dividend_ts = flat_rate(0.0, day_counter, settlement_date)
    s0 = SimpleQuote(4468.17)
    options = [
        HestonModelHelper(
            # rounded to weeks
            maturity=weeks(int((t + 3) / 7.0)),
            calendar=TARGET(),
            s0=s0,
            strike_price=float(strike),
            volatility=SimpleQuote(_VOLATILITIES[s * len(_DAYS) + m]),
            risk_free_rate=risk_free_ts,
            dividend_yield=dividend_ts,
            calibration_error_type=CalibrationErrorType.ImpliedVolError,
        )
        for s, strike in enumerate(_STRIKES)
        for m, t in enumerate(_DAYS)
    ]
    return DaxMarket(s0, risk_free_ts, dividend_ts, options)


def heston_process(
    risk_free_ts: YieldTermStructure,
    dividend_ts: YieldTermStructure,
    s0: float,
    parameters: Sequence[float],
    discretization: Discretization = Discretization.QuadraticExponentialMartingale,
) -> HestonProcess:
    """``parameters`` are v0, kappa, theta, sigma and rho, in the order of C++'s constructor."""
    v0, kappa, theta, sigma, rho = parameters
    return HestonProcess(
        risk_free_rate=risk_free_ts,
        dividend_yield=dividend_ts,
        s0=SimpleQuote(s0),
        v0=v0,
        kappa=kappa,
        theta=theta,
        sigma=sigma,
        rho=rho,
        discretization=discretization,
    )


def heston_model(
    risk_free_ts: YieldTermStructure, dividend_ts: YieldTermStructure, s0: float, parameters: Sequence[float]
) -> HestonModel:
    return HestonModel(heston_process(risk_free_ts, dividend_ts, s0, parameters))


def european(option_type: OptionType, strike: float, maturity: Date) -> VanillaOption:
    return VanillaOption(PlainVanillaPayoff(option_type, strike), EuropeanExercise(maturity))


def value(option: VanillaOption, engine: PricingEngine) -> float:
    option.set_pricing_engine(engine)
    return option.npv()
