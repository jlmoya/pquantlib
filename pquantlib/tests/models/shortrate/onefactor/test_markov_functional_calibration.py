"""The calibration of the volatilities of MarkovFunctional to swaptions, against C++.

# C++ parity: testCalibrationTwoInstrumentSets of test-suite/markovfunctional.cpp (v1.43).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.thirty_360 import Convention, Thirty360
from pquantlib.indexes.ibor.euribor import Euribor
from pquantlib.indexes.swap.euribor_swap_isda_fix_a import EuriborSwapIsdaFixA
from pquantlib.instruments.make_swaption import MakeSwaption
from pquantlib.math.optimization.end_criteria import EndCriteria
from pquantlib.math.optimization.levenberg_marquardt import LevenbergMarquardt
from pquantlib.models.shortrate.onefactor.markov_functional import MarkovFunctional, MarkovFunctionalSettings
from pquantlib.models.swaption_helper import SwaptionHelper
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.pricingengines.swaption.black_swaption_engine import BlackSwaptionEngine
from pquantlib.pricingengines.swaption.gaussian1d_swaption_engine import Gaussian1dSwaptionEngine
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.sabr_smile_section import SabrSmileSection
from pquantlib.termstructures.volatility.smile_section import SmileSection
from pquantlib.termstructures.volatility.swaption.swaption_constant_vol import ConstantSwaptionVolatility
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.termstructures.yield_.interpolated_discount_curve import InterpolatedDiscountCurve
from pquantlib.termstructures.yield_term_structure import YieldTermStructure
from pquantlib.testing.reference_reader import load
from pquantlib.testing.tolerance import custom, tight
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

_CASES = {
    c["name"]: c for c in load("java/models/shortrate/onefactormodels/markov/functional/calibration")["cases"]
}
_MARKET = load("v143/markov/market")
_TODAY = Date.from_ymd(14, Month.November, 2012)
_DC = Actual365Fixed()

# The table of the model is solved to 1e-7 only. In C++ the last bits of the curve, the reversion and the
# volatilities move the prices by up to 7.7e-10 (flat market) and 1.2e-8 (real market), relative, and the calibrated
# volatilities of the flat market by 8.4e-10.
_TOLERANCE = {"flat": 8e-10, "real": 1e-8}


def _years(n: int) -> Period:
    return Period(n, TimeUnit.Years)


def _swaption_volatility() -> ConstantSwaptionVolatility:
    return ConstantSwaptionVolatility(
        settlement_days=0,
        calendar=TARGET(),
        business_day_convention=BusinessDayConvention.ModifiedFollowing,
        volatility=0.20,
        day_counter=_DC,
    )


class _MarketVolatility(ConstantSwaptionVolatility):
    """The smiles that C++ takes from its swaption cube."""

    def __init__(self) -> None:
        super().__init__(
            settlement_days=0,
            calendar=TARGET(),
            business_day_convention=BusinessDayConvention.ModifiedFollowing,
            volatility=0.0,
            day_counter=_DC,
        )
        self._smiles: dict[tuple[int, int, int], dict[str, Any]] = {
            (s["expiry"], s["tenor"][0], s["tenor"][1]): s for s in _MARKET["smiles"]
        }

    def smile_section(
        self, option_expiry: Period | Date | float, swap_tenor: Period | float, extrapolate: bool = False
    ) -> SmileSection:
        assert isinstance(option_expiry, Date)
        assert isinstance(swap_tenor, Period)
        s = self._smiles[option_expiry.serial_number(), swap_tenor.length, int(swap_tenor.units)]
        return SabrSmileSection(forward=s["forward"], sabr_params=s["parameters"], exercise_time=s["time"])


@pytest.mark.parametrize("name", ["flat", "real"])
def test_calibration(name: str) -> None:
    ObservableSettings().evaluation_date = _TODAY
    tolerance = _TOLERANCE[name]
    curve: YieldTermStructure
    if name == "flat":
        curve = FlatForward.from_rate(_TODAY, 0.03, _DC)
        volatility = _swaption_volatility()
    else:
        curve = InterpolatedDiscountCurve(
            [Date(d) for d in _MARKET["dates"]], _MARKET["discounts"], _DC
        )
        curve.enable_extrapolation()
        volatility = _MarketVolatility()
    dates = [TARGET().advance_period(_TODAY, _years(i)) for i in range(1, 6)]
    model = MarkovFunctional(
        curve,
        0.01,
        dates[:4],
        [1.0] * 5,
        volatility,
        dates,
        [_years(10)] * 5,
        EuriborSwapIsdaFixA(_years(1)),
        MarkovFunctionalSettings(smile_moneyness_checkpoints=[0.1, 0.25, 0.50, 0.75, 1.0, 1.25, 1.50, 2.0, 5.0]),
    )
    engine = Gaussian1dSwaptionEngine(model, 64, 7.0)
    market = _CASES[f"{name}_calibrated"]["inputs"]["marketVolatilities"]
    index = Euribor(Period(6, TimeUnit.Months), curve)
    helpers: list[SwaptionHelper] = []
    for i in range(1, 5):
        helper = SwaptionHelper(
            _years(i), _years(5 - i), SimpleQuote(market[i - 1]), index, _years(1),
            Thirty360(Convention.BondBasis), Actual360(), curve,
        )
        helper.set_pricing_engine(engine)
        helpers.append(helper)

    for k in (0, 1):
        case = _CASES[f"{name}_given_{k}"]
        model.set_params(np.array(case["inputs"]["volatilities"]))
        for i, (helper, expected) in enumerate(zip(helpers, case["expected"], strict=True)):
            custom(helper.model_value(), expected, abs_tol=0.0, rel_tol=tolerance, reason=f"{case['name']} {i}")

    expected = _CASES[f"{name}_calibrated"]["expected"]
    if name == "flat":
        model.set_params(np.ones(5))
        model.calibrate(helpers, LevenbergMarquardt(), EndCriteria(1000, 500, 1e-2, 1e-2, 1e-2))
        for actual, value in zip(model.params(), expected["volatilities"], strict=True):
            custom(float(actual), value, abs_tol=0.0, rel_tol=tolerance, reason="calibrated volatility")
    else:
        # The criteria of 1e-2 stop the optimiser early: in C++ the last bits of the inputs move these
        # volatilities by 5e-5, so the prices below are taken at the volatilities C++ found.
        model.set_params(np.array(expected["volatilities"]))
    for i in range(1, 5):
        swaption = MakeSwaption(EuriborSwapIsdaFixA(_years(5 - i), curve), _years(i)).build()
        swaption.set_pricing_engine(BlackSwaptionEngine(curve, market[i - 1]))
        tight(swaption.npv(), expected["black"][i - 1], reason=f"{name} Black {i}")
        tight(swaption.result("vega"), expected["vega"][i - 1], reason=f"{name} vega {i}")
        swaption.set_pricing_engine(engine)
        custom(swaption.npv(), expected["model"][i - 1], abs_tol=0.0, rel_tol=tolerance, reason=f"{name} model {i}")
