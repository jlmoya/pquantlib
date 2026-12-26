"""HullWhite calibrated to swaptions that JamshidianSwaptionEngine prices, with all the digits of C++.

Reference: ``migration-harness/cpp/probes/java/models/shortrate/hull_white_calibration_probe.cpp``.
"""

from __future__ import annotations

from typing import Any

import pytest

from pquantlib.cashflows.ibor_coupon import IborCoupon
from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.thirty_360 import Convention, Thirty360
from pquantlib.indexes.ibor.euribor import Euribor6M
from pquantlib.indexes.ibor_index import IborIndex
from pquantlib.math.optimization.end_criteria import EndCriteria
from pquantlib.math.optimization.levenberg_marquardt import LevenbergMarquardt
from pquantlib.models.shortrate.onefactor.hull_white import HullWhite
from pquantlib.models.swaption_helper import SwaptionHelper
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.pricingengines.swaption.jamshidian_swaption_engine import JamshidianSwaptionEngine
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing.reference_reader import load
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit
from tests.outcomes import check

_CASES: list[dict[str, Any]] = load("java/models/shortrate/hull/white/calibration")["cases"]


@pytest.mark.parametrize("case", _CASES, ids=[c["name"] for c in _CASES])
def test_calibration(case: dict[str, Any]) -> None:
    inputs = case["inputs"]
    ObservableSettings().evaluation_date = Date.from_ymd(15, Month.February, 2002)
    if inputs["at par"]:
        IborCoupon.Settings().create_at_par_coupons()
    else:
        IborCoupon.Settings().create_indexed_coupons()
    curve = FlatForward(Date.from_ymd(19, Month.February, 2002), 0.04875825, Actual365Fixed())
    fixed_reversion = inputs["fixed reversion"]
    model = HullWhite(curve, 0.05, 0.01) if fixed_reversion else HullWhite(curve)
    index: IborIndex = Euribor6M(curve)
    if inputs["no delay"]:
        index = IborIndex(
            index.family_name(), index.tenor(), 0, index.currency(), index.fixing_calendar(),
            index.business_day_convention(), index.end_of_month(), index.day_counter(), curve,
        )
    engine = JamshidianSwaptionEngine(model)
    helpers: list[SwaptionHelper] = []
    for i, volatility in enumerate([0.1148, 0.1108, 0.1070, 0.1021, 0.1000]):
        helper = SwaptionHelper(
            Period(i + 1, TimeUnit.Years), Period(5 - i, TimeUnit.Years), SimpleQuote(volatility), index,
            Period(1, TimeUnit.Years), Thirty360(Convention.BondBasis), Actual360(), curve,
        )
        helper.set_pricing_engine(engine)
        helpers.append(helper)
    if fixed_reversion:
        model.calibrate(
            helpers, LevenbergMarquardt(), EndCriteria(1000, 500, 1e-8, 1e-8, 1e-8),
            fix_parameters=HullWhite.fixed_reversion(),
        )
    else:
        model.calibrate(helpers, LevenbergMarquardt(1.0e-8, 1.0e-8, 1.0e-8), EndCriteria(10000, 100, 1e-6, 1e-8, 1e-8))
    actual = {
        "parameters": list(model.params()),
        "value": model.value(model.params(), helpers),
        "market values": [h.market_value() for h in helpers],
        "model values": [h.model_value() for h in helpers],
        "errors": [h.calibration_error() for h in helpers],
        "end criteria": int(model.end_criteria),
        "evaluations": model.function_evaluation,
    }
    check(actual, case["expected"])
