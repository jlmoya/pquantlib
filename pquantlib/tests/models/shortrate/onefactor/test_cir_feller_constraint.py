"""The Feller constraint of the Cox-Ingersoll-Ross models and calibrations with and without it against C++."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.thirty_360 import Convention, Thirty360
from pquantlib.exceptions import LibraryException
from pquantlib.indexes.ibor.euribor import Euribor6M
from pquantlib.math.optimization.end_criteria import EndCriteria
from pquantlib.math.optimization.levenberg_marquardt import LevenbergMarquardt
from pquantlib.models.shortrate.onefactor.cox_ingersoll_ross import CoxIngersollRoss
from pquantlib.models.shortrate.onefactor.extended_cox_ingersoll_ross import ExtendedCoxIngersollRoss
from pquantlib.models.swaption_helper import SwaptionHelper
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.pricingengines.swaption.jamshidian_swaption_engine import JamshidianSwaptionEngine
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing.reference_reader import load
from pquantlib.testing.tolerance import tight
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

_CASES: dict[str, dict[str, Any]] = {
    c["name"]: c for c in load("java/model/shortrate/cir/feller/constraint")["cases"]
}
_TODAY = Date.from_ymd(15, Month.February, 2027)
_SETTLEMENT = Date.from_ymd(19, Month.February, 2027)


def _curve() -> FlatForward:
    ObservableSettings().evaluation_date = _TODAY
    return FlatForward.from_rate(_SETTLEMENT, 0.04875825, Actual365Fixed())


def _accepted(model: CoxIngersollRoss, trials: list[list[float]]) -> list[bool]:
    return [model.constraint.test(np.array(t)) for t in trials]


@pytest.mark.parametrize("name", [n for n in _CASES if n.startswith("constructor/")])
def test_constructor(name: str) -> None:
    p, expected = _CASES[name]["inputs"], _CASES[name]["expected"]
    if name == "constructor/no_arguments":
        model = CoxIngersollRoss()
        assert list(model.params()) == expected["params"]
        assert _accepted(model, p["trials"]) == expected["accepted"]
        return
    flag = {} if p["flag"] == "default" else {"with_feller_constraint": p["flag"] == "true"}

    def build() -> CoxIngersollRoss:
        if p["extended"]:
            return ExtendedCoxIngersollRoss(_curve(), p["theta"], p["k"], p["sigma"], p["r0"], **flag)
        return CoxIngersollRoss(p["r0"], p["theta"], p["k"], p["sigma"], **flag)

    if expected["error"]:
        with pytest.raises(LibraryException) as e:
            build()
        # C++ prints the number without a decimal point
        assert str(e.value).replace("0.0:", "0:").replace("1.0:", "1:") == expected["error"]
    else:
        assert _accepted(build(), p["trials"]) == expected["accepted"]


@pytest.mark.parametrize("name", [n for n in _CASES if n.startswith("calibration/")])
def test_calibration(name: str) -> None:
    p, expected = _CASES[name]["inputs"], _CASES[name]["expected"]
    curve = _curve()
    years = TimeUnit.Years
    index = Euribor6M(curve)
    model = CoxIngersollRoss(0.05, 0.05, 0.1, 0.05, p["feller"])
    engine = JamshidianSwaptionEngine(model, curve)
    helpers: list[SwaptionHelper] = []
    for start in range(1, 6):
        helper = SwaptionHelper(
            Period(start, years), Period(6 - start, years), SimpleQuote(p["vol"] * (1.0 - 0.03 * start)), index,
            Period(1, years), Thirty360(Convention.BondBasis), Actual360(), curve,
        )
        helper.set_pricing_engine(engine)
        helpers.append(helper)
    for helper, value in zip(helpers, expected["start_values"], strict=True):
        tight(helper.model_value(), value)

    model.calibrate(
        helpers,
        LevenbergMarquardt(1.0e-6, 1.0e-13, 1.0e-13),
        EndCriteria(10000, 100, 1e-13, 1e-15, 1e-13),
        fix_parameters=[False, True, False, True],
    )
    assert int(model.end_criteria) == expected["end_criteria"]
    for actual, value in zip(model.params(), expected["params"], strict=True):
        tight(float(actual), value)
    for helper, value in zip(helpers, expected["values"], strict=True):
        tight(helper.model_value(), value)
    tight(model.value(model.params(), helpers), expected["error"])
