"""``G2.swaption`` with the arguments of a swaption.

Reference: ``migration-harness/cpp/probes/java/models/shortrate/g2_swaption_probe.cpp``.
"""

from __future__ import annotations

from typing import Any

import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.thirty_360 import Convention, Thirty360
from pquantlib.exceptions import LibraryException
from pquantlib.exercise import EuropeanExercise
from pquantlib.indexes.ibor.euribor import Euribor
from pquantlib.instruments.swap import SwapType
from pquantlib.instruments.swaption import Swaption, SwaptionArguments
from pquantlib.instruments.vanilla_swap import VanillaSwap
from pquantlib.models.shortrate.twofactor.g2 import G2
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.pricingengines.swaption.g2_swaption_engine import G2SwaptionEngine
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing import tolerance
from pquantlib.testing.reference_reader import load
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import Schedule
from pquantlib.time.time_unit import TimeUnit

_CASES: dict[str, Any] = {c["name"]: c for c in load("java/models/shortrate/g2/swaption")["cases"]}
_TODAY = Date.from_ymd(16, Month.September, 2015)
_SWAPS = {
    "payer": (SwapType.Payer, 100.0),
    "receiver": (SwapType.Receiver, 1000.0),
    "another rate": (SwapType.Payer, 100.0),
    "no single nominal": (SwapType.Payer, 100.0),
}


@pytest.mark.parametrize("name", list(_CASES))
def test_matches_cpp(name: str) -> None:
    ObservableSettings().evaluation_date = _TODAY
    curve = FlatForward.from_rate(_TODAY, 0.03, Actual365Fixed())
    index = Euribor(Period(6, TimeUnit.Months), curve)
    model = G2(curve, 0.05, 0.01, 0.07, 0.012, -0.6)
    start, end = Date.from_ymd(20, Month.September, 2016), Date.from_ymd(20, Month.September, 2021)
    convention = BusinessDayConvention.ModifiedFollowing
    fixed, floating = (
        Schedule.from_rule(start, end, tenor, TARGET(), convention, convention, DateGeneration.Forward, False)
        for tenor in (Period(1, TimeUnit.Years), Period(6, TimeUnit.Months))
    )
    swap_type, nominal = _SWAPS[name]
    swap = VanillaSwap(
        swap_type, nominal, fixed, 0.03, Thirty360(Convention.BondBasis), floating, index, 0.0, index.day_counter()
    )
    swaption = Swaption(swap, EuropeanExercise(Date.from_ymd(16, Month.September, 2016)))
    arguments = SwaptionArguments()
    swaption.setup_arguments(arguments)
    rate, range_, intervals = (_CASES[name]["inputs"][k] for k in ("rate", "range", "intervals"))
    expected = _CASES[name]["expected"]
    if isinstance(expected, str):
        arguments.nominal = None
        with pytest.raises(LibraryException) as e:
            model.swaption(arguments, rate, range_, intervals)
        assert str(e.value) == expected
        return
    tolerance.tight(model.swaption(arguments, rate, range_, intervals), expected[0])
    swaption.set_pricing_engine(G2SwaptionEngine(model, range_, intervals))
    tolerance.tight(swaption.npv(), expected[1])
