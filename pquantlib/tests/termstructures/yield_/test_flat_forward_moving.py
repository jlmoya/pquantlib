"""A FlatForward that starts a number of business days after the evaluation date.

C++ probe: migration-harness/cpp/probes/v143_ts_movingflatforward/probe.cpp.
"""

from __future__ import annotations

import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing import tolerance
from pquantlib.testing.reference_reader import load
from pquantlib.time.calendar import EmptyCalendar
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.compounding import Compounding
from pquantlib.time.date import Date
from pquantlib.time.frequency import Frequency
from pquantlib.time.month import Month

_STEPS = load("v143/ts/movingflatforward")["steps"]


class _Flag:
    def __init__(self) -> None:
        self.up = False

    def update(self) -> None:
        self.up = True


def test_curve_follows_the_evaluation_date_and_its_rate() -> None:
    settings = ObservableSettings()
    curve: FlatForward | None = None
    rate = SimpleQuote(0.03)
    flag = _Flag()
    fixed = Date.from_ymd(1, Month.July, 2026)
    for step in _STEPS:
        days = step["settlement_days"]
        if step["step"] == "new":
            settings.evaluation_date = Date(step["evaluation_date"])
            rate = SimpleQuote(0.03)
            curve = FlatForward(
                None,
                rate,
                Actual365Fixed(),
                Compounding.Compounded,
                Frequency.Semiannual,
                settlement_days=days,
                calendar=TARGET(),
            )
            flag = _Flag()
            curve.register_with(flag)
        elif step["step"] == "evaluation_date":
            settings.evaluation_date = Date(step["evaluation_date"])
        elif step["step"] == "rate":
            rate.set_value(rate.value() + 0.001)
        else:
            curve = FlatForward.from_rate(None, 0.025, Actual365Fixed(), settlement_days=days, calendar=TARGET())
        assert curve is not None
        assert flag.up is step["notified"]
        assert curve.reference_date().serial_number() == step["reference_date"]
        assert curve.settlement_days() == days
        tolerance.tight(curve.discount(2.0), step["discount_2y"])
        tolerance.tight(curve.discount(fixed), step["discount_fixed_date"])
        zero = curve.zero_rate(fixed, Compounding.Continuous, Frequency.NoFrequency)
        tolerance.tight(zero.rate(), step["zero_rate"])
        flag.up = False
    assert len(_STEPS) == 36


def test_rejected_curve_releases_evaluation_date() -> None:
    expected = load("v143/ts/movingflatforward")["rejected"]
    settings = ObservableSettings()
    today = Date.from_ymd(16, Month.September, 2015)
    settings.evaluation_date = today

    def curves() -> list[FlatForward]:
        return [o for o in settings.observers() if isinstance(o, FlatForward)]

    before = curves()
    with pytest.raises(LibraryException) as caught:
        FlatForward(None, 0.03, Actual365Fixed(), settlement_days=2, calendar=EmptyCalendar())
    subscriptions = len(curves()) - len(before)
    settings.evaluation_date = today + 1
    # Keep the traceback alive through the date move.
    assert {
        "error": str(caught.value),
        "subscriptions": subscriptions,
        "after_move": len(curves()) - len(before),
    } == expected
