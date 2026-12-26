"""The case that C++ QuantLib v1.44.1 added to the tests of its swaptions.

# C++ parity: test-suite/swaption.cpp:1199-1221.
"""

from __future__ import annotations

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.indexes.swap.euribor_swap_isda_fix_a import EuriborSwapIsdaFixA
from pquantlib.instruments.make_swaption import MakeSwaption
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit


def test_make_swaption_fixing_date_nominal() -> None:
    today = Date.from_ymd(9, Month.October, 2015)
    ObservableSettings().evaluation_date = today
    curve = FlatForward.from_rate(today, 0.05, Actual365Fixed())
    swap_index = EuriborSwapIsdaFixA(Period(5, TimeUnit.Years), curve)
    fixing_date = swap_index.fixing_calendar().advance(today, 1, TimeUnit.Years)

    swaption = MakeSwaption.from_fixing_date(swap_index, fixing_date, 0.05).build()
    assert swaption.underlying_swap().nominal() == 1.0

    with_nominal = MakeSwaption.from_fixing_date(swap_index, fixing_date, 0.05).with_nominal(1234.0).build()
    assert with_nominal.underlying_swap().nominal() == 1234.0
