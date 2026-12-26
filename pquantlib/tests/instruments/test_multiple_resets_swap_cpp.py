"""Cases of the C++ test suite for multiple-resets swaps.

# C++ parity: test-suite/multipleresetsswap.cpp (v1.44.1).
"""

from __future__ import annotations

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.indexes.ibor.euribor import Euribor3M
from pquantlib.instruments.make_multiple_resets_swap import MakeMultipleResetsSwap
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit


def test_maturity_on_holiday() -> None:
    today = Date.from_ymd(15, Month.January, 2024)
    ObservableSettings().evaluation_date = today
    euribor3m = Euribor3M(FlatForward.from_rate(today, 0.05, Actual365Fixed()))
    euribor3m.add_fixing(Date.from_ymd(11, Month.January, 2024), 0.05)
    # four years later is a Saturday
    tenor = Period(4, TimeUnit.Years)

    swap = MakeMultipleResetsSwap(tenor, euribor3m, 2).with_fixed_rate(0.05).with_settlement_days(0).build()
    assert len(swap.floating_leg()) == 8
    assert len(swap.fixed_leg()) == 8
    assert swap.fixed_schedule().start_date == today
    assert swap.floating_schedule().start_date == today
    assert swap.maturity_date() == Date.from_ymd(17, Month.January, 2028)

    # with one reset per coupon a stub would not be refused
    single = MakeMultipleResetsSwap(tenor, euribor3m, 1).with_fixed_rate(0.05).with_settlement_days(0).build()
    assert len(single.floating_leg()) == 16
    assert len(single.fixed_leg()) == 16
    assert single.fixed_schedule().start_date == today
    assert single.fixed_schedule().at(1) == Date.from_ymd(15, Month.April, 2024)
