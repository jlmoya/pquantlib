"""The extended Black variance surface at its nodes.

# C++ parity: test-suite/extendedblackvariancesurface.cpp (v1.44.1).
"""

from __future__ import annotations

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.experimental.volatility.extended_black_variance_surface import ExtendedBlackVarianceSurface
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.time.calendars.null_calendar import NullCalendar
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit


def test_variances_at_nodes() -> None:
    today = Date.from_ymd(15, Month.September, 2026)
    ObservableSettings().evaluation_date = today
    dc = Actual365Fixed()

    dates = [today + Period(1, TimeUnit.Years), today + Period(2, TimeUnit.Years)]
    strikes = [90.0, 100.0, 110.0]
    vols = [[0.10 + 0.10 * i + 0.01 * j for j in range(len(dates))] for i in range(len(strikes))]
    surface = ExtendedBlackVarianceSurface(
        reference_date=today,
        calendar=NullCalendar(),
        dates=dates,
        strikes=strikes,
        vol_matrix=[[SimpleQuote(vol) for vol in row] for row in vols],
        day_counter=dc,
    )

    failed: list[str] = []
    for strike, row in zip(strikes, vols, strict=True):
        for date, vol in zip(dates, row, strict=True):
            expected = dc.year_fraction(today, date) * vol * vol
            calculated = surface.black_variance(date, strike)
            if not abs(calculated - expected) <= 1.0e-10:
                failed.append(f"strike {strike}, {date}: calculated {calculated}, expected {expected}")
    assert not failed, "\n".join(failed)
