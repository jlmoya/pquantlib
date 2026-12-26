"""The rate that a Gaussian1dModel gives to an overnight coupon, for every way to observe the fixings.

Reference: ``migration-harness/cpp/probes/java/models/shortrate/gaussian1d_compounded_rate_probe.cpp``.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import pytest

from pquantlib.cashflows.overnight_indexed_coupon import OvernightIndexedCoupon
from pquantlib.cashflows.rate_averaging import RateAveraging
from pquantlib.currencies.europe import EURCurrency
from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.thirty_360 import Convention, Thirty360
from pquantlib.exceptions import LibraryException
from pquantlib.indexes.ibor.sofr import Sofr
from pquantlib.indexes.overnight_index import OvernightIndex
from pquantlib.models.shortrate.onefactor.gsr import Gsr
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing import tolerance
from pquantlib.testing.reference_reader import load
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.month import Month

_CASES: dict[str, list[Any]] = {
    c["name"]: c["expected"]["rates"]
    for c in load("java/models/shortrate/gaussian1d/compounded/rate")["cases"]
}
_TODAY = Date.from_ymd(16, Month.September, 2015)
_CURVE = FlatForward.from_rate(_TODAY, 0.03, Actual365Fixed())
_OTHER = FlatForward.from_rate(_TODAY, 0.025, Actual360())
_SOFR = Sofr(_CURVE)
_LAGGED = OvernightIndex("lagged", 2, EURCurrency(), TARGET(), Thirty360(Convention.BondBasis), _CURVE)


class _Terms(NamedTuple):
    overnight_index: OvernightIndex = _SOFR
    lookback: int | None = None
    lockout: int = 0
    shift: bool = False
    telescopic: bool = False
    averaging: RateAveraging = RateAveraging.Compound
    rate_start: Date | None = None
    rate_end: Date | None = None


_TERMS = {
    "plain": _Terms(),
    "shift without lookback": _Terms(shift=True),
    "lookback of zero, shift": _Terms(lookback=0, shift=True),
    "lookback": _Terms(lookback=5),
    "lookback, shift": _Terms(lookback=5, shift=True),
    "lookback, shift, lockout": _Terms(lookback=5, lockout=2, shift=True),
    "lookback, shift, telescopic": _Terms(lookback=5, shift=True, telescopic=True),
    "lockout": _Terms(lockout=3),
    "telescopic": _Terms(telescopic=True),
    "averaged": _Terms(averaging=RateAveraging.Simple),
    "rate of another period": _Terms(
        rate_start=Date.from_ymd(16, Month.June, 2016), rate_end=Date.from_ymd(14, Month.September, 2016)
    ),
    "lagged index": _Terms(_LAGGED),
    "lagged index, shift": _Terms(_LAGGED, shift=True),
    "lagged index, lookback, shift": _Terms(_LAGGED, lookback=5, shift=True),
}
_DATES = [
    None,
    _TODAY,
    Date.from_ymd(10, Month.June, 2016),
    Date.from_ymd(16, Month.September, 2016),
    Date.from_ymd(20, Month.September, 2016),
    Date.from_ymd(15, Month.November, 2016),
    Date.from_ymd(1, Month.February, 2017),
]


def _coupon(terms: _Terms, start: Date, end: Date) -> OvernightIndexedCoupon:
    return OvernightIndexedCoupon(
        end + 5,
        1.0e6,
        start,
        end,
        terms.overnight_index,
        0.7,
        0.001,
        day_counter=Actual365Fixed(),
        telescopic_value_dates=terms.telescopic,
        averaging_method=terms.averaging,
        lookback_days=terms.lookback,
        lockout_days=terms.lockout,
        apply_observation_shift=terms.shift,
        rate_computation_start_date=terms.rate_start,
        rate_computation_end_date=terms.rate_end,
    )


def _check(
    model: Gsr,
    coupon: OvernightIndexedCoupon,
    d: Date | None,
    y: float,
    curve: FlatForward | None,
    expected: float | str,
) -> None:
    if isinstance(expected, str):
        with pytest.raises(LibraryException) as e:
            model.compounded_rate(coupon, d, y, curve)
        assert str(e.value) == expected
    else:
        tolerance.tight(model.compounded_rate(coupon, d, y, curve), expected, reason=f"{d}, {y}")


def _model() -> Gsr:
    ObservableSettings().evaluation_date = _TODAY
    return Gsr(_CURVE, [Date.from_ymd(16, Month.September, 2016)], [0.012, 0.009], 0.02, 60.0)


@pytest.mark.parametrize("name", list(_TERMS))
def test_rate_of_a_coupon(name: str) -> None:
    model = _model()
    coupon = _coupon(
        _TERMS[name], Date.from_ymd(18, Month.September, 2016), Date.from_ymd(17, Month.December, 2016)
    )
    settings = [(d, y, curve) for d in _DATES for y in (-1.5, 0.0, 2.0) for curve in (None, _OTHER)]
    for (d, y, curve), expected in zip(settings, _CASES[name], strict=True):
        _check(model, coupon, d, y, curve, expected)


def test_a_coupon_that_has_started_has_no_rate() -> None:
    model = _model()
    coupon = _coupon(
        _TERMS["plain"], Date.from_ymd(1, Month.September, 2015), Date.from_ymd(1, Month.December, 2015)
    )
    dates = [None, _TODAY, Date.from_ymd(1, Month.October, 2015)]
    for d, expected in zip(dates, _CASES["running"], strict=True):
        _check(model, coupon, d, 0.0, None, expected)
