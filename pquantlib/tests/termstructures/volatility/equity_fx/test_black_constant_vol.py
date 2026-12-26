"""Tests for BlackConstantVol — cross-validated against L2-E probe."""

from __future__ import annotations

import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.math.constants import QL_MAX_REAL
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.equity_fx.black_constant_vol import BlackConstantVol
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing import reference_reader, tolerance
from pquantlib.time.calendars.null_calendar import NullCalendar
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.month import Month

_REF = reference_reader.load("cluster/l2e")
_BCV = _REF["black_constant_vol"]
_BCV_Q = _REF["black_constant_vol_via_quote"]


def _new_bcv(vol: float = 0.20) -> BlackConstantVol:
    return BlackConstantVol(
        reference_date=Date.from_ymd(15, Month.June, 2026),
        calendar=NullCalendar(),
        day_counter=Actual365Fixed(),
        volatility=vol,
    )


def test_reference_date_round_trip() -> None:
    bcv = _new_bcv()
    assert bcv.reference_date().serial == _BCV["reference_date_serial"]


def test_max_date_is_unbounded() -> None:
    bcv = _new_bcv()
    assert bcv.max_date() == Date.max_date()


def test_min_max_strike_are_infinite() -> None:
    bcv = _new_bcv()
    assert bcv.min_strike() == -QL_MAX_REAL
    assert bcv.max_strike() == QL_MAX_REAL


def test_black_vol_constant_regardless_of_time_or_strike() -> None:
    bcv = _new_bcv()
    tolerance.exact(bcv.black_vol_at_time(1.0, 100.0), _BCV["vol_t1"])
    tolerance.exact(bcv.black_vol_at_time(2.0, 90.0), _BCV["vol_t2"])


def test_black_variance_constant_in_strike_linear_in_t() -> None:
    bcv = _new_bcv()
    tolerance.tight(bcv.black_variance_at_time(1.0, 100.0), _BCV["variance_t1"])
    tolerance.tight(bcv.black_variance_at_time(2.0, 90.0), _BCV["variance_t2"])


def test_forward_vol_equals_spot_vol_for_constant() -> None:
    bcv = _new_bcv()
    tolerance.exact(
        bcv.black_forward_vol_at_time(1.0, 2.0, 100.0), _BCV["forward_vol_t1_t2"]
    )


def test_forward_variance_equals_diff_for_constant() -> None:
    bcv = _new_bcv()
    tolerance.tight(
        bcv.black_forward_variance_at_time(1.0, 2.0, 100.0),
        _BCV["forward_variance_t1_t2"],
    )


# --- Quote-driven constructor ------------------------------------------------


def test_quote_driven_initial_vol() -> None:
    q = SimpleQuote(0.25)
    bcv = BlackConstantVol(
        reference_date=Date.from_ymd(15, Month.June, 2026),
        calendar=NullCalendar(),
        day_counter=Actual365Fixed(),
        volatility=q,
    )
    tolerance.exact(bcv.black_vol_at_time(1.0, 100.0), _BCV_Q["initial_vol"])


def test_quote_driven_update_propagates() -> None:
    q = SimpleQuote(0.25)
    bcv = BlackConstantVol(
        reference_date=Date.from_ymd(15, Month.June, 2026),
        calendar=NullCalendar(),
        day_counter=Actual365Fixed(),
        volatility=q,
    )
    q.set_value(0.30)
    tolerance.exact(bcv.black_vol_at_time(1.0, 100.0), _BCV_Q["after_update_vol"])


def test_quote_change_notifies_term_structure_observers() -> None:
    q = SimpleQuote(0.25)
    bcv = BlackConstantVol(
        reference_date=Date.from_ymd(15, Month.June, 2026),
        calendar=NullCalendar(),
        day_counter=Actual365Fixed(),
        volatility=q,
    )

    counts = [0]

    class _Counter:
        def update(self) -> None:
            counts[0] += 1

    obs = _Counter()
    bcv.register_with(obs)
    q.set_value(0.30)
    assert counts[0] == 1


def test_settlement_days_move_the_reference_date_with_the_evaluation_date() -> None:
    settings = ObservableSettings()
    settings.evaluation_date = Date.from_ymd(16, Month.September, 2015)
    day_counter = Actual365Fixed()
    vol = BlackConstantVol(settlement_days=2, calendar=TARGET(), day_counter=day_counter, volatility=0.25)
    curve = FlatForward.from_rate(None, 0.02, day_counter, settlement_days=2, calendar=TARGET())
    assert vol.reference_date() == curve.reference_date() == Date.from_ymd(18, Month.September, 2015)
    settings.evaluation_date = Date.from_ymd(17, Month.September, 2015)
    assert vol.reference_date() == curve.reference_date() == Date.from_ymd(21, Month.September, 2015)


def test_wants_either_a_date_or_settlement_days() -> None:
    with pytest.raises(LibraryException, match="exactly one of reference_date or settlement_days"):
        BlackConstantVol(calendar=TARGET(), day_counter=Actual365Fixed(), volatility=0.25)
