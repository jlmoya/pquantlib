"""Forwards on a bond, and the price of a future on it.

# C++ parity: test-suite/bondforward.cpp (v1.44.1).
"""

from __future__ import annotations

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.actual_actual import ActualActual, Convention
from pquantlib.instruments.bond_forward import BondForward
from pquantlib.instruments.bonds.fixed_rate_bond import FixedRateBond
from pquantlib.position import PositionType
from pquantlib.pricingengines.bond.discounting_bond_engine import DiscountingBondEngine
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.frequency import Frequency
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import Schedule
from tests.cpp_suite.bonds._tools import date, set_evaluation_date
from tests.cpp_suite.utilities import flat_rate

_FOLLOWING = BusinessDayConvention.Following
_DELIVERY = date(10, Month.March, 2022)
_TOLERANCE = 1.0e-2


def _bond_and_forward() -> tuple[FixedRateBond, BondForward]:
    """A bond of 2.5% from 2015 to 2046, and a long forward on it."""
    today = date(7, Month.March, 2022)
    set_evaluation_date(today)
    curve = flat_rate(0.0004977, Actual365Fixed(), today)

    schedule = Schedule.from_rule(
        date(15, Month.August, 2015),
        date(15, Month.August, 2046),
        Period.from_frequency(Frequency.Annual),
        TARGET(),
        _FOLLOWING,
        _FOLLOWING,
        DateGeneration.Backward,
        False,
    )
    day_counter = ActualActual(Convention.ISDA)
    bond = FixedRateBond(2, 1.0e5, schedule, [0.025], day_counter)
    bond.set_pricing_engine(DiscountingBondEngine(curve))
    forward = BondForward(
        curve.reference_date(),
        _DELIVERY,
        PositionType.Long,
        0.0,
        2,
        day_counter,
        TARGET(),
        _FOLLOWING,
        bond,
        curve,
        curve,
    )
    return bond, forward


def test_futures_price_replication() -> None:
    _, forward = _bond_and_forward()
    conversion_factor = 0.76871
    futures_price = forward.clean_forward_price() / conversion_factor
    assert abs(futures_price - 207.47) <= _TOLERANCE, futures_price


def test_clean_forward_price_replication() -> None:
    bond, forward = _bond_and_forward()
    calculated = forward.clean_forward_price()
    expected = forward.forward_value() - bond.accrued_amount(_DELIVERY)
    assert abs(calculated - expected) <= _TOLERANCE, (calculated, expected)


def test_that_forward_value_is_equal_to_spot_value_if_no_income() -> None:
    bond, forward = _bond_and_forward()
    forward_value, dirty_price = forward.forward_value(), bond.dirty_price()
    assert abs(forward_value - dirty_price) <= _TOLERANCE, (forward_value, dirty_price)
