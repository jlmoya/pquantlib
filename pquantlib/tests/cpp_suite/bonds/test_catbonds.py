"""Catastrophe bonds: the events that a risk makes, and bonds that lose their notional to them.

# C++ parity: test-suite/catbonds.cpp (v1.44.1). ``testBetaRisk`` is in tests/experimental/catbonds/test_beta_risk.py.
"""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from pquantlib.cashflows.coupon_pricer import BlackIborCouponPricer, set_coupon_pricer
from pquantlib.cashflows.ibor_coupon import IborCoupon
from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_actual import ActualActual, Convention
from pquantlib.indexes.ibor.usd_libor import USDLibor
from pquantlib.instruments.bonds.floating_rate_bond import FloatingRateBond
from pquantlib.instruments.cat_bond import FloatingCatBond
from pquantlib.instruments.cat_risk import BetaRisk, CatRisk, EventPath, EventSet
from pquantlib.instruments.risky_notional import (
    DigitalNotionalRisk,
    NoOffset,
    NotionalRisk,
    ProportionalNotionalRisk,
)
from pquantlib.pricingengines.bond.discounting_bond_engine import DiscountingBondEngine
from pquantlib.pricingengines.monte_carlo_cat_bond_engine import MonteCarloCatBondEngine
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.united_states import UnitedStates
from pquantlib.time.compounding import Compounding
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.frequency import Frequency
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import Schedule
from pquantlib.time.time_unit import TimeUnit
from tests.cpp_suite.bonds._tools import Checks, date, set_evaluation_date
from tests.cpp_suite.utilities import flat_rate

_SAMPLE_EVENTS: EventPath = [
    (date(1, Month.February, 2012), 100.0),
    (date(1, Month.July, 2013), 150.0),
    (date(5, Month.January, 2014), 50.0),
]


def _paths(events: EventPath, start: Date, end: Date) -> list[EventPath]:
    """All paths of the events of 2011 to 2014, moved to the period from ``start`` to ``end``."""
    risk = EventSet(events, date(1, Month.January, 2011), date(31, Month.December, 2014))
    simulation = risk.new_simulation(start, end)
    result: list[EventPath] = []
    path: EventPath = []
    while simulation.next_path(path):
        result.append(list(path))
    return result


def test_event_set_for_whole_years() -> None:
    paths = _paths(_SAMPLE_EVENTS, date(1, Month.January, 2015), date(31, Month.December, 2015))
    assert paths == [
        [],
        [(date(1, Month.February, 2015), 100.0)],
        [(date(1, Month.July, 2015), 150.0)],
        [(date(5, Month.January, 2015), 50.0)],
    ]


def test_event_set_for_irregular_periods() -> None:
    paths = _paths(_SAMPLE_EVENTS, date(2, Month.January, 2015), date(5, Month.January, 2016))
    assert paths == [
        [],
        [(date(1, Month.July, 2015), 150.0), (date(5, Month.January, 2016), 50.0)],
    ]


def test_event_set_for_no_events() -> None:
    assert _paths([], date(2, Month.January, 2015), date(5, Month.January, 2016)) == [[], []]


class _Market:
    """The bonds of the cases: 6 months of USD Libor from 2004 to 2008."""

    def __init__(self) -> None:
        today = date(22, Month.November, 2004)
        set_evaluation_date(today)
        self.risk_free_rate = flat_rate(0.025, Actual360(), today)
        self.discount_curve = flat_rate(0.03, Actual360(), today)
        self.index = USDLibor(Period(6, TimeUnit.Months), self.risk_free_rate)
        self.pricer = BlackIborCouponPricer()
        self.day_counter = ActualActual(Convention.ISMA)
        self.issue_date = date(30, Month.November, 2004)
        self.schedule = Schedule.from_rule(
            self.issue_date,
            date(30, Month.November, 2008),
            Period.from_frequency(Frequency.Semiannual),
            UnitedStates(UnitedStates.Market.GovernmentBond),
            BusinessDayConvention.ModifiedFollowing,
            BusinessDayConvention.ModifiedFollowing,
            DateGeneration.Backward,
            False,
        )

    def bond(self, spreads: tuple[float, ...] = ()) -> FloatingRateBond:
        bond = FloatingRateBond(
            1,
            1000000.0,
            self.schedule,
            self.index,
            self.day_counter,
            BusinessDayConvention.ModifiedFollowing,
            1,
            (),
            spreads,
            None,
            None,
            False,
            100.0,
            self.issue_date,
        )
        set_coupon_pricer(bond.cashflows(), self.pricer)
        return bond

    def cat_bond(self, notional_risk: NotionalRisk, spreads: tuple[float, ...] = ()) -> FloatingCatBond:
        bond = FloatingCatBond(
            1,
            1000000.0,
            self.schedule,
            self.index,
            self.day_counter,
            notional_risk,
            BusinessDayConvention.ModifiedFollowing,
            1,
            (),
            spreads,
            None,
            None,
            False,
            100.0,
            self.issue_date,
        )
        set_coupon_pricer(bond.cashflows(), self.pricer)
        return bond


def _no_cat_risk() -> EventSet:
    return EventSet([], date(1, Month.January, 2000), date(31, Month.December, 2010))


def _doom_once_in_ten_years() -> EventSet:
    """40 years with one event, that is one of the ten periods of 4 years."""
    maturity = date(30, Month.November, 2008)
    return EventSet([(maturity, 1000.0)], date(30, Month.November, 2004), date(30, Month.November, 2044))


@pytest.mark.parametrize("using_at_par_coupons", [True, False])
def test_risk_free_against_floating_rate_bond(using_at_par_coupons: bool) -> None:
    if using_at_par_coupons:
        IborCoupon.Settings().create_at_par_coupons()
    else:
        IborCoupon.Settings().create_indexed_coupons()
    m = _Market()
    notional_risk = DigitalNotionalRisk(NoOffset(), 100.0)
    tolerance = 1.0e-6

    cases: tuple[tuple[str, FlatForward, tuple[float, ...], float], ...] = (
        ("plain", m.risk_free_rate, (), 99.874646 if using_at_par_coupons else 99.874645),
        ("different risk-free and discount curve", m.discount_curve, (), 97.955904),
        (
            "varying spread",
            m.discount_curve,
            (0.001, 0.0012, 0.0014, 0.0016),
            98.495459 if using_at_par_coupons else 98.495458,
        ),
    )
    with Checks() as checks:
        for name, curve, spreads, cached_price in cases:
            bond = m.bond(spreads)
            bond.set_pricing_engine(DiscountingBondEngine(curve))
            cat_bond = m.cat_bond(notional_risk, spreads)
            cat_bond.set_pricing_engine(MonteCarloCatBondEngine(_no_cat_risk(), curve))
            checks.close(bond.clean_price(), cached_price, tolerance, name, "bond")
            checks.close(cat_bond.clean_price(), bond.clean_price(), tolerance, name, "cat bond")


def test_cat_bond_in_doom_scenario() -> None:
    """The event comes for certain."""
    m = _Market()
    start, end = date(30, Month.November, 2004), date(30, Month.November, 2008)
    cat_bond = m.cat_bond(DigitalNotionalRisk(NoOffset(), 100.0))
    cat_bond.set_pricing_engine(
        MonteCarloCatBondEngine(EventSet([(start, 1000.0)], start, end), m.discount_curve)
    )
    with Checks() as checks:
        checks.equal(cat_bond.clean_price(), 0.0, "price")
        checks.close_percent(cat_bond.loss_probability(), 1.0, 1.0e-6, "loss probability")
        checks.close_percent(cat_bond.exhaustion_probability(), 1.0, 1.0e-6, "exhaustion probability")
        checks.close_percent(cat_bond.expected_loss(), 1.0, 1.0e-6, "expected loss")


@dataclass(frozen=True, slots=True)
class _Results:
    price: float
    yield_: float
    loss_probability: float
    exhaustion_probability: float
    expected_loss: float


def _with_and_without_risk(notional_risk: NotionalRisk, cat_risk: CatRisk) -> tuple[_Results, _Results]:
    """The results of the same bond with the risk, and then with an engine that has no event."""
    m = _Market()
    cat_bond = m.cat_bond(notional_risk)

    def results(risk: CatRisk) -> _Results:
        cat_bond.set_pricing_engine(MonteCarloCatBondEngine(risk, m.discount_curve))
        return _Results(
            cat_bond.clean_price(),
            cat_bond.yield_rate(m.day_counter, Compounding.Simple, Frequency.Annual),
            cat_bond.loss_probability(),
            cat_bond.exhaustion_probability(),
            cat_bond.expected_loss(),
        )

    return results(cat_risk), results(_no_cat_risk())


def test_cat_bond_with_doom_once_in_ten_years() -> None:
    risky, risk_free = _with_and_without_risk(
        DigitalNotionalRisk(NoOffset(), 100.0), _doom_once_in_ten_years()
    )
    with Checks() as checks:
        checks.close_percent(risky.loss_probability, 0.1, 1.0e-6, "loss probability")
        checks.close_percent(risky.exhaustion_probability, 0.1, 1.0e-6, "exhaustion probability")
        checks.close_percent(risky.expected_loss, 0.1, 1.0e-6, "expected loss")

        checks.equal(risk_free.loss_probability, 0.0, "risk-free loss probability")
        checks.equal(risk_free.exhaustion_probability, 0.0, "risk-free exhaustion probability")
        checks.that(abs(risk_free.expected_loss) < 1.0e-6, "risk-free expected loss", risk_free.expected_loss)

        checks.close_percent(risky.price, risk_free.price * 0.9, 1.0e-6, "price")
        checks.that(risk_free.yield_ < risky.yield_, "yields", risk_free.yield_, risky.yield_)


def test_cat_bond_with_doom_once_in_ten_years_proportional() -> None:
    """The event takes half of the notional."""
    risky, risk_free = _with_and_without_risk(
        ProportionalNotionalRisk(NoOffset(), 500.0, 1500.0), _doom_once_in_ten_years()
    )
    with Checks() as checks:
        checks.close_percent(risky.loss_probability, 0.1, 1.0e-6, "loss probability")
        checks.equal(risky.exhaustion_probability, 0.0, "exhaustion probability")
        checks.close_percent(risky.expected_loss, 0.05, 1.0e-6, "expected loss")

        checks.equal(risk_free.loss_probability, 0.0, "risk-free loss probability")
        checks.that(abs(risk_free.expected_loss) < 1.0e-6, "risk-free expected loss", risk_free.expected_loss)

        checks.close_percent(risky.price, risk_free.price * 0.95, 1.0e-6, "price")
        checks.that(risk_free.yield_ < risky.yield_, "yields", risk_free.yield_, risky.yield_)


def test_cat_bond_with_generated_events_proportional() -> None:
    risky, risk_free = _with_and_without_risk(
        ProportionalNotionalRisk(NoOffset(), 500.0, 1500.0), BetaRisk(5000.0, 50.0, 500.0, 500.0)
    )
    with Checks() as checks:
        checks.that(0.0 < risky.loss_probability < 1.0, "loss probability", risky.loss_probability)
        checks.that(
            0.0 < risky.exhaustion_probability < 1.0, "exhaustion probability", risky.exhaustion_probability
        )
        checks.that(risky.expected_loss > 0.0, "expected loss", risky.expected_loss)

        checks.equal(risk_free.loss_probability, 0.0, "risk-free loss probability")
        checks.that(abs(risk_free.expected_loss) < 1.0e-6, "risk-free expected loss", risk_free.expected_loss)

        checks.that(risk_free.price > risky.price, "prices", risk_free.price, risky.price)
        checks.that(risk_free.yield_ < risky.yield_, "yields", risk_free.yield_, risky.yield_)
