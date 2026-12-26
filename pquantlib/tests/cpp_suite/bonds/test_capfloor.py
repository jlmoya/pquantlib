"""Caps, floors and collars: how they depend on the market and on each other, and known values.

# C++ parity: test-suite/capfloor.cpp (v1.44.1).
"""

from __future__ import annotations

import itertools

import pytest

from pquantlib.cashflows.cash_flow import CashFlow
from pquantlib.cashflows.floating_rate_coupon import FloatingRateCoupon
from pquantlib.cashflows.ibor_coupon import IborCoupon, IborLeg
from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_actual import ActualActual, Convention
from pquantlib.exceptions import LibraryException
from pquantlib.indexes.ibor.euribor import Euribor6M
from pquantlib.instruments.cap_floor import Cap, CapFloor, CapFloorType, Collar, Floor
from pquantlib.instruments.swap import SwapType
from pquantlib.instruments.vanilla_swap import VanillaSwap
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.pricingengines.capfloor.bachelier_capfloor_engine import BachelierCapFloorEngine
from pquantlib.pricingengines.capfloor.black_capfloor_engine import (
    BlackCapFloorEngine,
    BlackStyleCapFloorEngine,
)
from pquantlib.pricingengines.swap.discounting_swap_engine import DiscountingSwapEngine
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.relinkable_yield_term_structure import RelinkableYieldTermStructure
from pquantlib.termstructures.volatility.volatility_type import VolatilityType
from pquantlib.termstructures.yield_.zero_spreaded_term_structure import ZeroSpreadedTermStructure
from pquantlib.time.business_day_convention import BusinessDayConvention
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

_LENGTHS = (1, 2, 3, 5, 7, 10, 15, 20)
_VOLS = (0.01, 0.05, 0.10, 0.15, 0.20)
_CONVENTION = BusinessDayConvention.ModifiedFollowing


class _CommonVars:
    def __init__(self) -> None:
        self.nominal = 100.0
        self.term_structure = RelinkableYieldTermStructure()
        self.index = Euribor6M(self.term_structure)
        self.calendar = self.index.fixing_calendar()
        today = ObservableSettings().evaluation_date_or_today()
        self.settlement = self.calendar.advance(today, 2, TimeUnit.Days)
        self.term_structure.link_to(flat_rate(0.05, ActualActual(Convention.ISDA), self.settlement))

    def make_schedule(self, start_date: Date, length: int) -> Schedule:
        return Schedule.from_rule(
            start_date,
            self.calendar.advance(start_date, length, TimeUnit.Years, _CONVENTION),
            Period.from_frequency(Frequency.Semiannual),
            self.calendar,
            _CONVENTION,
            _CONVENTION,
            DateGeneration.Forward,
            False,
        )

    def make_leg(self, start_date: Date, length: int) -> list[CashFlow]:
        return (
            IborLeg(self.make_schedule(start_date, length), self.index)
            .with_notionals(self.nominal)
            .with_payment_day_counter(self.index.day_counter())
            .with_payment_adjustment(_CONVENTION)
            .with_fixing_days(2)
            .build()
        )

    def make_engine(self, volatility: float, is_log_normal: bool = True) -> BlackStyleCapFloorEngine:
        engine = BlackCapFloorEngine if is_log_normal else BachelierCapFloorEngine
        return engine(self.term_structure, SimpleQuote(volatility))

    def make_cap_floor(
        self,
        type_: CapFloorType,
        leg: list[CashFlow],
        strike: float,
        volatility: float,
        is_log_normal: bool = True,
    ) -> CapFloor:
        result = Cap(leg, [strike]) if type_ == CapFloorType.Cap else Floor(leg, [strike])
        result.set_pricing_engine(self.make_engine(volatility, is_log_normal))
        return result

    def make_swap(self, length: int, rate: float) -> VanillaSwap:
        """The payer swap on the leg of the same length."""
        schedule = self.make_schedule(self.term_structure.reference_date(), length)
        day_counter = self.index.day_counter()
        swap = VanillaSwap(
            SwapType.Payer, self.nominal, schedule, rate, day_counter, schedule, self.index, 0.0, day_counter
        )
        swap.set_pricing_engine(DiscountingSwapEngine(self.term_structure))
        return swap


def test_vega() -> None:
    v = _CommonVars()
    start_date = v.term_structure.reference_date()
    shift, tolerance = 1e-8, 0.005

    with Checks() as checks:
        for length in (1, 2, 3, 4, 5, 6, 7, 10, 15, 20, 30):
            leg = v.make_leg(start_date, length)
            for vol, strike, type_ in itertools.product(
                _VOLS,
                (0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09),
                (CapFloorType.Cap, CapFloorType.Floor),
            ):
                value1 = v.make_cap_floor(type_, leg, strike, vol - shift).npv()
                value2 = v.make_cap_floor(type_, leg, strike, vol + shift).npv()
                numerical = (value2 - value1) / (2 * shift)
                if numerical > 1.0e-4:
                    analytical = v.make_cap_floor(type_, leg, strike, vol).result("vega")
                    checks.that(
                        abs(numerical - analytical) / numerical <= tolerance,
                        f"vega of {type_}, {length} years, strike {strike}, volatility {vol}: "
                        f"calculated {analytical}, expected {numerical}",
                    )


def test_strike_dependency() -> None:
    v = _CommonVars()
    start_date = v.term_structure.reference_date()
    strikes = (0.03, 0.04, 0.05, 0.06, 0.07)

    with Checks() as checks:
        for length in _LENGTHS:
            leg = v.make_leg(start_date, length)
            for vol in _VOLS:
                caps = [v.make_cap_floor(CapFloorType.Cap, leg, k, vol).npv() for k in strikes]
                checks.that(
                    all(a >= b for a, b in itertools.pairwise(caps)),
                    f"NPV is increasing with the strike in a cap: {length} years, volatility {vol}: {caps}",
                )
                floors = [v.make_cap_floor(CapFloorType.Floor, leg, k, vol).npv() for k in strikes]
                checks.that(
                    all(a <= b for a, b in itertools.pairwise(floors)),
                    f"NPV is decreasing with the strike in a floor: {length} years, volatility {vol}: {floors}",
                )


def test_consistency() -> None:
    """A collar is a cap less a floor, and each of the three is the sum of its optionlets.

    C++ looks at the optionlets only after the first check has failed, that is never.
    """
    v = _CommonVars()
    start_date = v.term_structure.reference_date()
    rates = (0.03, 0.04, 0.05, 0.06, 0.07)

    with Checks() as checks:
        for length in _LENGTHS:
            leg = v.make_leg(start_date, length)
            for cap_rate, floor_rate, vol in itertools.product(rates, rates, _VOLS):
                context = f"{length} years, cap {cap_rate}, floor {floor_rate}, volatility {vol}"
                cap = v.make_cap_floor(CapFloorType.Cap, leg, cap_rate, vol)
                floor = v.make_cap_floor(CapFloorType.Floor, leg, floor_rate, vol)
                collar = Collar(leg, [cap_rate], [floor_rate])
                collar.set_pricing_engine(v.make_engine(vol))
                checks.close(cap.npv() - floor.npv(), collar.npv(), 1e-10, "collar,", context)

                for instrument in (cap, floor, collar):
                    # two per year
                    optionlets = [instrument.optionlet(m) for m in range(length * 2)]
                    engine = v.make_engine(vol)
                    for optionlet in optionlets:
                        optionlet.set_pricing_engine(engine)
                    total = sum(optionlet.npv() for optionlet in optionlets)
                    checks.close(
                        total, instrument.npv(), 1e-10, f"optionlets of the {instrument.type()},", context
                    )


def test_parity() -> None:
    v = _CommonVars()
    start_date = v.term_structure.reference_date()

    with Checks() as checks:
        for length in _LENGTHS:
            leg = v.make_leg(start_date, length)
            for strike in (0.0, 0.03, 0.04, 0.05, 0.06, 0.07):
                swap = v.make_swap(length, strike)
                for vol in _VOLS:
                    cap = v.make_cap_floor(CapFloorType.Cap, leg, strike, vol)
                    floor = v.make_cap_floor(CapFloorType.Floor, leg, strike, vol)
                    checks.close(
                        cap.npv() - floor.npv(),
                        swap.npv(),
                        1.0e-10,
                        f"cap less floor against swap: {length} years, strike {strike}, volatility {vol}",
                    )


def test_atm_rate() -> None:
    v = _CommonVars()
    start_date = v.term_structure.reference_date()

    with Checks() as checks:
        for length in _LENGTHS:
            leg = v.make_leg(start_date, length)
            for strike, vol in itertools.product((0.0, 0.03, 0.04, 0.05, 0.06, 0.07), _VOLS):
                context = f"{length} years, strike {strike}, volatility {vol}"
                cap_rate = v.make_cap_floor(CapFloorType.Cap, leg, strike, vol).atm_rate(v.term_structure)
                floor_rate = v.make_cap_floor(CapFloorType.Floor, leg, strike, vol).atm_rate(v.term_structure)
                checks.that(abs(floor_rate - cap_rate) < 1.0e-10, cap_rate, floor_rate, context)
                npv = v.make_swap(length, floor_rate).npv()
                checks.that(abs(npv) < 1.0e-10, f"swap at the ATM rate {floor_rate} is worth {npv}:", context)


def test_implied_volatility() -> None:
    v = _CommonVars()
    max_evaluations, tolerance = 100, 1.0e-8

    failures: list[str] = []
    for length in (1, 5, 10):
        leg = v.make_leg(v.settlement, length)
        for type_, strike in itertools.product((CapFloorType.Cap, CapFloorType.Floor), (0.02, 0.03, 0.04)):
            cap_floor = v.make_cap_floor(type_, leg, strike, 0.0)
            for r in (0.02, 0.03, 0.04, 0.05, 0.06, 0.07):
                v.term_structure.link_to(flat_rate(r, Actual360(), v.settlement))
                for vol in (0.01, 0.05, 0.10, 0.20, 0.30, 0.70, 0.90):
                    context = f"{type_}, {length} years, strike {strike}, rate {r}, volatility {vol}"
                    cap_floor.set_pricing_engine(v.make_engine(vol))
                    value = cap_floor.npv()
                    try:
                        implied = cap_floor.implied_volatility(
                            value,
                            v.term_structure,
                            0.10,
                            tolerance,
                            max_evaluations,
                            10.0e-7,
                            4.0,
                            VolatilityType.ShiftedLognormal,
                            0.0,
                        )
                    except LibraryException as e:
                        # couldn't bracket?
                        cap_floor.set_pricing_engine(v.make_engine(0.0))
                        if not abs(value - cap_floor.npv()) < tolerance:
                            failures.append(f"{context}: price {value}: {e}")
                        continue
                    if not abs(implied - vol) <= tolerance:
                        # the difference might not matter
                        cap_floor.set_pricing_engine(v.make_engine(implied))
                        value2 = cap_floor.npv()
                        if not abs(value - value2) <= tolerance:
                            failures.append(
                                f"{context}: price {value}, implied {implied} with price {value2}"
                            )
    assert not failures, "\n".join(failures)


# the values of the cap and of the floor, for par coupons and for the fixings of the index
_CACHED_NPVS = {
    True: (6.87570026732, 2.65812927959),
    False: (6.87630307745, 2.65796764715),
}


def _cached_cap_and_floor(using_at_par_coupons: bool) -> tuple[CapFloor, CapFloor]:
    if using_at_par_coupons:
        IborCoupon.Settings().create_at_par_coupons()
    else:
        IborCoupon.Settings().create_indexed_coupons()
    v = _CommonVars()
    set_evaluation_date(date(14, Month.March, 2002))
    v.term_structure.link_to(flat_rate(0.05, Actual360(), date(18, Month.March, 2002)))
    leg = v.make_leg(v.term_structure.reference_date(), 20)
    return (
        v.make_cap_floor(CapFloorType.Cap, leg, 0.07, 0.20),
        v.make_cap_floor(CapFloorType.Floor, leg, 0.03, 0.20),
    )


@pytest.mark.parametrize("using_at_par_coupons", [True, False])
def test_cached_value(using_at_par_coupons: bool) -> None:
    cap, floor = _cached_cap_and_floor(using_at_par_coupons)
    cached_cap_npv, cached_floor_npv = _CACHED_NPVS[using_at_par_coupons]
    with Checks() as checks:
        checks.close(cap.npv(), cached_cap_npv, 1.0e-11, "cap")
        checks.close(floor.npv(), cached_floor_npv, 1.0e-11, "floor")


@pytest.mark.parametrize("using_at_par_coupons", [True, False])
def test_cached_value_from_option_lets(using_at_par_coupons: bool) -> None:
    cap, floor = _cached_cap_and_floor(using_at_par_coupons)
    cached_cap_npv, cached_floor_npv = _CACHED_NPVS[using_at_par_coupons]
    caplet_prices = cap.result("optionletsPrice")
    with Checks() as checks:
        checks.equal(len(caplet_prices), 40, "number of caplets")
        checks.close(sum(caplet_prices), cached_cap_npv, 1.0e-11, "sum of the caplets")
        checks.close(sum(floor.result("optionletsPrice")), cached_floor_npv, 1.0e-11, "sum of the floorlets")


def _check_optionlets_delta(volatility: float, is_log_normal: bool) -> None:
    """The deltas of the optionlets against finite differences.

    These are differences by the forward rate, without the effect of the change of the discount factor.
    """
    v = _CommonVars()
    set_evaluation_date(date(14, Month.March, 2002))
    base_curve = flat_rate(0.05, Actual360(), date(18, Month.March, 2002))
    eps = 1.0e-6
    spread = SimpleQuote(0.0)
    v.term_structure.link_to(ZeroSpreadedTermStructure(base_curve, spread, Compounding.Continuous))
    leg = v.make_leg(v.term_structure.reference_date(), 20)

    with Checks() as checks:
        for type_ in (CapFloorType.Cap, CapFloorType.Floor):
            instrument = v.make_cap_floor(type_, leg, 0.05, volatility, is_log_normal)
            spread.set_value(0.0)
            analytic_delta = instrument.result("optionletsDelta")

            shifted: list[list[tuple[float, float, float]]] = []
            for s in (eps, -eps):
                spread.set_value(s)
                shifted.append(
                    list(
                        zip(
                            instrument.result("optionletsPrice"),
                            instrument.result("optionletsDiscountFactor"),
                            instrument.result("optionletsAtmForward"),
                            strict=True,
                        )
                    )
                )

            checks.equal(len(analytic_delta), 40, f"number of optionlets of the {type_}")
            for n, (coupon, up, down) in enumerate(zip(instrument.floating_leg(), *shifted, strict=True)):
                assert isinstance(coupon, FloatingRateCoupon)
                # The first rate is fixed today, and its delta is 0 although the caplet is in the money.
                expected = 0.0
                if n > 0 or type_ == CapFloorType.Floor:
                    accrual_factor = coupon.nominal() * coupon.accrual_period() * coupon.gearing()
                    expected = (up[0] / up[1] - down[0] / down[1]) / (up[2] - down[2]) / accrual_factor
                checks.close(analytic_delta[n], expected, 1.0e-6, f"delta of optionlet {n} of the {type_}")


def test_option_lets_delta() -> None:
    _check_optionlets_delta(0.20, is_log_normal=True)


def test_bachelier_option_lets_delta() -> None:
    _check_optionlets_delta(0.01, is_log_normal=False)
