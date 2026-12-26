"""Bermudan swaptions on vanilla and overnight-indexed swaps, in a tree and on a grid.

# C++ parity: test-suite/bermudanswaption.cpp (v1.44.1).
"""

from __future__ import annotations

import pytest

from pquantlib.cashflows.coupon import Coupon
from pquantlib.cashflows.ibor_coupon import IborCoupon
from pquantlib.cashflows.rate_averaging import RateAveraging
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.thirty_360 import Convention, Thirty360
from pquantlib.exercise import BermudanExercise
from pquantlib.indexes.ibor.eonia import Eonia
from pquantlib.indexes.ibor.euribor import Euribor3M, Euribor6M
from pquantlib.instruments.fixed_vs_floating_swap import FixedVsFloatingSwap
from pquantlib.instruments.make_vanilla_swap import MakeVanillaSwap
from pquantlib.instruments.overnight_indexed_swap import OvernightIndexedSwap
from pquantlib.instruments.swap import SwapType
from pquantlib.instruments.swaption import Swaption
from pquantlib.instruments.vanilla_swap import VanillaSwap
from pquantlib.models.shortrate.onefactor.hull_white import HullWhite
from pquantlib.models.shortrate.twofactor.g2 import G2
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.pricingengines.pricing_engine import PricingEngine
from pquantlib.pricingengines.swap.discounting_swap_engine import DiscountingSwapEngine
from pquantlib.pricingengines.swaption.fd_g2_swaption_engine import FdG2SwaptionEngine
from pquantlib.pricingengines.swaption.fd_hull_white_swaption_engine import FdHullWhiteSwaptionEngine
from pquantlib.pricingengines.swaption.tree_swaption_engine import TreeSwaptionEngine
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.frequency import Frequency
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import Schedule
from pquantlib.time.time_unit import TimeUnit
from tests.cpp_suite.utilities import flat_rate


class _CommonVars:
    """# C++ parity: ``CommonVars``, with the dates and the curve of the case.

    The flat curve implies a 1x5 swap at 5%.
    """

    def __init__(self, today: Date, settlement: Date) -> None:
        ObservableSettings().evaluation_date = today
        self.term_structure = flat_rate(0.04875825, Actual365Fixed(), settlement)
        self.index = Euribor6M(self.term_structure)
        self.calendar = self.index.fixing_calendar()
        start_years, length = 1, 5
        self.type = SwapType.Payer
        self.nominal = 1000.0
        self.floating_convention = BusinessDayConvention.ModifiedFollowing
        self.fixed_day_count = Thirty360(Convention.BondBasis)
        start = self.calendar.advance(settlement, start_years, TimeUnit.Years)
        maturity = self.calendar.advance(start, length, TimeUnit.Years)
        self.fixed_schedule, self.float_schedule = (
            Schedule.from_rule(
                start,
                maturity,
                Period.from_frequency(frequency),
                self.calendar,
                convention,
                convention,
                DateGeneration.Forward,
                False,
            )
            for frequency, convention in (
                (Frequency.Annual, BusinessDayConvention.Unadjusted),
                (Frequency.Semiannual, self.floating_convention),
            )
        )

    def make_swap(self, fixed_rate: float) -> VanillaSwap:
        swap = VanillaSwap(
            self.type,
            self.nominal,
            self.fixed_schedule,
            fixed_rate,
            self.fixed_day_count,
            self.float_schedule,
            self.index,
            0.0,
            self.index.day_counter(),
        )
        swap.set_pricing_engine(DiscountingSwapEngine(self.term_structure))
        return swap

    def make_ois(
        self,
        fixed_rate: float,
        payment_adjustment: BusinessDayConvention = BusinessDayConvention.Following,
        averaging_method: RateAveraging = RateAveraging.Compound,
        lockout_days: int = 0,
    ) -> OvernightIndexedSwap:
        """The swap with the economics of ``make_swap``."""
        ois = OvernightIndexedSwap(
            self.type,
            self.nominal,
            self.fixed_schedule,
            fixed_rate,
            self.fixed_day_count,
            Eonia(self.term_structure),
            0.0,
            0,
            payment_adjustment,
            None,
            False,
            averaging_method,
            None,
            lockout_days,
            overnight_schedule=self.float_schedule,
        )
        ois.set_pricing_engine(DiscountingSwapEngine(self.term_structure))
        return ois


def _in_2002() -> _CommonVars:
    return _CommonVars(Date.from_ymd(15, Month.February, 2002), Date.from_ymd(19, Month.February, 2002))


def _fixed_periods_start(swap: FixedVsFloatingSwap) -> list[Date]:
    dates: list[Date] = []
    for coupon in swap.fixed_leg():
        assert isinstance(coupon, Coupon)
        dates.append(coupon.accrual_start_date())
    return dates


def _value(swap: FixedVsFloatingSwap, exercise: BermudanExercise, engine: PricingEngine) -> float:
    swaption = Swaption(swap, exercise)
    swaption.set_pricing_engine(engine)
    return swaption.npv()


def _set_coupons(using_at_par_coupons: bool) -> None:
    if using_at_par_coupons:
        IborCoupon.Settings().create_at_par_coupons()
    else:
        IborCoupon.Settings().create_indexed_coupons()


@pytest.mark.parametrize("using_at_par_coupons", [True, False])
def test_cached_values(using_at_par_coupons: bool) -> None:
    """In the Hull-White model; C++ checks the values for the setting that the suite runs with."""
    _set_coupons(using_at_par_coupons)
    v = _in_2002()
    atm_rate = v.make_swap(0.0).fair_rate()
    swaps = [v.make_swap(x * atm_rate) for x in (0.8, 1.0, 1.2)]

    model = HullWhite(v.term_structure, 0.048696, 0.0058904)
    exercise_dates = _fixed_periods_start(swaps[1])
    exercise = BermudanExercise(exercise_dates)
    earlier = BermudanExercise([v.calendar.adjust(d - 10) for d in exercise_dates])
    tree_engine = TreeSwaptionEngine(model, 50)
    fdm_engine = FdHullWhiteSwaptionEngine(model)

    # in, at and out of the money
    if using_at_par_coupons:
        expected = {
            "tree": (42.2460, 12.9069, 2.4985),
            "grid": (42.2091, 12.8864, 2.4437),
            "tree, earlier exercise": (42.1849, 12.7736, 2.4379),
        }
    else:
        expected = {
            "tree": (42.2402, 12.9032, 2.49758),
            "grid": (42.2111, 12.8879, 2.44443),
            "tree, earlier exercise": (42.1791, 12.7699, 2.4368),
        }
    calculated = {
        "tree": [_value(swap, exercise, tree_engine) for swap in swaps],
        "grid": [_value(swap, exercise, fdm_engine) for swap in swaps],
        "tree, earlier exercise": [_value(swap, earlier, tree_engine) for swap in swaps],
    }
    errors = [
        f"{what}: {c}, expected {e}"
        for what in expected
        for c, e in zip(calculated[what], expected[what], strict=True)
        if abs(c - e) > 1.0e-4
    ]
    assert not errors, "\n".join(errors)


@pytest.mark.parametrize("using_at_par_coupons", [True, False])
def test_cached_g2_values(using_at_par_coupons: bool) -> None:
    """C++ checks the values for the setting that the suite runs with."""
    _set_coupons(using_at_par_coupons)
    v = _CommonVars(Date.from_ymd(15, Month.September, 2016), Date.from_ymd(19, Month.September, 2016))
    atm_rate = v.make_swap(0.0).fair_rate()

    g2_model = G2(v.term_structure, 0.1, 0.01, 0.2, 0.013, -0.5)
    fdm_engine = FdG2SwaptionEngine(g2_model, 50, 75, 75, 0, 1e-3)
    tree_engine = TreeSwaptionEngine(g2_model, 50)

    if using_at_par_coupons:
        expected_fdm = [103.227, 54.6502, 20.0469, 5.26924, 1.07093]
        expected_tree = [103.248, 54.6726, 20.1685, 5.44118, 1.12737]
    else:
        expected_fdm = [103.231, 54.6519, 20.0475, 5.26941, 1.07097]
        expected_tree = [103.245, 54.6685, 20.1656, 5.43999, 1.12702]

    errors: list[str] = []
    for i, s in enumerate((0.5, 0.75, 1.0, 1.25, 1.5)):
        swap = v.make_swap(s * atm_rate)
        exercise = BermudanExercise(_fixed_periods_start(swap))
        for what, engine, expected in (
            ("grid", fdm_engine, expected_fdm[i]),
            ("tree", tree_engine, expected_tree[i]),
        ):
            calculated = _value(swap, exercise, engine)
            if abs(calculated - expected) > 0.005:
                errors.append(f"{what}, {s} times the fair rate: {calculated}, expected {expected}")
    assert not errors, "\n".join(errors)


def test_tree_engine_time_snapping() -> None:
    today = Date.from_ymd(8, Month.July, 2021)
    ObservableSettings().evaluation_date = today
    curve = FlatForward.from_rate(today, 0.02, Actual365Fixed())
    index = Euribor3M(curve)
    effective_date = Date.from_ymd(15, Month.May, 2025)
    initial_call_date = Date.from_ymd(15, Month.May, 2030)

    interval_of_days_to_test = 10
    timesteps = 14 * 4 * 4
    errors: list[str] = []
    for i in range(-interval_of_days_to_test, interval_of_days_to_test + 1):
        call_date = initial_call_date + i
        if not index.fixing_calendar().is_business_day(call_date):
            continue
        swap = (
            MakeVanillaSwap(Period(10, TimeUnit.Years), index)
            .with_fixed_rate(0.05)
            .with_effective_date(effective_date)
            .with_nominal(10000.00)
            .with_type(SwapType.Payer)
            .build()
        )
        swaption = Swaption(swap, BermudanExercise([effective_date, call_date]))
        model = HullWhite(curve)
        swaption.set_pricing_engine(FdHullWhiteSwaptionEngine(model))
        npv_fd = swaption.npv()
        swaption.set_pricing_engine(TreeSwaptionEngine(model, timesteps))
        npv_tree = swaption.npv()
        if abs(npv_tree - npv_fd) > 1.0:
            errors.append(f"{call_date}: {npv_fd} on the grid, {npv_tree} in the tree")
    assert not errors, "\n".join(errors)


def _relative_difference(a: float, b: float) -> float:
    return abs(a - b) / max(abs(b), 1e-10)


def test_bermudan_ois_swaption_with_hw() -> None:
    v = _in_2002()
    # Under a flat single curve, the VanillaSwap ATM rate equals the OIS ATM rate
    atm_rate = v.make_swap(0.0).fair_rate()
    exercise = BermudanExercise(_fixed_periods_start(v.make_ois(atm_rate)))
    fdm_engine = FdHullWhiteSwaptionEngine(HullWhite(v.term_structure, 0.048696, 0.0058904))
    rates = [x * atm_rate for x in (0.8, 1.0, 1.2)]

    itm, atm, otm = values = [_value(v.make_ois(rate), exercise, fdm_engine) for rate in rates]
    assert min(values) > 0.0
    assert itm > atm > otm

    # Under single-factor HW with flat curve, VanillaSwap and OIS Bermudans should be close
    # (floating leg = par in both cases). Allow up to 5% relative difference.
    vanilla = [_value(v.make_swap(rate), exercise, fdm_engine) for rate in rates]
    differences = [_relative_difference(a, b) for a, b in zip(values, vanilla, strict=True)]
    assert max(differences) <= 0.05, f"{values} with an OIS, {vanilla} with a vanilla swap"


def test_bermudan_ois_swaption_with_g2() -> None:
    v = _in_2002()
    # Under a flat single curve, the VanillaSwap ATM rate equals the OIS ATM rate
    atm_rate = v.make_swap(0.0).fair_rate()
    atm_ois = v.make_ois(atm_rate)
    exercise = BermudanExercise(_fixed_periods_start(atm_ois))
    fdm_engine = FdG2SwaptionEngine(G2(v.term_structure))

    ois_value = _value(atm_ois, exercise, fdm_engine)
    assert ois_value > 0.0
    vanilla_value = _value(v.make_swap(atm_rate), exercise, fdm_engine)
    assert _relative_difference(ois_value, vanilla_value) <= 0.05


def test_bermudan_ois_swaption_preserves_features() -> None:
    v = _in_2002()
    # Under a flat single curve, the VanillaSwap ATM rate equals the OIS ATM rate
    atm_rate = v.make_swap(0.0).fair_rate()

    def make_ois(averaging_method: RateAveraging, lockout_days: int) -> OvernightIndexedSwap:
        return v.make_ois(atm_rate, v.floating_convention, averaging_method, lockout_days)

    exercise = BermudanExercise(_fixed_periods_start(make_ois(RateAveraging.Compound, 0)))
    fdm_engine = FdHullWhiteSwaptionEngine(HullWhite(v.term_structure, 0.048696, 0.0058904))
    compound, simple, lockout = (
        _value(make_ois(averaging_method, lockout_days), exercise, fdm_engine)
        for averaging_method, lockout_days in (
            (RateAveraging.Compound, 0),
            (RateAveraging.Simple, 0),
            (RateAveraging.Compound, 5),
        )
    )

    # Simple vs compound averaging produces ~9-10% difference at 5% rate level (arithmetic vs geometric compounding
    # over semi-annual periods). Use a conservative 0.1% floor to avoid false passes.
    assert abs(compound - simple) / max(compound, 1e-10) >= 0.001

    # Lockout freezes the last N fixings, producing a small but non-zero change.
    # Use relative tolerance rather than exact equality.
    assert abs(lockout - compound) / max(compound, 1e-10) >= 1e-8
