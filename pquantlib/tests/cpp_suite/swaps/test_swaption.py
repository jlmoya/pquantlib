"""European swaptions in Black's and Bachelier's models: monotonicity, spreads, Greeks and implied volatilities.

# C++ parity: test-suite/swaption.cpp (v1.44.1).

Its other case is in ``tests/instruments/test_swaption_cpp.py``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from itertools import pairwise

import pytest

from pquantlib.cashflows.ibor_coupon import IborCoupon
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.thirty_360 import Convention, Thirty360
from pquantlib.exceptions import LibraryException
from pquantlib.exercise import EuropeanExercise
from pquantlib.indexes.ibor.eonia import Eonia
from pquantlib.indexes.ibor.euribor import Euribor6M
from pquantlib.indexes.swap.euribor_swap_isda_fix_a import EuriborSwapIsdaFixA
from pquantlib.instruments.fixed_vs_floating_swap import FixedVsFloatingSwap
from pquantlib.instruments.make_ois import MakeOIS
from pquantlib.instruments.make_swaption import MakeSwaption
from pquantlib.instruments.make_vanilla_swap import MakeVanillaSwap
from pquantlib.instruments.overnight_indexed_swap import OvernightIndexedSwap
from pquantlib.instruments.swap import SwapType
from pquantlib.instruments.swaption import SettlementMethod, SettlementType, Swaption, SwaptionPriceType
from pquantlib.instruments.vanilla_swap import VanillaSwap
from pquantlib.math.ieee import divide
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.pricingengines.swap.discounting_swap_engine import DiscountingSwapEngine
from pquantlib.pricingengines.swaption.black_swaption_engine import (
    BachelierSwaptionEngine,
    BlackSwaptionEngine,
    CashAnnuityModel,
)
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.volatility_type import VolatilityType
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.termstructures.yield_.zero_spreaded_term_structure import ZeroSpreadedTermStructure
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
from tests.cpp_suite.utilities import flat_rate

_D, _M, _Y = TimeUnit.Days, TimeUnit.Months, TimeUnit.Years

_EXERCISES = [Period(n, _Y) for n in (1, 2, 3, 5, 7, 10)]
_LENGTHS = [Period(n, _Y) for n in (1, 2, 3, 5, 7, 10, 15, 20)]
_TYPES = [SwapType.Receiver, SwapType.Payer]
_PHYSICAL = (SettlementType.Physical, SettlementMethod.PhysicalOTC)
_CASH = (SettlementType.Cash, SettlementMethod.ParYieldCurve)
_SPREADS = [-0.002, -0.001, 0.0, 0.001, 0.002]


class _CommonVars:
    """# C++ parity: ``CommonVars``, which starts from the day on which the C++ suite runs.

    The port has no relinkable handle: ``link_to`` makes the indexes on the new curve.
    """

    def __init__(self) -> None:
        self.settlement_days = 2
        self.nominal = 1000000.0
        self.fixed_frequency = Frequency.Annual
        self.fixed_day_count = Thirty360(Convention.BondBasis)
        index = Euribor6M()
        self.floating_convention = index.business_day_convention()
        self.floating_tenor = index.tenor()
        self.calendar = index.fixing_calendar()
        self.today = self.calendar.adjust(ObservableSettings().evaluation_date_or_today())
        ObservableSettings().evaluation_date = self.today
        self.settlement = self.calendar.advance(self.today, self.settlement_days, _D)
        self.link_to(flat_rate(0.05, Actual365Fixed(), self.settlement))

    def link_to(self, curve: FlatForward) -> None:
        self.term_structure = curve
        self.index = Euribor6M(curve)
        self.ois_index = Eonia(ZeroSpreadedTermStructure(curve, SimpleQuote(-0.01)))

    def make_engine(
        self, volatility: float, model: CashAnnuityModel = CashAnnuityModel.SwapRate
    ) -> BlackSwaptionEngine:
        return BlackSwaptionEngine(self.term_structure, SimpleQuote(volatility), Actual365Fixed(), 0.0, model)

    def make_swaption(
        self,
        swap: FixedVsFloatingSwap,
        exercise: Date,
        volatility: float,
        settlement: tuple[SettlementType, SettlementMethod] = _PHYSICAL,
        model: CashAnnuityModel = CashAnnuityModel.SwapRate,
    ) -> Swaption:
        """``makeSwaption`` and ``makeOISwaption``."""
        result = Swaption(swap, EuropeanExercise(exercise), *settlement)
        result.set_pricing_engine(self.make_engine(volatility, model))
        return result

    def make_swap(
        self, length: Period, start_date: Date, fixed_rate: float, spread: float, swap_type: SwapType
    ) -> VanillaSwap:
        return (
            MakeVanillaSwap(length, self.index)
            .with_fixed_rate(fixed_rate)
            .with_effective_date(start_date)
            .with_fixed_leg_tenor(Period(1, _Y))
            .with_fixed_leg_day_count(self.fixed_day_count)
            .with_floating_leg_spread(spread)
            .with_type(swap_type)
            .build()
        )

    def dates(self) -> Iterator[tuple[Period, Date, Date]]:
        """The exercise tenors with the exercise date and the start of the swap."""
        for exercise in _EXERCISES:
            exercise_date = self.calendar.advance_period(self.today, exercise)
            yield exercise, exercise_date, self.calendar.advance(exercise_date, self.settlement_days, _D)


def test_black_engine_caching() -> None:
    v = _CommonVars()
    exercise_date = v.calendar.advance(v.today, 1, _Y)
    start_date = v.calendar.advance(exercise_date, v.settlement_days, _D)
    swap = v.make_swap(Period(1, _Y), start_date, 0.03, 0.0, SwapType.Payer)
    swaption = v.make_swaption(swap, exercise_date, 0.12)

    assert not swaption.is_calculated()
    swaption.npv()
    assert swaption.is_calculated()


def test_strike_dependency() -> None:
    v = _CommonVars()
    errors: list[str] = []
    for exercise, exercise_date, start_date in v.dates():
        for length in _LENGTHS:
            for k in _TYPES:
                swaps = [v.make_swap(length, start_date, x, 0.0, k) for x in (0.03, 0.04, 0.05, 0.06, 0.07)]
                for settlement in (_PHYSICAL, _CASH):
                    values = [v.make_swaption(swap, exercise_date, 0.20, settlement).npv() for swap in swaps]
                    if k == SwapType.Receiver:
                        values.reverse()
                    if any(a < b for a, b in pairwise(values)):
                        errors.append(f"{exercise} x {length} {k}, {settlement}: wrong way: {values}")
    assert not errors, "\n".join(errors)


def test_spread_dependency() -> None:
    v = _CommonVars()
    errors: list[str] = []
    for exercise, exercise_date, start_date in v.dates():
        for length in _LENGTHS:
            for k in _TYPES:
                swaps = [v.make_swap(length, start_date, 0.06, spread, k) for spread in _SPREADS]
                for settlement in (_PHYSICAL, _CASH):
                    values = [v.make_swaption(swap, exercise_date, 0.20, settlement).npv() for swap in swaps]
                    if k == SwapType.Receiver:
                        values.reverse()
                    if any(a > b for a, b in pairwise(values)):
                        errors.append(f"{exercise} x {length} {k}, {settlement}: wrong way: {values}")
    assert not errors, "\n".join(errors)


def test_spread_treatment() -> None:
    v = _CommonVars()
    errors: list[str] = []
    for exercise, exercise_date, start_date in v.dates():
        for length in _LENGTHS:
            for k in _TYPES:
                for spread in _SPREADS:
                    swap = v.make_swap(length, start_date, 0.06, spread, k)
                    correction = spread * swap.floating_leg_bps() / swap.fixed_leg_bps()
                    equivalent_swap = v.make_swap(length, start_date, 0.06 + correction, 0.0, k)
                    for settlement in (_PHYSICAL, _CASH):
                        npv1 = v.make_swaption(swap, exercise_date, 0.20, settlement).npv()
                        npv2 = v.make_swaption(equivalent_swap, exercise_date, 0.20, settlement).npv()
                        if abs(npv1 - npv2) > 1.0e-6:
                            errors.append(
                                f"{exercise} x {length} {k}, spread {spread}, {settlement}: "
                                f"original {npv1}, equivalent {npv2}"
                            )
    assert not errors, "\n".join(errors)


@pytest.mark.parametrize("using_at_par_coupons", [True, False])
def test_cached_value(using_at_par_coupons: bool) -> None:
    """C++ checks the values for the setting that the suite runs with."""
    if using_at_par_coupons:
        IborCoupon.Settings().create_at_par_coupons()
    else:
        IborCoupon.Settings().create_indexed_coupons()
    v = _CommonVars()
    v.today = Date.from_ymd(13, Month.March, 2002)
    v.settlement = Date.from_ymd(15, Month.March, 2002)
    ObservableSettings().evaluation_date = v.today
    v.link_to(flat_rate(0.05, Actual365Fixed(), v.settlement))
    exercise_date = v.calendar.advance(v.settlement, 5, _Y)
    start_date = v.calendar.advance(exercise_date, v.settlement_days, _D)
    swap = (
        MakeVanillaSwap(Period(10, _Y), v.index)
        .with_fixed_rate(0.06)
        .with_effective_date(start_date)
        .with_fixed_leg_tenor(Period(1, _Y))
        .with_fixed_leg_day_count(v.fixed_day_count)
        .build()
    )
    swaption = v.make_swaption(swap, exercise_date, 0.20)
    cached_npv = 0.036418158579 if using_at_par_coupons else 0.036421429684
    assert abs(swaption.npv() - cached_npv) <= 1.0e-12

    ois = (
        MakeOIS(Period(10, _Y), v.ois_index)
        .with_fixed_rate(0.06)
        .with_effective_date(start_date)
        .with_payment_frequency(Frequency.Annual)
        .with_fixed_leg_day_count(v.fixed_day_count)
        .build()
    )
    ois_swaption = v.make_swaption(ois, exercise_date, 0.20)
    assert abs(ois_swaption.npv() - 0.014101075767) <= 1.0e-12


def test_vega() -> None:
    v = _CommonVars()
    shift = 1e-8
    tolerance = 0.015
    errors: list[str] = []
    for exercise, exercise_date, start_date in v.dates():
        for length in _LENGTHS:
            for strike in (0.03, 0.04, 0.05, 0.06, 0.07):
                for k, settlement in zip(_TYPES, (_PHYSICAL, _CASH), strict=True):
                    swap = v.make_swap(length, start_date, strike, 0.0, k)
                    for vol in (0.01, 0.20, 0.30, 0.70, 0.90):
                        swaption, swaption1, swaption2 = (
                            v.make_swaption(swap, exercise_date, x, settlement)
                            for x in (vol, vol - shift, vol + shift)
                        )
                        npv = swaption.npv()
                        numerical = (swaption2.npv() - swaption1.npv()) / (200.0 * shift)
                        # check only relevant vega; a value of 0 has none
                        if divide(numerical, npv) > 1.0e-7:
                            analytical = swaption.result("vega") / 100.0
                            discrepancy = abs(analytical - numerical) / numerical
                            if discrepancy > tolerance:
                                errors.append(
                                    f"{exercise} x {length} {k}, strike {strike}, volatility {vol}: "
                                    f"vega {analytical}, expected {numerical}"
                                )
    assert not errors, "\n".join(errors)


def test_cash_settled_swaptions() -> None:
    v = _CommonVars()
    strike = 0.05
    unadjusted, modified = BusinessDayConvention.Unadjusted, BusinessDayConvention.ModifiedFollowing
    swap_engine = DiscountingSwapEngine(v.term_structure)
    errors: list[str] = []
    for exercise, exercise_date, start_date in v.dates():
        for length in _LENGTHS:
            maturity = v.calendar.advance_period(start_date, length, v.floating_convention)
            float_schedule = Schedule.from_rule(
                start_date,
                maturity,
                v.floating_tenor,
                v.calendar,
                v.floating_convention,
                v.floating_convention,
                DateGeneration.Forward,
                False,
            )
            for convention, day_count in (
                (unadjusted, Thirty360(Convention.BondBasis)),
                (modified, Actual365Fixed()),
                (modified, Thirty360(Convention.BondBasis)),
                (unadjusted, Actual365Fixed()),
            ):
                fixed_schedule = Schedule.from_rule(
                    start_date,
                    maturity,
                    Period.from_frequency(v.fixed_frequency),
                    v.calendar,
                    convention,
                    convention,
                    DateGeneration.Forward,
                    True,
                )
                swap = VanillaSwap(
                    _TYPES[0],
                    v.nominal,
                    fixed_schedule,
                    strike,
                    day_count,
                    float_schedule,
                    v.index,
                    0.0,
                    v.index.day_counter(),
                )
                swap.set_pricing_engine(swap_engine)
                curve = FlatForward.from_rate(
                    v.settlement, swap.fair_rate(), day_count, Compounding.Compounded, v.fixed_frequency
                )

                # Annuity calculated by the swap
                annuity = swap.fixed_leg_bps() / 0.0001
                if swap.swap_type() == SwapType.Payer:
                    annuity = -annuity
                # Modified annuity (cash settlement)
                cash_annuity = sum(cf.amount() / strike * curve.discount(cf.date()) for cf in swap.fixed_leg())

                value_p = v.make_swaption(swap, exercise_date, 0.20).npv()
                value_c = v.make_swaption(swap, exercise_date, 0.20, _CASH).npv()
                # the NPV's ratio must be equal to annuities ratio
                if abs(cash_annuity / annuity - value_c / value_p) > 1e-10:
                    errors.append(
                        f"{exercise} x {length}, {convention.name}, {day_count.name()}: values {value_c} and {value_p}, "
                        f"annuities {cash_annuity} and {annuity}"
                    )
    assert not errors, "\n".join(errors)


def _check_implied_volatility(
    v: _CommonVars, make_swap: Callable[[Period, Date, float, SwapType], FixedVsFloatingSwap]
) -> None:
    max_evaluations = 100
    tolerance = 1.0e-08

    def price(swaption: Swaption, price_type: SwaptionPriceType) -> float:
        return swaption.npv() if price_type == SwaptionPriceType.Spot else swaption.result("forwardPrice")

    errors: list[str] = []
    for exercise, exercise_date, start_date in v.dates():
        for length in _LENGTHS:
            for strike in (0.02, 0.03, 0.04, 0.05, 0.06, 0.07):
                for k in _TYPES:
                    swap = make_swap(length, start_date, strike, k)
                    for settlement in (_PHYSICAL, _CASH):
                        for price_type in (SwaptionPriceType.Spot, SwaptionPriceType.Forward):
                            for vol in (0.01, 0.05, 0.10, 0.20, 0.30, 0.70, 0.90):
                                swaption = v.make_swaption(
                                    swap, exercise_date, vol, settlement, CashAnnuityModel.DiscountCurve
                                )
                                value = price(swaption, price_type)
                                what = (
                                    f"{exercise} x {length} {k}, {settlement}, {price_type.name}, strike {strike}, "
                                    f"volatility {vol}, price {value}"
                                )
                                impl_vol = 0.0
                                try:
                                    impl_vol = swaption.implied_volatility(
                                        value,
                                        v.term_structure,
                                        0.10,
                                        tolerance,
                                        max_evaluations,
                                        1.0e-7,
                                        4.0,
                                        VolatilityType.ShiftedLognormal,
                                        0.0,
                                        price_type,
                                    )
                                except LibraryException as e:
                                    # couldn't bracket?
                                    swaption.set_pricing_engine(v.make_engine(0.0, CashAnnuityModel.DiscountCurve))
                                    if abs(value - price(swaption, price_type)) < tolerance:
                                        # ok, just skip
                                        continue
                                    errors.append(f"{what}: {e}")
                                if abs(impl_vol - vol) > tolerance:
                                    # the difference might not matter
                                    swaption.set_pricing_engine(
                                        v.make_engine(impl_vol, CashAnnuityModel.DiscountCurve)
                                    )
                                    value2 = price(swaption, price_type)
                                    if abs(value - value2) > tolerance:
                                        errors.append(f"{what}: implied {impl_vol} with price {value2}")
    assert not errors, "\n".join(errors)


def test_implied_volatility() -> None:
    v = _CommonVars()

    def make_swap(length: Period, start_date: Date, strike: float, k: SwapType) -> VanillaSwap:
        return v.make_swap(length, start_date, strike, 0.0, k)

    _check_implied_volatility(v, make_swap)


def test_implied_volatility_ois() -> None:
    v = _CommonVars()

    def make_swap(length: Period, start_date: Date, strike: float, k: SwapType) -> OvernightIndexedSwap:
        return (
            MakeOIS(length, v.ois_index)
            .with_fixed_rate(strike)
            .with_effective_date(start_date)
            .with_payment_frequency(Frequency.Annual)
            .with_fixed_leg_day_count(v.fixed_day_count)
            .with_type(k)
            .build()
        )

    _check_implied_volatility(v, make_swap)


def _check_swaption_delta(
    engine_class: type[BlackSwaptionEngine | BachelierSwaptionEngine], use_bachelier_vol: bool
) -> None:
    """# C++ parity: ``checkSwaptionDelta``. It relinks the quote of the curve; here the quote takes the new value."""
    v = _CommonVars()
    bump = 1.0e-4
    epsilon = 1.0e-10
    projection_rate = 0.01
    projection_quote = SimpleQuote(projection_rate)
    projection_curve = FlatForward(v.today, projection_quote, Actual365Fixed())
    discount_curve = FlatForward(v.today, SimpleQuote(0.0085), Actual365Fixed())
    swap_engine = DiscountingSwapEngine(discount_curve)
    index = Euribor6M(projection_curve)
    settlements = (_PHYSICAL, (SettlementType.Cash, SettlementMethod.CollateralizedCashPrice))

    errors: list[str] = []
    for vol in (0.0, 0.10, 0.20, 0.30, 0.70, 0.90):
        volatility = vol / 100.0 if use_bachelier_vol else vol
        for exercise in _EXERCISES:
            exercise_date = v.calendar.advance_period(v.today, exercise)
            start_date = v.calendar.advance(exercise_date, 2, _D)
            for length in _LENGTHS:
                for strike in (0.03, 0.04, 0.05, 0.06, 0.07):
                    for k, settlement in zip(_TYPES, settlements, strict=True):
                        swaption_engine = engine_class(discount_curve, SimpleQuote(volatility))
                        projection_quote.set_value(projection_rate)
                        underlying = (
                            MakeVanillaSwap(length, index)
                            .with_fixed_rate(strike)
                            .with_effective_date(start_date)
                            .with_fixed_leg_tenor(Period(1, _Y))
                            .with_fixed_leg_day_count(Thirty360(Convention.BondBasis))
                            .with_floating_leg_spread(0.0)
                            .with_type(k)
                            .build()
                        )
                        underlying.set_pricing_engine(swap_engine)
                        fair_rate = underlying.fair_rate()

                        swaption = Swaption(underlying, EuropeanExercise(exercise_date), *settlement)
                        swaption.set_pricing_engine(swaption_engine)
                        value = swaption.npv()
                        delta = swaption.result("delta") * bump

                        projection_quote.set_value(projection_rate + bump)
                        bumped_fair_rate = underlying.fair_rate()
                        bumped_value = swaption.npv()
                        bumped_delta = swaption.result("delta") * bump

                        approx_delta = (bumped_value - value) / (bumped_fair_rate - fair_rate) * bump
                        lower_bound = min(delta, bumped_delta) - epsilon
                        upper_bound = max(delta, bumped_delta) + epsilon

                        # Based on the Mean Value Theorem, the below inequality should hold for any function that is
                        # monotonic in the area of the bump.
                        if not lower_bound < approx_delta < upper_bound:
                            errors.append(
                                f"{exercise} x {length} {k}, volatility {volatility}, strike {strike}, {settlement}: "
                                f"value {value}, delta {delta}, expected {approx_delta}"
                            )
    assert not errors, "\n".join(errors)


def test_swaption_delta_in_black_model() -> None:
    _check_swaption_delta(BlackSwaptionEngine, False)


def test_swaption_delta_in_bachelier_model() -> None:
    _check_swaption_delta(BachelierSwaptionEngine, True)


def test_make_swaption_with_exercise_calendar() -> None:
    # Use a specific date where TARGET and US Settlement diverge: 1Y advance from Oct 9, 2015 gives
    # Oct 10, 2016 (TARGET) vs Oct 11, 2016 (US), because Oct 10 is Columbus Day.
    today = Date.from_ymd(9, Month.October, 2015)
    ObservableSettings().evaluation_date = today
    swap_index = EuriborSwapIsdaFixA(Period(5, _Y), flat_rate(0.05, Actual365Fixed(), today))
    target_calendar = swap_index.fixing_calendar()
    us_calendar = UnitedStates(UnitedStates.Market.Settlement)
    modified = BusinessDayConvention.ModifiedFollowing

    # Default uses swap index's fixing calendar (TARGET)
    default_exercise = MakeSwaption(swap_index, Period(1, _Y), 0.05).build().exercise().dates()[0]
    assert default_exercise == target_calendar.advance(target_calendar.adjust(today), 1, _Y, modified)

    # With custom calendar, exercise date differs
    custom = MakeSwaption(swap_index, Period(1, _Y), 0.05).with_exercise_calendar(us_calendar).build()
    custom_exercise = custom.exercise().dates()[0]
    assert custom_exercise == us_calendar.advance(us_calendar.adjust(today), 1, _Y, modified)
    assert custom_exercise != default_exercise

    # Explicit with_exercise_date takes precedence over calendar
    explicit_date = target_calendar.advance(today, 6, _M)
    fixing_date = target_calendar.advance(today, 1, _Y)
    explicit = (
        MakeSwaption.from_fixing_date(swap_index, fixing_date, 0.05)
        .with_exercise_calendar(us_calendar)
        .with_exercise_date(explicit_date)
        .build()
    )
    assert explicit.exercise().dates()[0] == explicit_date
