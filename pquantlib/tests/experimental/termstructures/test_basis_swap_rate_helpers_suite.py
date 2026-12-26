"""The C++ tests of the basis-swap rate helpers.

# C++ parity: test-suite/basisswapratehelpers.cpp (v1.44.1), with its inputs.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest

from pquantlib.cashflows.coupon import Coupon
from pquantlib.cashflows.ibor_coupon import IborCoupon, IborLeg
from pquantlib.cashflows.overnight_indexed_coupon import OvernightIndexedCoupon, OvernightLeg
from pquantlib.cashflows.rate_averaging import RateAveraging
from pquantlib.cashflows.stub_ibor_coupon import StubIborCoupon, StubIndexSelection
from pquantlib.currencies.oceania import NZDCurrency
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.experimental.termstructures.basis_swap_rate_helpers import (
    IborIborBasisSwapRateHelper,
    OvernightIborBasisSwapRateHelper,
    OvernightOvernightBasisSwapRateHelper,
)
from pquantlib.indexes.ibor.bkbm import Bkbm1M, Bkbm3M, Bkbm6M
from pquantlib.indexes.ibor.fed_funds import FedFunds
from pquantlib.indexes.ibor.sofr import Sofr
from pquantlib.indexes.ibor.usd_libor import USDLibor
from pquantlib.indexes.ibor_index import IborIndex
from pquantlib.indexes.overnight_index import OvernightIndex
from pquantlib.instruments.swap import Leg, Swap
from pquantlib.math.interpolations.linear import LinearInterpolation
from pquantlib.math.interpolations.log_interpolation import LogLinearInterpolation
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.pricingengines.swap.discounting_swap_engine import DiscountingSwapEngine
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.protocols import YieldTermStructureProtocol
from pquantlib.termstructures.relinkable_yield_term_structure import RelinkableYieldTermStructure
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.termstructures.yield_.piecewise_yield_curve import PiecewiseYieldCurve
from pquantlib.termstructures.yield_.yield_traits import Discount, ZeroYield
from pquantlib.testing import tolerance
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.new_zealand import NewZealand
from pquantlib.time.calendars.united_states import UnitedStates
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.frequency import Frequency
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import MakeSchedule, Schedule
from pquantlib.time.time_unit import TimeUnit

_FOLLOWING = BusinessDayConvention.Following
_MODIFIED_FOLLOWING = BusinessDayConvention.ModifiedFollowing
_CALENDAR = UnitedStates(UnitedStates.Market.GovernmentBond)
_SETTLEMENT_DAYS = 2
_QUOTES = [(1, 0.0010), (2, 0.0012), (3, 0.0015), (5, 0.0015), (8, 0.0018), (10, 0.0020), (15, 0.0021), (20, 0.0021)]
_ON_QUOTES = [(1, 0.0008), (2, 0.0010), (3, 0.0011), (5, 0.0013), (10, 0.0015)]


@pytest.fixture(autouse=True)
def _evaluation_date() -> None:  # pyright: ignore[reportUnusedFunction]
    """C++ runs these on the current date, unless a test sets another one."""
    ObservableSettings().evaluation_date = Date.from_ymd(15, Month.January, 2024)


def _flat(rate: float) -> FlatForward:
    return FlatForward.from_rate(ObservableSettings().evaluation_date_or_today(), rate, Actual365Fixed())


def _years(n: int) -> Period:
    return Period(n, TimeUnit.Years)


def _months(n: int) -> Period:
    return Period(n, TimeUnit.Months)


def _spot() -> Date:
    return _CALENDAR.advance(ObservableSettings().evaluation_date_or_today(), _SETTLEMENT_DAYS, TimeUnit.Days)


def _schedule(maturity: Date, tenor: Period, rule: DateGeneration = DateGeneration.Backward) -> Schedule:
    return (
        MakeSchedule()
        .from_date(_spot())
        .to(maturity)
        .with_tenor(tenor)
        .with_calendar(_CALENDAR)
        .with_convention(_FOLLOWING)
        .with_rule(rule)
        .build()
    )


def _npv(leg1: Leg, leg2: Leg, discount_curve: YieldTermStructureProtocol) -> float:
    swap = Swap.from_legs(leg1, leg2)
    swap.set_pricing_engine(DiscountingSwapEngine(discount_curve))
    return swap.npv()


def _ibor(coupon: object) -> IborCoupon:
    assert isinstance(coupon, IborCoupon)
    return coupon


def _overnight(coupon: object) -> OvernightIndexedCoupon:
    assert isinstance(coupon, OvernightIndexedCoupon)
    return coupon


def _accrual_dates(coupon: object) -> tuple[Date, Date]:
    assert isinstance(coupon, Coupon)
    return coupon.accrual_start_date(), coupon.accrual_end_date()


def _check_ibor_ibor_bootstrap(bootstrap_base_curve: bool, payment_lag: int = 0) -> None:
    known_forecast_curve, discount_curve = _flat(0.01), _flat(0.005)
    base_curve, other_curve = (None, known_forecast_curve) if bootstrap_base_curve else (known_forecast_curve, None)
    helpers = [
        IborIborBasisSwapRateHelper(
            SimpleQuote(basis), _years(n), _SETTLEMENT_DAYS, _CALENDAR, _FOLLOWING, False,
            USDLibor(_months(3), base_curve), USDLibor(_months(6), other_curve), discount_curve, bootstrap_base_curve,
            None, DateGeneration.Backward, payment_lag,
        )
        for n, basis in _QUOTES
    ]  # fmt: skip
    curve = PiecewiseYieldCurve(
        ZeroYield, None, helpers, Actual365Fixed(), _CALENDAR, LinearInterpolation, settlement_days=0
    )
    base_index = USDLibor(_months(3), curve if bootstrap_base_curve else known_forecast_curve)
    other_index = USDLibor(_months(6), known_forecast_curve if bootstrap_base_curve else curve)
    for n, basis in _QUOTES:
        maturity = _spot() + _years(n)
        leg1 = (
            IborLeg(_schedule(maturity, base_index.tenor()), base_index)
            .with_spreads(basis)
            .with_notionals(100.0)
            .with_payment_lag(payment_lag)
            .build()
        )
        leg2 = (
            IborLeg(_schedule(maturity, other_index.tenor()), other_index)
            .with_notionals(100.0)
            .with_payment_lag(payment_lag)
            .build()
        )
        assert abs(_npv(leg1, leg2, discount_curve)) <= 1e-8, f"{n}-year(s) swap"


def _check_overnight_ibor_bootstrap(
    external_discount_curve: bool,
    bootstrap_base_curve: bool = False,
    payment_lag: int = 0,
    averaging_method: RateAveraging = RateAveraging.Compound,
    telescopic_value_dates: bool = False,
    link_discount_after_construction: bool = False,
) -> None:
    known_forecast_curve = _flat(0.01)
    discount_curve = _discount_link(external_discount_curve, link_discount_after_construction)
    base_curve, other_curve = (None, known_forecast_curve) if bootstrap_base_curve else (known_forecast_curve, None)
    helpers = [
        OvernightIborBasisSwapRateHelper(
            SimpleQuote(basis), _years(n), _SETTLEMENT_DAYS, _CALENDAR, _FOLLOWING, False, Sofr(base_curve),
            USDLibor(_months(6), other_curve), discount_curve, bootstrap_base_curve, payment_lag, None, None,
            DateGeneration.Backward, averaging_method, telescopic_value_dates,
        )
        for n, basis in _QUOTES
    ]  # fmt: skip
    curve = PiecewiseYieldCurve(
        ZeroYield, None, helpers, Actual365Fixed(), _CALENDAR, LinearInterpolation, settlement_days=0
    )
    if discount_curve is not None and link_discount_after_construction:
        # Built once with the curve itself for discounting.
        curve.discount(helpers[-1].pillar_date())
        discount_curve.link_to(_flat(0.005))
    base_index = Sofr(curve if bootstrap_base_curve else known_forecast_curve)
    other_index = USDLibor(_months(6), known_forecast_curve if bootstrap_base_curve else curve)
    for n, basis in _QUOTES:
        schedule = _schedule(_spot() + _years(n), other_index.tenor())
        leg1 = (
            OvernightLeg(schedule, base_index)
            .with_spreads(basis)
            .with_notionals(100.0)
            .with_payment_lag(payment_lag)
            .with_telescopic_value_dates(telescopic_value_dates and averaging_method == RateAveraging.Compound)
            .with_averaging_method(averaging_method)
            .build()
        )
        leg2 = IborLeg(schedule, other_index).with_notionals(100.0).with_payment_lag(payment_lag).build()
        npv = _npv(leg1, leg2, curve if discount_curve is None else discount_curve)
        assert abs(npv) <= 1e-8, f"{n}-year(s) swap"


def _check_overnight_overnight_bootstrap(
    external_discount_curve: bool, bootstrap_base_curve: bool, link_discount_after_construction: bool = False
) -> None:
    payment_lag, frequency = 2, Frequency.Quarterly
    base_averaging, other_averaging = RateAveraging.Simple, RateAveraging.Compound
    known_forecast_curve = _flat(0.01)
    discount_curve = _discount_link(external_discount_curve, link_discount_after_construction)
    base_curve, other_curve = (None, known_forecast_curve) if bootstrap_base_curve else (known_forecast_curve, None)
    helpers = [
        OvernightOvernightBasisSwapRateHelper(
            SimpleQuote(basis), _years(n), _SETTLEMENT_DAYS, _CALENDAR, _FOLLOWING, False, FedFunds(base_curve),
            Sofr(other_curve), discount_curve, bootstrap_base_curve, payment_lag, frequency, base_averaging,
            other_averaging,
        )
        for n, basis in _ON_QUOTES
    ]  # fmt: skip
    base_leg, other_leg = helpers[0].swap().legs()
    assert _overnight(base_leg[0]).averaging_method() == base_averaging
    assert _overnight(other_leg[0]).averaging_method() == other_averaging
    assert len(base_leg) == len(other_leg) == 4

    curve = PiecewiseYieldCurve(
        ZeroYield, None, helpers, Actual365Fixed(), _CALENDAR, LinearInterpolation, settlement_days=0
    )
    if discount_curve is not None and link_discount_after_construction:
        # Built once with the curve itself for discounting.
        curve.discount(helpers[-1].pillar_date())
        discount_curve.link_to(_flat(0.005))
    base_index = FedFunds(curve if bootstrap_base_curve else known_forecast_curve)
    other_index = Sofr(known_forecast_curve if bootstrap_base_curve else curve)
    for helper, (n, basis) in zip(helpers, _ON_QUOTES, strict=True):
        maturity = _CALENDAR.advance(_spot(), n, TimeUnit.Years, _FOLLOWING)
        schedule = _schedule(maturity, Period.from_frequency(frequency), DateGeneration.Forward)
        leg1 = (
            OvernightLeg(schedule, base_index)
            .with_notionals(100.0)
            .with_spreads(basis)
            .with_payment_lag(payment_lag)
            .with_averaging_method(base_averaging)
            .build()
        )
        leg2 = (
            OvernightLeg(schedule, other_index)
            .with_notionals(100.0)
            .with_payment_lag(payment_lag)
            .with_averaging_method(other_averaging)
            .build()
        )
        npv = _npv(leg1, leg2, curve if discount_curve is None else discount_curve)
        assert abs(npv) < 1e-8, f"{n}-year(s) swap"
        assert abs(helper.implied_quote() - basis) < 1e-8, f"{n}-year(s) helper"


def _discount_link(external_discount_curve: bool, link_after_construction: bool) -> RelinkableYieldTermStructure | None:
    if not external_discount_curve:
        return None
    return RelinkableYieldTermStructure(None if link_after_construction else _flat(0.005))


def test_ibor_ibor_base_curve_bootstrap() -> None:
    _check_ibor_ibor_bootstrap(True)


def test_ibor_ibor_other_curve_bootstrap() -> None:
    _check_ibor_ibor_bootstrap(False)


@pytest.mark.parametrize("bootstrap_base_curve", [True, False])
def test_ibor_ibor_bootstrap_with_payment_lag(bootstrap_base_curve: bool) -> None:
    _check_ibor_ibor_bootstrap(bootstrap_base_curve, 2)


def test_basis_swap_rate_helpers_reject_null_indexes() -> None:
    curve = _flat(0.01)
    overnight_index, ibor_index = Sofr(curve), USDLibor(_months(3), curve)
    basis = SimpleQuote(0.0010)

    def make_ibor_ibor_helper(base: IborIndex | None, other: IborIndex | None) -> None:
        IborIborBasisSwapRateHelper(
            basis, _years(2), 2, _CALENDAR, _FOLLOWING, False, base, other, curve, False
        )

    def make_overnight_ibor_helper(base: OvernightIndex | None, other: IborIndex | None) -> None:
        OvernightIborBasisSwapRateHelper(
            basis, _years(2), 2, _CALENDAR, _FOLLOWING, False, base, other, curve, False
        )

    with pytest.raises(LibraryException, match="null base ibor index"):
        make_ibor_ibor_helper(None, ibor_index)
    with pytest.raises(LibraryException, match="null other ibor index"):
        make_ibor_ibor_helper(ibor_index, None)
    with pytest.raises(LibraryException, match="null base overnight index"):
        make_overnight_ibor_helper(None, ibor_index)
    with pytest.raises(LibraryException, match="null other ibor index"):
        make_overnight_ibor_helper(overnight_index, None)


def _check_indexed_coupon_override(make_helper: Callable[[bool], Swap], legs: tuple[int, ...]) -> None:
    # Each helper is built against the opposite global setting, so the checks can only pass if the override wins.
    IborCoupon.Settings().create_at_par_coupons()
    indexed_swap = make_helper(True)
    IborCoupon.Settings().create_indexed_coupons()
    at_par_swap = make_helper(False)
    for i in legs:
        indexed_coupon, at_par_coupon = _ibor(indexed_swap.leg(i)[0]), _ibor(at_par_swap.leg(i)[0])
        assert indexed_coupon.fixing_end_date() == indexed_coupon.fixing_maturity_date()
        assert at_par_coupon.fixing_end_date() != at_par_coupon.fixing_maturity_date()


def test_ibor_ibor_indexed_coupon_override() -> None:
    # Spot is the last UK business day of the month, so the end-of-month rule of the index makes the two dates differ.
    ObservableSettings().evaluation_date = Date.from_ymd(27, Month.January, 2010)
    curve = _flat(0.01)

    def make_helper(use_indexed_coupons: bool) -> Swap:
        return IborIborBasisSwapRateHelper(
            SimpleQuote(0.0010), _years(2), 2, _CALENDAR, _FOLLOWING, False, USDLibor(_months(3), curve),
            USDLibor(_months(6), curve), curve, False, use_indexed_coupons,
        ).swap()  # fmt: skip

    _check_indexed_coupon_override(make_helper, (0, 1))


def test_overnight_ibor_indexed_coupon_override() -> None:
    ObservableSettings().evaluation_date = Date.from_ymd(27, Month.January, 2010)
    curve = _flat(0.01)

    def make_helper(use_indexed_coupons: bool) -> Swap:
        return OvernightIborBasisSwapRateHelper(
            SimpleQuote(0.0010), _years(2), 2, _CALENDAR, _FOLLOWING, False, Sofr(curve),
            USDLibor(_months(3), curve), curve, False, 0, Frequency.Annual, use_indexed_coupons,
        ).swap()  # fmt: skip

    _check_indexed_coupon_override(make_helper, (1,))


def test_overnight_ibor_different_payment_frequencies() -> None:
    ObservableSettings().evaluation_date = Date.from_ymd(27, Month.January, 2010)
    curve = _flat(0.01)

    def leg_sizes(frequency: Frequency) -> list[int]:
        helper = OvernightIborBasisSwapRateHelper(
            SimpleQuote(0.0010), _years(2), 2, _CALENDAR, _FOLLOWING, False, Sofr(curve),
            USDLibor(_months(3), curve), curve, False, 0, frequency,
        )  # fmt: skip
        return [len(leg) for leg in helper.swap().legs()]

    # The overnight leg pays with this frequency, the ibor leg at the tenor of its index.
    assert leg_sizes(Frequency.Annual) == [2, 8]
    assert leg_sizes(Frequency.NoFrequency) == [1, 8]


def _first_accrual_ends(swap: Swap) -> list[Date]:
    return [_accrual_dates(leg[0])[1] for leg in swap.legs()]


def test_overnight_ibor_date_generation_rule() -> None:
    ObservableSettings().evaluation_date = Date.from_ymd(27, Month.January, 2010)
    curve = _flat(0.01)

    def make_helper(rule: DateGeneration) -> OvernightIborBasisSwapRateHelper:
        # 18M against an annual frequency, and an annual index, leave a six-month stub on both legs.
        return OvernightIborBasisSwapRateHelper(
            SimpleQuote(0.0010), _months(18), 2, _CALENDAR, _FOLLOWING, False, Sofr(curve), USDLibor(_years(1), curve),
            curve, False, 0, Frequency.Annual, None, rule,
        )  # fmt: skip

    backward, forward = make_helper(DateGeneration.Backward), make_helper(DateGeneration.Forward)
    assert [len(leg) for h in (backward, forward) for leg in h.swap().legs()] == [2, 2, 2, 2]
    assert _first_accrual_ends(backward.swap()) == [_CALENDAR.adjust(_spot() + _months(6), _FOLLOWING)] * 2
    assert _first_accrual_ends(forward.swap()) == [_CALENDAR.adjust(_spot() + _years(1), _FOLLOWING)] * 2
    expected_maturity = _CALENDAR.adjust(_spot() + _months(18), _FOLLOWING)
    assert backward.maturity_date() == forward.maturity_date() == expected_maturity


def test_overnight_ibor_bootstrap_without_discount_curve() -> None:
    _check_overnight_ibor_bootstrap(False)


def test_overnight_ibor_bootstrap_with_discount_curve() -> None:
    _check_overnight_ibor_bootstrap(True)


def test_overnight_ibor_bootstrap_with_late_linked_discount_curve() -> None:
    _check_overnight_ibor_bootstrap(True, link_discount_after_construction=True)


def test_overnight_ibor_base_curve_bootstrap_without_discount_curve() -> None:
    _check_overnight_ibor_bootstrap(False, True)


def test_overnight_ibor_base_curve_bootstrap_with_discount_curve() -> None:
    _check_overnight_ibor_bootstrap(True, True)


@pytest.mark.parametrize("bootstrap_base_curve", [False, True])
@pytest.mark.parametrize("external_discount_curve", [False, True])
def test_overnight_ibor_bootstrap_with_payment_lag(external_discount_curve: bool, bootstrap_base_curve: bool) -> None:
    _check_overnight_ibor_bootstrap(external_discount_curve, bootstrap_base_curve, 2)


def _check_interpolated_stub(coupon: object, short: IborIndex, long: IborIndex) -> None:
    assert isinstance(coupon, StubIborCoupon)
    fixing_date = coupon.fixing_date()
    start, end = _accrual_dates(coupon)
    short_maturity, long_maturity = short.maturity_date(start), long.maturity_date(start)
    assert short_maturity < end < long_maturity
    weight = (end - short_maturity) / (long_maturity - short_maturity)
    short_fixing = short.fixing(fixing_date)
    expected = short_fixing + (long.fixing(fixing_date) - short_fixing) * weight
    assert abs(coupon.index_fixing() - expected) < 1e-14


def test_overnight_ibor_stub_index_bootstrap() -> None:
    calendar = NewZealand()
    short_forecast_curve, ibor_forecast_curve = _flat(0.02), _flat(0.04)
    overnight = OvernightIndex("Nzionia", 0, NZDCurrency(), calendar, Actual365Fixed())
    bkbm1m, bkbm3m = Bkbm1M(short_forecast_curve), Bkbm3M(ibor_forecast_curve)
    selection = StubIndexSelection(StubIndexSelection.Convention.Interpolated, [bkbm1m, bkbm3m])

    def make_helper(
        basis: float, tenor: Period, index: OvernightIndex, bootstrap_base_curve: bool
    ) -> OvernightIborBasisSwapRateHelper:
        return OvernightIborBasisSwapRateHelper(
            SimpleQuote(basis), tenor, 0, calendar, _MODIFIED_FOLLOWING, False, index, bkbm3m, None,
            bootstrap_base_curve, 0, None, True, DateGeneration.Backward, RateAveraging.Compound, False, False,
            selection,
        )  # fmt: skip

    # The overnight curve is bootstrapped; the ibor leg is exogenous.
    helpers = [
        make_helper(10e-4, _months(6), overnight, True),
        make_helper(12e-4, _months(8), overnight, True),
        make_helper(15e-4, _years(1), overnight, True),
    ]
    # The backward quarterly ibor schedule of the 8M helper has a broken front period.
    _check_interpolated_stub(helpers[1].swap().leg(1)[0], bkbm1m, bkbm3m)

    curve = PiecewiseYieldCurve(
        Discount, None, helpers, Actual365Fixed(), calendar, LogLinearInterpolation, settlement_days=0
    )
    curve.discount(1.0)
    for h in helpers:
        tolerance.tight(h.implied_quote(), h.quote().value())

    # The selection is refused when the ibor forecast curve is the one being bootstrapped.
    with_curve = OvernightIndex("Nzionia", 0, NZDCurrency(), calendar, Actual365Fixed(), short_forecast_curve)
    with pytest.raises(LibraryException, match="stub index conventions are not supported"):
        make_helper(10e-4, _months(8), with_curve, False)


def test_ibor_ibor_stub_index_bootstrap() -> None:
    calendar = NewZealand()
    discount_curve = _flat(0.03)
    bkbm1m, bkbm3m, bkbm6m = Bkbm1M(_flat(0.02)), Bkbm3M(), Bkbm6M(_flat(0.04))
    other_config = StubIndexSelection(StubIndexSelection.Convention.Interpolated, [bkbm1m, bkbm6m])

    def make_helper(
        basis: float, tenor: Period, base_stubs: StubIndexSelection, other_stubs: StubIndexSelection
    ) -> IborIborBasisSwapRateHelper:
        # The base (3M) curve is bootstrapped; the 6M leg is exogenous.
        return IborIborBasisSwapRateHelper(
            SimpleQuote(basis), tenor, 0, calendar, _MODIFIED_FOLLOWING, False, bkbm3m, bkbm6m, discount_curve, True,
            True, DateGeneration.Backward, 0, base_stubs, other_stubs,
        )  # fmt: skip

    none = StubIndexSelection()
    helpers = [
        make_helper(10e-4, _months(6), none, other_config),
        make_helper(12e-4, _months(8), none, other_config),
        make_helper(15e-4, _years(1), none, other_config),
    ]
    # The backward semiannual schedule of the 8M helper has a broken front period on the 6M leg.
    _check_interpolated_stub(helpers[1].swap().leg(1)[0], bkbm1m, bkbm6m)

    curve = PiecewiseYieldCurve(
        ZeroYield, None, helpers, Actual365Fixed(), calendar, LinearInterpolation, settlement_days=0
    )
    curve.discount(1.0)
    for h in helpers:
        assert abs(h.implied_quote() - h.quote().value()) < 1e-10

    # The selection is refused on the leg whose curve is being bootstrapped.
    with pytest.raises(LibraryException, match="stub index conventions are not supported"):
        make_helper(10e-4, _months(8), other_config, none)


def test_overnight_ibor_averaging_and_telescopic_value_dates() -> None:
    curve = _flat(0.01)
    overnight_index, ibor_index = Sofr(curve), USDLibor(_months(3), curve)

    def make_helper(averaging: RateAveraging, telescopic: bool) -> OvernightIborBasisSwapRateHelper:
        return OvernightIborBasisSwapRateHelper(
            SimpleQuote(0.0010), _years(2), 2, _CALENDAR, _FOLLOWING, False, overnight_index, ibor_index, curve, False,
            0, Frequency.Annual, None, DateGeneration.Backward, averaging, telescopic,
        )  # fmt: skip

    def coupon(helper: OvernightIborBasisSwapRateHelper) -> OvernightIndexedCoupon:
        return _overnight(helper.swap().leg(0)[0])

    full_simple = coupon(make_helper(RateAveraging.Simple, False))
    telescopic_simple = coupon(make_helper(RateAveraging.Simple, True))
    full_compounded = coupon(make_helper(RateAveraging.Compound, False))
    helper = make_helper(RateAveraging.Compound, True)
    assert full_simple.averaging_method() == RateAveraging.Simple
    assert full_compounded.averaging_method() == RateAveraging.Compound
    assert len(telescopic_simple.value_dates()) == len(full_simple.value_dates())
    assert len(coupon(helper).value_dates()) < len(full_compounded.value_dates())

    last_base, last_other = _overnight(helper.swap().leg(0)[-1]), _ibor(helper.swap().leg(1)[-1])
    last_fixing_end = overnight_index.maturity_date(overnight_index.value_date(last_base.fixing_date()))
    assert helper.latest_relevant_date() == max(
        helper.maturity_date(), last_base.date(), last_other.date(), last_fixing_end, last_other.fixing_end_date()
    )

    _check_overnight_ibor_bootstrap(True, False, 0, RateAveraging.Simple, True)


@pytest.mark.parametrize("external_discount_curve", [False, True])
def test_overnight_overnight_other_curve_bootstrap(external_discount_curve: bool) -> None:
    _check_overnight_overnight_bootstrap(external_discount_curve, False)


@pytest.mark.parametrize("external_discount_curve", [False, True])
def test_overnight_overnight_base_curve_bootstrap(external_discount_curve: bool) -> None:
    _check_overnight_overnight_bootstrap(external_discount_curve, True)


def test_overnight_overnight_bootstrap_with_late_linked_discount_curve() -> None:
    _check_overnight_overnight_bootstrap(True, False, link_discount_after_construction=True)


def test_overnight_overnight_date_generation_rule() -> None:
    ObservableSettings().evaluation_date = Date.from_ymd(27, Month.January, 2010)
    curve = _flat(0.01)
    terms = (
        SimpleQuote(0.0010), _months(18), 2, _CALENDAR, _FOLLOWING, False, FedFunds(curve), Sofr(curve), curve,
    )  # fmt: skip

    def make_helper(rule: DateGeneration) -> OvernightOvernightBasisSwapRateHelper:
        return OvernightOvernightBasisSwapRateHelper(
            *terms, False, 0, Frequency.Annual, RateAveraging.Compound, RateAveraging.Compound, False, rule
        )

    backward, forward = make_helper(DateGeneration.Backward), make_helper(DateGeneration.Forward)
    default = OvernightOvernightBasisSwapRateHelper(*terms)
    assert [len(leg) for h in (backward, default, forward) for leg in h.swap().legs()] == [2] * 6
    assert _first_accrual_ends(backward.swap()) == [_CALENDAR.adjust(_spot() + _months(6), _FOLLOWING)] * 2
    assert _first_accrual_ends(default.swap()) == _first_accrual_ends(backward.swap())
    assert _first_accrual_ends(forward.swap()) == [_CALENDAR.adjust(_spot() + _years(1), _FOLLOWING)] * 2
    expected_maturity = _CALENDAR.adjust(_spot() + _months(18), _FOLLOWING)
    assert [h.maturity_date() for h in (backward, default, forward)] == [expected_maturity] * 3


def test_overnight_overnight_no_frequency() -> None:
    curve = _flat(0.01)
    helper = OvernightOvernightBasisSwapRateHelper(
        SimpleQuote(0.0010), _years(5), 2, _CALENDAR, _FOLLOWING, False, FedFunds(curve), Sofr(curve), curve, False, 0,
        Frequency.NoFrequency,
    )  # fmt: skip
    for leg in helper.swap().legs():
        assert len(leg) == 1
        assert _accrual_dates(leg[0]) == (helper.earliest_date(), helper.maturity_date())


def test_overnight_overnight_telescopic_value_dates_with_simple_averaging() -> None:
    base_index = FedFunds(_flat(0.01))

    def coupons(telescopic: bool) -> list[OvernightIndexedCoupon]:
        helper = OvernightOvernightBasisSwapRateHelper(
            SimpleQuote(0.0010), _years(1), 2, _CALENDAR, _FOLLOWING, False, base_index, Sofr(), None, False, 0,
            Frequency.Annual, RateAveraging.Simple, RateAveraging.Compound, telescopic,
        )  # fmt: skip
        return [_overnight(leg[0]) for leg in helper.swap().legs()]

    full_simple, full_compounded = coupons(False)
    telescopic_simple, telescopic_compounded = coupons(True)
    assert len(telescopic_simple.value_dates()) == len(full_simple.value_dates())
    assert len(telescopic_compounded.value_dates()) < len(full_compounded.value_dates())
    assert abs(telescopic_simple.rate() - full_simple.rate()) < 1.0e-14


def test_overnight_ibor_margin_on_ibor_leg() -> None:
    quotes = [(1, -0.0010), (2, -0.0012), (5, -0.0015), (10, -0.0020)]
    known_forecast_curve, discount_curve = _flat(0.01), _flat(0.005)
    base_index = Sofr(known_forecast_curve)
    helpers = [
        OvernightIborBasisSwapRateHelper(
            SimpleQuote(basis), _years(n), _SETTLEMENT_DAYS, _CALENDAR, _FOLLOWING, False, base_index,
            USDLibor(_months(6)), discount_curve, False, 0, None, None, DateGeneration.Backward,
            RateAveraging.Compound, False, True,
        )
        for n, basis in quotes
    ]  # fmt: skip
    curve = PiecewiseYieldCurve(
        ZeroYield, None, helpers, Actual365Fixed(), _CALENDAR, LinearInterpolation, settlement_days=0
    )
    other_index = USDLibor(_months(6), curve)
    for n, basis in quotes:
        schedule = _schedule(_spot() + _years(n), other_index.tenor())
        leg1 = OvernightLeg(schedule, base_index).with_notionals(100.0).build()
        leg2 = IborLeg(schedule, other_index).with_spreads(basis).with_notionals(100.0).build()
        assert abs(_npv(leg1, leg2, discount_curve)) <= 1e-8, f"{n}-year(s) swap"
