"""Swaps, and what is built from them, refuse the same things as C++, with the same words.

Reference: ``migration-harness/cpp/probes/java/instruments/swap_messages_probe.cpp``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from functools import partial
from math import isnan
from typing import Any, cast

import pytest

from pquantlib.cashflows.cash_flow import CashFlow
from pquantlib.cashflows.coupon import Coupon
from pquantlib.cashflows.rate_averaging import RateAveraging
from pquantlib.cashflows.simple_cash_flow import SimpleCashFlow
from pquantlib.currencies.europe import EURCurrency
from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.thirty_360 import Convention, Thirty360
from pquantlib.exceptions import LibraryException
from pquantlib.indexes.equity_index import EquityIndex
from pquantlib.indexes.ibor.estr import Estr
from pquantlib.indexes.ibor.euribor import Euribor, Euribor1M, Euribor6M
from pquantlib.indexes.inflation.cpi import InterpolationType
from pquantlib.indexes.inflation.eu_hicp import EUHICP
from pquantlib.indexes.inflation.inflation_index import YoYInflationIndex
from pquantlib.indexes.swap.euribor_swap_isda_fix_a import EuriborSwapIsdaFixA
from pquantlib.instruments.bond import BondPrice, BondPriceType
from pquantlib.instruments.bond_forward import BondForward
from pquantlib.instruments.bonds.btp import BTP, RendistatoBasket
from pquantlib.instruments.bonds.fixed_rate_bond import FixedRateBond
from pquantlib.instruments.callability import Callability, CallabilityType
from pquantlib.instruments.composite_instrument import CompositeInstrument
from pquantlib.instruments.cpi_swap import CPISwap, CPISwapArguments, CPISwapResults
from pquantlib.instruments.equity_total_return_swap import EquityTotalReturnSwap
from pquantlib.instruments.fixed_vs_floating_swap import (
    FixedVsFloatingSwap,
    FixedVsFloatingSwapArguments,
)
from pquantlib.instruments.instrument import Instrument, InstrumentResults
from pquantlib.instruments.make_cms import MakeCms
from pquantlib.instruments.make_multiple_resets_swap import MakeMultipleResetsSwap
from pquantlib.instruments.make_ois import MakeOIS
from pquantlib.instruments.make_vanilla_swap import MakeVanillaSwap
from pquantlib.instruments.multiple_resets_swap import MultipleResetsSwap
from pquantlib.instruments.overnight_indexed_swap import OvernightIndexedSwap
from pquantlib.instruments.swap import Swap, SwapArguments, SwapEngine, SwapType
from pquantlib.instruments.vanilla_swap import VanillaSwap
from pquantlib.instruments.year_on_year_inflation_swap import (
    YearOnYearInflationSwap,
    YearOnYearInflationSwapArguments,
    YearOnYearInflationSwapResults,
)
from pquantlib.instruments.zero_coupon_inflation_swap import ZeroCouponInflationSwap
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.position import PositionType
from pquantlib.pricingengines.bond.discounting_bond_engine import DiscountingBondEngine
from pquantlib.pricingengines.generic_engine import GenericEngine
from pquantlib.pricingengines.pricing_engine import PricingEngineArguments
from pquantlib.pricingengines.swap.discounting_swap_engine import DiscountingSwapEngine
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.inflation.interpolated_yoy_inflation_curve import (
    InterpolatedYoYInflationCurve,
)
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing.reference_reader import load
from pquantlib.testing.tolerance import tight
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendar import Calendar, EmptyCalendar
from pquantlib.time.calendars.null_calendar import NullCalendar
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.compounding import Compounding
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.frequency import Frequency
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import Schedule
from pquantlib.time.time_unit import TimeUnit

_CASES: dict[str, Any] = {
    c["name"]: c["expected"] for c in load("java/instruments/swap/messages")["cases"]
}
_TODAY = Date.from_ymd(16, Month.September, 2015)
_START = Date.from_ymd(18, Month.September, 2015)
_END = Date.from_ymd(18, Month.September, 2018)
_SATURDAY = Date.from_ymd(31, Month.October, 2020)
_FOLLOWING = BusinessDayConvention.Following
_MODIFIED = BusinessDayConvention.ModifiedFollowing
_THIRTY = Thirty360(Convention.BondBasis)
_FIXED = Actual365Fixed()
_LAG = Period(3, TimeUnit.Months)
_YEARLY = Period(1, TimeUnit.Years)
_HALF_YEARLY = Period(6, TimeUnit.Months)
_FIVE = Period(5, TimeUnit.Years)


@pytest.fixture(autouse=True)
def _pin_eval_date() -> Iterator[None]:  # pyright: ignore[reportUnusedFunction]
    settings = ObservableSettings()
    before = settings.evaluation_date
    settings.evaluation_date = _TODAY
    yield
    settings.evaluation_date = before


def _raise(case: str, call: Callable[[], object]) -> None:
    expected = _CASES[case]
    if expected == "no error":
        call()
        return
    with pytest.raises(LibraryException) as e:
        call()
    assert str(e.value) == expected["error"]


def _curve(rate: float = 0.03) -> FlatForward:
    return FlatForward.from_rate(_TODAY, rate, _FIXED)


def _schedule(tenor: Period) -> Schedule:
    return Schedule.from_rule(
        _START, _END, tenor, TARGET(), _MODIFIED, _MODIFIED, DateGeneration.Forward, False
    )


def _swap() -> Swap:
    leg: list[CashFlow] = [SimpleCashFlow(1.0, _TODAY + 100)]
    return Swap.from_legs(leg, leg)


def _price(engine: SwapEngine) -> float:
    swap = _swap()
    swap.set_pricing_engine(engine)
    return swap.npv()


class _BareArguments(PricingEngineArguments):
    def validate(self) -> None: ...


def _of_different_sizes() -> None:
    arguments = SwapArguments()
    arguments.legs = [[], []]
    arguments.payer = [1.0]
    arguments.validate()


_SWAPS: dict[str, Callable[[], object]] = {
    "sizes": lambda: Swap.from_multi([_swap().leg(0), _swap().leg(1)], [True]),
    "leg": lambda: _swap().leg(2),
    "payer": lambda: _swap().payer(3),
    "leg npv": lambda: _swap().leg_npv(2),
    "leg bps": lambda: _swap().leg_bps(2),
    "start discounts": lambda: _swap().start_discounts(2),
    "end discounts": lambda: _swap().end_discounts(2),
    "argument type": lambda: _swap().setup_arguments(_BareArguments()),
    "arguments": _of_different_sizes,
    "start of no legs": lambda: Swap.from_multi([], []).start_date(),
    "maturity of no legs": lambda: Swap.from_multi([], []).maturity_date(),
    "no curve": lambda: _price(DiscountingSwapEngine(None)),
    "settlement date": lambda: _price(DiscountingSwapEngine(_curve(), False, _TODAY - 1)),
    "npv date": lambda: _price(DiscountingSwapEngine(_curve(), False, _TODAY + 1, _TODAY - 2)),
}


@pytest.mark.parametrize("case", list(_SWAPS))
def test_swap_messages(case: str) -> None:
    _raise(f"swap/{case}", _SWAPS[case])


@pytest.mark.parametrize("j", [-1, -2])
def test_a_negative_number_is_no_leg(j: int) -> None:
    """C++ takes an unsigned number."""
    swap = _swap()
    for f in (swap.leg, swap.payer, swap.leg_npv, swap.leg_bps, swap.start_discounts, swap.end_discounts):
        with pytest.raises(LibraryException, match="doesn't exist"):
            f(j)


def test_swap_type() -> None:
    assert f"{SwapType.Payer} {SwapType.Receiver}" == _CASES["swap/type"]


def test_fixed_against_floating_needs_an_index() -> None:
    _raise(
        "fixed/no index",
        lambda: VanillaSwap(
            SwapType.Payer, 1.0, _schedule(_YEARLY), 0.02, _THIRTY, _schedule(_HALF_YEARLY),
            cast(Any, None), 0.0, Actual360(),
        ),
    )


@pytest.mark.parametrize("case", [c for c in _CASES if c.startswith("fixed/arguments/")])
def test_fixed_against_floating_arguments(case: str) -> None:
    arguments = FixedVsFloatingSwapArguments()
    names = (
        "fixed_nominals", "fixed_reset_dates", "fixed_pay_dates", "fixed_coupons", "floating_nominals",
        "floating_reset_dates", "floating_fixing_dates", "floating_pay_dates", "floating_accrual_times",
        "floating_spreads", "floating_coupons",
    )
    changed = case.rsplit("/", maxsplit=1)[-1].replace(" ", "_")
    for name in names:
        value = _TODAY if name.endswith("dates") else 0.0
        setattr(arguments, name, [value] * (1 if name == changed else 2))
    _raise(case, arguments.validate)


# --- inflation ----------------------------------------------------------------


def _yoy_index(*, with_curve: bool = True) -> YoYInflationIndex:
    curve = InterpolatedYoYInflationCurve(
        reference_date=_TODAY,
        dates=[Date.from_ymd(1, Month.June, 2015), Date.from_ymd(1, Month.June, 2020)],
        rates=[0.02, 0.03],
        frequency=Frequency.Monthly,
        day_counter=_FIXED,
    )
    return YoYInflationIndex.from_underlying(EUHICP(), ts=curve if with_curve else None)


def _yoy_swap(*, with_curve: bool = True) -> YearOnYearInflationSwap:
    return YearOnYearInflationSwap(
        type_=SwapType.Payer,
        nominal=100.0,
        fixed_schedule=_schedule(_YEARLY),
        fixed_rate=0.02,
        fixed_day_count=_THIRTY,
        yoy_schedule=_schedule(_YEARLY),
        yoy_index=_yoy_index(with_curve=with_curve),
        observation_lag=_LAG,
        interpolation=InterpolationType.Flat,
        spread=0.001,
        yoy_day_count=Actual360(),
        payment_calendar=TARGET(),
    )


@pytest.mark.parametrize("case", [c for c in _CASES if c.startswith("yoy/arguments/")])
def test_year_on_year_arguments(case: str) -> None:
    arguments = YearOnYearInflationSwapArguments()
    changed = case.rsplit("/", maxsplit=1)[-1].replace(" ", "_")
    names = (
        "fixed_reset_dates", "fixed_pay_dates", "fixed_coupons", "yoy_reset_dates", "yoy_fixing_dates",
        "yoy_pay_dates", "yoy_accrual_times", "yoy_spreads", "yoy_coupons",
    )
    for name in names:
        value = _TODAY if name.endswith("dates") else 0.0
        setattr(arguments, name, [value] * (1 if name == changed else 2))
    arguments.nominal = None if changed == "nominal" else 1.0
    _raise(case, arguments.validate)


def test_year_on_year_gives_its_arguments() -> None:
    expected = _CASES["yoy/filled arguments"]
    arguments = YearOnYearInflationSwapArguments()
    _yoy_swap().setup_arguments(arguments)
    assert int(arguments.type) == expected.pop("type")
    for name, values in expected.items():
        actual = getattr(arguments, name)
        if name.endswith("dates"):
            assert [d.serial_number() for d in actual] == values, name
        elif name == "nominal":
            tight(actual, values)
        else:
            assert len(actual) == len(values)
            for a, b in zip(actual, values, strict=True):
                tight(a, b)


def test_year_on_year_coupons_without_a_curve() -> None:
    arguments = YearOnYearInflationSwapArguments()
    _yoy_swap(with_curve=False).setup_arguments(arguments)
    assert [c is None for c in arguments.yoy_coupons] == _CASES["yoy/coupons without a curve"]


class _GivenYoY(GenericEngine[YearOnYearInflationSwapArguments, YearOnYearInflationSwapResults]):
    def __init__(self) -> None:
        super().__init__(YearOnYearInflationSwapArguments(), YearOnYearInflationSwapResults())

    def calculate(self) -> None:
        self._results.value = 3.0
        self._results.fair_rate = 0.0123
        self._results.fair_spread = 0.0045


class _GivenCpi(GenericEngine[CPISwapArguments, CPISwapResults]):
    def __init__(self) -> None:
        super().__init__(CPISwapArguments(), CPISwapResults())

    def calculate(self) -> None:
        self._results.value = 3.0
        self._results.fair_rate = 0.0123
        self._results.fair_spread = 0.0045


def test_year_on_year_takes_the_fair_values_of_the_engine() -> None:
    swap = _yoy_swap()
    swap.set_pricing_engine(_GivenYoY())
    assert [swap.npv(), swap.fair_rate(), swap.fair_spread()] == _CASES["yoy/results of the engine"]
    _raise("yoy/no leg results", swap.fixed_leg_npv)


def _cpi_swap(floating: Schedule, fixed: Schedule) -> CPISwap:
    return CPISwap(
        type_=SwapType.Payer,
        nominal=100.0,
        subtract_inflation_nominal=True,
        spread=0.001,
        float_day_count=Actual360(),
        float_schedule=floating,
        float_payment_roll=_MODIFIED,
        fixing_days=2,
        float_index=Euribor.six_months(_curve()),
        fixed_rate=0.01,
        base_cpi=100.0,
        fixed_day_count=_THIRTY,
        fixed_schedule=fixed,
        fixed_payment_roll=_MODIFIED,
        observation_lag=_LAG,
        fixed_index=EUHICP(),
        observation_interpolation=InterpolationType.Flat,
    )


def test_cpi_swap() -> None:
    _raise("cpi/no float schedule", lambda: _cpi_swap(Schedule([]), _schedule(_YEARLY)))
    _raise("cpi/no fixed schedule", lambda: _cpi_swap(_schedule(_HALF_YEARLY), Schedule([])))
    swap = _cpi_swap(_schedule(_HALF_YEARLY), _schedule(_YEARLY))
    swap.set_pricing_engine(_GivenCpi())
    assert [swap.npv(), swap.fair_rate(), swap.fair_spread()] == _CASES["cpi/results of the engine"]


def _zero_swap(
    convention: BusinessDayConvention = _FOLLOWING,
    inf_convention: BusinessDayConvention | None = None,
    inf_calendar: Calendar | None = None,
    lag: Period = _LAG,
    interpolation: InterpolationType = InterpolationType.Flat,
) -> ZeroCouponInflationSwap:
    return ZeroCouponInflationSwap(
        type_=SwapType.Payer,
        nominal=100.0,
        start_date=_START,
        maturity=_SATURDAY,
        fix_calendar=TARGET(),
        fix_convention=convention,
        day_counter=_FIXED,
        fixed_rate=0.02,
        index=EUHICP(),
        observation_lag=lag,
        observation_interpolation=interpolation,
        inf_calendar=inf_calendar,
        inf_convention=inf_convention,
    )


@pytest.mark.parametrize("case", [c for c in _CASES if c.startswith("zero/dates/")])
def test_zero_coupon_dates(case: str) -> None:
    """``Following`` for the inflation leg stands for the convention of the fixed leg."""
    _, _, fixed, inflation, calendar = case.split("/")
    for empty in (None, EmptyCalendar()):
        swap = _zero_swap(
            BusinessDayConvention[fixed],
            BusinessDayConvention[inflation],
            NullCalendar() if calendar == "own" else empty,
        )
        dates = [leg[0].date().serial_number() for leg in (swap.fixed_leg(), swap.inflation_leg())]
        assert dates == _CASES[case]


class _NoDiscounts(SwapEngine):
    def calculate(self) -> None:
        self._results.value = 1.0


def test_zero_coupon_messages() -> None:
    _raise(
        "zero/linear lag",
        lambda: _zero_swap(lag=Period(1, TimeUnit.Months), interpolation=InterpolationType.Linear),
    )
    _raise("zero/flat lag", lambda: _zero_swap(lag=Period(2, TimeUnit.Weeks)))
    swap = _zero_swap()
    swap.set_pricing_engine(_NoDiscounts())
    _raise("zero/fixed leg bps", swap.fixed_leg_bps)


# --- total return of an equity index --------------------------------------------


def _total(nominal: float, schedule: Schedule, calendar: Calendar | None) -> EquityTotalReturnSwap:
    return EquityTotalReturnSwap.with_ibor_index(
        SwapType.Payer,
        nominal,
        schedule,
        EquityIndex("eqIndex", TARGET(), EURCurrency(), _curve()),
        Euribor.six_months(_curve()),
        Actual360(),
        0.0,
        1.0,
        calendar,
    )


@pytest.mark.parametrize("empty", [None, EmptyCalendar()])
def test_equity_total_return_swap(empty: Calendar | None) -> None:
    bare = Schedule([_START, Date.from_ymd(18, Month.March, 2016)], calendar=EmptyCalendar())
    _raise("equity/negative nominal", lambda: _total(-1.0, _schedule(_HALF_YEARLY), empty))
    _raise("equity/no calendar", lambda: _total(1.0, bare, empty))
    _raise("equity/payment calendar", lambda: _total(1.0, bare, TARGET()))
    swap = _total(1.0, _schedule(_HALF_YEARLY), empty)
    assert swap.equity_leg()[0].date().serial_number() == _CASES["equity/calendar of the schedule"]


# --- composite instruments --------------------------------------------------------


class _Switch(Instrument):
    """An instrument that is told whether it is expired."""

    def __init__(self) -> None:
        super().__init__()
        self.expired: bool = True

    def is_expired(self) -> bool:
        return self.expired

    def setup_arguments(self, args: PricingEngineArguments) -> None: ...

    def fetch_results(self, results: Any) -> None:
        assert isinstance(results, InstrumentResults)

    def _perform_calculations(self) -> None:
        self._npv = 2.0


class _Listener:
    def __init__(self) -> None:
        self.heard: int = 0

    def update(self) -> None:
        self.heard += 1


def test_composite_instrument() -> None:
    composite = CompositeInstrument()
    _raise("composite/none", lambda: composite.add(cast(Any, None)))
    component = _Switch()
    composite.add(component, 2.0)
    listener = _Listener()
    composite.register_with(listener)
    assert composite.npv() == _CASES["composite/expired"]
    component.expired = False
    component.update()
    assert listener.heard == _CASES["composite/heard"]
    assert composite.npv() == _CASES["composite/alive"]


# --- CMS swaps ----------------------------------------------------------------------


def test_cms_swaps() -> None:
    index = EuriborSwapIsdaFixA(Period(10, TimeUnit.Years), _curve())
    blind = EuriborSwapIsdaFixA(Period(10, TimeUnit.Years))
    euribor = Euribor.six_months(_curve())
    _raise("cms/no spread", lambda: MakeCms(_FIVE, index, euribor, None).build())
    _raise(
        "cms/at the money without an Ibor curve",
        lambda: MakeCms(_FIVE, index, Euribor.six_months()).with_atm_spread().build(),
    )
    _raise(
        "cms/at the money without a swap curve",
        lambda: MakeCms(_FIVE, blind, euribor).with_atm_spread().build(),
    )
    _raise(
        "cms/at the money without a pricer",
        lambda: MakeCms(_FIVE, index, euribor).with_atm_spread().build(),
    )
    _raise("cms/swap without a curve", lambda: MakeCms(_FIVE, blind, euribor).build())
    _raise("cms/value without a curve", lambda: MakeCms(_FIVE, blind, euribor).build().npv())


# --- bonds ----------------------------------------------------------------------------


def test_rendistato_basket() -> None:
    btp = BTP(Date.from_ymd(1, Month.March, 2022), 0.05)
    quote = SimpleQuote(101.0)
    _raise("btp/none", lambda: RendistatoBasket([], [], []))
    _raise("btp/outstandings", lambda: RendistatoBasket([btp], [1.0, 2.0], [quote]))
    _raise("btp/quotes", lambda: RendistatoBasket([btp], [1.0], [quote, quote]))
    _raise("btp/negative outstanding", lambda: RendistatoBasket([btp, btp], [1.0, -1.0], [quote, quote]))
    some, nothing = _CASES["btp/weights"]
    assert RendistatoBasket([btp, btp], [1.0, 3.0], [quote, quote]).weights() == some
    assert nothing == [None, None]  # NaN
    assert all(isnan(w) for w in RendistatoBasket([btp, btp], [0.0, 0.0], [quote, quote]).weights())


def test_callability() -> None:
    _raise("call/price", lambda: Callability(BondPrice(), CallabilityType.Call, _TODAY).price().amount())
    settings = ObservableSettings()
    price = BondPrice(100.0, BondPriceType.Clean)
    before = settings.include_reference_date_events
    try:
        for days, setting, *expected in _CASES["call/occurred"]:
            settings.include_reference_date_events = setting
            call = Callability(price, CallabilityType.Call, _TODAY + days)
            assert [
                call.has_occurred(),
                call.has_occurred(_TODAY),
                call.has_occurred(_TODAY, True),
                call.has_occurred(_TODAY, False),
            ] == expected, (days, setting)
    finally:
        settings.include_reference_date_events = before


def _bond_forward(
    delivery: Date, discount: FlatForward | None, income: FlatForward | None, strike: float = 95.0
) -> BondForward:
    schedule = Schedule.from_rule(
        Date.from_ymd(18, Month.March, 2015), Date.from_ymd(18, Month.March, 2020), _HALF_YEARLY,
        TARGET(), _FOLLOWING, _FOLLOWING, DateGeneration.Forward, False,
    )
    bond = FixedRateBond(2, 100.0, schedule, [0.05], _THIRTY)
    bond.set_pricing_engine(DiscountingBondEngine(_curve()))
    return BondForward(
        _START, delivery, PositionType.Long, strike, 2, _FIXED, TARGET(), _FOLLOWING, bond, discount, income
    )


def test_bond_forward() -> None:
    before_coupon = Date.from_ymd(1, Month.February, 2016)
    after_coupon = Date.from_ymd(1, Month.June, 2016)
    curve = _curve()
    income = _curve(0.01)

    expected = _CASES["forward/two curves"]
    forward = _bond_forward(after_coupon, curve, income)
    tight(forward.forward_value(), expected["forward_value"])
    tight(forward.clean_forward_price(), expected["clean_forward_price"])
    tight(forward.npv(), expected["npv"])
    tight(forward.spot_income(income), expected["spot_income"])
    implied = forward.implied_yield(105.0, 107.0, _TODAY, Compounding.Simple, _FIXED)
    tight(implied.rate(), expected["implied_yield"])
    _raise("forward/valuation date", forward.valuation_date)
    _raise("forward/error estimate", forward.error_estimate)

    expected = _CASES["forward/no income, no curve for it"]
    forward = _bond_forward(before_coupon, curve, None)
    tight(forward.forward_value(), expected["forward_value"])
    tight(forward.npv(), expected["npv"])

    _raise("forward/income but no curve for it", _bond_forward(after_coupon, curve, None).npv)
    _raise("forward/no discount curve", _bond_forward(after_coupon, None, income).npv)
    _raise("forward/strike", lambda: _bond_forward(after_coupon, None, None, -1.0))


def _described(swap: FixedVsFloatingSwap) -> dict[str, Any]:
    swap.set_pricing_engine(DiscountingSwapEngine(_curve()))
    first = [cast(Coupon, leg[0]) for leg in swap.legs()]
    return {
        "dates": [c.date().serial_number() for leg in swap.legs() for c in leg],
        "day counters": [c.day_counter().name() for c in first],
        "fixed": swap.fixed_day_count().name(),
        "convention": int(swap.payment_convention()),
    }


@pytest.mark.parametrize("calendar", [None, EmptyCalendar()])
def test_swaps_with_arguments_left_empty(calendar: Calendar | None) -> None:
    curve = _curve()
    monthly = _schedule(Period(1, TimeUnit.Months))
    swaps: dict[str, FixedVsFloatingSwap] = {
        "vanilla": VanillaSwap(
            SwapType.Payer, 100.0, _schedule(_YEARLY), 0.02, None, _schedule(_HALF_YEARLY),
            Euribor6M(curve), 0.001, None,
        ),
        "overnight": OvernightIndexedSwap(
            SwapType.Payer, 100.0, _schedule(_YEARLY), 0.02, None, Estr(curve), 0.001, 3,
            _FOLLOWING, calendar,
        ),
        "multiple resets": MultipleResetsSwap(
            SwapType.Payer, 100.0, _schedule(_YEARLY), 0.02, None, monthly, Euribor1M(curve), 3,
            0.001, RateAveraging.Compound, None, 3, calendar,
        ),
    }  # fmt: skip
    for name, swap in swaps.items():
        expected = dict(_CASES[f"defaults/{name}"])
        rate = expected.pop("rate")
        assert _described(swap) == expected
        tight(swap.fair_rate(), rate)


def test_swaps_made_without_a_curve() -> None:
    blind, monthly, overnight = Euribor6M(), Euribor1M(), Estr()
    makers: dict[str, Callable[[float | None], Swap]] = {
        "vanilla": lambda rate: MakeVanillaSwap(_FIVE, blind, rate).build(),
        "overnight": lambda rate: MakeOIS(_FIVE, overnight, rate).build(),
        "multiple resets": lambda rate: (
            MakeMultipleResetsSwap(_FIVE, monthly, 3)
            if rate is None
            else MakeMultipleResetsSwap(_FIVE, monthly, 3).with_fixed_rate(rate)
        ).build(),
    }
    for name, make in makers.items():
        _raise(f"makers/{name} without a curve", make(0.02).npv)
        _raise(f"makers/{name} without a curve and a rate", partial(make, None))
