"""Whom inflation cash flows tell about a change, their caplets and floorlets, and what they refuse.

Reference: ``migration-harness/cpp/probes/java/cashflows/inflation_coupons_probe.cpp``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, cast

import pytest

from pquantlib.cashflows.capflored_inflation_coupon import CappedFlooredYoYInflationCoupon
from pquantlib.cashflows.cash_flow import CashFlow
from pquantlib.cashflows.coupon import Coupon
from pquantlib.cashflows.cpi_coupon import CPICashFlow, CPICoupon, CPILeg
from pquantlib.cashflows.cpi_coupon_pricer import CPICouponPricer
from pquantlib.cashflows.inflation_coupon import InflationCoupon
from pquantlib.cashflows.inflation_coupon_pricer import InflationCouponPricer, set_coupon_pricer
from pquantlib.cashflows.yoy_inflation_coupon import YoYInflationCoupon
from pquantlib.cashflows.yoy_inflation_coupon_pricer import (
    BachelierYoYInflationCouponPricer,
    BlackYoYInflationCouponPricer,
    UnitDisplacedBlackYoYInflationCouponPricer,
    YoYInflationCouponPricer,
)
from pquantlib.cashflows.zero_inflation_cashflow import ZeroInflationCashFlow
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.indexes.inflation.cpi import InterpolationType
from pquantlib.indexes.inflation.eu_hicp import EUHICP, YYEUHICP
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.patterns.observer import Observable
from pquantlib.payoffs import OptionType
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.inflation.interpolated_yoy_inflation_curve import InterpolatedYoYInflationCurve
from pquantlib.termstructures.inflation.interpolated_zero_inflation_curve import (
    InterpolatedZeroInflationCurve,
)
from pquantlib.termstructures.volatility.inflation.constant_cpi_volatility import ConstantCPIVolatility
from pquantlib.termstructures.volatility.inflation.constant_yoy_optionlet_volatility import (
    ConstantYoYOptionletVolatility,
)
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing import tolerance
from pquantlib.testing.reference_reader import load
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.frequency import Frequency
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import Schedule
from pquantlib.time.time_unit import TimeUnit

_CASES: dict[str, Any] = {c["name"]: c["expected"] for c in load("java/cashflows/inflation/coupons")["cases"]}
_TODAY = Date.from_ymd(16, Month.September, 2015)
_NEXT_YEAR = Date.from_ymd(16, Month.September, 2016)
_JULY = Date.from_ymd(1, Month.July, 2015)
_LAG = Period(3, TimeUnit.Months)
_FLAT = InterpolationType.Flat


def _names(kind: str) -> list[str]:
    return [name.removeprefix(kind) for name in _CASES if name.startswith(kind)]


class _Plain(CPICouponPricer):
    """A caplet of this model shows what the pricer gives to its model."""

    def _optionlet_price_imp(
        self, option_type: OptionType, strike: float, forward: float, std_dev: float
    ) -> float:
        return float(option_type) * (forward - strike) + 100.0 * std_dev


class _Market:
    def __init__(self) -> None:
        ObservableSettings().evaluation_date = _TODAY
        self.vol, self.other_vol, self.rate = SimpleQuote(0.2), SimpleQuote(0.3), SimpleQuote(0.01)
        nodes = [Date.from_ymd(1, Month.June, year) for year in (2015, 2016, 2025)]
        self.level = EUHICP(
            ts=InterpolatedZeroInflationCurve(
                _TODAY, nodes, [0.01, 0.015, 0.02], Frequency.Monthly, Actual365Fixed()
            )
        )
        self.quoted = YYEUHICP(
            ts=InterpolatedYoYInflationCurve(
                _TODAY, nodes, [0.012, 0.016, 0.021], Frequency.Monthly, Actual365Fixed()
            )
        )
        for i in range(24):
            d = Date.from_ymd(1, Month.July, 2013) + Period(i, TimeUnit.Months)
            self.level.add_fixing(d, 100.0 + 0.1 * i, True)
            self.quoted.add_fixing(d, 0.01 + 0.0001 * i, True)
        self.nominal = FlatForward(_TODAY, self.rate, Actual365Fixed())

    def yoy_vol(self, vol: SimpleQuote) -> ConstantYoYOptionletVolatility:
        return ConstantYoYOptionletVolatility(
            vol=vol, settlement_days=0, calendar=TARGET(), business_day_convention=BusinessDayConvention.Following,
            day_counter=Actual365Fixed(), observation_lag=_LAG, frequency=Frequency.Monthly,
            index_is_interpolated=False,
        )

    def cpi_vol(self, vol: SimpleQuote) -> ConstantCPIVolatility:
        return ConstantCPIVolatility(
            vol=vol, settlement_days=0, calendar=TARGET(), business_day_convention=BusinessDayConvention.Following,
            day_counter=Actual365Fixed(), observation_lag=_LAG, frequency=Frequency.Monthly,
            index_is_interpolated=False,
        )

    def cpi(self, start: int) -> CPICoupon:
        return CPICoupon(
            Date.from_ymd(20, Month.September, start + 1), 1000.0, Date.from_ymd(16, Month.September, start),
            Date.from_ymd(16, Month.September, start + 1), self.level, _LAG, _FLAT, Actual365Fixed(), 0.02, 100.0,
        )

    def yoy(self, start: int, gearing: float = 1.0) -> YoYInflationCoupon:
        return YoYInflationCoupon(
            Date.from_ymd(20, Month.September, start + 1), 1000.0, Date.from_ymd(16, Month.September, start),
            Date.from_ymd(16, Month.September, start + 1), 2, self.quoted, _LAG, _FLAT, Actual365Fixed(), gearing,
            0.001,
        )

    def capped(self, start: int, cap: float, floor: float, gearing: float = 1.0) -> CappedFlooredYoYInflationCoupon:
        return CappedFlooredYoYInflationCoupon(
            Date.from_ymd(20, Month.September, start + 1), 1000.0, Date.from_ymd(16, Month.September, start),
            Date.from_ymd(16, Month.September, start + 1), 2, self.quoted, _LAG, _FLAT, Actual365Fixed(), gearing,
            0.001, cap, floor,
        )


def _compare(actual: object, expected: Any, where: str) -> None:
    if isinstance(expected, list):
        assert isinstance(actual, list | tuple)
        for i, (a, e) in enumerate(zip(cast(list[object], actual), cast(list[Any], expected), strict=True)):
            _compare(a, e, f"{where}[{i}]")
    else:
        assert isinstance(actual, float | int)
        tolerance.tight(float(actual), expected, reason=where)


class _Flag:
    def __init__(self) -> None:
        self.up = False

    def update(self) -> None:
        self.up = True


def _change_evaluation_date(m: _Market) -> None:
    del m
    ObservableSettings().evaluation_date = _TODAY + 1


_CHANGES: dict[str, Callable[[_Market], object]] = {
    "fixing of the level": lambda m: m.level.add_fixing(_JULY, 103.0),
    "fixing of the rate": lambda m: m.quoted.add_fixing(_JULY, 0.013),
    "evaluation date": _change_evaluation_date,
    "nominal curve": lambda m: m.rate.set_value(0.02),
    "volatility": lambda m: m.vol.set_value(0.25),
    "the volatility that the pricers had before": lambda m: m.vol.set_value(0.25),
}


@pytest.mark.parametrize("change", _names("told: "))
def test_notifications_match_cpp(change: str) -> None:
    m = _Market()
    cpi_pricer = CPICouponPricer(m.nominal, m.cpi_vol(m.vol))
    yoy_pricer = BlackYoYInflationCouponPricer(m.nominal, m.yoy_vol(m.vol))
    if change == "the volatility that the pricers had before":
        cpi_pricer.set_caplet_volatility(m.cpi_vol(m.other_vol))
        yoy_pricer.set_caplet_volatility(m.yoy_vol(m.other_vol))
    cpi, yoy = m.cpi(2015), m.yoy(2015)
    capped = CappedFlooredYoYInflationCoupon.from_underlying(m.yoy(2015), 0.03)
    cpi.set_pricer(cpi_pricer)
    yoy.set_pricer(yoy_pricer)
    capped.set_pricer(yoy_pricer)
    flow = ZeroInflationCashFlow(1000.0, m.level, _FLAT, _TODAY, _NEXT_YEAR, _LAG, _NEXT_YEAR)
    cpi_flow = CPICashFlow(1000.0, m.level, Date(), 100.0, _NEXT_YEAR, _LAG, _FLAT, _NEXT_YEAR)
    flows: list[CashFlow] = [cpi, yoy, capped, flow, cpi_flow]
    for f in flows:
        f.amount()
    subjects: dict[str, Observable] = {
        "cpi coupon": cpi, "yoy coupon": yoy, "capped coupon": capped, "zero inflation flow": flow,
        "cpi flow": cpi_flow, "cpi pricer": cpi_pricer, "yoy pricer": yoy_pricer,
    }
    flags = {name: _Flag() for name in subjects}
    for name, subject in subjects.items():
        subject.register_with(flags[name])
    if change == "another pricer":
        cpi.set_pricer(CPICouponPricer(m.nominal))
        yoy.set_pricer(YoYInflationCouponPricer(m.nominal))
        capped.set_pricer(yoy_pricer)
    elif change == "another volatility of the pricers":
        cpi_pricer.set_caplet_volatility(m.cpi_vol(m.other_vol))
        yoy_pricer.set_caplet_volatility(m.yoy_vol(m.other_vol))
    else:
        _CHANGES[change](m)
    assert {name: flag.up for name, flag in flags.items()} == _CASES[f"told: {change}"]


def _optionlets(name: str, m: _Market) -> tuple[InflationCoupon, InflationCouponPricer]:
    model, year = name.split()
    if model == "black":
        return m.yoy(int(year)), BlackYoYInflationCouponPricer(m.nominal, m.yoy_vol(m.vol))
    if model == "displaced":
        return m.yoy(int(year), -0.5), UnitDisplacedBlackYoYInflationCouponPricer(m.nominal, m.yoy_vol(m.vol))
    if model == "bachelier":
        return m.yoy(int(year), 2.0), BachelierYoYInflationCouponPricer(m.nominal, m.yoy_vol(m.vol))
    return m.cpi(int(year)), _Plain(m.nominal, m.cpi_vol(m.vol))


@pytest.mark.parametrize("name", _names("optionlets: "))
def test_optionlets_match_cpp(name: str) -> None:
    coupon, pricer = _optionlets(name, _Market())
    coupon.set_pricer(pricer)
    pricer.initialize(coupon)
    actual = [
        [pricer.caplet_rate(k), pricer.floorlet_rate(k), pricer.caplet_price(k), pricer.floorlet_price(k)]
        for k in (0.005, 0.015, 0.03)
    ]
    _compare(actual, _CASES[f"optionlets: {name}"], name)


@pytest.mark.parametrize(("name", "gearing"), [("capped", 1.0), ("capped, negative gearing", -1.0)])
def test_capped_and_floored_coupon_matches_cpp(name: str, gearing: float) -> None:
    m = _Market()
    c = m.capped(2016, 0.017, 0.012, gearing)
    c.set_pricer(BachelierYoYInflationCouponPricer(m.nominal, m.yoy_vol(m.vol)))
    _compare([c.rate(), c.cap(), c.floor(), c.effective_cap(), c.effective_floor()], _CASES[name], name)


def _leg(m: _Market, tenor: Period | None) -> CPILeg:
    """The periods at both ends of the schedule are not regular."""
    dates = [
        Date.from_ymd(16, Month.December, 2015), _NEXT_YEAR, Date.from_ymd(18, Month.September, 2017),
        Date.from_ymd(16, Month.February, 2018),
    ]
    schedule = Schedule(
        dates, calendar=TARGET(), convention=BusinessDayConvention.Following, tenor=tenor,
        is_regular=[False, True, False],
    )
    return CPILeg(schedule, m.level, 100.0, _LAG).with_notionals(1000.0).with_fixed_rates(0.02)


_EX_COUPON: dict[str, Callable[[CPILeg], object]] = {
    "no ex-coupon period": lambda _: None,
    "empty ex-coupon period": lambda leg: leg.with_ex_coupon_period(
        Period(), TARGET(), BusinessDayConvention.Preceding
    ),
    "ex-coupon period": lambda leg: leg.with_ex_coupon_period(
        Period(5, TimeUnit.Days), TARGET(), BusinessDayConvention.Preceding
    ),
    "ex-coupon months": lambda leg: leg.with_ex_coupon_period(
        Period(1, TimeUnit.Months), TARGET(), BusinessDayConvention.Unadjusted, True
    ),
}


@pytest.mark.parametrize("name", _names("leg: "))
def test_dates_of_a_leg_match_cpp(name: str) -> None:
    leg = _leg(_Market(), Period(1, TimeUnit.Years))
    _EX_COUPON[name](leg)
    dates = [
        [d.serial_number() for d in (c.date(), c.reference_period_start(), c.reference_period_end(), c.ex_coupon_date())]
        for c in leg.build()
        if isinstance(c, Coupon)
    ]
    assert dates == _CASES[f"leg: {name}"]


def _capped_by_leg(m: _Market) -> float:
    capped = CappedFlooredYoYInflationCoupon.from_underlying(m.yoy(2015), 0.03)
    set_coupon_pricer([capped], YoYInflationCouponPricer(m.nominal))
    return capped.rate()


def _priced(coupon: InflationCoupon, pricer: InflationCouponPricer, price: bool) -> float:
    pricer.initialize(coupon)
    return pricer.caplet_price(0.02) if price else pricer.floorlet_rate(0.02)


_REFUSE: dict[str, Callable[[_Market], object]] = {
    "coupon without pricer": lambda m: m.yoy(2015).rate(),
    "no pricer": lambda m: m.yoy(2015).set_pricer(None),
    "another kind of pricer": lambda m: m.yoy(2015).set_pricer(CPICouponPricer()),
    "another kind of coupon": lambda m: YoYInflationCouponPricer().initialize(m.cpi(2015)),
    "capped coupon without pricer": lambda m: m.capped(2015, 0.02, 0.01).rate(),
    "cap below floor": lambda m: m.capped(2015, 0.01, 0.02),
    "pricer of the leg for the coupon under a capped one": _capped_by_leg,
    "empty volatility of the yoy pricer": lambda _: YoYInflationCouponPricer().set_caplet_volatility(None),
    "empty volatility of the cpi pricer": lambda _: CPICouponPricer().set_caplet_volatility(None),
    "yoy caplet without curve": lambda m: _priced(m.yoy(2015), YoYInflationCouponPricer(), True),
    "yoy caplet without volatility": lambda m: _priced(
        m.yoy(2015), BlackYoYInflationCouponPricer(m.nominal), True
    ),
    "yoy caplet without model": lambda m: _priced(
        m.yoy(2015), YoYInflationCouponPricer(m.nominal, m.yoy_vol(m.vol)), False
    ),
    "cpi caplet without curve": lambda m: _priced(m.cpi(2015), CPICouponPricer(), True),
    "cpi caplet without volatility": lambda m: _priced(m.cpi(2015), CPICouponPricer(m.nominal), False),
    "cpi caplet without model": lambda m: _priced(
        m.cpi(2015), CPICouponPricer(m.nominal, m.cpi_vol(m.vol)), False
    ),
    "schedule of a leg without tenor": lambda m: _leg(m, None).build(),
}


@pytest.mark.parametrize("name", _names("refused: "))
def test_refusals_match_cpp(name: str) -> None:
    m = _Market()
    with pytest.raises(LibraryException) as refused:
        _REFUSE[name](m)
    assert str(refused.value) == _CASES[f"refused: {name}"]


@pytest.mark.parametrize("base_cpi", [100.0, None, 0.0])
def test_cpi_coupon_rejects_missing_index_before_base_checks(base_cpi: float | None) -> None:
    start = Date.from_ymd(19, Month.March, 2013)
    end = Date.from_ymd(19, Month.March, 2014)
    settings = ObservableSettings()
    settings.evaluation_date = end
    before = settings.observers()
    with pytest.raises(LibraryException) as refused:
        CPICoupon(end, 100.0, start, end, None, _LAG, _FLAT, Actual365Fixed(), 0.02, base_cpi=base_cpi)
    assert str(refused.value) == "no index provided"
    assert settings.observers() == before


@pytest.mark.parametrize(
    ("base_cpi", "base_date"),
    [(None, None), (None, Date()), (0.0, None), (1e-16, _JULY), (-1e-16, None), (float("nan"), _JULY)],
)
def test_cpi_coupon_detaches_on_invalid_base(base_cpi: float | None, base_date: Date | None) -> None:
    index = EUHICP()
    settings = ObservableSettings()
    before = index.observers(), settings.observers()
    with pytest.raises(LibraryException) as refused:
        CPICoupon(
            _NEXT_YEAR, 100.0, _TODAY, _NEXT_YEAR, index, _LAG, _FLAT, Actual365Fixed(), 0.02, base_cpi, base_date
        )
    expected = (
        "baseCPI and baseDate can not be both null, provide a valid baseCPI or baseDate"
        if base_cpi is None
        else "|baseCPI_| < 1e-16, future divide-by-zero problem"
    )
    assert str(refused.value) == expected
    # Keep the traceback alive so weak references cannot hide a missed unregistration.
    assert (index.observers(), settings.observers()) == before


@pytest.mark.parametrize(("base_cpi", "base_date"), [(100.0, None), (None, _JULY), (100.0, _JULY)])
def test_cpi_coupon_observes_index_and_date(base_cpi: float | None, base_date: Date | None) -> None:
    index = EUHICP()
    coupon = CPICoupon(
        _NEXT_YEAR, 100.0, _TODAY, _NEXT_YEAR, index, _LAG, _FLAT, Actual365Fixed(), 0.02, base_cpi, base_date
    )
    assert coupon in index.observers()
    assert coupon in ObservableSettings().observers()
