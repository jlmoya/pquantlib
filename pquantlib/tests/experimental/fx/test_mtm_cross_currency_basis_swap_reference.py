"""FX-reset cash flows, the mark-to-market cross-currency basis swap and its engine against C++.

C++ probe: migration-harness/cpp/probes/java/experimental/fx/mtm_cross_currency_basis_swap_probe.cpp.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from pquantlib.cashflows.coupon import Coupon
from pquantlib.cashflows.floating_rate_coupon import FloatingRateCoupon
from pquantlib.cashflows.ibor_coupon import IborLeg
from pquantlib.cashflows.overnight_indexed_coupon import OvernightLeg
from pquantlib.cashflows.rate_averaging import RateAveraging
from pquantlib.cashflows.simple_cash_flow import SimpleCashFlow
from pquantlib.cashflows.stub_ibor_coupon import StubIndexSelection
from pquantlib.currencies.america import USDCurrency
from pquantlib.currencies.asia import JPYCurrency
from pquantlib.currencies.currency import Currency
from pquantlib.currencies.europe import EURCurrency, GBPCurrency
from pquantlib.currencies.exchange_rate import ExchangeRate
from pquantlib.currencies.exchange_rate_manager import ExchangeRateManager
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.experimental.fx.discounting_mtm_cross_currency_basis_swap_engine import (
    DiscountingMtMCrossCurrencyBasisSwapEngine,
)
from pquantlib.experimental.fx.fx_reset_cash_flows import (
    DiscountingFxResetPricer,
    FxReset,
    FxResetConvention,
    FxResetCoupon,
    FxResetNotionalExchange,
    set_fx_reset_pricer,
)
from pquantlib.experimental.fx.mtm_cross_currency_basis_swap import (
    MtMCrossCurrencyBasisSwap,
    MtMCrossCurrencyBasisSwapArguments,
    MtMCrossCurrencyBasisSwapEngine,
)
from pquantlib.indexes.ibor.estr import Estr
from pquantlib.indexes.ibor.euribor import Euribor
from pquantlib.indexes.ibor.sofr import Sofr
from pquantlib.indexes.ibor.usd_libor import USDLibor
from pquantlib.indexes.ibor_index import IborIndex
from pquantlib.instruments.swap import Leg
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.patterns.observer import Observable
from pquantlib.pricingengines.pricing_engine import PricingEngine
from pquantlib.pricingengines.swap.discounting_const_notional_cross_currency_swap_engine import (
    DiscountingConstNotionalCrossCurrencySwapEngine,
)
from pquantlib.pricingengines.swap.discounting_swap_engine import DiscountingSwapEngine
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.termstructures.yield_.zero_curve import InterpolatedZeroCurve
from pquantlib.testing import tolerance
from pquantlib.testing.reference_reader import load
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendar import Calendar
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.calendars.united_states import UnitedStates
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import Schedule
from pquantlib.time.time_unit import TimeUnit

_CASES: dict[str, dict[str, Any]] = {
    c["name"]: c for c in load("java/experimental/fx/mtm/cross/currency/basis/swap")["cases"]
}
_TODAY = Date.from_ymd(28, Month.January, 2026)
_FOLLOWING, _UNADJUSTED = BusinessDayConvention.Following, BusinessDayConvention.Unadjusted
_US = UnitedStates(UnitedStates.Market.GovernmentBond)
_EUR, _USD = EURCurrency(), USDCurrency()
_Type = MtMCrossCurrencyBasisSwap.Type


def _names(kind: str) -> list[str]:
    return [name for name in _CASES if name.startswith(kind + "/")]


def _expected(name: str) -> Any:
    return _CASES[name]["expected"]


def _inputs(name: str, **changes: Any) -> dict[str, Any]:
    return {**_CASES[name]["inputs"], **changes}


_DEFAULTS = "swap/defaults/quote resets"


@pytest.fixture(autouse=True)
def _evaluation_date() -> None:  # pyright: ignore[reportUnusedFunction]
    ObservableSettings().evaluation_date = _TODAY


def _curve(*rates: float) -> InterpolatedZeroCurve:
    dates = [_TODAY, _TODAY + Period(3, TimeUnit.Years), _TODAY + Period(40, TimeUnit.Years)]
    return InterpolatedZeroCurve(dates, list(rates), Actual365Fixed())


def _date(serial: int | None) -> Date | None:
    return None if serial is None else Date(serial)


def _calendar(name: str) -> Calendar | None:
    return {"none": None, "target": TARGET(), "us": _US}[name]


def _options(side: str, o: dict[str, Any]) -> dict[str, Any]:
    result = {f"fx_{side}_{key}": value for key, value in o.items() if key != "simple"}
    result[f"fx_{side}_averaging_method"] = RateAveraging.Simple if o["simple"] else RateAveraging.Compound
    return result


class _Market:
    def __init__(self) -> None:
        self.eur, self.usd = _curve(0.010, 0.025, 0.040), _curve(0.030, 0.035, 0.045)
        self.spot = SimpleQuote(1.17)  # USD per EUR
        self.euribor, self.libor = self.index(3, False), self.index(3, True)
        self.estr, self.sofr = Estr(self.eur), Sofr(self.usd)
        manager = ExchangeRateManager()
        first = Date.from_ymd(1, Month.November, 2025)
        for k in range(_TODAY - first):
            d = first + k
            for index, base, n in (
                (self.euribor, 0.0200, 7),
                (self.libor, 0.0380, 5),
                (self.estr, 0.0190, 6),
                (self.sofr, 0.0360, 4),
            ):
                if index.is_valid_fixing_date(d):
                    index.add_fixing(d, base + 0.0001 * (k % n))
            manager.add(ExchangeRate(_EUR, _USD, 1.12 + 0.001 * (k % 11)), d, d)

    def index(self, months: int, american: bool) -> IborIndex:
        tenor = Period(months, TimeUnit.Months)
        return USDLibor(tenor, self.usd) if american else Euribor(tenor, self.eur)

    def selection(self, kind: str, american: bool) -> StubIndexSelection | None:
        if kind == "none":
            return None
        conventions = StubIndexSelection.Convention
        return StubIndexSelection(
            conventions.ClosestIndex if kind == "closest" else conventions.Interpolated,
            [self.index(1, american), self.index(3, american)],
        )

    def swap(
        self, c: dict[str, Any], base_nominal: float | None = 100.0, quote_nominal: float | None = 118.0
    ) -> MtMCrossCurrencyBasisSwap:
        def schedule(months: int, calendar: Calendar) -> Schedule:
            return Schedule.from_rule(
                Date(c["start"]), Date(c["end"]), Period(months, TimeUnit.Months), calendar,
                _UNADJUSTED if c["unadjusted"] else BusinessDayConvention.ModifiedFollowing,
                _UNADJUSTED if c["unadjusted"] else _FOLLOWING, DateGeneration.Backward, False,
            )  # fmt: skip

        overnight = c["overnight"]
        return MtMCrossCurrencyBasisSwap(
            _Type.PayFxBaseCurrency if c["pay_base"] else _Type.ReceiveFxBaseCurrency,
            base_nominal, _EUR, schedule(3, TARGET()), self.estr if overnight else self.euribor, 0.0015, 1.1,
            quote_nominal, _USD, schedule(6 if overnight else 3, _US), self.sofr if overnight else self.libor,
            0.0005, 0.9, c["reset_base"], c["fixing_days"], _calendar(c["calendar"]), *c["lags"],
            *(BusinessDayConvention(x) for x in c["conventions"]),
            **_options("base", c["base"]),
            **_options("quote", c["quote"]),
            telescopic_value_dates=c["telescopic"],
            use_indexed_coupons=c["indexed"],
            fx_base_stub_index_selection=self.selection(c["stubs"][0], False),
            fx_quote_stub_index_selection=self.selection(c["stubs"][1], True),
        )  # fmt: skip

    def engine(self, c: dict[str, Any]) -> DiscountingMtMCrossCurrencyBasisSwapEngine:
        dates = (c["include"], _date(c["settlement"]), _date(c["npv_date"]), _date(c["fx_date"]))
        if c["domestic_base"]:
            spot = SimpleQuote(1.0 / self.spot.value())
            return DiscountingMtMCrossCurrencyBasisSwapEngine(_EUR, self.eur, _USD, self.usd, spot, *dates)
        return DiscountingMtMCrossCurrencyBasisSwapEngine(_USD, self.usd, _EUR, self.eur, self.spot, *dates)

    def pricer(self, reset_base: bool, settle: Date | None = None) -> DiscountingFxResetPricer:
        if reset_base:
            return DiscountingFxResetPricer(_USD, _EUR, self.usd, self.eur, self.spot, False, settle)
        return DiscountingFxResetPricer(_EUR, _USD, self.eur, self.usd, self.spot, True, settle)


def _reset(r: FxReset | None) -> list[int] | None:
    return None if r is None else [r.fixing_date.serial_number(), r.value_date.serial_number()]


def _check_flows(leg: Leg, expected: list[dict[str, Any]]) -> None:
    for cf, row in zip(leg, expected, strict=True):
        assert cf.date().serial_number() == row["date"]
        tolerance.tight(cf.amount(), row["amount"])
        if isinstance(cf, FxResetCoupon):
            kind = "reset coupon"
            assert _reset(cf.fx_reset()) == row["reset"]
            assert [cf.fx_reset_date().serial_number(), cf.fx_reset_value_date().serial_number()] == row["reset"]
        elif isinstance(cf, FxResetNotionalExchange):
            kind = "reset exchange"
            assert _reset(cf.previous_reset()) == row["previous"]
            assert _reset(cf.current_reset()) == row["current"]
        else:
            kind = "coupon" if isinstance(cf, Coupon) else "exchange"
        assert kind == row["kind"]
        if isinstance(cf, Coupon):
            tolerance.tight(cf.nominal(), row["nominal"])
            tolerance.tight(cf.rate(), row["rate"])


def _check_discount(actual: Callable[[], float], expected: float | str) -> None:
    if isinstance(expected, str):
        with pytest.raises(LibraryException) as e:
            actual()
        assert str(e.value) == expected
    else:
        tolerance.tight(actual(), expected)


@pytest.mark.parametrize("name", _names("swap"))
def test_swap(name: str) -> None:
    market, inputs, expected = _Market(), _CASES[name]["inputs"], _expected(name)
    swap = market.swap(inputs)
    swap.set_pricing_engine(market.engine(inputs))

    tolerance.tight(swap.npv(), expected["npv"])
    assert swap.valuation_date().serial_number() == expected["valuation_date"]
    tolerance.tight(swap.npv_date_discount(), expected["npv_date_discount"])
    assert [swap.resetting_leg_index(), swap.constant_leg_index()] == expected["indices"]
    assert swap.constant_leg_notional() == expected["constant_notional"]
    assert swap.fx_reset_fixing_days() == inputs["fixing_days"]
    assert swap.fx_reset_fixing_calendar().empty() is not expected["has_fixing_calendar"]
    for actual, rows in ((swap.fx_reset_rates(), "rates"), (swap.fx_reset_notionals(), "notionals")):
        for x, y in zip(actual, expected[rows], strict=True):
            tolerance.tight(x, y)
    fair = (
        swap.fair_fx_base_spread(), swap.fair_fx_quote_spread(), swap.fair_pay_spread(), swap.fair_rec_spread()
    )  # fmt: skip
    for x, y in zip(fair, expected["fair"], strict=True):
        tolerance.tight(x, y)
    pay = [
        swap.pay_nominal(), swap.pay_currency().code, swap.pay_index().name(), swap.pay_spread(),
        swap.pay_gearing(), len(swap.pay_schedule()),
    ]  # fmt: skip
    rec = [
        swap.rec_nominal(), swap.rec_currency().code, swap.rec_index().name(), swap.rec_spread(),
        swap.rec_gearing(), len(swap.rec_schedule()),
    ]  # fmt: skip
    assert pay == expected["pay"]
    assert rec == expected["rec"]

    set_fx_reset_pricer(swap.resetting_leg(), market.pricer(inputs["reset_base"]))
    for i, leg in enumerate(expected["legs"]):
        _check_flows(swap.leg(i), leg["flows"])
        assert swap.payer(i) == leg["payer"]
        assert swap.leg_currency(i).code == leg["currency"]
        tolerance.tight(swap.leg_npv(i), leg["npv"])
        tolerance.tight(swap.leg_bps(i), leg["bps"])
        for value, key in (
            (swap.in_ccy_leg_npv(i), "npv_in_currency"),
            (swap.in_ccy_leg_bps(i), "bps_in_currency"),
            (swap.npv_date_discounts(i), "npv_date_discount"),
        ):
            assert value is not None
            tolerance.tight(value, leg[key])
        _check_discount(lambda i=i: swap.start_discounts(i), leg["start_discount"])
        _check_discount(lambda i=i: swap.end_discounts(i), leg["end_discount"])


@pytest.mark.parametrize("name", _names("coupon"))
def test_coupon(name: str) -> None:
    market, inputs, expected = _Market(), _CASES[name]["inputs"], _expected(name)
    schedule = Schedule.from_rule(
        Date.from_ymd(8, Month.December, 2025), Date.from_ymd(8, Month.June, 2026), Period(3, TimeUnit.Months),
        TARGET(), _FOLLOWING, _FOLLOWING, DateGeneration.Forward, False,
    )  # fmt: skip
    legs: list[Leg] = [
        IborLeg(schedule, market.euribor).with_notionals(250.0).with_spreads(0.001).with_gearings(1.2).build(),
        OvernightLeg(schedule, market.estr).with_notionals(250.0).with_spreads(0.001).with_gearings(1.2).build(),
    ]
    number: int = inputs["number"]
    underlying = legs[1 if inputs["overnight"] else 0][number]
    assert isinstance(underlying, FloatingRateCoupon)
    start = underlying.accrual_start_date()
    coupon = FxResetCoupon(underlying, 1000.0, FxReset(start, start))
    coupon.set_fx_reset_pricer(market.pricer(True))

    assert coupon.underlying() is underlying
    assert coupon.constant_leg_notional() == 1000.0
    assert coupon.fixing_date().serial_number() == expected["fixing_date"]
    for actual, key in (
        (coupon.nominal(), "nominal"),
        (coupon.rate(), "rate"),
        (coupon.amount(), "amount"),
        (coupon.accrual_period(), "accrual_period"),
        (coupon.index_fixing(), "index_fixing"),
        (coupon.adjusted_fixing(), "adjusted_fixing"),
        (coupon.convexity_adjustment(), "convexity_adjustment"),
        (coupon.price(market.eur), "price"),
    ):
        tolerance.tight(actual, expected[key])
    for serial, period, amount in expected["accrued"]:
        tolerance.tight(coupon.accrued_period(Date(serial)), period)
        tolerance.tight(coupon.accrued_amount(Date(serial)), amount)


def test_fx_rates() -> None:
    market, settings, manager = _Market(), ObservableSettings(), ExchangeRateManager()
    past, following = Date.from_ymd(15, Month.January, 2026), Date.from_ymd(30, Month.January, 2026)
    checked: set[str] = set()

    def check(name: str) -> None:
        for suffix, pricer in (
            ("dollars per euro", market.pricer(False)),
            ("euros per dollar", market.pricer(True)),
            ("settles later", market.pricer(False, following)),
        ):
            case = f"pricer/{name}, {suffix}"
            checked.add(case)
            for fixing, value, expected in _expected(case):
                reset = FxReset(Date(fixing), Date(value))
                if isinstance(expected, str):
                    with pytest.raises(LibraryException) as e:
                        pricer.fx_rate(reset)
                    assert str(e.value) == expected
                else:
                    tolerance.tight(pricer.fx_rate(reset), expected)

    check("without the rate of today")
    settings.enforces_todays_historic_fixings = True
    check("today enforced and missing")
    manager.add(ExchangeRate(_USD, _EUR, 0.8), _TODAY, _TODAY)
    check("today enforced and known")
    settings.enforces_todays_historic_fixings = False
    check("today known")
    manager.clear()
    check("no history")
    manager.add(ExchangeRate(_USD, GBPCurrency(), 0.75), past, past)
    manager.add(ExchangeRate(_EUR, GBPCurrency(), 0.86), past, past)
    check("triangulated")
    manager.clear()
    manager.add(ExchangeRate(_EUR, _USD, -1.1), past, past)
    check("negative")
    manager.clear()
    market.spot.set_value(0.0)
    check("no spot value")
    assert checked == set(_names("pricer"))


@pytest.mark.parametrize("name", _names("convention"))
def test_convention(name: str) -> None:
    inputs = _CASES[name]["inputs"]
    convention = FxResetConvention(inputs["days"], _calendar(inputs["calendar"]))

    def attempt(f: Callable[[], Date]) -> int | str:
        try:
            return f().serial_number()
        except LibraryException as e:
            return str(e)

    for serial, fixing, value in _expected(name):
        d = Date(serial)
        assert attempt(lambda d=d: convention.reset(d).fixing_date) == fixing
        assert attempt(lambda d=d: convention.value_date(d)) == value


class _Ear:
    def __init__(self) -> None:
        self.heard = False

    def update(self) -> None:
        self.heard = True


def test_notifications() -> None:
    market = _Market()
    checked: set[str] = set()

    def check(
        name: str,
        subject: Observable,
        sources: dict[str, Observable],
        calculate: Callable[[], object] = lambda: None,
    ) -> None:
        heard: dict[str, bool] = {}
        for source, observable in sources.items():
            calculate()
            ear = _Ear()
            subject.register_with(ear)
            observable.notify_observers()
            heard[source] = ear.heard
        checked.add("forwards/" + name)
        assert heard == _expected("forwards/" + name)

    sources: dict[str, Observable] = {
        "eur curve": market.eur,
        "usd curve": market.usd,
        "spot": market.spot,
        "euribor": market.euribor,
        "libor": market.libor,
        "estr": market.estr,
    }
    pricer = market.pricer(False)
    check("pricer", pricer, sources)
    engine = DiscountingMtMCrossCurrencyBasisSwapEngine(_USD, market.usd, _EUR, market.eur, market.spot)
    check("engine", engine, sources)
    swap = market.swap(_inputs(_DEFAULTS))
    swap.set_pricing_engine(engine)
    check("swap", swap, sources, swap.npv)
    flows: dict[str, Observable] = {
        "constant coupon": swap.constant_leg()[1],
        "reset coupon": swap.resetting_leg()[1],
        "constant exchange": swap.constant_leg()[0],
        "reset exchange": swap.resetting_leg()[0],
    }
    check("swap, its flows", swap, flows, swap.npv)

    other = market.swap(_inputs(_DEFAULTS))
    exchange, coupon = other.resetting_leg()[:2]
    assert isinstance(coupon, FxResetCoupon)
    set_fx_reset_pricer(other.resetting_leg(), pricer)
    more = {**sources, "pricer": pricer, "underlying": coupon.underlying()}
    check("reset coupon", coupon, more, coupon.amount)
    check("reset exchange", exchange, more, exchange.amount)
    check("reset coupon, not calculated", coupon, more, coupon.update)
    set_fx_reset_pricer(other.resetting_leg(), market.pricer(False))
    check("former pricer", coupon, {"pricer": pricer}, coupon.amount)
    assert checked == set(_names("forwards"))


class _Some(MtMCrossCurrencyBasisSwapEngine):
    """An engine that knows only some of the results."""

    def __init__(self, bps: list[float]) -> None:
        super().__init__()
        self._bps = bps

    def calculate(self) -> None:
        self._results.value = 7.0
        self._results.leg_bps = self._bps


def test_refused() -> None:  # noqa: PLR0915
    market = _Market()
    checked: set[str] = set()

    def refused(name: str, f: Callable[[], object]) -> None:
        checked.add("error/" + name)
        with pytest.raises(LibraryException) as e:
            f()
        assert str(e.value) == _expected("error/" + name)

    eur, usd, spot, null = market.eur, market.usd, market.spot, Date()
    refused("reset, no fixing date", lambda: FxReset(null, _TODAY))
    refused("reset, no value date", lambda: FxReset(_TODAY, null))
    refused("reset, fixing after value", lambda: FxReset(_TODAY + 1, _TODAY))
    refused("convention, no value date", lambda: FxResetConvention(2).reset(null))
    refused("convention, no fixing date", lambda: FxResetConvention(2).value_date(null))
    refused("pricer, no constant curve", lambda: DiscountingFxResetPricer(_EUR, _USD, None, usd, spot, True))
    refused("pricer, no resettable curve", lambda: DiscountingFxResetPricer(_EUR, _USD, eur, None, None, True))
    refused("pricer, no spot", lambda: DiscountingFxResetPricer(_EUR, _USD, eur, usd, None, True))
    refused("exchange, no date", lambda: FxResetNotionalExchange(null, 1.0, FxReset(_TODAY, _TODAY), None))
    refused("exchange, no reset", lambda: FxResetNotionalExchange(_TODAY, 1.0, None, None))
    defaults = _inputs(_DEFAULTS)
    refused("swap, no constant notional", lambda: market.swap(defaults, None))
    refused("swap, zero constant notional", lambda: market.swap(defaults, 0.0))
    refused("swap, zero resettable notional", lambda: market.swap(defaults, 100.0, 0.0))

    swap = market.swap(defaults)
    exchange, coupon = swap.resetting_leg()[:2]
    assert isinstance(coupon, Coupon)
    refused("flows, coupon without pricer", coupon.amount)
    refused("flows, nominal without pricer", coupon.nominal)
    refused("flows, exchange without pricer", exchange.amount)
    refused("swap, no engine", swap.npv)

    def with_engine(engine: PricingEngine, f: Callable[[], float] = swap.npv) -> Callable[[], float]:
        def run() -> float:
            swap.set_pricing_engine(engine)
            return f()

        return run

    refused("swap, engine of a plain swap", with_engine(DiscountingSwapEngine(eur)))
    refused(
        "swap, engine of constant notionals",
        with_engine(DiscountingConstNotionalCrossCurrencySwapEngine(_USD, usd, _EUR, eur, spot)),
    )
    refused("swap, zero base BPS", with_engine(_Some([0.0, 1.0])))
    refused("swap, zero quote BPS", with_engine(_Some([1.0, 0.0])))
    refused("swap, no BPS, base spread", with_engine(_Some([]), swap.fair_fx_base_spread))
    refused("swap, no BPS, quote spread", with_engine(_Some([]), swap.fair_fx_quote_spread))

    def engine(
        domestic: InterpolatedZeroCurve | None,
        foreign: InterpolatedZeroCurve | FlatForward | None,
        fx: SimpleQuote | None,
        *dates: Date | None,
        other: Currency = _EUR,
    ) -> Callable[[], float]:
        return with_engine(
            DiscountingMtMCrossCurrencyBasisSwapEngine(_USD, domestic, other, foreign, fx, None, *dates)
        )

    refused("engine, no domestic curve", engine(None, eur, None))
    refused("engine, no foreign curve", engine(usd, None, None))
    refused("engine, no spot", engine(usd, eur, None))
    later = FlatForward.from_rate(_TODAY + 1, 0.02, Actual365Fixed())
    refused("engine, two reference dates", engine(usd, later, spot))
    refused("engine, early settlement", engine(usd, eur, spot, _TODAY - 1))
    refused("engine, early npv date", engine(usd, eur, spot, None, _TODAY - 1))
    refused("engine, early fx date", engine(usd, eur, spot, None, null, _TODAY - 1))
    refused("engine, third currency", engine(usd, eur, spot, other=JPYCurrency()))

    ExchangeRateManager().clear()
    old = market.swap(_inputs(_DEFAULTS, start=Date.from_ymd(8, Month.December, 2025).serial_number()))
    old.set_pricing_engine(market.engine(defaults))
    refused("engine, no exchange rate", old.npv)
    ObservableSettings().evaluation_date = _TODAY - 7
    early = _inputs(_DEFAULTS, fixing_days=2)
    dated = market.swap(early)
    dated.set_pricing_engine(market.engine(early))
    refused("engine, spot settles before the curves", dated.npv)

    leg: Leg = [SimpleCashFlow(1.0, _TODAY)]
    for name, change in {
        "currencies": {"currencies": [_EUR]},
        "no resetting leg": {"resetting_leg_index": None},
        "no constant leg": {"constant_leg_index": None},
        "resetting leg out of range": {"resetting_leg_index": 2},
        "constant leg out of range": {"constant_leg_index": 3},
        "same leg": {"constant_leg_index": 0},
        "no base spread": {"fx_base_spread": None},
        "no quote spread": {"fx_quote_spread": None},
    }.items():
        arguments = MtMCrossCurrencyBasisSwapArguments()
        complete: dict[str, Any] = {
            "legs": [leg, leg], "payer": [1.0, -1.0], "currencies": [_EUR, _USD], "resetting_leg_index": 0,
            "constant_leg_index": 1, "fx_base_spread": 0.0, "fx_quote_spread": 0.0,
        }  # fmt: skip
        for key, value in complete.items():
            setattr(arguments, key, value)
        arguments.validate()
        for key, value in change.items():
            setattr(arguments, key, value)
        refused("arguments, " + name, arguments.validate)
    assert checked == {name for name in _names("error") if _expected(name) != "no error"}


def test_the_nominal_of_the_resettable_leg_does_not_matter() -> None:
    """In C++ it can even be ``Null<Real>()``."""
    market, inputs = _Market(), _inputs(_DEFAULTS)
    for nominal in (None, 1.0, 118.0):
        swap = market.swap(inputs, quote_nominal=nominal)
        swap.set_pricing_engine(market.engine(inputs))
        tolerance.tight(swap.npv(), _expected(_DEFAULTS)["npv"])


def test_pricing_leaves_the_flows_of_the_swap_alone() -> None:
    market, inputs = _Market(), _inputs(_DEFAULTS)
    swap = market.swap(inputs)
    swap.set_pricing_engine(market.engine(inputs))
    swap.npv()
    for cf in swap.resetting_leg():
        assert isinstance(cf, FxResetCoupon | FxResetNotionalExchange)
        assert cf.fx_reset_pricer() is None


def test_the_reference_is_complete() -> None:
    kinds = ("swap", "coupon", "pricer", "convention", "forwards", "error")
    assert sum(len(_names(kind)) for kind in kinds) == len(_CASES)
