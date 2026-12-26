"""The options of the three cross-currency rate helpers, and the swaps that they expose, against C++.

C++ probe: migration-harness/cpp/probes/java/experimental/termstructures/cross_currency_rate_helpers_options_probe.cpp.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from pquantlib.cashflows.ibor_coupon import IborCoupon
from pquantlib.cashflows.stub_ibor_coupon import StubIndexSelection
from pquantlib.currencies.america import USDCurrency
from pquantlib.currencies.europe import EURCurrency
from pquantlib.currencies.exchange_rate import ExchangeRate
from pquantlib.currencies.exchange_rate_manager import ExchangeRateManager
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.thirty_360 import Convention, Thirty360
from pquantlib.exceptions import LibraryException
from pquantlib.experimental.termstructures.cross_currency_rate_helpers import (
    ConstNotionalCrossCurrencyBasisSwapRateHelper,
    ConstNotionalCrossCurrencySwapRateHelper,
    MtMCrossCurrencyBasisSwapRateHelper,
)
from pquantlib.indexes.ibor.estr import Estr
from pquantlib.indexes.ibor.euribor import Euribor
from pquantlib.indexes.ibor.sofr import Sofr
from pquantlib.indexes.ibor.usd_libor import USDLibor
from pquantlib.indexes.ibor_index import IborIndex
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.patterns.observer import Observable
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.yield_.zero_curve import InterpolatedZeroCurve
from pquantlib.testing import tolerance
from pquantlib.testing.reference_reader import load
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendar import Calendar
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.calendars.united_states import UnitedStates
from pquantlib.time.date import Date
from pquantlib.time.frequency import Frequency
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

type _Helper = (
    ConstNotionalCrossCurrencyBasisSwapRateHelper
    | MtMCrossCurrencyBasisSwapRateHelper
    | ConstNotionalCrossCurrencySwapRateHelper
)

_CASES: dict[str, dict[str, Any]] = {
    c["name"]: c for c in load("java/experimental/termstructures/cross/currency/rate/helpers/options")["cases"]
}
_TODAY = Date.from_ymd(28, Month.January, 2026)


def _names(kind: str) -> list[str]:
    return [name for name in _CASES if name.startswith(kind + "/")]


@pytest.fixture(autouse=True)
def _evaluation_date() -> None:  # pyright: ignore[reportUnusedFunction]
    ObservableSettings().evaluation_date = _TODAY


def _curve(*rates: float) -> InterpolatedZeroCurve:
    dates = [_TODAY, _TODAY + Period(3, TimeUnit.Years), _TODAY + Period(40, TimeUnit.Years)]
    return InterpolatedZeroCurve(dates, list(rates), Actual365Fixed())


def _calendar(name: str) -> Calendar | None:
    return {"none": None, "target": TARGET(), "us": UnitedStates(UnitedStates.Market.GovernmentBond)}[name]


def _frequency(value: int | None) -> Frequency | None:
    return None if value is None else Frequency(value)


def _selection(kind: str, *indices: IborIndex) -> StubIndexSelection | None:
    if kind == "none":
        return None
    conventions = StubIndexSelection.Convention
    return StubIndexSelection(conventions.ClosestIndex if kind == "closest" else conventions.Interpolated, indices)


class _Market:
    def __init__(self) -> None:
        base_forecast, quote_forecast = _curve(0.010, 0.025, 0.040), _curve(0.030, 0.035, 0.045)
        self.collateral, self.solved = _curve(0.028, 0.033, 0.042), _curve(0.012, 0.030, 0.043)
        one, three = Period(1, TimeUnit.Months), Period(3, TimeUnit.Months)
        self.base1, self.base3 = Euribor(one, base_forecast), Euribor(three, base_forecast)
        self.quote1, self.quote3 = USDLibor(one, quote_forecast), USDLibor(three, quote_forecast)
        self.estr, self.sofr = Estr(base_forecast), Sofr(quote_forecast)

    def make(self, inputs: dict[str, Any], *, with_collateral: bool = True) -> _Helper:
        base, quote = (self.estr, self.sofr) if inputs["overnight"] else (self.base3, self.quote3)
        base_stubs = _selection(inputs["stubs"][0], self.base1, self.base3)
        quote_stubs = _selection(inputs["stubs"][1], self.quote1, self.quote3)
        collateral = self.collateral if with_collateral else None
        calendar = _calendar(inputs["calendar"])
        assert calendar is not None
        rate, tenor = SimpleQuote(0.0), Period(inputs["months"], TimeUnit.Months)
        convention, end_of_month = BusinessDayConvention(inputs["convention"]), inputs["end_of_month"]
        frequency, lag, indexed = _frequency(inputs["frequency"]), inputs["lag"], inputs["indexed"]
        if inputs["kind"] == "fixed_float":
            return ConstNotionalCrossCurrencySwapRateHelper(
                rate, tenor, 2, calendar, convention, end_of_month, Frequency.Semiannual,
                Thirty360(Convention.BondBasis), base, collateral, inputs["collateral_on_base"], lag, indexed,
                frequency, base_stubs,
            )  # fmt: skip
        quote_frequency = _frequency(inputs["quote_frequency"])
        if inputs["kind"] == "const_basis":
            return ConstNotionalCrossCurrencyBasisSwapRateHelper(
                rate, tenor, 2, calendar, convention, end_of_month, base, quote, collateral,
                inputs["collateral_on_base"], inputs["basis_on_base"], frequency, lag, quote_frequency, indexed,
                inputs["lag_on_exchanges"], base_stubs, quote_stubs,
            )  # fmt: skip
        return MtMCrossCurrencyBasisSwapRateHelper(
            rate, tenor, 2, calendar, convention, end_of_month, base, quote, collateral,
            inputs["collateral_on_base"], inputs["basis_on_base"], inputs["base_resettable"], frequency, lag,
            quote_frequency, inputs["fixing_days"], _calendar(inputs["fixing_calendar"]), indexed, base_stubs,
            quote_stubs,
        )  # fmt: skip


def _add_exchange_rate() -> None:
    yesterday = _TODAY - 1
    ExchangeRateManager().add(ExchangeRate(EURCurrency(), USDCurrency(), 1.02), yesterday, yesterday)


def _tight(actual: list[float], expected: list[float]) -> None:
    for x, y in zip(actual, expected, strict=True):
        tolerance.tight(x, y)


def _check(helper: _Helper, expected: dict[str, Any]) -> None:
    dates = [
        helper.earliest_date(), helper.maturity_date(), helper.latest_relevant_date(), helper.pillar_date(),
        helper.latest_date(),
    ]  # fmt: skip
    assert [d.serial_number() for d in dates] == expected["dates"]
    tolerance.tight(helper.implied_quote(), expected["quote"])

    of_swap = expected["swap"]
    swap = helper.swap()
    tolerance.tight(swap.npv(), of_swap["npv"])
    if isinstance(helper, MtMCrossCurrencyBasisSwapRateHelper):
        mtm = helper.swap()
        _tight([mtm.fair_fx_base_spread(), mtm.fair_fx_quote_spread()], of_swap["fair"])
        _tight(mtm.fx_reset_rates(), of_swap["rates"])
        _tight(mtm.fx_reset_notionals(), of_swap["notionals"])
        assert [helper.fx_reset_fixing_days(), mtm.fx_reset_fixing_days()] == of_swap["fixing_days"]
        calendars = helper.fx_reset_fixing_calendar(), mtm.fx_reset_fixing_calendar()
        assert [c.empty() for c in calendars] == of_swap["no_calendar"]
    elif isinstance(helper, ConstNotionalCrossCurrencyBasisSwapRateHelper):
        const = helper.swap()
        _tight([const.fair_pay_spread(), const.fair_rec_spread()], of_swap["fair"])
    else:
        fixed = helper.swap()
        _tight([fixed.fair_rate(), fixed.fair_spread()], of_swap["fair"])

    for i, leg in enumerate(of_swap["legs"]):
        assert swap.payer(i) == leg["payer"]
        currency = swap.leg_currency(i)
        assert ("" if currency.empty() else currency.code) == leg["currency"]
        _tight([swap.leg_npv(i), swap.leg_bps(i)], [leg["npv"], leg["bps"]])
        for cf, (serial, amount) in zip(swap.leg(i), leg["flows"], strict=True):
            assert cf.date().serial_number() == serial
            if amount is not None:
                tolerance.tight(cf.amount(), amount)
    assert len(swap.legs()) == len(of_swap["legs"])


@pytest.mark.parametrize("name", _names("quote"))
def test_quote_and_swap(name: str) -> None:
    _add_exchange_rate()
    if name.startswith("quote/globally indexed"):
        IborCoupon.Settings().create_indexed_coupons()
    else:
        IborCoupon.Settings().create_at_par_coupons()
    market = _Market()
    helper = market.make(_CASES[name]["inputs"])
    helper.set_term_structure(market.solved)
    _check(helper, _CASES[name]["expected"])


@pytest.mark.parametrize("name", _names("moved"))
def test_swap_after_a_change_of_the_evaluation_date(name: str) -> None:
    IborCoupon.Settings().create_at_par_coupons()
    market = _Market()
    helper = market.make(_CASES[name]["inputs"])
    helper.set_term_structure(market.solved)
    helper.implied_quote()
    ObservableSettings().evaluation_date = _TODAY + 40
    _check(helper, _CASES[name]["expected"])


class _Flag:
    def __init__(self) -> None:
        self.up = False

    def update(self) -> None:
        self.up = True


@pytest.mark.parametrize("name", _names("observed"))
def test_observed(name: str) -> None:
    market = _Market()
    helper = market.make(_CASES[name]["inputs"])
    flag = _Flag()
    helper.register_with(flag)
    sources: dict[str, Observable] = {
        "base index": market.base3,
        "quote index": market.quote3,
        "base candidate": market.base1,
        "quote candidate": market.quote1,
        "other index": market.estr,
        "collateral": market.collateral,
    }
    heard: dict[str, bool] = {}
    for source, observable in sources.items():
        flag.up = False
        observable.notify_observers()
        heard[source] = flag.up
    assert heard == _CASES[name]["expected"]


def _message(f: Callable[[], object]) -> str:
    try:
        f()
    except LibraryException as e:
        return str(e)
    return "no error"


@pytest.mark.parametrize("name", _names("error"))
def test_without_curves(name: str) -> None:
    market, inputs = _Market(), _CASES[name]["inputs"]
    no_curve, no_collateral = market.make(inputs), market.make(inputs, with_collateral=False)
    no_collateral.set_term_structure(market.solved)
    assert _CASES[name]["expected"] == {
        "no curve": _message(no_curve.implied_quote),
        "no curve, swap": _message(no_curve.swap().npv),
        "no collateral": _message(no_collateral.implied_quote),
        "no collateral, swap": _message(no_collateral.swap().npv),
    }


@pytest.mark.parametrize("name", [n for n in _names("refused") if n != "refused/no floating index"])
def test_refused(name: str) -> None:
    _add_exchange_rate()
    IborCoupon.Settings().create_at_par_coupons()
    market = _Market()

    def quote() -> None:
        helper = market.make(_CASES[name]["inputs"])
        helper.set_term_structure(market.solved)
        helper.implied_quote()

    assert _message(quote) == _CASES[name]["expected"]["message"]


def test_no_floating_index() -> None:
    with pytest.raises(LibraryException) as e:
        ConstNotionalCrossCurrencySwapRateHelper(
            SimpleQuote(0.0), Period(5, TimeUnit.Years), 2, TARGET(), BusinessDayConvention.Following, False,
            Frequency.Annual, Actual365Fixed(), None, _Market().collateral, True,
        )  # fmt: skip
    assert str(e.value) == _CASES["refused/no floating index"]["expected"]["message"]


def test_the_reference_is_complete() -> None:
    kinds = ("quote", "moved", "observed", "error", "refused")
    assert sum(len(_names(kind)) for kind in kinds) == len(_CASES)
