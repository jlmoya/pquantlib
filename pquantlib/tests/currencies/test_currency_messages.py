"""What currencies, money and exchange rates refuse, their texts, and divisions by zero, against C++."""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Iterator
from typing import Any

import pytest

from pquantlib.currencies.america import USDCurrency
from pquantlib.currencies.asia import JPYCurrency
from pquantlib.currencies.currency import Currency
from pquantlib.currencies.europe import ATSCurrency, EURCurrency, GBPCurrency
from pquantlib.currencies.exchange_rate import ExchangeRate, ExchangeRateType
from pquantlib.currencies.exchange_rate_manager import ExchangeRateManager
from pquantlib.currencies.money import ConversionType, Money, MoneySettings
from pquantlib.exceptions import LibraryException
from pquantlib.math.rounding import Rounding
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.testing import reference_reader, tolerance
from pquantlib.time.date import Date
from pquantlib.time.month import Month

_CASES: dict[str, dict[str, Any]] = {
    c["name"]: c["expected"] for c in reference_reader.load("java/currencies/currency/messages")["cases"]
}
_CALLS: dict[str, Any] = reference_reader.load("java/currencies/empty/currency")["cases"][0]["expected"]
_NONE, _EUR, _USD, _JPY = Currency(), EURCurrency(), USDCurrency(), JPYCurrency()


@pytest.fixture(autouse=True)
def _settings() -> Iterator[None]:  # pyright: ignore[reportUnusedFunction]
    dates, money, manager = ObservableSettings(), MoneySettings.instance(), ExchangeRateManager.instance()
    saved = dates.evaluation_date, money.conversion_type, money.base_currency
    dates.evaluation_date = Date.from_ymd(16, Month.September, 2015)
    manager.clear()
    yield
    dates.evaluation_date, money.conversion_type, money.base_currency = saved
    manager.clear()


def _same(actual: Any, expected: Any) -> None:
    if expected is None:
        assert not math.isfinite(actual)
    elif isinstance(expected, float):
        tolerance.tight(actual, expected)
    else:
        assert actual == expected


def _check(name: str, action: Callable[[], Any]) -> None:
    expected = _CASES[name]
    if "message" in expected:
        with pytest.raises(LibraryException, match=re.escape(expected["message"]) + "$"):
            action()
    else:
        _same(action(), expected["value"])


def _ratio(a: Money, b: Money) -> Any:
    return a / b


_UNNAMED = Currency("", "", 0, "", "", 100, Rounding())
_ACTIONS: dict[str, Callable[[], Any]] = {
    "name": lambda: _NONE.name,
    "code": lambda: _NONE.code,
    "numeric code": lambda: _NONE.numeric_code,
    "symbol": lambda: _NONE.symbol,
    "fraction symbol": lambda: _NONE.fraction_symbol,
    "fractions per unit": lambda: _NONE.fractions_per_unit,
    "rounding": lambda: _NONE.rounding,
    "triangulation currency": lambda: _NONE.triangulation_currency,
    "minor unit codes": lambda: _NONE.minor_unit_codes,
    "unnamed, empty": _UNNAMED.empty,
    "unnamed, code": lambda: _UNNAMED.code,
    "unnamed, equal to an empty one": lambda: _UNNAMED == _NONE,
    "unnamed, text": lambda: str(_UNNAMED),
    "text of an amount without currency": lambda: str(Money(1.0, _NONE)),
    "amount divided by zero": lambda: (Money(1.0, _EUR) / 0.0).value,  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType, reportUnknownLambdaType]
    "ratio with zero": lambda: _ratio(Money(1.0, _EUR), Money(0.0, _EUR)),
    "ratio of zeros": lambda: _ratio(Money(0.0, _EUR), Money(0.0, _EUR)),
    "ratio of two currencies": lambda: _ratio(Money(1.0, _EUR), Money(1.0, _USD)),
    "sum of two currencies": lambda: Money(1.0, _EUR) + Money(1.0, _USD),
}


@pytest.mark.parametrize("name", _ACTIONS)
def test_currencies_and_money(name: str) -> None:
    _check(name, _ACTIONS[name])


@pytest.mark.parametrize("amount", [100.0, 12.345, 1234567.891, -7.5, 1e15])
def test_text_of_money(amount: float) -> None:
    _check(f"text of euros {amount:f}", lambda: str(Money(amount, _EUR)))
    _check(f"text of yens {amount:f}", lambda: str(Money(amount, _JPY)))


def test_exchange_rates() -> None:
    zero, dollars, yens = (
        ExchangeRate(_EUR, _USD, 0.0),
        ExchangeRate(_EUR, _USD, 1.1),
        ExchangeRate(_USD, _JPY, 120.0),
    )
    chain = ExchangeRate.chain
    _check("exchange with a rate of zero", lambda: zero.exchange(Money(1.0, _EUR)).value)
    _check("exchange back with a rate of zero", lambda: zero.exchange(Money(1.0, _USD)).value)
    _check("exchange of another currency", lambda: dollars.exchange(Money(1.0, _JPY)))
    _check("chain", lambda: chain(dollars, yens).rate)
    _check(
        "exchange of another currency with a chain",
        lambda: chain(dollars, yens).exchange(Money(1.0, GBPCurrency())),
    )
    _check("chain with zero", lambda: chain(ExchangeRate(_USD, _EUR, 0.0), yens).rate)
    _check("chain with zero the other way", lambda: chain(dollars, ExchangeRate(_JPY, _USD, 0.0)).rate)
    _check("chain with zero twice", lambda: chain(dollars, ExchangeRate(_JPY, _EUR, 0.0)).rate)
    _check("chain of others", lambda: chain(dollars, ExchangeRate(GBPCurrency(), _JPY, 1.0)))


def test_exchange_rate_lookup() -> None:
    manager, money = ExchangeRateManager.instance(), MoneySettings.instance()
    for year, rate in ((2014, 1.3), (2015, 1.1)):
        manager.add(
            ExchangeRate(_EUR, _USD, rate),
            Date.from_ymd(1, Month.January, year),
            Date.from_ymd(31, Month.December, year),
        )
    in_2014, in_2016 = (Date.from_ymd(16, Month.September, y) for y in (2014, 2016))
    _check("lookup today", lambda: manager.lookup(_EUR, _USD).rate)
    _check("lookup of a null date", lambda: manager.lookup(_EUR, _USD, Date()).rate)
    _check("lookup in 2014", lambda: manager.lookup(_EUR, _USD, in_2014).rate)
    _check("lookup in 2016", lambda: manager.lookup(_EUR, _USD, in_2016))
    _check("direct lookup in 2016", lambda: manager.lookup(_EUR, _USD, in_2016, ExchangeRateType.Direct))
    _check("lookup without conversion", lambda: manager.lookup(_EUR, _JPY))
    money.conversion_type = ConversionType.BASE_CURRENCY_CONVERSION
    _check("sum without base currency", lambda: Money(1.0, _EUR) + Money(1.0, _USD))
    money.base_currency = _EUR
    _check("sum in the base currency", lambda: str(Money(1.0, _EUR) + Money(1.0, _USD)))
    money.conversion_type = ConversionType.AUTOMATED_CONVERSION
    _check("sum with a conversion", lambda: str(Money(1.0, _USD) + Money(1.0, _EUR)))


def _call(name: str, action: Callable[[], Any]) -> None:
    expected = _CALLS[name]
    if expected == "error":
        with pytest.raises(LibraryException):
            action()
    else:
        _same(action(), expected)


def test_an_empty_currency() -> None:
    _call("empty", _NONE.empty)
    _call("text", lambda: str(_NONE))
    _call("equal to an empty one", lambda: Currency() == _NONE)
    _call("equal to another", lambda: _NONE == _USD)
    _call("another equal to it", lambda: _USD == _NONE)
    _call("triangulation of ATS", lambda: str(ATSCurrency().triangulation_currency))
    _call("money/value", lambda: Money().value)
    _call("money/currency", lambda: str(Money().currency))
    _call("money/rounded", lambda: Money().rounded())
    _call("money/text", lambda: str(Money()))
    _call("money/negative", lambda: (-Money(2.0, _NONE)).value)
    _call("money/times", lambda: (Money(2.0, _NONE) * 3.0).value)
    rate = ExchangeRate(_NONE, _USD, 1.5)
    manager = ExchangeRateManager.instance()
    _call("rate/exchange empty", lambda: rate.exchange(Money(2.0, _NONE)).value)
    _call("rate/exchange dollars", lambda: rate.exchange(Money(5.0, _USD)).value)
    _call("rate/exchange others", lambda: rate.exchange(Money(1.0, _EUR)))
    _call("rate/lookup", lambda: manager.lookup(_NONE, _USD))
    _call("rate/lookup the other way", lambda: manager.lookup(_USD, _NONE))
    _call("rate/lookup empty", lambda: manager.lookup(_NONE, _NONE).rate)
    _call("rate/add", lambda: manager.add(rate))


@pytest.mark.parametrize("index", range(4))
def test_money_with_an_empty_currency(index: int) -> None:
    amount, dollars = Money(2.0, _NONE), Money(5.0, _USD)
    if index > 0:
        MoneySettings.instance().conversion_type = ConversionType(index - 1)
    s = f"money/{index}/"
    _call(s + "sum of empty ones", lambda: (amount + Money(3.0, _NONE)).value)
    _call(s + "sum", lambda: amount + dollars)
    _call(s + "sum the other way", lambda: dollars + amount)
    _call(s + "ratio of empty ones", lambda: _ratio(amount, Money(4.0, _NONE)))
    _call(s + "less", lambda: amount < dollars)
    _call(s + "equal", lambda: amount == dollars)
    _call(s + "two currencies", lambda: dollars + Money(1.0, _EUR))


def test_representations_of_what_has_no_currency() -> None:
    assert "null currency" in repr(_NONE)
    assert "null currency" in repr(Money())
    assert "null currency" in repr(ExchangeRate())
