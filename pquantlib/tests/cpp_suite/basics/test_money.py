"""Money.

# C++ parity: test-suite/money.cpp (v1.44.1).
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from pquantlib.currencies.america import USDCurrency
from pquantlib.currencies.europe import EURCurrency, GBPCurrency
from pquantlib.currencies.exchange_rate import ExchangeRate
from pquantlib.currencies.exchange_rate_manager import ExchangeRateManager
from pquantlib.currencies.money import ConversionType, Money, MoneySettings, close, close_enough

_EUR = EURCurrency()
_GBP = GBPCurrency()
_USD = USDCurrency()
_EUR_USD_RATE = 1.2042
_EUR_GBP_RATE = 0.6612
_EUR_USD = ExchangeRate(_EUR, _USD, _EUR_USD_RATE)
_EUR_GBP = ExchangeRate(_EUR, _GBP, _EUR_GBP_RATE)


@pytest.fixture(autouse=True)
def _money_settings() -> Iterator[None]:  # pyright: ignore[reportUnusedFunction]
    settings = MoneySettings()
    saved = settings.conversion_type, settings.base_currency
    yield
    settings.conversion_type, settings.base_currency = saved


def _assert_same_currency_and_close(calculated: Money, expected: Money) -> None:
    assert calculated.currency == expected.currency
    assert abs(calculated.value - expected.value) < 0.01, f"{calculated}, expected {expected}"


def test_none() -> None:
    """No conversion."""
    m1 = 50000.0 * _EUR
    m2 = 100000.0 * _EUR
    m3 = 500000.0 * _EUR

    MoneySettings().conversion_type = ConversionType.NO_CONVERSION

    calculated = m1 * 3.0 + 2.5 * m2 - m3 / 5.0 + m1 * (m2 / m3)
    x = m1.value * 3.0 + 2.5 * m2.value - m3.value / 5.0 + m1.value * (m2.value / m3.value)
    _assert_same_currency_and_close(calculated, Money(x, _EUR))


def test_base_currency() -> None:
    """Every amount is converted to the base currency."""
    gbp = 50000.0 * _GBP
    eur = 100000.0 * _EUR
    usd = 500000.0 * _USD

    ExchangeRateManager().add(_EUR_USD)
    ExchangeRateManager().add(_EUR_GBP)
    MoneySettings().conversion_type = ConversionType.BASE_CURRENCY_CONVERSION
    MoneySettings().base_currency = _EUR

    calculated = gbp * 3.0 + 2.5 * eur - usd / 5.0 + gbp * (eur / usd)

    gbp_in_eur = gbp.value / _EUR_GBP_RATE
    usd_in_eur = usd.value / _EUR_USD_RATE
    x = gbp_in_eur * 3.0 + 2.5 * eur.value - usd_in_eur / 5.0 + gbp_in_eur * eur.value / usd_in_eur
    _assert_same_currency_and_close(calculated, Money(x, _EUR))


def test_automated() -> None:
    """The second amount is converted to the currency of the first."""
    gbp = 50000.0 * _GBP
    eur = 100000.0 * _EUR
    usd = 500000.0 * _USD

    ExchangeRateManager().add(_EUR_USD)
    ExchangeRateManager().add(_EUR_GBP)
    MoneySettings().conversion_type = ConversionType.AUTOMATED_CONVERSION

    calculated = (gbp * 3.0 + 2.5 * eur) - usd / 5.0 + gbp * (eur / usd)

    eur_in_gbp = eur.value * _EUR_GBP_RATE
    usd_in_eur = usd.value / _EUR_USD_RATE
    usd_in_gbp = usd.value * _EUR_GBP_RATE / _EUR_USD_RATE
    x = gbp.value * 3.0 + 2.5 * eur_in_gbp - usd_in_gbp / 5.0 + gbp.value * eur.value / usd_in_eur
    _assert_same_currency_and_close(calculated, Money(x, _GBP))


@pytest.mark.parametrize(
    "conversion_type",
    [
        ConversionType.AUTOMATED_CONVERSION,
        ConversionType.NO_CONVERSION,
        ConversionType.BASE_CURRENCY_CONVERSION,
    ],
)
def test_comparisons(conversion_type: ConversionType) -> None:
    ExchangeRateManager().add(_EUR_USD)
    ExchangeRateManager().add(_EUR_GBP)
    MoneySettings().conversion_type = conversion_type
    if conversion_type == ConversionType.BASE_CURRENCY_CONVERSION:
        MoneySettings().base_currency = _EUR

    def eur(value: float) -> Money:
        return Money(value, _EUR)

    def usd(value: float) -> Money:
        return Money(value, _USD)

    assert eur(123.45) == eur(123.45)
    assert eur(1) != eur(2)
    assert eur(1) < eur(2)
    assert eur(1) <= eur(2)
    assert eur(2) <= eur(2)
    assert eur(2) > eur(1)
    assert eur(2) >= eur(1)
    assert eur(2) >= eur(2)
    assert close(eur(1), eur(1))
    assert close(eur(1 + 1e-15), eur(1))
    assert close_enough(eur(1), eur(1))
    assert close_enough(eur(1 + 1e-15), eur(1))

    if conversion_type != ConversionType.NO_CONVERSION:
        assert eur(1) == usd(_EUR_USD_RATE)
        assert eur(1) != usd(100)
        assert eur(1) < usd(100)
        assert eur(1) <= usd(100)
        assert eur(100) > usd(1)
        assert eur(100) >= usd(1)
        assert close(eur(1), usd(_EUR_USD_RATE))
        assert close(eur(1 + 1e-15), usd(_EUR_USD_RATE))
        assert close_enough(eur(1), usd(_EUR_USD_RATE))
        assert close_enough(eur(1 + 1e-15), usd(_EUR_USD_RATE))
