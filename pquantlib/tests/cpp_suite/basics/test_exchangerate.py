"""Exchange rates.

# C++ parity: test-suite/exchangerate.cpp (v1.44.1).
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from pquantlib.currencies.america import USDCurrency
from pquantlib.currencies.asia import JPYCurrency
from pquantlib.currencies.europe import CHFCurrency, EURCurrency, GBPCurrency, ITLCurrency, SEKCurrency
from pquantlib.currencies.exchange_rate import ExchangeRate, ExchangeRateType
from pquantlib.currencies.exchange_rate_manager import ExchangeRateManager
from pquantlib.currencies.money import ConversionType, Money, MoneySettings, close

from ._tools import AUG, date

_EUR = EURCurrency()
_USD = USDCurrency()
_GBP = GBPCurrency()
_CHF = CHFCurrency()
_SEK = SEKCurrency()
_JPY = JPYCurrency()
_ITL = ITLCurrency()

_DAY1 = date(4, AUG, 2004)
_DAY2 = date(5, AUG, 2004)


@pytest.fixture(autouse=True)
def _no_conversion() -> Iterator[None]:  # pyright: ignore[reportUnusedFunction]
    settings = MoneySettings()
    saved = settings.conversion_type
    settings.conversion_type = ConversionType.NO_CONVERSION
    yield
    settings.conversion_type = saved


def _assert_close(calculated: Money, expected: Money) -> None:
    assert close(calculated, expected), f"{calculated!r}, expected {expected!r}"


def test_direct() -> None:
    rate = 1.2042
    eur_usd = ExchangeRate(_EUR, _USD, rate)
    m1 = 50000.0 * _EUR
    m2 = 100000.0 * _USD
    _assert_close(eur_usd.exchange(m1), Money(m1.value * rate, _USD))
    _assert_close(eur_usd.exchange(m2), Money(m2.value / rate, _EUR))


def test_derived() -> None:
    eur_usd = 1.2042
    eur_gbp = 0.6612
    derived = ExchangeRate.chain(ExchangeRate(_EUR, _USD, eur_usd), ExchangeRate(_EUR, _GBP, eur_gbp))
    m1 = 50000.0 * _GBP
    m2 = 100000.0 * _USD
    _assert_close(derived.exchange(m1), Money(m1.value * eur_usd / eur_gbp, _USD))
    _assert_close(derived.exchange(m2), Money(m2.value * eur_gbp / eur_usd, _GBP))


def test_direct_lookup() -> None:
    manager = ExchangeRateManager()
    eur_usd1 = 1.1983
    eur_usd2 = 1.0 / 1.2042
    manager.add(ExchangeRate(_EUR, _USD, eur_usd1), _DAY1)
    manager.add(ExchangeRate(_USD, _EUR, eur_usd2), _DAY2)

    m1 = 50000.0 * _EUR
    m2 = 100000.0 * _USD

    eur_usd = manager.lookup(_EUR, _USD, _DAY1, ExchangeRateType.Direct)
    _assert_close(eur_usd.exchange(m1), Money(m1.value * eur_usd1, _USD))
    eur_usd = manager.lookup(_EUR, _USD, _DAY2, ExchangeRateType.Direct)
    _assert_close(eur_usd.exchange(m1), Money(m1.value / eur_usd2, _USD))

    usd_eur = manager.lookup(_USD, _EUR, _DAY1, ExchangeRateType.Direct)
    _assert_close(usd_eur.exchange(m2), Money(m2.value / eur_usd1, _EUR))
    usd_eur = manager.lookup(_USD, _EUR, _DAY2, ExchangeRateType.Direct)
    _assert_close(usd_eur.exchange(m2), Money(m2.value * eur_usd2, _EUR))


def test_triangulated_lookup() -> None:
    manager = ExchangeRateManager()
    eur_usd1 = 1.1983
    eur_usd2 = 1.2042
    manager.add(ExchangeRate(_EUR, _USD, eur_usd1), _DAY1)
    manager.add(ExchangeRate(_EUR, _USD, eur_usd2), _DAY2)

    m1 = 50000000.0 * _ITL
    m2 = 100000.0 * _USD

    itl_usd = manager.lookup(_ITL, _USD, _DAY1)
    _assert_close(itl_usd.exchange(m1), Money(m1.value * eur_usd1 / 1936.27, _USD))
    itl_usd = manager.lookup(_ITL, _USD, _DAY2)
    _assert_close(itl_usd.exchange(m1), Money(m1.value * eur_usd2 / 1936.27, _USD))

    usd_itl = manager.lookup(_USD, _ITL, _DAY1)
    _assert_close(usd_itl.exchange(m2), Money(m2.value * 1936.27 / eur_usd1, _ITL))
    usd_itl = manager.lookup(_USD, _ITL, _DAY2)
    _assert_close(usd_itl.exchange(m2), Money(m2.value * 1936.27 / eur_usd2, _ITL))


def test_smart_lookup() -> None:
    manager = ExchangeRateManager()

    eur_usd1 = 1.1983
    eur_usd2 = 1.0 / 1.2042
    manager.add(ExchangeRate(_EUR, _USD, eur_usd1), _DAY1)
    manager.add(ExchangeRate(_USD, _EUR, eur_usd2), _DAY2)

    eur_gbp1 = 1.0 / 0.6596
    eur_gbp2 = 0.6612
    manager.add(ExchangeRate(_GBP, _EUR, eur_gbp1), _DAY1)
    manager.add(ExchangeRate(_EUR, _GBP, eur_gbp2), _DAY2)

    usd_chf1 = 1.2847
    usd_chf2 = 1.0 / 1.2774
    manager.add(ExchangeRate(_USD, _CHF, usd_chf1), _DAY1)
    manager.add(ExchangeRate(_CHF, _USD, usd_chf2), _DAY2)

    chf_sek1 = 0.1674
    chf_sek2 = 1.0 / 0.1677
    manager.add(ExchangeRate(_SEK, _CHF, chf_sek1), _DAY1)
    manager.add(ExchangeRate(_CHF, _SEK, chf_sek2), _DAY2)

    jpy_sek1 = 14.5450
    jpy_sek2 = 1.0 / 14.6110
    manager.add(ExchangeRate(_SEK, _JPY, jpy_sek1), _DAY1)
    manager.add(ExchangeRate(_JPY, _SEK, jpy_sek2), _DAY2)

    m1 = 100000.0 * _USD
    m2 = 100000.0 * _EUR
    m3 = 100000.0 * _GBP
    m5 = 100000.0 * _SEK
    m6 = 100000.0 * _JPY

    # two rates
    usd_sek = manager.lookup(_USD, _SEK, _DAY1)
    _assert_close(usd_sek.exchange(m1), Money(m1.value * usd_chf1 / chf_sek1, _SEK))
    usd_sek = manager.lookup(_SEK, _USD, _DAY2)
    _assert_close(usd_sek.exchange(m5), Money(m5.value * usd_chf2 / chf_sek2, _USD))

    # three rates
    eur_sek = manager.lookup(_EUR, _SEK, _DAY1)
    _assert_close(eur_sek.exchange(m2), Money(m2.value * eur_usd1 * usd_chf1 / chf_sek1, _SEK))
    eur_sek = manager.lookup(_SEK, _EUR, _DAY2)
    _assert_close(eur_sek.exchange(m5), Money(m5.value * eur_usd2 * usd_chf2 / chf_sek2, _EUR))

    # four rates
    eur_jpy = manager.lookup(_EUR, _JPY, _DAY1)
    _assert_close(eur_jpy.exchange(m2), Money(m2.value * eur_usd1 * usd_chf1 * jpy_sek1 / chf_sek1, _JPY))
    eur_jpy = manager.lookup(_JPY, _EUR, _DAY2)
    _assert_close(eur_jpy.exchange(m6), Money(m6.value * jpy_sek2 * eur_usd2 * usd_chf2 / chf_sek2, _EUR))

    # five rates
    gbp_jpy = manager.lookup(_GBP, _JPY, _DAY1)
    _assert_close(
        gbp_jpy.exchange(m3), Money(m3.value * eur_gbp1 * eur_usd1 * usd_chf1 * jpy_sek1 / chf_sek1, _JPY)
    )
    gbp_jpy = manager.lookup(_JPY, _GBP, _DAY2)
    _assert_close(
        gbp_jpy.exchange(m6), Money(m6.value * jpy_sek2 * eur_usd2 * usd_chf2 * eur_gbp2 / chf_sek2, _GBP)
    )
