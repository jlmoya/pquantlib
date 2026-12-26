"""Forwards on an exchange rate.

# C++ parity: test-suite/fxforward.cpp (v1.44.1).
"""

from __future__ import annotations

import math

from pquantlib.currencies.america import USDCurrency
from pquantlib.currencies.asia import SGDCurrency
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.instruments.fx_forward import FxForward
from pquantlib.pricingengines.forward.discounting_fx_forward_engine import DiscountingFxForwardEngine
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.relinkable_yield_term_structure import RelinkableYieldTermStructure
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit
from tests.cpp_suite.bonds._tools import Checks, RelinkableQuote, date, set_evaluation_date
from tests.cpp_suite.utilities import flat_rate

_USD, _SGD = USDCurrency(), SGDCurrency()
_USD_NOMINAL, _SGD_NOMINAL = 1000000.0, 1350000.0


class _CommonVars:
    """Rates of 5% in USD and 3.5% in SGD, and 1.35 SGD for a USD."""

    def __init__(self) -> None:
        self.today = date(15, Month.March, 2024)
        set_evaluation_date(self.today)
        self.maturity_date = self.today + Period(6, TimeUnit.Months)
        self.usd_curve = RelinkableYieldTermStructure(flat_rate(0.05, Actual365Fixed(), self.today))
        self.sgd_curve = RelinkableYieldTermStructure(flat_rate(0.035, Actual365Fixed(), self.today))
        self.spot_fx = RelinkableQuote(SimpleQuote(1.35))

    def forward(
        self,
        pay_usd: bool = True,
        *,
        sgd_nominal: float = _SGD_NOMINAL,
        maturity_date: Date | None = None,
    ) -> FxForward:
        return FxForward(
            _USD_NOMINAL,
            _USD,
            sgd_nominal,
            _SGD,
            self.maturity_date if maturity_date is None else maturity_date,
            pay_usd,
        )

    def forward_with_rate(self, rate: float) -> FxForward:
        return FxForward.from_forward_rate(_USD_NOMINAL, _USD, _SGD, rate, self.maturity_date, True)

    def engine(self) -> DiscountingFxForwardEngine:
        return DiscountingFxForwardEngine(self.usd_curve, self.sgd_curve, self.spot_fx)

    def fair_rate(self, settlement_date: Date) -> float:
        """The discount factors run from the settlement to the maturity: F = S * DF_USD / DF_SGD."""
        df_usd = self.usd_curve.discount(self.maturity_date) / self.usd_curve.discount(settlement_date)
        df_sgd = self.sgd_curve.discount(self.maturity_date) / self.sgd_curve.discount(settlement_date)
        return self.spot_fx.value() * df_usd / df_sgd


def test_fx_forward_construction() -> None:
    v = _CommonVars()
    fwd = v.forward()
    assert fwd.source_nominal() == _USD_NOMINAL
    assert fwd.target_nominal() == _SGD_NOMINAL
    assert fwd.source_currency() == _USD
    assert fwd.target_currency() == _SGD
    assert fwd.maturity_date() == v.maturity_date
    assert fwd.pay_source_currency() is True
    assert fwd.is_expired() is False


def test_fx_forward_construction_with_rate() -> None:
    fwd = _CommonVars().forward_with_rate(1.36)
    with Checks() as checks:
        checks.equal(fwd.source_nominal(), _USD_NOMINAL, "source nominal")
        checks.close_percent(fwd.target_nominal(), _USD_NOMINAL * 1.36, 1.0e-4, "target nominal")
        checks.equal(fwd.source_currency(), _USD, "source currency")
        checks.equal(fwd.target_currency(), _SGD, "target currency")


def test_contracted_forward_rate() -> None:
    v = _CommonVars()
    fwd1, fwd2 = v.forward(), v.forward_with_rate(1.36)
    with Checks() as checks:
        checks.close_percent(fwd1.forward_rate(), _SGD_NOMINAL / _USD_NOMINAL, 1.0e-10, "from nominals")
        checks.close_percent(fwd2.forward_rate(), 1.36, 1.0e-10, "from a rate")

        # the contract is not at its fair value
        fwd1.set_pricing_engine(v.engine())
        checks.that(fwd1.forward_rate() != fwd1.fair_forward_rate(), "contracted rate is the fair one")


def test_fx_forward_expiry() -> None:
    v = _CommonVars()
    assert v.forward(maturity_date=v.today - Period(1, TimeUnit.Days)).is_expired() is True


def test_discounting_fx_forward_engine() -> None:
    v = _CommonVars()
    fwd = v.forward()
    fwd.set_pricing_engine(v.engine())
    assert math.isfinite(fwd.npv())
    assert fwd.fair_forward_rate() > 0.0


def test_fair_forward_rate() -> None:
    v = _CommonVars()
    engine = v.engine()
    fwd = v.forward()
    fwd.set_pricing_engine(engine)
    calculated = fwd.fair_forward_rate()

    at_the_money = v.forward_with_rate(calculated)
    at_the_money.set_pricing_engine(engine)
    with Checks() as checks:
        checks.close_percent(calculated, v.fair_rate(fwd.settlement_date()), 1.0e-4, "fair rate")
        checks.close(at_the_money.npv(), 0.0, 1.0e-4, "value at the fair rate")


def test_at_the_money() -> None:
    v = _CommonVars()
    settlement_date = v.forward(sgd_nominal=_USD_NOMINAL).settlement_date()
    fwd = v.forward(sgd_nominal=_USD_NOMINAL * v.fair_rate(settlement_date))
    fwd.set_pricing_engine(v.engine())
    assert abs(fwd.npv()) < 1.0e-4


def test_position_direction() -> None:
    v = _CommonVars()
    engine = v.engine()
    long_usd, short_usd = v.forward(False), v.forward(True)
    long_usd.set_pricing_engine(engine)
    short_usd.set_pricing_engine(engine)
    with Checks() as checks:
        checks.close_percent(long_usd.npv(), -short_usd.npv(), 1.0e-4, "long against short")


def test_ir_curve_sensitivity() -> None:
    """Who pays USD gains from higher rates in USD and loses from higher rates in SGD."""
    v = _CommonVars()
    fwd = v.forward()
    fwd.set_pricing_engine(v.engine())
    base = fwd.npv()

    v.usd_curve.link_to(flat_rate(0.051, Actual365Fixed(), v.today))
    usd_up = fwd.npv()

    v.usd_curve.link_to(flat_rate(0.05, Actual365Fixed(), v.today))
    v.sgd_curve.link_to(flat_rate(0.036, Actual365Fixed(), v.today))
    sgd_up = fwd.npv()

    assert usd_up > base > sgd_up


def test_spot_fx_sensitivity() -> None:
    """The SGD to receive are worth less in USD when a USD costs more of them."""
    v = _CommonVars()
    fwd = v.forward()
    fwd.set_pricing_engine(v.engine())
    base = fwd.npv()

    v.spot_fx.link_to(SimpleQuote(1.40))
    spot_up = fwd.npv()

    v.spot_fx.link_to(SimpleQuote(1.30))
    spot_down = fwd.npv()

    assert spot_up < base < spot_down


def test_additional_results() -> None:
    v = _CommonVars()
    fwd = v.forward()
    fwd.set_pricing_engine(v.engine())
    fwd.npv()
    results = fwd.additional_results()
    with Checks() as checks:
        checks.close_percent(results["spotFx"], 1.35, 1.0e-4, "spot")
        for name in ("sourceCurrencyDiscountFactor", "targetCurrencyDiscountFactor"):
            checks.that(0.0 < results[name] < 1.0, name, results[name])


def test_settlement_days() -> None:
    v = _CommonVars()
    nominals = (_USD_NOMINAL, _USD, _SGD_NOMINAL, _SGD, v.maturity_date, True)
    for fwd, days in (
        (FxForward(*nominals, 0), 0),  # overnight
        (FxForward(*nominals, 1), 1),  # tomorrow/next
        (FxForward(*nominals), 2),  # spot, the default
    ):
        assert fwd.settlement_days() == days
        assert fwd.settlement_date() == v.today + days


def test_settlement_days_with_calendar() -> None:
    v = _CommonVars()
    calendar = TARGET()
    friday = date(15, Month.March, 2024)
    set_evaluation_date(friday)
    fwd = FxForward(_USD_NOMINAL, _USD, _SGD_NOMINAL, _SGD, v.maturity_date, True, 2, calendar)
    assert fwd.settlement_date() == calendar.advance(friday, 2, TimeUnit.Days)
    assert fwd.settlement_date() == date(19, Month.March, 2024)
