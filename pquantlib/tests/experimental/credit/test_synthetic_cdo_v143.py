"""SyntheticCDO with the midpoint engine and the Gaussian LHP model, against C++.

Prices and basket statistics while the quotes of the model change, and the implied correlation.
"""

from __future__ import annotations

from typing import Any

import pytest

from pquantlib.currencies.europe import EURCurrency
from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.experimental.credit.basket import Basket
from pquantlib.experimental.credit.default_probability_key import NorthAmericaCorpDefaultKey
from pquantlib.experimental.credit.default_type import Seniority
from pquantlib.experimental.credit.gaussian_lhp_loss_model import GaussianLHPLossModel
from pquantlib.experimental.credit.issuer import Issuer
from pquantlib.experimental.credit.pool import Pool
from pquantlib.experimental.credit.recovery_rate_quote import RecoveryRateQuote
from pquantlib.experimental.credit.synthetic_cdo import ProtectionSide, SyntheticCDO
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.pricingengines.credit.midpoint_cdo_engine import MidPointCDOEngine
from pquantlib.quotes.quote import Quote
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.credit.flat_hazard_rate import FlatHazardRate
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing.reference_reader import load
from pquantlib.testing.tolerance import tight
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import MakeSchedule
from pquantlib.time.time_unit import TimeUnit

_CASES: dict[str, dict[str, Any]] = {c["name"]: c for c in load("java/credit/synthetic/cdo")["cases"]}
_INCEPTION = Date.from_ymd(15, Month.June, 2010)
_NOTIONALS = [100.0, 150.0, 80.0, 120.0, 50.0]
_HAZARD_RATES = [0.01, 0.02, 0.015, 0.005, 0.03]
_RECOVERIES = [0.4, 0.3, 0.5, 0.4, 0.25]


def _cdo(p: dict[str, Any]) -> SyntheticCDO:
    pool = Pool()
    names = [f"issuer-{i}" for i in range(len(_NOTIONALS))]
    for name, hazard_rate in zip(names, _HAZARD_RATES, strict=True):
        key = NorthAmericaCorpDefaultKey(EURCurrency(), Seniority.SecDom, Period(0, TimeUnit.Weeks), 10.0)
        curve = FlatHazardRate(_INCEPTION, SimpleQuote(hazard_rate), Actual365Fixed())
        trigger = NorthAmericaCorpDefaultKey(EURCurrency(), Seniority.SecDom, Period(0, TimeUnit.Days), 1.0)
        pool.add(name, Issuer(probabilities=[(key, curve)]), trigger)
    basket = Basket(_INCEPTION, names, _NOTIONALS, pool, p["attachment"], p["detachment"])
    schedule = (
        MakeSchedule()
        .from_date(_INCEPTION)
        .to(Date.from_ymd(15, Month.June, 2015))
        .with_tenor(Period(3, TimeUnit.Months))
        .with_calendar(TARGET())
        .build()
    )
    cdo = SyntheticCDO(
        basket,
        ProtectionSide.Buyer if p["buyer"] else ProtectionSide.Seller,
        schedule,
        p["upfront"],
        p["running"],
        Actual360(),
        BusinessDayConvention.Following,
        p["notional"],
    )
    cdo.set_pricing_engine(MidPointCDOEngine(FlatForward.from_rate(_INCEPTION, 0.03, Actual365Fixed())))
    return cdo


def _check_prices(cdo: SyntheticCDO, expected: dict[str, Any], where: str) -> None:
    for name, actual in (
        ("npv", cdo.npv()),
        ("premium", cdo.premium_value()),
        ("protection", cdo.protection_value()),
        ("fair_premium", cdo.fair_premium()),
        ("fair_upfront", cdo.fair_upfront_premium()),
        ("leverage", cdo.leverage_factor()),
    ):
        tight(actual, expected[name], reason=f"{where} {name}")
    for i, (actual, value) in enumerate(zip(cdo.expected_tranche_loss(), expected["tranche_losses"], strict=True)):
        tight(actual, value, reason=f"{where} loss {i}")


class _RelinkableQuote(Quote):
    """Stands in for the relinkable handle of C++."""

    def __init__(self, quote: Quote) -> None:
        super().__init__()
        self.link_to(quote)

    def link_to(self, quote: Quote) -> None:
        self._quote = quote
        quote.register_with(self)
        self.update()

    def update(self) -> None:
        self.notify_observers()

    def value(self) -> float:
        return self._quote.value()

    def is_valid(self) -> bool:
        return self._quote.is_valid()


def test_quotes() -> None:
    """The instrument follows every quote of the loss model."""
    ObservableSettings().evaluation_date = _INCEPTION
    first, second = SimpleQuote(0.2), SimpleQuote(0.35)
    correlation = _RelinkableQuote(first)
    recoveries = [RecoveryRateQuote(r) for r in _RECOVERIES]
    cdo = _cdo({
        "buyer": False, "attachment": 0.03, "detachment": 0.12, "upfront": 0.0, "running": 0.05, "notional": None,
    })
    basket = cdo.basket()
    basket.set_loss_model(GaussianLHPLossModel(correlation, recoveries))
    date = Date.from_ymd(15, Month.June, 2013)

    def check(name: str) -> None:
        expected = _CASES[f"quotes/{name}"]["expected"]
        _check_prices(cdo, expected, name)
        tight(basket.prob_over_loss(date, 0.3), expected["over_loss"], reason=name)
        tight(basket.percentile(date, 0.97), expected["percentile"], reason=name)
        tight(basket.expected_shortfall(date, 0.9), expected["shortfall"], reason=name)
        tight(basket.recovery_rate(date, 1), expected["recovery"], reason=name)

    check("0_start")
    first.set_value(0.5)
    check("1_correlation_changed")
    correlation.link_to(second)
    check("2_correlation_relinked")
    second.set_value(0.05)
    check("3_new_correlation_changed")
    recoveries[1].set_value(0.6)
    check("4_recovery_changed")


@pytest.mark.parametrize("name", [n for n in _CASES if n.startswith("implied/")])
def test_implicit_correlation(name: str) -> None:
    p, expected = _CASES[name]["inputs"], _CASES[name]["expected"]
    ObservableSettings().evaluation_date = Date(p["evaluation_date"])
    cdo = _cdo(p)
    curve = FlatForward.from_rate(_INCEPTION, p["discount_rate"], Actual365Fixed())
    given = {} if p["accuracy"] == 1.0e-3 else {"target_npv": p["target"], "accuracy": p["accuracy"]}
    if expected["error"]:
        with pytest.raises(LibraryException) as e:
            cdo.implicit_correlation(_RECOVERIES, curve, **given)
        assert str(e.value) == expected["error"]
    else:
        tight(cdo.implicit_correlation(_RECOVERIES, curve, **given), expected["correlation"])
    # the basket keeps the model that was used to solve
    _check_prices(cdo, expected["prices"], name)
