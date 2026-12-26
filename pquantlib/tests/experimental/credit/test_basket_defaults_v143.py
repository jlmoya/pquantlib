"""A basket with default events against C++: what is left of it, and what the loss models say.

Every case is run with a new basket and with one that was used at the earlier evaluation dates.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable
from typing import Any, cast

import pytest

from pquantlib.currencies.america import USDCurrency
from pquantlib.currencies.currency import Currency
from pquantlib.currencies.europe import EURCurrency
from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.experimental.credit.base_correlation_loss_model import GaussianLHPFlatBCLM
from pquantlib.experimental.credit.base_correlation_structure import BaseCorrelationTermStructure
from pquantlib.experimental.credit.basket import Basket
from pquantlib.experimental.credit.binomial_loss_model import BinomialLossModel
from pquantlib.experimental.credit.constant_loss_latent_model import (
    ConstantLossLatentmodel,
    ConstantLossModel,
)
from pquantlib.experimental.credit.default_event import BankruptcyEvent, DefaultEvent, FailureToPayEvent
from pquantlib.experimental.credit.default_loss_model import DefaultLossModel
from pquantlib.experimental.credit.default_probability_key import NorthAmericaCorpDefaultKey
from pquantlib.experimental.credit.default_type import AtomicDefault, DefaultType, Restructuring, Seniority
from pquantlib.experimental.credit.gaussian_lhp_loss_model import GaussianLHPLossModel
from pquantlib.experimental.credit.homogeneous_pool import HomogeneousPoolLossModel
from pquantlib.experimental.credit.inhomogeneous_pool import InhomogeneousPoolLossModel
from pquantlib.experimental.credit.issuer import Issuer
from pquantlib.experimental.credit.pool import Pool
from pquantlib.experimental.credit.random_default_latent_model import RandomDefaultLM
from pquantlib.experimental.credit.recursive_loss_model import RecursiveLossModel
from pquantlib.experimental.credit.saddlepoint_loss_model import SaddlePointLossModel
from pquantlib.experimental.credit.synthetic_cdo import ProtectionSide, SyntheticCDO
from pquantlib.experimental.math.gaussian_copula_policy import GaussianCopulaPolicy
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.pricingengines.credit.midpoint_cdo_engine import MidPointCDOEngine
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.credit.flat_hazard_rate import FlatHazardRate
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing.reference_reader import load
from pquantlib.testing.tolerance import tight
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import Schedule
from pquantlib.time.time_unit import TimeUnit

_REF: dict[str, Any] = load("v143/credit/basket")
_INCEPTION = Date.from_ymd(15, Month.June, 2010)
_HORIZON = Date(_REF["horizon"])
_NOTIONALS = [100.0, 150.0, 80.0, 120.0, 50.0]
_HAZARD_RATES = [0.03, 0.06, 0.045, 0.015, 0.09]
_RECOVERIES = [0.4, 0.3, 0.5, 0.4, 0.25]


def _bankruptcy(day: Date, currency: Currency, settled: Date, recovery: float) -> BankruptcyEvent:
    return BankruptcyEvent.from_rate(day, currency, Seniority.SecDom, settled, recovery)


def _events() -> list[list[DefaultEvent]]:
    eur, usd, sec = EURCurrency(), USDCurrency(), Seniority.SecDom
    return [
        # far in the future
        [DefaultEvent.from_rate(
            Date.from_ymd(16, Month.May, 2016),
            DefaultType(AtomicDefault.Restructuring, Restructuring.FullRestructuring),
            eur, sec, Date.from_ymd(15, Month.June, 2016), 0.35,
        )],
        # settled
        [_bankruptcy(Date.from_ymd(20, Month.December, 2010), eur, Date.from_ymd(20, Month.January, 2011), 0.25)],
        # another currency, and one that is too small for the contract
        [
            _bankruptcy(Date.from_ymd(20, Month.July, 2010), usd, Date.from_ymd(20, Month.August, 2010), 0.25),
            FailureToPayEvent.from_rate(
                Date.from_ymd(20, Month.August, 2010), eur, sec, 5.0, Date.from_ymd(20, Month.September, 2010), 0.25
            ),
        ],
        # not settled, and within the grace period of the contract at first
        [FailureToPayEvent.from_rate(Date.from_ymd(10, Month.March, 2011), eur, sec, 100.0, None, 0.4)],
        # before the basket was set up
        [_bankruptcy(Date.from_ymd(1, Month.June, 2010), eur, Date.from_ymd(1, Month.July, 2010), 0.1)],
    ]


def _basket(attachment: float, detachment: float) -> Basket:
    pool = Pool()
    names = [f"issuer-{i}" for i in range(5)]
    for name, h, events in zip(names, _HAZARD_RATES, _events(), strict=True):
        key = NorthAmericaCorpDefaultKey(EURCurrency(), Seniority.SecDom, Period(30, TimeUnit.Days), 10.0)
        curve = FlatHazardRate(_INCEPTION, SimpleQuote(h), Actual365Fixed())
        pool.add(name, Issuer([(key, curve)], events), key)
    return Basket(_INCEPTION, names, _NOTIONALS, pool, attachment, detachment)


def _weights() -> list[list[float]]:
    return [[w] for w in (0.5, 0.4, 0.6, 0.3, 0.55)]


def _latent() -> ConstantLossLatentmodel:
    return ConstantLossLatentmodel(_weights(), _RECOVERIES, GaussianCopulaPolicy(_weights()))


def _surface() -> BaseCorrelationTermStructure:
    quotes = [[SimpleQuote(x) for x in row] for row in ([0.20, 0.30, 0.45], [0.25, 0.35, 0.50], [0.30, 0.40, 0.55])]
    return BaseCorrelationTermStructure(
        0,
        TARGET(),
        BusinessDayConvention.Following,
        [Period(n, TimeUnit.Years) for n in (1, 3, 6)],
        [0.03, 0.10, 0.60],
        quotes,
        Actual365Fixed(),
    )


_MODELS: dict[str, Callable[[], DefaultLossModel]] = {
    "lhp": lambda: GaussianLHPLossModel(0.25, _RECOVERIES),
    "binomial": lambda: BinomialLossModel(_latent()),
    "recursive": lambda: RecursiveLossModel(_latent(), 1),
    "saddlepoint": lambda: SaddlePointLossModel(_latent()),
    "homogeneous": lambda: HomogeneousPoolLossModel(_latent(), 20),
    "inhomogeneous": lambda: InhomogeneousPoolLossModel(_latent(), 20),
    "random": lambda: RandomDefaultLM(_latent(), n_sims=400),
    "base_correlation": lambda: GaussianLHPFlatBCLM(_surface(), _RECOVERIES),
    "constant_loss": lambda: ConstantLossModel(_weights(), _RECOVERIES, GaussianCopulaPolicy(_weights())),
}


def _compare(call: Callable[[], Any], expected: Any, where: str) -> None:
    if isinstance(expected, dict):
        with pytest.raises(LibraryException) as e:
            call()
        # there C++ stops at a null pointer
        if "Boost assertion" not in expected["error"]:
            assert str(e.value) == expected["error"], where
        return
    actual = call()
    if isinstance(expected, list) and expected and isinstance(expected[0], float):
        values = cast("list[float]", expected)
        for i, (a, x) in enumerate(zip(actual, values, strict=True)):
            tight(a, x, reason=f"{where} {i}")
    elif isinstance(expected, float):
        tight(actual, expected, reason=where)
    else:
        assert actual == expected, where


def _inspect(basket: Basket, expected: dict[str, Any], where: str) -> None:
    for name, call in (
        ("settled_loss", basket.settled_loss),
        ("cumulated_loss", basket.cumulated_loss),
        ("remaining_notional", basket.remaining_notional),
        ("remaining_notionals", basket.remaining_notionals),
        ("remaining_names", basket.remaining_names),
        ("live_list", basket.live_list),
        ("remaining_size", basket.remaining_size),
        ("remaining_keys", lambda: len(basket.remaining_default_keys())),
        ("remaining_attachment", basket.remaining_attachment_amount),
        ("remaining_detachment", basket.remaining_detachment_amount),
        ("remaining_probabilities", lambda: basket.remaining_probabilities(_HORIZON)),
        ("probabilities", lambda: basket.probabilities(_HORIZON)),
        ("remaining_tranche", basket.remaining_tranche_notional),
    ):
        _compare(call, expected[name], f"{where} {name}")
    for at in expected["dated"]:
        d = Date(at["date"])
        for name, dated in (
            ("settled_loss", basket.settled_loss),
            ("cumulated_loss", basket.cumulated_loss),
            ("remaining_notional", basket.remaining_notional),
            ("remaining_notionals", basket.remaining_notionals),
            ("remaining_names", basket.remaining_names),
            ("live_list", basket.live_list),
            ("remaining_size", basket.remaining_size),
            ("remaining_attachment", basket.remaining_attachment_amount),
            ("remaining_detachment", basket.remaining_detachment_amount),
            ("remaining_probabilities", basket.remaining_probabilities),
        ):
            _compare(lambda dated=dated, d=d: dated(d), at[name], f"{where} {d} {name}")


def test_what_is_left_of_a_basket() -> None:
    for tranche, cases in itertools.groupby(_REF["baskets"], lambda c: (c["attachment"], c["detachment"])):
        ObservableSettings().evaluation_date = _INCEPTION
        used = _basket(*tranche)
        for case in cases:
            today = Date(case["today"])
            ObservableSettings().evaluation_date = today
            _inspect(_basket(*tranche), case["new"], f"new {tranche} {today}")
            _inspect(used, case["used"], f"used {tranche} {today}")


def _check_statistics(basket: Basket, d: Date, expected: dict[str, Any], where: str) -> None:
    _compare(basket.remaining_tranche_notional, expected["remaining_tranche"], f"{where} tranche")
    _compare(lambda: basket.remaining_tranche_notional(d), expected["remaining_tranche_at"], f"{where} tranche at")
    _compare(lambda: basket.expected_tranche_loss(d), expected["loss"], f"{where} loss")
    for x, value in zip((0.2, 0.8), expected["over_loss"], strict=True):
        _compare(lambda x=x: basket.prob_over_loss(d, x), value, f"{where} over loss {x}")
    for p, value, shortfall in zip((0.92, 0.96), expected["percentile"], expected["shortfall"], strict=True):
        _compare(lambda p=p: basket.percentile(d, p), value, f"{where} percentile {p}")
        _compare(lambda p=p: basket.expected_shortfall(d, p), shortfall, f"{where} shortfall {p}")
    _compare(lambda: basket.recovery_rate(d, 1), expected["recovery"], f"{where} recovery")
    for n, at_least, nth in zip((1, 2, 3), expected["at_least"], expected["nth"], strict=True):
        _compare(lambda n=n: basket.prob_at_least_n_events(n, d), at_least, f"{where} at least {n}")
        _compare(lambda n=n: basket.probs_being_nth_event(n, d), nth, f"{where} nth {n}")
    _compare(lambda: basket.default_correlation(d, 0, 2), expected["correlation"], f"{where} correlation")


@pytest.mark.parametrize("model", _MODELS)
def test_loss_models_after_defaults(model: str) -> None:
    cases = [c for c in _REF["statistics"] if c["model"] == model]
    assert cases
    for tranche, group in itertools.groupby(cases, lambda c: (c["attachment"], c["detachment"])):
        ObservableSettings().evaluation_date = _INCEPTION
        used = _basket(*tranche)
        used.set_loss_model(_MODELS[model]())
        for case in group:
            today, d = Date(case["today"]), Date(case["date"])
            ObservableSettings().evaluation_date = today
            new = _basket(*tranche)
            new.set_loss_model(_MODELS[model]())
            _check_statistics(new, d, case["new"], f"new {tranche} {today}")
            if case["used"] is not None:
                _check_statistics(used, d, case["used"], f"used {tranche} {today}")


@pytest.mark.parametrize("model", ["recursive", "saddlepoint", "homogeneous", "inhomogeneous"])
def test_a_model_that_would_read_beyond_what_is_left(model: str) -> None:
    """C++ does so, and the result is undefined."""
    ObservableSettings().evaluation_date = _INCEPTION
    basket = _basket(0.05, 0.4)
    basket.set_loss_model(_MODELS[model]())
    basket.expected_tranche_loss(Date.from_ymd(1, Month.December, 2010))
    ObservableSettings().evaluation_date = Date.from_ymd(21, Month.December, 2010)
    with pytest.raises(LibraryException, match="names of the basket"):
        basket.expected_tranche_loss(_HORIZON)


@pytest.mark.parametrize("model", ["lhp", "binomial"])
def test_a_default_between_today_and_the_requested_date(model: str) -> None:
    """C++ reads beyond the notionals in this case."""
    ObservableSettings().evaluation_date = _INCEPTION
    basket = _basket(0.05, 0.4)
    basket.set_loss_model(_MODELS[model]())
    with pytest.raises(LibraryException, match="names of the basket default between"):
        basket.expected_tranche_loss(_HORIZON)


def test_a_basket_that_does_not_exist_yet() -> None:
    ObservableSettings().evaluation_date = _INCEPTION - 1
    _compare(lambda: _basket(0.0, 1.0), _REF["early"], "early")


def test_a_basket_set_back_before_its_inception() -> None:
    ObservableSettings().evaluation_date = _INCEPTION
    basket = _basket(0.0, 1.0)
    basket.set_loss_model(_MODELS["binomial"]())
    message = r"could not notify one or more observers: Target date lies before basket inception$"
    with pytest.raises(LibraryException, match=message):
        ObservableSettings().evaluation_date = _INCEPTION - 1
    assert ObservableSettings().evaluation_date == _INCEPTION - 1
    assert basket.settled_loss() == 0.0
    assert basket.remaining_notional() == 500.0
    assert basket.live_list() == [0, 1, 2, 3, 4]
    _compare(lambda: basket.settled_loss(_INCEPTION - 1), _REF["early"], "explicit date")
    _compare(basket.remaining_tranche_notional, _REF["early"], "set back")
    ObservableSettings().evaluation_date = _INCEPTION
    assert basket.live_list() == [0, 1, 2, 3, 4]
    assert basket.remaining_tranche_notional() == 500.0


@pytest.mark.parametrize("case", _REF["lhp"], ids=lambda c: f"{c['correlation']}-{c['recovery']}")
def test_arguments_of_the_large_pool_model(case: dict[str, Any]) -> None:
    _compare(
        lambda: bool(GaussianLHPLossModel(case["correlation"], [case["recovery"]] * 5)),
        case["built"],
        "",
    )


@pytest.mark.parametrize("case", _REF["gap"], ids=lambda c: str(Date(c["today"])))
def test_tranche_between_the_end_of_its_accrual_and_the_payment(case: dict[str, Any]) -> None:
    """The date halfway is rounded towards the start of the curve and not before it."""
    today = Date(case["today"])
    ObservableSettings().evaluation_date = today
    basket = _basket(0.05, 0.4)
    basket.set_loss_model(_MODELS["lhp"]())
    schedule = Schedule.from_rule(
        Date.from_ymd(20, Month.June, 2010),
        Date.from_ymd(18, Month.December, 2010),
        Period(3, TimeUnit.Months),
        TARGET(),
        BusinessDayConvention.Unadjusted,
        BusinessDayConvention.Unadjusted,
        DateGeneration.Backward,
        False,
    )
    cdo = SyntheticCDO(
        basket, ProtectionSide.Seller, schedule, 0.02, 0.05, Actual360(), BusinessDayConvention.Following
    )
    cdo.set_pricing_engine(MidPointCDOEngine(FlatForward.from_rate(today, 0.03, Actual365Fixed())))
    _compare(cdo.npv, case["npv"], "npv")
    _compare(cdo.premium_value, case["premium"], "premium")
    _compare(cdo.protection_value, case["protection"], "protection")
    _compare(cdo.expected_tranche_loss, case["losses"], "losses")
