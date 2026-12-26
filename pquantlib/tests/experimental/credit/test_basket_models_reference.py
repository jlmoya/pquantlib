"""Loss models of a basket that C++ chooses with template arguments.

These are the generators of the random models, and the models on which a base correlation model can stand.

Reference: ``migration-harness/cpp/probes/java/experimental/credit/basket_models_probe.cpp``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any, Final

import pytest

from pquantlib.currencies.europe import EURCurrency
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.experimental.credit.base_correlation_loss_model import (
    BaseCorrelationLossModel,
    BaseModel,
    gaussian_binomial_base,
    gaussian_inhomogeneous_pool_base,
    gaussian_lhp_base,
    t_binomial_base,
)
from pquantlib.experimental.credit.base_correlation_structure import BaseCorrelationTermStructure
from pquantlib.experimental.credit.basket import Basket
from pquantlib.experimental.credit.constant_loss_latent_model import ConstantLossLatentmodel
from pquantlib.experimental.credit.default_probability_key import NorthAmericaCorpDefaultKey
from pquantlib.experimental.credit.default_type import Seniority
from pquantlib.experimental.credit.issuer import Issuer
from pquantlib.experimental.credit.pool import Pool
from pquantlib.experimental.credit.random_default_latent_model import RandomDefaultLM
from pquantlib.experimental.credit.random_loss_latent_model import RandomLossLM
from pquantlib.experimental.credit.spot_loss_latent_model import SpotRecoveryLatentModel
from pquantlib.experimental.math.gaussian_copula_policy import GaussianCopulaPolicy
from pquantlib.experimental.math.latent_model import LatentModel, LatentModelIntegrationType
from pquantlib.experimental.math.t_copula_policy import TCopulaPolicy
from pquantlib.math import ieee
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.credit.flat_hazard_rate import FlatHazardRate
from pquantlib.testing.reference_reader import load
from pquantlib.testing.tolerance import tight
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

_CASES: Final[dict[str, Any]] = {c["name"]: c for c in load("java/experimental/credit/basket/models")["cases"]}
_TODAY: Final = Date.from_ymd(19, Month.March, 2014)
_NAMES: Final = 10
_SEED: Final = 2863311530
_RECOVERIES: Final = [0.4] * _NAMES
_WEIGHTS: Final = [[ieee.sqrt(0.05)]] * _NAMES
_SPOT_WEIGHTS: Final = [[ieee.sqrt(0.05)]] * (2 * _NAMES)
_ORDERS: Final = [3, 3]


@pytest.fixture(autouse=True)
def _today() -> Iterator[None]:  # pyright: ignore[reportUnusedFunction]
    settings = ObservableSettings()
    before = settings.evaluation_date
    settings.evaluation_date = _TODAY
    yield
    settings.evaluation_date = before


def _basket(scale: float = 1.0) -> Basket:
    pool = Pool()
    key = NorthAmericaCorpDefaultKey(EURCurrency(), Seniority.SeniorSec, Period(), 1.0)
    names = [f"Acme{i}" for i in range(_NAMES)]
    for i, name in enumerate(names):
        curve = FlatHazardRate.with_settlement_days(
            0, TARGET(), scale * (0.001 if i == 0 else 0.01 * i), Actual365Fixed()
        )
        curve.enable_extrapolation()
        pool.add(name, Issuer([(key, curve)]), key)
    return Basket(_TODAY, names, [100.0] * _NAMES, pool, 0.03, 0.06)


def _after(years: int) -> Date:
    return TARGET().advance(_TODAY, years, TimeUnit.Years)


def _gaussian() -> ConstantLossLatentmodel:
    return ConstantLossLatentmodel(_WEIGHTS, _RECOVERIES, GaussianCopulaPolicy(_WEIGHTS))


def _student() -> ConstantLossLatentmodel:
    return ConstantLossLatentmodel(
        _WEIGHTS, _RECOVERIES, TCopulaPolicy(_WEIGHTS, _ORDERS), LatentModelIntegrationType.Trapezoid
    )


def _random(name: str, simulations: int) -> RandomDefaultLM | RandomLossLM:
    if name == "defaults, Gaussian, Sobol":
        return RandomDefaultLM(_gaussian(), _RECOVERIES, simulations, 1e-6, _SEED)
    if name == "defaults, Gaussian, Box-Muller":
        return RandomDefaultLM(
            _gaussian(), _RECOVERIES, simulations, 1e-6, _SEED, LatentModel.BoxMullerFactorSampler
        )
    if name == "defaults, Student, Sobol":
        return RandomDefaultLM(_student(), _RECOVERIES, simulations, 1e-6, _SEED)
    if name == "defaults, Student, polar":
        return RandomDefaultLM(
            _student(), _RECOVERIES, simulations, 1e-6, _SEED, LatentModel.PolarStudentTFactorSampler
        )
    if name == "losses, Gaussian, Box-Muller":
        spot = SpotRecoveryLatentModel(_SPOT_WEIGHTS, _RECOVERIES, 2.2, GaussianCopulaPolicy(_SPOT_WEIGHTS))
        return RandomLossLM(spot, simulations, 1e-6, _SEED, LatentModel.BoxMullerFactorSampler)
    spot = SpotRecoveryLatentModel(_SPOT_WEIGHTS, _RECOVERIES, 2.2, TCopulaPolicy(_SPOT_WEIGHTS, _ORDERS))
    return RandomLossLM(spot, simulations, 1e-6, _SEED, LatentModel.PolarStudentTFactorSampler)


@pytest.mark.parametrize("name", [name for name in _CASES if name.startswith(("defaults", "losses"))])
def test_generators_of_the_random_models(name: str) -> None:
    case = _CASES[name]
    expected = case["expected"]
    basket = _basket()
    basket.set_loss_model(_random(name, case["inputs"]["simulations"]))
    d = _after(5)
    assert [basket.prob_at_least_n_events(n, d) for n in range(5)] == expected["at least n"]
    for years, loss in zip((1, 5), expected["expected tranche loss"], strict=True):
        tight(basket.expected_tranche_loss(_after(years)), loss)
    tight(basket.percentile(d, 0.9), expected["percentile"])
    tight(basket.default_correlation(d, 8, 9), expected["correlation"])


@pytest.mark.parametrize(
    ("name", "generator"),
    [("reset defaults", "defaults, Gaussian, Sobol"), ("reset losses", "losses, Gaussian, Box-Muller")],
)
def test_horizon_after_basket_change(name: str, generator: str) -> None:
    case = _CASES[name]
    inputs, expected = case["inputs"], case["expected"]
    initial, changed = _basket(), _basket(inputs["hazard scale"])
    model = _random(generator, inputs["simulations"])

    def check(basket: Basket, state: str) -> None:
        ref = expected[state]
        tight(basket.expected_tranche_loss(_after(5)), ref["loss"])
        paths = model.sims_buffer()
        assert len(paths) == ref["paths"]
        assert sum(map(len, paths)) == ref["events"]
        assert sum(event.day_from_ref for path in paths for event in path) == ref["days"]

    initial.set_loss_model(model)
    check(initial, "initial")
    changed.set_loss_model(model)
    check(changed, "reset")
    model.update()
    check(changed, "updated")
    model = _random(generator, inputs["simulations"])
    changed.set_loss_model(model)
    check(changed, "fresh")


def test_basket_reset_with_the_same_pool_repeats_the_seeded_paths() -> None:
    basket = _basket()
    model = _random("defaults, Gaussian, Sobol", 32)
    basket.set_loss_model(model)
    loss = basket.expected_tranche_loss(_after(5))
    first = list(model.sims_buffer())
    basket.set_loss_model(model)
    assert basket.expected_tranche_loss(_after(5)) == loss
    assert model.sims_buffer() == first
    other = Basket(_TODAY, basket.names(), [100.0] * _NAMES, basket.pool(), 0.03, 0.06)
    other.set_loss_model(model)
    assert other.expected_tranche_loss(_after(5)) == loss
    assert model.sims_buffer() == first + first
    assert model.get_sim(0) is not model.get_sim(32)


_BASES: Final[dict[str, Callable[[], BaseModel]]] = {
    "Gaussian large homogeneous pool": lambda: gaussian_lhp_base,
    "Gaussian binomial": lambda: gaussian_binomial_base,
    "Student binomial": lambda: t_binomial_base(_ORDERS),
    "Gaussian inhomogeneous pool": lambda: gaussian_inhomogeneous_pool_base,
}


@pytest.mark.parametrize("name", _BASES)
def test_bases_of_the_base_correlation_model(name: str) -> None:
    expected = _CASES[name]["expected"]
    quotes = [[SimpleQuote(0.05), SimpleQuote(0.15)], [SimpleQuote(0.10), SimpleQuote(0.25)]]
    surface = BaseCorrelationTermStructure(
        0,
        TARGET(),
        BusinessDayConvention.Unadjusted,
        [Period(1, TimeUnit.Years), Period(5, TimeUnit.Years)],
        [0.03, 0.12],
        quotes,
        Actual365Fixed(),
    )
    basket = _basket()
    basket.set_loss_model(BaseCorrelationLossModel(surface, _RECOVERIES, _BASES[name]()))
    for years, loss in zip((1, 3, 5), expected[:3], strict=True):
        tight(basket.expected_tranche_loss(_after(years)), loss)
    quotes[1][1].set_value(0.30)
    tight(basket.expected_tranche_loss(_after(5)), expected[3])


def test_the_default_base_is_the_large_homogeneous_pool() -> None:
    surface = BaseCorrelationTermStructure(
        0,
        TARGET(),
        BusinessDayConvention.Unadjusted,
        [Period(1, TimeUnit.Years), Period(5, TimeUnit.Years)],
        [0.03, 0.12],
        [[SimpleQuote(0.05), SimpleQuote(0.15)], [SimpleQuote(0.10), SimpleQuote(0.25)]],
        Actual365Fixed(),
    )
    basket = _basket()
    basket.set_loss_model(BaseCorrelationLossModel(surface, _RECOVERIES))
    tight(basket.expected_tranche_loss(_after(5)), _CASES["Gaussian large homogeneous pool"]["expected"][2])


@pytest.mark.parametrize(
    ("generator", "same_pool", "retry_loss", "retry_prob", "clean_loss", "clean_prob"),
    [
        ("defaults, Gaussian, Sobol", False, 29.82, 0.934, 29.88, 0.936),
        ("defaults, Gaussian, Sobol", True, 26.46, 0.598, 26.52, 0.600),
        ("losses, Gaussian, Box-Muller", False, 29.26796875, 0.920, 29.32796875, 0.922),
        ("losses, Gaussian, Box-Muller", True, 24.680625, 0.574, 24.740625, 0.576),
    ],
)
def test_retry_after_failed_default_time_inversion(
    generator: str, same_pool: bool, retry_loss: float, retry_prob: float, clean_loss: float, clean_prob: float
) -> None:
    initial, zero = _basket(), _basket(0.0)
    retry = (
        Basket(_TODAY, initial.names(), initial.notionals(), initial.pool(), 0.03, 0.06)
        if same_pool else _basket(4.0)
    )
    model = _random(generator, 500)
    d = _after(5)
    initial.set_loss_model(model)
    initial.expected_tranche_loss(d)
    model.update()
    zero.set_loss_model(model)
    with pytest.raises(LibraryException, match=r"^t < 0$"):
        zero.expected_tranche_loss(d)

    retry.set_loss_model(model)
    tight(retry.expected_tranche_loss(d), retry_loss)
    tight(retry.prob_at_least_n_events(2, d), retry_prob)
    assert len(model.sims_buffer()) == 501
    assert model.sims_buffer()[0] == []

    model.update()
    tight(retry.expected_tranche_loss(d), clean_loss)
    tight(retry.prob_at_least_n_events(2, d), clean_prob)
    assert len(model.sims_buffer()) == 500
