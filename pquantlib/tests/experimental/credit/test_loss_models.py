"""BinomialLossModel and RecursiveLossModel against C++, every value of the reference.

Both models are driven through ``Basket``, as in C++. The saddle-point and the
pool models have their own files, test_saddlepoint_loss_model_v143.py and
test_pool_loss_models_v143.py.

Probe source: migration-harness/cpp/probes/v143_experimental_lossmodels/probe.cpp
Reference:    migration-harness/references/v143/experimental/lossmodels.json
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from functools import cache
from typing import Any, NamedTuple, cast

import pytest

from pquantlib.currencies.america import USDCurrency
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.experimental.credit.basket import Basket
from pquantlib.experimental.credit.binomial_loss_model import BinomialLossModel
from pquantlib.experimental.credit.constant_loss_latent_model import ConstantLossLatentmodel
from pquantlib.experimental.credit.default_loss_model import DefaultLossModel
from pquantlib.experimental.credit.default_probability_key import NorthAmericaCorpDefaultKey
from pquantlib.experimental.credit.default_probability_latent_model import (
    LatentModelIntegrationType,
)
from pquantlib.experimental.credit.default_type import Seniority
from pquantlib.experimental.credit.issuer import Issuer
from pquantlib.experimental.credit.pool import Pool
from pquantlib.experimental.credit.recursive_loss_model import RecursiveLossModel
from pquantlib.experimental.math.gaussian_copula_policy import GaussianCopulaPolicy
from pquantlib.experimental.math.t_copula_policy import TCopulaPolicy
from pquantlib.instruments.claim import FaceValueClaim
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.termstructures.credit.flat_hazard_rate import FlatHazardRate
from pquantlib.testing import reference_reader, tolerance
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

_REF: dict[str, Any] = reference_reader.load("v143/experimental/lossmodels")
_TODAY = Date.from_ymd(15, Month.January, 2024)
_YEARS = (0, 1, 5, 10)
_PERCENTILES = [0.0, 0.2, 0.5, 0.75, 0.9, 0.95, 0.99, 0.9999, 1.0]
_MKT_GRID = [-6.0, -2.5, -1.0, -0.25, 0.0, 0.4, 1.75, 3.0]


class _Portfolio(NamedTuple):
    hazards: list[float]
    notionals: list[float]
    recoveries: list[float]
    attach: float
    detach: float
    weights: list[list[float]]


_W3 = [[0.5]] * 3
_W5 = [[0.5], [0.6], [0.4], [0.55], [0.3]]
_W10 = [[math.sqrt(0.3)]] * 10
_MIXED = _Portfolio(
    [0.008, 0.015, 0.025, 0.035, 0.06],
    [100.0, 150.0, 80.0, 200.0, 120.0],
    [0.4, 0.45, 0.35, 0.5, 0.2],
    0.05,
    0.3,
    _W5,
)
_PORTFOLIOS = {
    "homogeneous": _Portfolio([0.02] * 10, [100.0] * 10, [0.4] * 10, 0.03, 0.06, _W10),
    "whole": _Portfolio([0.02] * 10, [100.0] * 10, [0.4] * 10, 0.0, 1.0, _W10),
    "mixed": _MIXED,
    "twofactor": _MIXED._replace(
        weights=[[0.5, 0.2], [0.6, -0.1], [0.4, 0.3], [0.55, 0.0], [0.3, 0.45]]
    ),
    # One name is sure to default, one loses nothing when it does.
    "extreme": _Portfolio([5.0, 0.03, 0.03], [100.0, 100.0, 50.0], [0.4, 1.0, 0.0], 0.0, 0.5, _W3),
    "doomed": _Portfolio([5.0] * 3, [100.0] * 3, [0.4] * 3, 0.1, 0.9, _W3),
    "lossless": _Portfolio([0.03] * 3, [100.0] * 3, [1.0] * 3, 0.0, 0.5, _W3),
    "single": _Portfolio([0.04], [250.0], [0.3], 0.1, 0.4, [[0.45]]),
}
_OTHER = _MIXED._replace(notionals=[300.0, 50.0, 120.0, 60.0, 90.0])


@pytest.fixture(scope="module", autouse=True)
def _basket_market() -> Iterator[None]:  # pyright: ignore[reportUnusedFunction]
    """Keep cached baskets within their market date and release them before earlier valuations."""
    ObservableSettings().evaluation_date = _TODAY
    yield
    _priced.cache_clear()


def _horizon(years: int) -> Date:
    return _TODAY + Period(years, TimeUnit.Years)


def _basket(p: _Portfolio) -> Basket:
    key = NorthAmericaCorpDefaultKey(
        USDCurrency(), Seniority.SecDom, Period(0, TimeUnit.Weeks), 1.0
    )
    pool = Pool()
    names = [f"N{i}" for i in range(len(p.hazards))]
    for name, rate in zip(names, p.hazards, strict=True):
        curve = FlatHazardRate.from_rate(_TODAY, rate, Actual365Fixed())
        pool.add(name, Issuer(probabilities=[(key, curve)]), key)
    return Basket(_TODAY, names, p.notionals, pool, p.attach, p.detach, FaceValueClaim())


def _gaussian(p: _Portfolio) -> ConstantLossLatentmodel:
    return ConstantLossLatentmodel(
        p.weights,
        p.recoveries,
        GaussianCopulaPolicy(p.weights),
        LatentModelIntegrationType.GaussianQuadrature,
    )


def _student(
    p: _Portfolio,
    integration: LatentModelIntegrationType = LatentModelIntegrationType.GaussianQuadrature,
) -> ConstantLossLatentmodel:
    return ConstantLossLatentmodel(
        p.weights, p.recoveries, TCopulaPolicy(p.weights, [5, 5]), integration
    )


@cache
def _priced(tag: str) -> tuple[Basket, BinomialLossModel | RecursiveLossModel]:
    """The basket and the model behind the reference values that start with ``tag``."""
    ObservableSettings().evaluation_date = _TODAY
    kind, _, name = tag.partition("_")
    name, _, buckets = name.partition("_")
    p = _PORTFOLIOS.get(name, _MIXED)
    model: BinomialLossModel | RecursiveLossModel
    if name in ("reused", "fresh"):
        p = _OTHER
        model = RecursiveLossModel(_gaussian(p))
        if name == "reused":
            # keeps the multiples of the loss unit of its first basket
            first = _basket(_MIXED)
            first.set_loss_model(model)
            first.recalculate()
    else:
        latent_model = _student(p) if name == "student" else _gaussian(p)
        if kind == "binomial":
            model = BinomialLossModel(latent_model)
        else:
            n_buckets = int(buckets.removesuffix("buckets")) if buckets else 1
            model = RecursiveLossModel(latent_model, n_buckets)
    basket = _basket(p)
    basket.set_loss_model(model)
    basket.recalculate()
    return basket, model


def _statistics(statistic: Callable[[Date, float], float], d: Date) -> Callable[[int], float]:
    return lambda k: statistic(d, _PERCENTILES[k])


def _conditional(tag: str, years: int, what: str) -> list[float]:
    """The binomial steps at each market factor of the grid."""
    basket, model = _priced(tag)
    assert isinstance(model, BinomialLossModel)
    d = _horizon(years)
    p = _PORTFOLIOS[tag.removeprefix("binomial_")]
    latent_model = _gaussian(p)
    names = basket.pool().names()
    keys = basket.default_keys()
    inverted = [
        latent_model.inverse_cumulative_y(
            basket.pool().get(names[i]).default_probability(keys[i]).default_probability(d), i
        )
        for i in range(basket.size())
    ]
    points = model.loss_points(d)
    result: list[float] = []
    for m in _MKT_GRID:
        mkt = [m] * len(p.weights[0])
        if what == "cond_density":
            result.extend(model.loss_probability(d, p.notionals, inverted, mkt))
        elif what == "cond_tranche_loss":
            result.append(model.cond_tranche_loss(d, points, p.notionals, inverted, mkt))
        else:
            result.append(model.average_loss(d, p.notionals, mkt))
    return result


def _value(key: str) -> object:
    """The port's counterpart of a reference value ``<tag>_<years>y_<what>``."""
    tag, _, rest = key.rpartition("y_")
    tag, _, years = tag.rpartition("_")
    d = _horizon(int(years))
    basket, model = _priced(tag)
    if rest == "etl":
        return basket.expected_tranche_loss(d)
    if rest == "losses":
        return list(basket.loss_distribution(d))
    if rest == "cdf":
        return list(basket.loss_distribution(d).values())
    if rest == "percentiles":
        return _statistics(basket.percentile, d)
    if rest == "shortfalls":
        return _statistics(basket.expected_shortfall, d)
    if isinstance(model, RecursiveLossModel):
        assert rest == "loss_probability"
        return model.loss_probability(d)
    if rest == "loss_points":
        return model.loss_points(d)
    if rest == "expected_distribution":
        return model.expected_distribution(d)
    if rest == "cond_lgd":
        return model.exp_conditional_lgd(d, [0.4])
    return _conditional(tag, int(years), rest)


# -----------------------------------------------------------------------------
# Every value of the reference
# -----------------------------------------------------------------------------

_ELSEWHERE = [
    "trapezoid_binomial_etl",
    "trapezoid_recursive_etl",
    "trapezoid_binomial_error",
    "trapezoid_recursive_error",
    "recursive_0buckets_etl",
    "wrong_size_error",
    "latent_today_default_correlation",
    "latent_today_prob_of_default",
    "latent_today_prob_at_least_n",
    "binomial_student_0y_error",
    "recursive_student_0y_error",
]


@pytest.mark.parametrize(
    "key", [k for k in _REF if k not in _ELSEWHERE and not k.endswith(("percentiles", "shortfalls"))]
)
def test_loss_model_matches_cpp(key: str) -> None:
    ObservableSettings().evaluation_date = _TODAY
    actual, expected = _value(key), _REF[key]
    if not isinstance(expected, list):
        tolerance.tight(cast("float", actual), expected, reason=key)
        return
    pairs = zip(cast("list[float]", actual), cast("list[float]", expected), strict=True)
    for i, (a, e) in enumerate(pairs):
        tolerance.tight(a, e, reason=f"{key}[{i}]")


@pytest.mark.parametrize("key", [k for k in _REF if k.endswith(("percentiles", "shortfalls"))])
def test_percentile_and_shortfall_match_cpp(key: str) -> None:
    ObservableSettings().evaluation_date = _TODAY
    statistic = cast("Callable[[int], float]", _value(key))
    for k, expected in enumerate(_REF[key]):
        if isinstance(expected, str):
            if expected != "undefined":
                with pytest.raises(LibraryException, match=expected):
                    statistic(k)
        else:
            tolerance.tight(statistic(k), expected, reason=f"{key}[{_PERCENTILES[k]}]")


def test_undefined_percentiles() -> None:
    """C++ leaves its map here. The port has an answer only below the first loss."""
    ObservableSettings().evaluation_date = _TODAY
    d = _horizon(1)
    recursive = _priced("recursive_homogeneous")[0]
    assert _REF["recursive_homogeneous_1y_percentiles"][2] == "undefined"
    assert recursive.percentile(d, _PERCENTILES[2]) == 0.0
    student = _priced("recursive_student")[0]
    assert _REF["recursive_student_1y_percentiles"][7] == "undefined"
    with pytest.raises(LibraryException, match="percentile above the loss distribution"):
        student.percentile(d, _PERCENTILES[7])
    for tag in ("recursive_homogeneous", "binomial_homogeneous"):
        shortfalls = _REF[f"{tag}_1y_shortfalls"]
        for k in (0, 8):
            assert shortfalls[k] == "undefined"
            with pytest.raises(LibraryException, match="expected shortfall undefined"):
                _priced(tag)[0].expected_shortfall(d, _PERCENTILES[k])


# -----------------------------------------------------------------------------
# Student-t copula with the trapezoid integration
# -----------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["binomial", "recursive"])
def test_trapezoid_integration(kind: str) -> None:
    """It integrates the tranche loss but has no vector version for the distribution."""
    ObservableSettings().evaluation_date = _TODAY
    latent_model = _student(_MIXED, LatentModelIntegrationType.Trapezoid)
    basket = _basket(_MIXED)
    basket.set_loss_model(
        BinomialLossModel(latent_model) if kind == "binomial" else RecursiveLossModel(latent_model)
    )
    d = _horizon(5)
    tolerance.tight(
        basket.expected_tranche_loss(d), _REF[f"trapezoid_{kind}_etl"], reason=f"trapezoid {kind}"
    )
    with pytest.raises(LibraryException, match=_REF[f"trapezoid_{kind}_error"]):
        basket.loss_distribution(d)


@pytest.mark.parametrize("kind", ["binomial", "recursive"])
def test_student_copula_cannot_invert_a_zero_probability(kind: str) -> None:
    ObservableSettings().evaluation_date = _TODAY
    assert _REF[f"{kind}_student_0y_error"].startswith("invalid range: xMin_")
    with pytest.raises(LibraryException, match="invalid range"):
        _priced(f"{kind}_student")[0].expected_tranche_loss(_TODAY)


# -----------------------------------------------------------------------------
# The latent model itself on the evaluation date
# -----------------------------------------------------------------------------


def test_latent_model_before_any_default() -> None:
    """The default correlation of two impossible defaults is 0/0, not an error."""
    ObservableSettings().evaluation_date = _TODAY
    model = _gaussian(_MIXED)
    model.reset_basket(_basket(_MIXED))
    assert _REF["latent_today_default_correlation"] == ["nan", "nan"]
    assert math.isnan(model.default_correlation(_TODAY, 0, 0))
    assert math.isnan(model.default_correlation(_TODAY, 0, 1))
    tolerance.tight(model.prob_of_default(0, _TODAY), _REF["latent_today_prob_of_default"])
    for n, expected in enumerate(_REF["latent_today_prob_at_least_n"]):
        tolerance.tight(model.prob_at_least_n_events(n, _TODAY), expected)


# -----------------------------------------------------------------------------
# Construction and wiring
# -----------------------------------------------------------------------------


def _calculated(p: _Portfolio, model: DefaultLossModel) -> None:
    ObservableSettings().evaluation_date = _TODAY
    basket = _basket(p)
    basket.set_loss_model(model)
    basket.recalculate()


def test_recursive_loss_model_without_buckets() -> None:
    """C++ does not refuse zero buckets: the loss unit is infinite and the loss NaN."""
    ObservableSettings().evaluation_date = _TODAY
    assert _REF["recursive_0buckets_etl"] == "nan"
    basket = _basket(_MIXED)
    basket.set_loss_model(RecursiveLossModel(_gaussian(_MIXED), 0))
    assert math.isnan(basket.expected_tranche_loss(_horizon(5)))


def test_recursive_loss_model_needs_a_loss() -> None:
    p = _PORTFOLIOS["lossless"]
    with pytest.raises(LibraryException, match="no name of the basket has a loss given default"):
        _calculated(p, RecursiveLossModel(_gaussian(p)))


@pytest.mark.parametrize("model_type", [BinomialLossModel, RecursiveLossModel])
def test_loss_model_wiring(model_type: type[BinomialLossModel | RecursiveLossModel]) -> None:
    model = model_type(_gaussian(_PORTFOLIOS["extreme"]))
    with pytest.raises(LibraryException, match="No portfolio basket set"):
        model.basket()
    with pytest.raises(LibraryException, match="not a Basket"):
        model.set_basket(object())
    with pytest.raises(LibraryException, match=_REF["wrong_size_error"].removesuffix(".")):
        _calculated(_MIXED, model)


# -----------------------------------------------------------------------------
# Binomial vs Recursive — cross-check
# -----------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["homogeneous", "whole"])
def test_binomial_equals_recursive_for_equal_names(name: str) -> None:
    """The adjusted binomial is the exact distribution when all names are alike."""
    ObservableSettings().evaluation_date = _TODAY
    d = _horizon(5)
    tolerance.tight(_priced(f"binomial_{name}")[0].expected_tranche_loss(d), _priced(f"recursive_{name}")[0].expected_tranche_loss(d))


# -----------------------------------------------------------------------------
# DefaultLossModel — abstract surface enforcement
# -----------------------------------------------------------------------------


def test_default_loss_model_is_abstract() -> None:
    with pytest.raises(TypeError):
        _ = DefaultLossModel()  # pyright: ignore[reportAbstractUsage]


def test_default_loss_model_implements_no_statistic() -> None:
    """The texts of defaultlossmodel.hpp:66-134; two of them are not reached through a basket."""

    class _MinimalModel(DefaultLossModel):
        def reset_model(self) -> None:
            pass

    model = _MinimalModel()
    d = _horizon(5)
    for name, call in (
        ("expectedTrancheLoss", lambda: model.expected_tranche_loss(d)),
        ("splitESFLevel", lambda: model.split_esf_level(d, 10.0)),
        ("densityTrancheLoss", lambda: model.density_tranche_loss(d, 0.5)),
    ):
        with pytest.raises(LibraryException, match=f"{name} Not implemented for this model."):
            call()
