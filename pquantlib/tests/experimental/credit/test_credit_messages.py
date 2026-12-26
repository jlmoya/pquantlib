"""Checks of the credit classes, and models that follow a correlation quote.

Reference: migration-harness/references/java/experimental/credit/credit/messages.json
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import pytest

from pquantlib.currencies.europe import EURCurrency
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.thirty_360 import Convention as Thirty360Convention
from pquantlib.daycounters.thirty_360 import Thirty360
from pquantlib.experimental.credit.base_correlation_structure import BaseCorrelationTermStructure
from pquantlib.experimental.credit.basket import Basket
from pquantlib.experimental.credit.constant_loss_latent_model import (
    ConstantLossLatentmodel,
    ConstantLossModel,
)
from pquantlib.experimental.credit.default_probability_key import NorthAmericaCorpDefaultKey
from pquantlib.experimental.credit.default_type import (
    AtomicDefault,
    DefaultType,
    FailureToPay,
    Restructuring,
    Seniority,
)
from pquantlib.experimental.credit.interpolated_affine_hazard_rate_curve import (
    InterpolatedAffineHazardRateCurve,
)
from pquantlib.experimental.credit.issuer import Issuer
from pquantlib.experimental.credit.one_factor_copula import (
    OneFactorCopula,
    OneFactorGaussianCopula,
    OneFactorGaussianStudentCopula,
    OneFactorStudentCopula,
    OneFactorStudentGaussianCopula,
)
from pquantlib.experimental.credit.pool import Pool
from pquantlib.experimental.credit.random_default_model import GaussianRandomDefaultModel
from pquantlib.experimental.credit.recovery_rate_quote import RecoveryRateQuote
from pquantlib.experimental.math.gaussian_copula_policy import GaussianCopulaPolicy
from pquantlib.experimental.math.t_copula_policy import TCopulaPolicy
from pquantlib.math.interpolations.backward_flat import BackwardFlatInterpolation
from pquantlib.math.interpolations.linear import LinearInterpolation
from pquantlib.models.shortrate.onefactor.cox_ingersoll_ross import CoxIngersollRoss
from pquantlib.quotes.quote import Quote
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.credit.flat_hazard_rate import FlatHazardRate
from pquantlib.testing.reference_reader import load
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit
from tests.outcomes import check, outcome

_CASES: list[dict[str, Any]] = load("java/experimental/credit/credit/messages")["cases"]
_TODAY = Date.from_ymd(16, Month.September, 2015)

_COPULAS: dict[str, Callable[[Quote | float], OneFactorCopula]] = {
    "Gaussian": OneFactorGaussianCopula,
    "Gaussian, 10": lambda q: OneFactorGaussianCopula(q, 10.0, 200),
    "Student": lambda q: OneFactorStudentCopula(q, 5, 4),
    "Gaussian Student": lambda q: OneFactorGaussianStudentCopula(q, 5),
    "Student Gaussian": lambda q: OneFactorStudentGaussianCopula(q, 4),
}
_TOLERANCES = [0.5, 0.1, 0.05, 0.02, 0.01, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-9]


def _message(f: Callable[[], object]) -> str:
    result = outcome(f)
    return result if isinstance(result, str) else "none"


def _with(key: str) -> list[Any]:
    return [pytest.param(c["inputs"], c["expected"], id=c["name"]) for c in _CASES if key in c["inputs"]]


def _case(name: str) -> Any:
    return next(c["expected"] for c in _CASES if c["name"] == name)


def _hazard(rate: float) -> FlatHazardRate:
    curve = FlatHazardRate(_TODAY, SimpleQuote(rate), Actual365Fixed())
    curve.enable_extrapolation()
    return curve


def _pool(names: Sequence[str], rates: Sequence[float]) -> Pool:
    pool = Pool()
    key = NorthAmericaCorpDefaultKey(EURCurrency(), Seniority.SecDom, Period(), 1.0)
    for name, rate in zip(names, rates, strict=True):
        pool.add(name, Issuer([(key, _hazard(rate))]), key)
    return pool


def _surface(
    tenors: list[Period], losses: list[float], rows: int, columns: int
) -> BaseCorrelationTermStructure:
    quotes = [[SimpleQuote(0.3) for _ in range(columns)] for _ in range(rows)]
    convention = BusinessDayConvention.ModifiedFollowing
    return BaseCorrelationTermStructure(2, TARGET(), convention, tenors, losses, quotes, Actual365Fixed())


def _years(*years: int) -> list[Period]:
    return [Period(n, TimeUnit.Years) for n in years]


@pytest.mark.parametrize(("inputs", "expected"), _with("check"))
def test_base_correlation(inputs: dict[str, Any], expected: str) -> None:
    match inputs["check"]:
        case "tenors":
            choices: list[list[Period]] = [
                [Period(-1, TimeUnit.Months), *_years(5)],
                [Period(0, TimeUnit.Days), *_years(5)],
                [*_years(5), Period(18, TimeUnit.Months)],
                [*_years(1), Period(12, TimeUnit.Months)],
            ]
            i: int = inputs["case"]
            actual = _message(lambda: _surface(choices[i], [0.03, 0.06], 2, 2))
        case "losses":
            levels: list[float] = inputs["levels"]
            n = len(levels)
            actual = _message(lambda: _surface(_years(*range(1, n + 1)), levels, n, n).check_losses())
        case _:
            actual = _message(lambda: _surface(_years(1, 5), [0.03, 0.06], inputs["rows"], inputs["columns"]))
    assert actual == expected


@pytest.mark.parametrize(("inputs", "expected"), _with("copula"))
def test_one_factor_copula(inputs: dict[str, Any], expected: Any) -> None:
    make = _COPULAS[inputs["copula"]]
    if "quote" in inputs:
        quote = SimpleQuote(0.3)
        copula = make(quote)
        values: list[dict[str, float]] = []
        for correlation in (0.3, 0.6):
            quote.set_value(correlation)
            y = copula.inverse_cumulative_y(0.02)
            conditional = copula.conditional_probability(0.02, -1.5)
            values.append({"correlation": copula.correlation(), "y": y, "conditional": conditional})
        quote.set_value(1.5)
        probability = _message(lambda: copula.integral(1.5))
        check({"values": values, "correlation": copula.correlation(), "probability": probability}, expected)
    elif "moments" in inputs:
        copula = make(SimpleQuote(inputs["correlation"]))
        assert [_message(lambda t=t: copula.check_moments(t)) for t in _TOLERANCES] == expected
    else:
        assert _message(lambda: make(SimpleQuote(inputs["correlation"]))) == expected


def test_degrees_of_freedom() -> None:
    copulas: list[Callable[[], object]] = [
        lambda: OneFactorStudentCopula(0.3, 2, 5),
        lambda: OneFactorStudentCopula(0.3, 5, 2),
        lambda: OneFactorGaussianStudentCopula(0.3, 2),
        lambda: OneFactorStudentGaussianCopula(0.3, 2),
    ]
    assert [_message(f) for f in copulas] == _case("Student copula, 2 degrees of freedom")


@pytest.mark.parametrize(("inputs", "expected"), _with("times"))
def test_random_default_times(inputs: dict[str, Any], expected: Any) -> None:
    names = ["a", "b", "c", "d"]
    pool = _pool(names, [0.02, 0.5, 1e-4, 30.0])
    copula = OneFactorGaussianCopula(inputs["correlation"])
    model = GaussianRandomDefaultModel(pool, pool.default_keys(), copula, 1e-6, 42)
    paths: list[list[float]] = []

    def draw() -> None:
        for _ in range(3):
            model.next_sequence(inputs["tmax"])
            paths.append([pool.get_time(name) for name in names])

    message = _message(draw)
    check({"paths": paths, "message": message}, expected)


def test_sizes_of_latent_models() -> None:
    quote = SimpleQuote(0.3)
    weights = [[0.5], [0.5], [0.5]]
    uneven = [[0.5], [0.5, 0.1]]
    models: list[Callable[[], object]] = [
        lambda: ConstantLossLatentmodel(quote, [0.4, 0.4], GaussianCopulaPolicy, n_variables=3),
        lambda: ConstantLossLatentmodel(weights, [0.4, 0.4], GaussianCopulaPolicy),
        lambda: ConstantLossLatentmodel(uneven, [0.4, 0.4], GaussianCopulaPolicy()),
        lambda: ConstantLossLatentmodel(SimpleQuote(1.0), [0.4, 0.4], GaussianCopulaPolicy, n_variables=2),
    ]
    assert [_message(f) for f in models] == _case("latent model, sizes")


@pytest.mark.parametrize("kind", ["Gaussian", "Student"])
def test_latent_model_on_a_quote(kind: str) -> None:
    names = ["a", "b", "c"]
    quote = SimpleQuote(0.3)
    basket = Basket(_TODAY, names, [100.0] * 3, _pool(names, [0.02, 0.05, 0.01]))
    recoveries = [0.4, 0.3, 0.2]
    if kind == "Gaussian":
        model = ConstantLossModel(quote, recoveries, GaussianCopulaPolicy, n_variables=3)
    else:
        model = ConstantLossModel(quote, recoveries, lambda w: TCopulaPolicy(w, [5, 7]), n_variables=3)
    basket.set_loss_model(model)
    date = _TODAY + Period(5, TimeUnit.Years)
    actual: list[list[float]] = []
    for correlation in (0.3, 0.6):
        quote.set_value(correlation)
        events = [basket.prob_at_least_n_events(n, date) for n in (1, 2)]
        actual.append([*events, basket.default_correlation(date, 0, 1), basket.recovery_rate(date, 1)])
    check(actual, _case(f"{kind} latent model on a quote"))


def test_keys_of_a_pool() -> None:
    def key(seniority: Seniority) -> NorthAmericaCorpDefaultKey:
        return NorthAmericaCorpDefaultKey(EURCurrency(), seniority)

    pool = Pool()
    issuer = Issuer([(key(Seniority.SecDom), _hazard(0.02))])
    pool.add("zeta", issuer, key(Seniority.SecDom))
    pool.add("Beta", issuer, key(Seniority.SnrFor))
    pool.add("alpha", issuer, key(Seniority.SubLT2))
    steps = [{"names": pool.names(), "seniorities": [int(k.seniority) for k in pool.default_keys()]}]
    pool.clear()
    pool.add("gamma", issuer)
    steps.append({"names": pool.names(), "seniorities": [int(k.seniority) for k in pool.default_keys()]})
    default_key = pool.default_key("gamma")
    failure = default_key.event_types[0]
    assert isinstance(failure, FailureToPay)
    actual = {
        "steps": steps,
        "events": len(default_key.event_types),
        "amount": failure.amount_required,
        "missing": _message(lambda: pool.default_key("alpha")),
    }
    check(actual, _case("keys of a pool"))


def test_default_types() -> None:
    pairs = [
        (AtomicDefault.Restructuring, Restructuring.NoRestructuring),
        (AtomicDefault.Bankruptcy, Restructuring.FullRestructuring),
        (AtomicDefault.Restructuring, Restructuring.AnyRestructuring),
    ]
    assert [_message(lambda p=p: DefaultType(*p)) for p in pairs] == _case("default types")


def test_baskets() -> None:
    names = ["a", "b"]
    pool = _pool(names, [0.02, 0.03])
    arguments: list[tuple[list[float], float, float]] = [
        ([], 0.0, 1.0),
        ([1.0, 1.0], 0.5, 0.25),
        ([1.0, 1.0], -0.5, 0.25),
        ([1.0, 1.0], 0.5, 1.25),
        ([1.0], 0.0, 1.0),
    ]
    actual = [_message(lambda a=a: Basket(_TODAY, names, a[0], pool, a[1], a[2])) for a in arguments]
    assert actual == _case("baskets")


@pytest.mark.parametrize(("inputs", "expected"), _with("affine"))
def test_nodes_of_an_affine_curve(inputs: dict[str, Any], expected: object) -> None:
    def values() -> list[float]:
        curve = InterpolatedAffineHazardRateCurve(
            [Date(d) for d in inputs["dates"]],
            inputs["rates"],
            Thirty360(Thirty360Convention.BondBasis) if inputs["thirty"] else Actual365Fixed(),
            CoxIngersollRoss(0.02, 0.04, 0.5, 0.1, with_feller_constraint=True),
            interpolator=BackwardFlatInterpolation if inputs["affine"] == "backward flat" else LinearInterpolation,
        )
        return [f(t, True) for t in (0.0, 0.1, 0.5, 3.0) for f in (curve.hazard_rate, curve.survival_probability)]

    check(outcome(values), expected)


def test_recoveries_by_seniority() -> None:
    case = next(c for c in _CASES if c["name"] == "recoveries by seniority")
    recoveries = RecoveryRateQuote.make_isda_map(case["inputs"]["recoveries"])
    assert {str(int(seniority)): rate for seniority, rate in recoveries.items()} == case["expected"]


@pytest.mark.parametrize(("inputs", "expected"), _with("summed to"))
def test_cumulative_y_by_sums(inputs: dict[str, Any], expected: float) -> None:
    check(OneFactorGaussianCopula(inputs["correlation"]).test_cumulative_y(inputs["summed to"]), expected)
