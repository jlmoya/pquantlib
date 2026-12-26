"""The credit latent models against C++, every value of the reference.

Covers DefaultLatentModel (Gaussian and Student-t copula), ConstantLossLatentmodel,
ConstantLossModel, SpotRecoveryLatentModel, Root, RandomDefaultLM and RandomLossLM.
The two simulations are compared event by event, not only through their statistics.

Probe source: migration-harness/cpp/probes/v143_experimental_creditlm/probe.cpp
Reference:    migration-harness/references/v143/experimental/creditlm.json
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from functools import cache
from typing import Any, cast

import pytest

from pquantlib.currencies.america import USDCurrency
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.experimental.credit.basket import Basket
from pquantlib.experimental.credit.constant_loss_latent_model import (
    ConstantLossLatentmodel,
    ConstantLossModel,
)
from pquantlib.experimental.credit.default_probability_key import NorthAmericaCorpDefaultKey
from pquantlib.experimental.credit.default_probability_latent_model import (
    DefaultLatentModel,
    LatentModelIntegrationType,
)
from pquantlib.experimental.credit.default_type import Seniority
from pquantlib.experimental.credit.issuer import Issuer
from pquantlib.experimental.credit.pool import Pool
from pquantlib.experimental.credit.random_default_latent_model import RandomDefaultLM, Root
from pquantlib.experimental.credit.random_loss_latent_model import LossSimEvent, RandomLossLM
from pquantlib.experimental.credit.spot_loss_latent_model import SpotRecoveryLatentModel
from pquantlib.experimental.math.gaussian_copula_policy import GaussianCopulaPolicy
from pquantlib.experimental.math.latent_model import LatentModel
from pquantlib.experimental.math.t_copula_policy import TCopulaPolicy
from pquantlib.instruments.claim import FaceValueClaim
from pquantlib.math.randomnumbers.random_sequence_generator import SequenceSample
from pquantlib.math.randomnumbers.sobol_rsg import SobolRsg
from pquantlib.math.solvers1d.brent import Brent
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.termstructures.credit.default_probability_term_structure import (
    DefaultProbabilityTermStructure,
)
from pquantlib.termstructures.credit.flat_hazard_rate import FlatHazardRate
from pquantlib.testing import reference_reader, tolerance
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

_REF: dict[str, Any] = reference_reader.load("v143/experimental/creditlm")
_TODAY = Date.from_ymd(15, Month.January, 2024)
_HAZARD_RATES = [0.008, 0.015, 0.025, 0.035]
_NOTIONALS = [100.0] * 4
_WEIGHTS = [[0.5], [0.6], [0.4], [0.55]]
_SPOT_WEIGHTS = [*_WEIGHTS, [0.3], [0.35], [0.25], [0.4]]
_RECOVERIES = [0.4, 0.45, 0.35, 0.5]
_MODEL_A = 2.2
_T_ORDERS = [5, 5]
_MKT_GRID = [-2.5, -1.0, -0.25, 0.0, 0.4, 1.75, 3.0]
_PROB_GRID = [0.005, 0.02, 0.1, 0.35, 0.7]
_ALL_FACTORS = [0.7, -1.3, 0.45, 2.1, -0.6]
_CUMULATIVE_XS = [-2.0, -0.5, 0.0, 0.75, 1.5]
_ROOT_TS = [0.0, 0.5, 1.0, 30.0, 365.0, 900.0, 1234.5, 4050.0]
_ROOT_PDS = [0.001, 0.01, 0.05, 0.1, 0.19]
_RECOVERY_SAMPLES = [-3.0, -1.4, -0.2, 0.6, 2.2]
_SPOT_FACTORS = [0.7, -1.3, 0.45, 2.1, -0.6, 1.15, 0.33, -0.8, 1.9]
_PERCENTILES = [0.5, 0.9, 0.95, 0.99]
_SEED = 2863311530
_N_SIMS = 512
_YEARS = (1, 3, 5)
_NAMES = range(4)


@pytest.fixture(scope="module", autouse=True)
def _basket_market() -> Iterator[None]:  # pyright: ignore[reportUnusedFunction]
    """Keep cached baskets within their market date and release them before earlier valuations."""
    ObservableSettings().evaluation_date = _TODAY
    yield
    _default_model.cache_clear()
    _constant_loss_model.cache_clear()
    _constant_loss_basket.cache_clear()
    _spot_model.cache_clear()
    _simulated.cache_clear()


def _horizon(years: int) -> Date:
    return _TODAY + Period(years, TimeUnit.Years)


def _basket() -> Basket:
    key = NorthAmericaCorpDefaultKey(
        USDCurrency(), Seniority.SecDom, Period(0, TimeUnit.Weeks), 1.0
    )
    pool = Pool()
    names = [f"N{i}" for i in _NAMES]
    for name, rate in zip(names, _HAZARD_RATES, strict=True):
        curve = FlatHazardRate.from_rate(_TODAY, rate, Actual365Fixed())
        pool.add(name, Issuer(probabilities=[(key, curve)]), key)
    return Basket(_TODAY, names, _NOTIONALS, pool, 0.0, 0.5, FaceValueClaim())


def _curve(i: int) -> DefaultProbabilityTermStructure:
    basket = _basket()
    pool = basket.pool()
    return pool.get(pool.names()[i]).default_probability(basket.default_keys()[i])


@cache
def _default_model(copula: str) -> DefaultLatentModel:
    if copula == "gauss":
        model = DefaultLatentModel(
            _WEIGHTS, GaussianCopulaPolicy(_WEIGHTS), LatentModelIntegrationType.GaussianQuadrature
        )
    else:
        model = DefaultLatentModel(
            _WEIGHTS, TCopulaPolicy(_WEIGHTS, _T_ORDERS), LatentModelIntegrationType.Trapezoid
        )
    model.reset_basket(_basket())
    return model


@cache
def _constant_loss_model() -> ConstantLossLatentmodel:
    model = ConstantLossLatentmodel(
        _WEIGHTS, _RECOVERIES, GaussianCopulaPolicy(_WEIGHTS),
        LatentModelIntegrationType.GaussianQuadrature,
    )
    model.reset_basket(_basket())
    return model


@cache
def _constant_loss_basket() -> Basket:
    basket = _basket()
    basket.set_loss_model(
        ConstantLossModel(
            _WEIGHTS, _RECOVERIES, GaussianCopulaPolicy(_WEIGHTS),
            LatentModelIntegrationType.GaussianQuadrature,
        )
    )
    return basket


def _new_spot_model() -> SpotRecoveryLatentModel:
    return SpotRecoveryLatentModel(
        _SPOT_WEIGHTS, _RECOVERIES, _MODEL_A, GaussianCopulaPolicy(_SPOT_WEIGHTS),
        LatentModelIntegrationType.GaussianQuadrature,
    )


@cache
def _spot_model() -> SpotRecoveryLatentModel:
    model = _new_spot_model()
    model.reset_basket(_basket())
    return model


@cache
def _simulated(tag: str) -> tuple[Basket, RandomDefaultLM | RandomLossLM]:
    if tag == "rdlm":
        underlying = ConstantLossLatentmodel(
            _WEIGHTS, _RECOVERIES, GaussianCopulaPolicy(_WEIGHTS),
            LatentModelIntegrationType.GaussianQuadrature,
        )
        model: RandomDefaultLM | RandomLossLM = RandomDefaultLM(
            underlying, n_sims=_N_SIMS, accuracy=1.0e-6, seed=_SEED
        )
    else:
        model = RandomLossLM(_new_spot_model(), _N_SIMS, 1.0e-6, _SEED)
    basket = _basket()
    basket.set_loss_model(model)
    basket.recalculate()  # the basket hands itself over when it calculates
    model.calculate()
    return basket, model


class _SobolSamples:
    """SobolRsg gives the bare point; the sampler reads a weighted sample."""

    def __init__(self, dimension: int, seed: int) -> None:
        self._rsg = SobolRsg(dimension, seed)

    def next_sequence(self) -> SequenceSample:
        return SequenceSample(value=self._rsg.next_sequence(), weight=1.0)


def _sampler_stream(weights: Sequence[Sequence[float]], draws: int) -> list[float]:
    sampler = LatentModel.FactorSampler(GaussianCopulaPolicy(weights), _SEED, _SobolSamples)
    return [float(x) for _ in range(draws) for x in sampler.next_sequence().value]


def _brent_stride(pd: float) -> float:
    return float(int(Brent().solve(Root(_curve(1), pd), 1.0e-6, 0.0, 1.0)))


def _setup_values() -> dict[str, Callable[[], object]]:
    max_horizon = _TODAY + Period(4050, TimeUnit.Days)
    values: dict[str, Callable[[], object]] = {
        "setup_today_serial": _TODAY.serial_number,
        "setup_hazard_rates": lambda: _HAZARD_RATES,
        "setup_notionals": lambda: _basket().notionals(),
        "setup_attach_amount": lambda: _basket().attachment_amount(),
        "setup_detach_amount": lambda: _basket().detachment_amount(),
        "setup_basket_size": lambda: _basket().size(),
        "setup_recoveries": lambda: _RECOVERIES,
        "setup_model_a": lambda: _MODEL_A,
        "setup_mkt_grid": lambda: _MKT_GRID,
        "setup_prob_grid": lambda: _PROB_GRID,
        "setup_max_horizon_serial": max_horizon.serial_number,
        "setup_horizon_default_ps": lambda: [
            _curve(i).default_probability(max_horizon, True) for i in _NAMES
        ],
        "root_pd": lambda: 0.05,
        "root_ts": lambda: _ROOT_TS,
        "root_values": lambda: [Root(_curve(1), 0.05)(t) for t in _ROOT_TS],
        "root_brent_pds": lambda: _ROOT_PDS,
        "root_brent_day_strides": lambda: [_brent_stride(p) for p in _ROOT_PDS],
        "sampler_gauss_num_factors": lambda: GaussianCopulaPolicy(_WEIGHTS).num_factors(),
        "sampler_gauss_stream": lambda: _sampler_stream(_WEIGHTS, 6),
        "sampler_spot_num_factors": lambda: GaussianCopulaPolicy(_SPOT_WEIGHTS).num_factors(),
        "sampler_spot_stream": lambda: _sampler_stream(_SPOT_WEIGHTS, 4),
    }
    for y in _YEARS:
        d = _horizon(y)
        values[f"setup_horizon_{y}y_serial"] = lambda d=d: [d.serial_number()]
        values[f"setup_uncond_pd_{y}y"] = lambda d=d: [
            _curve(i).default_probability(d) for i in _NAMES
        ]
    return values


def _default_model_values(copula: str) -> dict[str, Callable[[], object]]:
    def model() -> DefaultLatentModel:
        return _default_model(copula)

    def conditional(inverted: bool) -> list[float]:
        lm = model()
        return [
            lm.conditional_default_probability_inv_p(lm.inverse_cumulative_y(p, i), i, [m])
            if inverted
            else lm.conditional_default_probability(p, i, [m])
            for i in _NAMES
            for p in _PROB_GRID
            for m in _MKT_GRID
        ]

    tag = f"dlm_{copula}"
    values: dict[str, Callable[[], object]] = {
        f"{tag}_size": lambda: model().size(),
        f"{tag}_num_factors": lambda: model().num_factors(),
        f"{tag}_num_total_factors": lambda: model().num_total_factors(),
        f"{tag}_idiosync_fctrs": lambda: model().idiosync_fctrs(),
        f"{tag}_latent_correl": lambda: [
            model().latent_variable_correl(i, j) for i in _NAMES for j in _NAMES
        ],
        f"{tag}_latent_var_sample": lambda: _ALL_FACTORS,
        f"{tag}_latent_var_value": lambda: [
            model().latent_var_value(_ALL_FACTORS, i) for i in _NAMES
        ],
        f"{tag}_cumulative_xs": lambda: _CUMULATIVE_XS,
        f"{tag}_cumulative_y": lambda: [model().cumulative_y(x, 0) for x in _CUMULATIVE_XS],
        f"{tag}_cumulative_z": lambda: [model().cumulative_z(x) for x in _CUMULATIVE_XS],
        f"{tag}_inverse_cumulative_y": lambda: [
            model().inverse_cumulative_y(p, 0) for p in _PROB_GRID
        ],
        f"{tag}_cond_def_prob": lambda: conditional(False),
        f"{tag}_cond_def_prob_inv_p": lambda: conditional(True),
    }
    for y in _YEARS:
        d = _horizon(y)
        values[f"{tag}_prob_of_default_{y}y"] = lambda d=d: [
            model().prob_of_default(i, d) for i in _NAMES
        ]
        values[f"{tag}_default_correlation_{y}y"] = lambda d=d: [
            model().default_correlation(d, i, j) for i in _NAMES for j in _NAMES
        ]
        values[f"{tag}_prob_at_least_n_{y}y"] = lambda d=d: [
            model().prob_at_least_n_events(n, d) for n in range(1, 5)
        ]
    if copula == "t":
        values["dlm_t_orders"] = lambda: _T_ORDERS
    return values


def _constant_loss_values() -> dict[str, Callable[[], object]]:
    d = _horizon(3)
    m = [0.4]
    model = _constant_loss_model
    basket = _constant_loss_basket
    return {
        "cllm_recoveries": lambda: model().recoveries(),
        "cllm_cond_recovery_date": lambda: [model().conditional_recovery(d, i, m) for i in _NAMES],
        "cllm_cond_recovery_prob": lambda: [
            model().conditional_recovery(0.1, i, m) for i in _NAMES
        ],
        "cllm_cond_recovery_inv_p": lambda: [
            model().conditional_recovery_inv_p(-1.28, i, m) for i in _NAMES
        ],
        "cllm_cond_recovery_sample": lambda: [
            model().conditional_recovery(-0.9, i, d) for i in _NAMES
        ],
        "cllm_expected_recovery": lambda: [
            model().expected_recovery(d, i, model().basket().default_keys()[i]) for i in _NAMES
        ],
        "cllm_prob_of_default_3y": lambda: [model().prob_of_default(i, d) for i in _NAMES],
        "cllm_prob_at_least_n_3y": lambda: [
            model().prob_at_least_n_events(n, d) for n in range(1, 5)
        ],
        "clmodel_default_correlation_3y": lambda: [
            basket().default_correlation(d, i, j) for i in _NAMES for j in _NAMES
        ],
        "clmodel_prob_at_least_n_3y": lambda: [
            basket().prob_at_least_n_events(n, d) for n in range(1, 5)
        ],
        "clmodel_recovery_rate_3y": lambda: [basket().recovery_rate(d, i) for i in _NAMES],
    }


def _spot_recovery_values() -> dict[str, Callable[[], object]]:
    d = _horizon(3)
    model = _spot_model

    def over_grid(f: Callable[[int, list[float]], float]) -> list[float]:
        return [f(i, [m]) for i in _NAMES for m in _MKT_GRID]

    return {
        "srlm_size": lambda: model().size(),
        "srlm_num_factors": lambda: model().num_factors(),
        "srlm_idiosync_fctrs": lambda: model().idiosync_fctrs(),
        "srlm_cond_def_prob_p": lambda: [
            model().conditional_default_probability(p, i, [m])
            for i in _NAMES
            for m in _MKT_GRID
            for p in _PROB_GRID
        ],
        "srlm_cond_def_prob_date_3y": lambda: over_grid(
            lambda i, m: model().conditional_default_probability(d, i, m)
        ),
        "srlm_cond_def_prob_inv_p": lambda: over_grid(
            lambda i, m: model().conditional_default_probability_inv_p(-1.5, i, m)
        ),
        "srlm_exp_cond_recovery_3y": lambda: over_grid(
            lambda i, m: model().exp_cond_recovery(d, i, m)
        ),
        "srlm_exp_cond_recovery_p": lambda: over_grid(
            lambda i, m: model().exp_cond_recovery_p(0.12, i, m)
        ),
        "srlm_exp_cond_recovery_inv": lambda: over_grid(
            lambda i, m: model().exp_cond_recovery_inv_p_inv_rr(-1.2, -0.25, i, m)
        ),
        "srlm_cond_recovery_samples": lambda: _RECOVERY_SAMPLES,
        "srlm_cond_recovery_3y": lambda: [
            model().conditional_recovery(s, i, d) for i in _NAMES for s in _RECOVERY_SAMPLES
        ],
        "srlm_all_factors": lambda: _SPOT_FACTORS,
        "srlm_latent_rr_var_value": lambda: [
            model().latent_rr_var_value(_SPOT_FACTORS, i) for i in _NAMES
        ],
        "srlm_latent_var_value": lambda: [
            model().latent_var_value(_SPOT_FACTORS, i) for i in _NAMES
        ],
    }


def _simulation_values(tag: str) -> dict[str, Callable[[], object]]:
    def basket() -> Basket:
        return _simulated(tag)[0]

    def model() -> RandomDefaultLM | RandomLossLM:
        lm = _simulated(tag)[1]
        lm.calculate()  # a new evaluation date, as before each test, drops the simulations
        return lm

    def events_head() -> list[int]:
        return [
            x
            for i in range(40)
            for event in model().get_sim(i)
            for x in (i, event.name_idx, event.day_from_ref)
        ]

    d = _horizon(5)
    values: dict[str, Callable[[], object]] = {
        f"{tag}_remaining_tranche_notional": lambda: basket().remaining_tranche_notional(),
        f"{tag}_n_sims": lambda: model().n_sims(),
        f"{tag}_total_events": lambda: sum(len(sim) for sim in model().sims_buffer()),
        f"{tag}_events_head": events_head,
        f"{tag}_etl_interval_mean_5y": lambda: model().expected_tranche_loss_interval(d, 0.95)[0],
        f"{tag}_etl_interval_width_5y": lambda: model().expected_tranche_loss_interval(d, 0.95)[1],
        f"{tag}_percentile_5y": lambda: [basket().percentile(d, p) for p in _PERCENTILES],
        f"{tag}_expected_shortfall_5y": lambda: [
            basket().expected_shortfall(d, p) for p in _PERCENTILES
        ],
        f"{tag}_loss_distribution_size": lambda: len(basket().loss_distribution(d)),
        f"{tag}_loss_distribution_keys": lambda: sorted(basket().loss_distribution(d)),
        f"{tag}_loss_distribution_values": lambda: [
            p for _, p in sorted(basket().loss_distribution(d).items())
        ],
    }
    for y in _YEARS:
        date = _horizon(y)
        values[f"{tag}_prob_at_least_n_{y}y"] = lambda date=date: [
            basket().prob_at_least_n_events(n, date) for n in range(5)
        ]
        values[f"{tag}_probs_being_nth_{y}y"] = lambda date=date: [
            p for n in range(1, 5) for p in basket().probs_being_nth_event(n, date)
        ]
        values[f"{tag}_default_correlation_{y}y"] = lambda date=date: [
            basket().default_correlation(date, i, j) for i in _NAMES for j in _NAMES
        ]
        values[f"{tag}_expected_tranche_loss_{y}y"] = lambda date=date: (
            basket().expected_tranche_loss(date)
        )
    if tag == "rllm":
        # The probe prints each recovery next to its event; the buffer keeps them.
        values["rllm_recoveries_head"] = lambda: [
            cast("LossSimEvent", event).recovery() for i in range(40) for event in model().get_sim(i)
        ]
        return values
    values |= {
        "rdlm_seed": lambda: _SEED,
        "rdlm_percentiles": lambda: _PERCENTILES,
        "rdlm_percentile_and_interval_5y": lambda: list(model().percentile_and_interval(d, 0.95)),
        "rdlm_histogram_bins": lambda: model().compute_histogram(d).bins(),
        "rdlm_histogram_breaks": lambda: list(model().compute_histogram(d).breaks()),
        "rdlm_histogram_frequencies": lambda: [
            model().compute_histogram(d).frequency(i)
            for i in range(model().compute_histogram(d).bins())
        ],
        "rdlm_split_var_level_input": lambda: basket().percentile(d, 0.9),
        "rdlm_split_var_level_5y": lambda: basket().split_var_level(d, basket().percentile(d, 0.9)),
        "rdlm_split_var_and_error_5y": lambda: [
            x
            for row in model().split_var_and_error(d, basket().percentile(d, 0.9), 0.95)
            for x in row
        ],
    }
    return values


_VALUES: dict[str, Callable[[], object]] = {
    **_setup_values(),
    **_default_model_values("gauss"),
    **_default_model_values("t"),
    **_constant_loss_values(),
    **_spot_recovery_values(),
    **_simulation_values("rdlm"),
    **_simulation_values("rllm"),
}


def _check(actual: Any, expected: Any, reason: str) -> None:
    if isinstance(expected, list):
        pairs = zip(cast("list[Any]", actual), cast("list[Any]", expected), strict=True)
        for i, (a, e) in enumerate(pairs):
            _check(a, e, f"{reason}[{i}]")
    elif isinstance(actual, int):
        assert actual == expected, reason
    else:
        tolerance.tight(actual, float(expected), reason=reason)


@pytest.mark.parametrize("key", [k for k in _REF if k != "srlm_cond_exp_loss_rr_status"])
def test_latent_model_matches_cpp(key: str) -> None:
    ObservableSettings().evaluation_date = _TODAY
    _check(_VALUES[key](), _REF[key], key)


def test_spot_recovery_expected_loss_has_no_cpp_behaviour() -> None:
    """Three members of the C++ template do not compile; the port refuses them."""
    assert "uninstantiable" in _REF["srlm_cond_exp_loss_rr_status"]
    ObservableSettings().evaluation_date = _TODAY
    model, d = _spot_model(), _horizon(3)
    for call in (
        lambda: model.conditional_exp_loss_rr_inv(-1.2, -0.25, 0, [0.4]),
        lambda: model.conditional_exp_loss_rr(d, 0, [0.4]),
        lambda: model.expected_loss(d, 0),
    ):
        with pytest.raises(LibraryException, match="cannot be instantiated"):
            call()
