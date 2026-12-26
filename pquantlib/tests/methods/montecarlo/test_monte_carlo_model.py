"""Tests for ``MonteCarloModel``.

# C++ parity: ql/methods/montecarlo/montecarlomodel.hpp:62-130 (v1.44.1).
"""

from __future__ import annotations

import math

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.math.statistics.general_statistics import GeneralStatistics
from pquantlib.math.statistics.statistics import Statistics
from pquantlib.methods.montecarlo.gaussian_sequence_generator import (
    make_pseudo_random_rsg,
)
from pquantlib.methods.montecarlo.monte_carlo_model import MonteCarloModel
from pquantlib.methods.montecarlo.path import Path
from pquantlib.methods.montecarlo.path_generator import PathGenerator
from pquantlib.methods.montecarlo.path_pricer import PathPricer
from pquantlib.processes.generalized_black_scholes_process import (
    GeneralizedBlackScholesProcess,
)
from pquantlib.processes.ornstein_uhlenbeck_process import OrnsteinUhlenbeckProcess
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.equity_fx.black_constant_vol import (
    BlackConstantVol,
)
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing import tolerance
from pquantlib.time.calendars.null_calendar import NullCalendar
from pquantlib.time.date import Date
from pquantlib.time.month import Month


class _TerminalCallPricer(PathPricer[Path]):
    def __init__(self, strike: float, discount: float) -> None:
        self._strike = strike
        self._discount = discount

    def __call__(self, path: Path) -> float:
        return self._discount * max(path.back() - self._strike, 0.0)


def _make_bsm() -> GeneralizedBlackScholesProcess:
    dc = Actual365Fixed()
    cal = NullCalendar()
    ref = Date.from_ymd(15, Month.May, 2026)
    spot = SimpleQuote(100.0)
    rf = FlatForward.from_rate(reference_date=ref, forward_rate=0.05, day_counter=dc)
    div = FlatForward.from_rate(reference_date=ref, forward_rate=0.0, day_counter=dc)
    vol = BlackConstantVol(
        reference_date=ref, calendar=cal, day_counter=dc, volatility=0.20
    )
    return GeneralizedBlackScholesProcess(
        x0=spot, dividend_ts=div, risk_free_ts=rf, black_vol_ts=vol
    )


def test_models_copy_initial_statistics_and_accumulate_independently() -> None:
    class ConstantPricer(PathPricer[Path]):
        def __call__(self, path: Path) -> float:
            return 2.0

    generator = PathGenerator(
        OrnsteinUhlenbeckProcess(speed=0.1, vol=0.2), 10.0, 12, make_pseudo_random_rsg(12, 42)
    )
    initial = Statistics()
    initial.add(10.0)
    active = MonteCarloModel[Path](generator, ConstantPricer(), initial, True)
    idle = MonteCarloModel[Path](generator, ConstantPricer(), initial, True)
    active.add_samples(2)

    accumulators = (initial, active.sample_accumulator(), idle.sample_accumulator())
    assert tuple(s.samples() for s in accumulators) == (1, 3, 1)
    for stats, mean in zip(accumulators, (10.0, 4.666666666666667, 10.0), strict=True):
        assert isinstance(stats, Statistics)
        tolerance.exact(stats.mean(), mean)


def test_mc_model_converges_to_analytic_european_call() -> None:
    """Run 10000 MC samples for a textbook BSM call and check vs analytic.

    Analytic: S=K=100, r=5%, q=0, sigma=20%, T=1 -> NPV ~= 10.45.
    """
    process = _make_bsm()
    gsg = make_pseudo_random_rsg(1, 42)
    pg = PathGenerator(process, length=1.0, time_steps=1, generator=gsg)
    discount = math.exp(-0.05 * 1.0)
    pricer = _TerminalCallPricer(strike=100.0, discount=discount)

    model = MonteCarloModel[Path](
        path_generator=pg,
        path_pricer=pricer,
        sample_accumulator=GeneralStatistics(),
        antithetic_variate=False,
    )
    model.add_samples(10000)
    stats = model.sample_accumulator()
    assert stats.samples() == 10000
    npv = stats.mean()
    err = stats.error_estimate()
    # From C++ with the same seed.
    tolerance.tight(npv, 10.347037622311388)
    tolerance.tight(err, 0.14503619093972872)
    assert abs(npv - 10.450583572185565) < err


def test_antithetic_reduces_error_vs_baseline() -> None:
    """Antithetic variate reduces standard error vs same-seed baseline."""
    process = _make_bsm()
    discount = math.exp(-0.05 * 1.0)

    # Baseline: no antithetic, 10000 samples.
    gsg1 = make_pseudo_random_rsg(1, 42)
    pg1 = PathGenerator(process, length=1.0, time_steps=1, generator=gsg1)
    baseline = MonteCarloModel[Path](
        path_generator=pg1,
        path_pricer=_TerminalCallPricer(100.0, discount),
        sample_accumulator=GeneralStatistics(),
        antithetic_variate=False,
    )
    baseline.add_samples(10000)
    stats1 = baseline.sample_accumulator()
    assert stats1.samples() == 10000

    # With antithetic, 5000 sample pairs (= 10000 effective draws).
    gsg2 = make_pseudo_random_rsg(1, 42)
    pg2 = PathGenerator(process, length=1.0, time_steps=1, generator=gsg2)
    antithetic = MonteCarloModel[Path](
        path_generator=pg2,
        path_pricer=_TerminalCallPricer(100.0, discount),
        sample_accumulator=GeneralStatistics(),
        antithetic_variate=True,
    )
    antithetic.add_samples(5000)
    stats2 = antithetic.sample_accumulator()
    assert stats2.samples() == 5000

    err_baseline = stats1.error_estimate()
    err_antithetic = stats2.error_estimate()
    # Antithetic should cut the error meaningfully (>20% reduction).
    assert err_antithetic < 0.8 * err_baseline


def test_control_variate_reduces_error() -> None:
    """A perfect control variate (the same pricer with known mean) cuts
    error to ~0 — exercises the CV codepath inside ``add_samples``.
    """
    process = _make_bsm()
    discount = math.exp(-0.05 * 1.0)
    main_pricer = _TerminalCallPricer(100.0, discount)
    cv_pricer = _TerminalCallPricer(100.0, discount)
    # CV value = sample mean — using a "perfect" CV (=pricer itself) should
    # give variance ~ 0 (every sample's price + (cv - cv) = price, but we
    # subtract its own value so the residual is 0 with deterministic mean).
    # Use a textbook 10.45 mean as the offset.
    gsg = make_pseudo_random_rsg(1, 42)
    pg = PathGenerator(process, length=1.0, time_steps=1, generator=gsg)
    model = MonteCarloModel[Path](
        path_generator=pg,
        path_pricer=main_pricer,
        sample_accumulator=GeneralStatistics(),
        antithetic_variate=False,
        cv_path_pricer=cv_pricer,
        cv_option_value=10.4506,
    )
    model.add_samples(1000)
    stats = model.sample_accumulator()
    assert stats.samples() == 1000
    # With cv = pricer itself, every per-sample contribution is exactly
    # cv_option_value = 10.4506 — N i.i.d. constant contributions whose
    # mean equals cv_option_value (modulo accumulator rounding).
    tolerance.tight(stats.mean(), 10.4506)
    # Variance of an exact-constant series is bounded by float roundoff.
    assert stats.variance() < 1e-20
