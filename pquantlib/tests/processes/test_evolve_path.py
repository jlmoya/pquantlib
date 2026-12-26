"""A path that a process gives at once is the one of ``evolve`` for each step, to the last digit."""

from __future__ import annotations

import numpy as np
import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.experimental.processes.extended_black_scholes_process import ExtendedBlackScholesMertonProcess
from pquantlib.math.randomnumbers.sobol_brownian_bridge_rsg import SobolBrownianBridgeRsg
from pquantlib.methods.montecarlo.gaussian_sequence_generator import SequenceSample
from pquantlib.methods.montecarlo.multi_path_generator import MultiPathGenerator
from pquantlib.methods.montecarlo.path_generator import PathGenerator
from pquantlib.processes.bates_process import BatesProcess
from pquantlib.processes.black_scholes_merton_process import BlackScholesMertonProcess
from pquantlib.processes.generalized_black_scholes_process import GeneralizedBlackScholesProcess
from pquantlib.processes.heston_process import Discretization, HestonProcess
from pquantlib.processes.heston_slv_process import HestonSLVProcess
from pquantlib.processes.hull_white_forward_process import HullWhiteForwardProcess
from pquantlib.processes.hybrid_heston_hull_white_process import Discretization as HybridDiscretization
from pquantlib.processes.hybrid_heston_hull_white_process import HybridHestonHullWhiteProcess
from pquantlib.processes.ornstein_uhlenbeck_process import OrnsteinUhlenbeckProcess
from pquantlib.processes.stochastic_process_array import StochasticProcessArray
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.equity_fx.black_constant_vol import BlackConstantVol
from pquantlib.termstructures.volatility.equity_fx.black_variance_curve import BlackVarianceCurve
from pquantlib.termstructures.volatility.equity_fx.black_variance_surface import BlackVarianceSurface
from pquantlib.termstructures.volatility.equity_fx.fixed_local_vol_surface import FixedLocalVolSurface
from pquantlib.termstructures.volatility.equity_fx.local_constant_vol import LocalConstantVol
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.termstructures.yield_.interpolated_zero_curve import InterpolatedZeroCurve
from pquantlib.time.calendars.null_calendar import NullCalendar
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.time_grid import TimeGrid

_TODAY = Date.from_ymd(16, Month.September, 2015)
_DC = Actual365Fixed()
_GRID = TimeGrid.with_mandatory_and_steps([0.3, 1.1, 2.0], 25)


class _Numbers:
    """The same draws for every path."""

    def __init__(self, dimension: int) -> None:
        self._sample = SequenceSample(value=np.random.default_rng(5).standard_normal(dimension), weight=1.0)

    def dimension(self) -> int:
        return len(self._sample.value)

    def next_sequence(self) -> SequenceSample:
        return self._sample

    def last_sequence(self) -> SequenceSample:
        return self._sample


def _zero_curve() -> InterpolatedZeroCurve:
    dates = [_TODAY, _TODAY + 100, _TODAY + 400, _TODAY + 800]
    return InterpolatedZeroCurve(dates, [0.01, 0.02, 0.015, 0.04], _DC)


def _variance_curve() -> BlackVarianceCurve:
    return BlackVarianceCurve(
        reference_date=_TODAY,
        dates=[_TODAY + 90, _TODAY + 365, _TODAY + 800],
        black_vol_curve=[0.2, 0.25, 0.23],
        day_counter=_DC,
    )


def _process(spot: SimpleQuote, vol: SimpleQuote | None = None) -> BlackScholesMertonProcess:
    return BlackScholesMertonProcess(
        x0=spot,
        dividend_ts=FlatForward.from_rate(_TODAY, 0.03, _DC),
        risk_free_ts=_zero_curve(),
        black_vol_ts=_variance_curve()
        if vol is None
        else BlackConstantVol(reference_date=_TODAY, calendar=NullCalendar(), day_counter=_DC, volatility=vol),
    )


def _steps(process: GeneralizedBlackScholesProcess, dw: np.ndarray) -> list[float]:
    values = [process.x0()]
    for i in range(len(_GRID) - 1):
        values.append(process.evolve_1d(_GRID[i], values[-1], _GRID.dt(i), float(dw[i])))
    return values


def test_one_asset_is_the_same_as_step_by_step() -> None:
    numbers = _Numbers(len(_GRID) - 1)
    dw = numbers.next_sequence().value
    spot, vol = SimpleQuote(100.0), SimpleQuote(0.2)
    for process in (_process(spot), _process(spot, vol)):
        generator = PathGenerator.with_time_grid(process, _GRID, numbers)
        assert process.evolve_path(_GRID, dw) is not None
        assert generator.next().value.values.tolist() == _steps(process, dw)
        assert generator.antithetic().value.values.tolist() == _steps(process, -dw)
        spot.set_value(90.0)
        vol.set_value(0.35)
        assert generator.next().value.values.tolist() == _steps(process, dw)


def test_several_assets_are_the_same_as_step_by_step() -> None:
    correlation = [[1.0, 0.4, 0.1, 0.2], [0.4, 1.0, 0.3, 0.25], [0.1, 0.3, 1.0, 0.5], [0.2, 0.25, 0.5, 1.0]]
    process = StochasticProcessArray(
        [_process(SimpleQuote(80.0 + 10 * i), None if i % 2 else SimpleQuote(0.1 * (i + 1))) for i in range(4)],
        correlation,
    )
    numbers = _Numbers(4 * (len(_GRID) - 1))
    generator = MultiPathGenerator(process, _GRID, numbers)
    for sign, sample in ((1.0, generator.next), (-1.0, generator.antithetic)):
        multi_path = sample().value
        dw = sign * numbers.next_sequence().value
        x = process.initial_values()
        states = [x]
        for i in range(len(_GRID) - 1):
            x = process.evolve(_GRID[i], x, _GRID.dt(i), dw[4 * i : 4 * i + 4])
            states.append(x)
        assert [multi_path[j].values.tolist() for j in range(4)] == np.array(states).T.tolist()


def test_steps_that_depend_on_the_underlying_are_taken_one_by_one() -> None:
    dw = _Numbers(len(_GRID) - 1).next_sequence().value
    spot = SimpleQuote(100.0)
    flat = FlatForward.from_rate(_TODAY, 0.03, _DC)
    surface = BlackVarianceSurface(
        reference_date=_TODAY,
        calendar=NullCalendar(),
        dates=[_TODAY + 90, _TODAY + 800],
        strikes=[80.0, 100.0, 120.0],
        black_vol_matrix=np.array([[0.22, 0.23], [0.20, 0.21], [0.19, 0.20]]),
        day_counter=_DC,
    )
    constant = LocalConstantVol(reference_date=_TODAY, volatility=0.2, day_counter=_DC)
    curve = _variance_curve()
    processes = [
        GeneralizedBlackScholesProcess(x0=spot, dividend_ts=flat, risk_free_ts=flat, black_vol_ts=surface),
        GeneralizedBlackScholesProcess(
            x0=spot, dividend_ts=flat, risk_free_ts=flat, black_vol_ts=curve, local_vol_ts=constant
        ),
        GeneralizedBlackScholesProcess(
            x0=spot, dividend_ts=flat, risk_free_ts=flat, black_vol_ts=curve, force_discretization=True
        ),
        ExtendedBlackScholesMertonProcess(x0=spot, dividend_ts=flat, risk_free_ts=flat, black_vol_ts=curve),
    ]
    for process in processes:
        assert process.evolve_path(_GRID, dw) is None
        array = StochasticProcessArray([process], [[1.0]])
        assert array.evolve_path(_GRID, dw) is None


def _heston(spot: SimpleQuote, scheme: Discretization, sigma: float) -> HestonProcess:
    return HestonProcess(
        risk_free_rate=_zero_curve(),
        dividend_yield=FlatForward.from_rate(_TODAY, 0.03, _DC),
        s0=spot,
        v0=0.04,
        kappa=1.2,
        theta=0.05,
        sigma=sigma,
        rho=-0.6,
        discretization=scheme,
    )


# with the high volatility of the variance both branches of the schemes are taken
@pytest.mark.parametrize("sigma", [0.2, 1.5])
@pytest.mark.parametrize(
    "scheme", [Discretization.QuadraticExponential, Discretization.QuadraticExponentialMartingale]
)
def test_spot_and_variance_are_the_same_as_step_by_step(scheme: Discretization, sigma: float) -> None:
    spot = SimpleQuote(100.0)
    process = _heston(spot, scheme, sigma)
    dw = _Numbers(2 * (len(_GRID) - 1)).next_sequence().value
    for s0 in (100.0, 90.0):
        spot.set_value(s0)
        x = process.initial_values()
        states = [x]
        for i in range(len(_GRID) - 1):
            x = process.evolve(_GRID[i], x, _GRID.dt(i), dw[2 * i : 2 * i + 2])
            states.append(x)
        path = process.evolve_path(_GRID, dw)
        assert path is not None
        assert path.tolist() == np.array(states).T.tolist()


def test_other_schemes_and_jumps_are_taken_one_by_one() -> None:
    dw = _Numbers(4 * (len(_GRID) - 1)).next_sequence().value
    spot = SimpleQuote(100.0)
    assert _heston(spot, Discretization.FullTruncation, 0.2).evolve_path(_GRID, dw) is None
    curve = FlatForward.from_rate(_TODAY, 0.03, _DC)
    bates = BatesProcess(
        risk_free_rate=curve,
        dividend_yield=curve,
        s0=spot,
        v0=0.04,
        kappa=1.2,
        theta=0.05,
        sigma=0.2,
        rho=-0.6,
        lambda_=0.1,
        nu=-0.1,
        delta=0.2,
        discretization=Discretization.QuadraticExponential,
    )
    assert bates.evolve_path(_GRID, dw) is None


def test_ornstein_uhlenbeck_paths_with_a_sobol_bridge_are_the_same_as_step_by_step() -> None:
    process = OrnsteinUhlenbeckProcess(-0.8, 0.15, 100.0, 90.0)
    numbers = SobolBrownianBridgeRsg(1, len(_GRID) - 1)
    generator = PathGenerator.with_time_grid(process, _GRID, numbers)
    for _ in range(3):
        dw = numbers.next_sequence()
        for sign, sample in ((1.0, generator.next), (-1.0, generator.antithetic)):
            values = [process.x0()]
            for i in range(len(_GRID) - 1):
                values.append(process.evolve_1d(_GRID[i], values[-1], _GRID.dt(i), sign * float(dw[i])))
            assert sample().value.values.tolist() == values


@pytest.mark.parametrize("scheme", HybridDiscretization)
def test_hybrid_paths_with_a_sobol_bridge_are_the_same_as_step_by_step(scheme: HybridDiscretization) -> None:
    hull_white = HullWhiteForwardProcess(_zero_curve(), 0.05, 0.02)
    hull_white.set_forward_measure_time(2.0)
    heston = _heston(SimpleQuote(100.0), Discretization.QuadraticExponentialMartingale, 1.5)
    process = HybridHestonHullWhiteProcess(heston, hull_white, -0.4, scheme)
    numbers = SobolBrownianBridgeRsg(3, len(_GRID) - 1)
    generator = MultiPathGenerator(process, _GRID, numbers)
    for _ in range(3):
        dw = numbers.next_sequence().reshape(-1, 3)
        for sign, sample in ((1.0, generator.next), (-1.0, generator.antithetic)):
            x = process.initial_values()
            states = [x]
            for i in range(len(_GRID) - 1):
                x = process.evolve(_GRID[i], x, _GRID.dt(i), sign * dw[i])
                states.append(x)
            multi_path = sample().value
            assert [multi_path[j].values.tolist() for j in range(3)] == np.array(states).T.tolist()


@pytest.mark.parametrize("sigma", [0.3, 1.8])
def test_slv_paths_are_the_same_as_step_by_step(sigma: float) -> None:
    leverage = FixedLocalVolSurface(
        reference_date=_TODAY,
        times=[0.0, 0.5, 1.5],
        strikes=[80.0, 100.0, 130.0],
        local_vol_matrix=np.array([[1.4, 1.3, 1.1], [1.0, 1.1, 0.9], [0.7, 0.8, 0.9]]),
        day_counter=_DC,
    )
    process = HestonSLVProcess(_heston(SimpleQuote(100.0), Discretization.QuadraticExponential, sigma), leverage, 0.8)
    numbers = SobolBrownianBridgeRsg(2, len(_GRID) - 1)
    generator = MultiPathGenerator(process, _GRID, numbers)
    for _ in range(20):
        dw = numbers.next_sequence().reshape(-1, 2)
        x = process.initial_values()
        states = [x]
        for i in range(len(_GRID) - 1):
            x = process.evolve(_GRID[i], x, _GRID.dt(i), dw[i])
            states.append(x)
        multi_path = generator.next().value
        assert [multi_path[j].values.tolist() for j in range(2)] == np.array(states).T.tolist()
