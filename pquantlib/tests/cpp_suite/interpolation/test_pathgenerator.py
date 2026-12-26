"""Paths of processes with one and with three assets against stored values.

# C++ parity: test-suite/pathgenerator.cpp (v1.44.1).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.math.randomnumbers.rng_traits import PseudoRandom
from pquantlib.methods.montecarlo.multi_path_generator import MultiPathGenerator
from pquantlib.methods.montecarlo.path_generator import PathGenerator
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.processes.black_scholes_merton_process import BlackScholesMertonProcess
from pquantlib.processes.geometric_brownian_motion_process import GeometricBrownianMotionProcess
from pquantlib.processes.ornstein_uhlenbeck_process import OrnsteinUhlenbeckProcess
from pquantlib.processes.square_root_process import SquareRootProcess
from pquantlib.processes.stochastic_process_1d import StochasticProcess1D
from pquantlib.processes.stochastic_process_array import StochasticProcessArray
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.time_grid import TimeGrid

from ..utilities import flat_rate, flat_vol

_SEED = 42
_LENGTH = 10.0
_TIME_STEPS = 12


def _black_scholes() -> BlackScholesMertonProcess:
    return BlackScholesMertonProcess(
        x0=SimpleQuote(100.0),
        dividend_ts=flat_rate(0.02, Actual360()),
        risk_free_ts=flat_rate(0.05, Actual360()),
        black_vol_ts=flat_vol(0.20, Actual360()),
    )


def _single(process: StochasticProcess1D, brownian_bridge: bool, expected: float, antithetic: float) -> list[str]:
    rsg = PseudoRandom.make_sequence_generator(_TIME_STEPS, _SEED)
    generator = PathGenerator(process, _LENGTH, _TIME_STEPS, rsg, brownian_bridge)
    for _ in range(100):
        generator.next()

    tag = f"{type(process).__name__}, {brownian_bridge=}"
    calculated = generator.next().value.back()
    failures: list[str] = []
    if not abs(calculated - expected) <= 2.0e-8:
        failures.append(f"{tag}: {calculated} instead of {expected}")
    calculated = generator.antithetic().value.back()
    if not abs(calculated - antithetic) <= 2.0e-7:
        failures.append(f"{tag}, antithetic sample: {calculated} instead of {antithetic}")
    return failures


def _multiple(
    process: StochasticProcess1D, correlation: np.ndarray, expected: Sequence[float], antithetic: Sequence[float]
) -> list[str]:
    assets = len(expected)
    array = StochasticProcessArray([process] * assets, correlation)
    rsg = PseudoRandom.make_sequence_generator(_TIME_STEPS * assets, _SEED)
    generator = MultiPathGenerator(array, TimeGrid.regular(_LENGTH, _TIME_STEPS), rsg, False)
    for _ in range(100):
        generator.next()

    failures: list[str] = []
    for tag, sample, references in (("sample", generator.next, expected), ("antithetic", generator.antithetic, antithetic)):
        calculated = [path.back() for path in sample().value]
        if not all(abs(a - b) <= 2.0e-7 for a, b in zip(calculated, references, strict=True)):
            failures.append(f"{type(process).__name__}, {tag}: {calculated} instead of {references}")
    return failures


def test_path_generator() -> None:
    ObservableSettings().evaluation_date = Date.from_ymd(26, Month.April, 2005)
    failures = _single(_black_scholes(), False, 26.13784357783, 467.2928561411)
    failures += _single(_black_scholes(), True, 60.28215549393, 202.6143139999)
    failures += _single(GeometricBrownianMotionProcess(100.0, 0.03, 0.20), False, 27.62223714065, 483.6026514084)
    failures += _single(OrnsteinUhlenbeckProcess(0.1, 0.20), False, -0.8372003433557, 0.8372003433557)
    failures += _single(SquareRootProcess(0.1, 0.1, 0.20, 10.0), False, 1.70608664108, 6.024200546031)
    assert not failures, "\n".join(failures)


def test_multi_path_generator() -> None:
    ObservableSettings().evaluation_date = Date.from_ymd(26, Month.April, 2005)
    correlation = np.array([[1.0, 0.9, 0.7], [0.9, 1.0, 0.4], [0.7, 0.4, 1.0]])
    failures = _multiple(
        _black_scholes(),
        correlation,
        (188.2235868185, 270.6713069569, 113.0431145652),
        (64.89105742957, 45.12494404804, 108.0475146914),
    )
    failures += _multiple(
        GeometricBrownianMotionProcess(100.0, 0.03, 0.20),
        correlation,
        (174.8266131680, 237.2692443633, 119.1168555440),
        (57.69082393020, 38.50016862915, 116.4056510107),
    )
    failures += _multiple(
        OrnsteinUhlenbeckProcess(0.1, 0.20),
        correlation,
        (0.2942058437284, 0.5525006418386, 0.02650931054575),
        (-0.2942058437284, -0.5525006418386, -0.02650931054575),
    )
    failures += _multiple(
        SquareRootProcess(0.1, 0.1, 0.20, 10.0),
        correlation,
        (4.279510844897, 4.943783503533, 3.590930385958),
        (2.763967737724, 2.226487196647, 3.503859264341),
    )
    assert not failures, "\n".join(failures)
