"""The two-factor process that is fitted to a curve: its shift, its short rate and its simulation.

# C++ parity: test-suite/g2process.cpp (v1.44.1).
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.math.randomnumbers.rng_traits import PseudoRandom
from pquantlib.methods.montecarlo.multi_path_generator import MultiPathGenerator
from pquantlib.models.shortrate.twofactor.g2 import G2
from pquantlib.processes.g2_forward_process import G2ForwardProcess
from pquantlib.processes.g2_process import G2Process
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.compounding import Compounding
from pquantlib.time.frequency import Frequency
from pquantlib.time.time_grid import TimeGrid


def _reference_phi(
    curve: FlatForward, t: float, a: float, sigma: float, b: float, eta: float, rho: float
) -> float:
    """The offset of G2++, written out once more."""
    forward = curve.forward_rate(t, t, Compounding.Continuous, Frequency.NoFrequency).rate()
    temp1 = sigma * (1.0 - math.exp(-a * t)) / a
    temp2 = eta * (1.0 - math.exp(-b * t)) / b
    return 0.5 * temp1 * temp1 + 0.5 * temp2 * temp2 + rho * temp1 * temp2 + forward


def _flat_curve(rate: float | SimpleQuote) -> FlatForward:
    quote = rate if isinstance(rate, SimpleQuote) else SimpleQuote(rate)
    return FlatForward(None, quote, Actual365Fixed(), settlement_days=0, calendar=TARGET())


def test_g2_process_drift_includes_term_structure() -> None:
    a, sigma, b, eta, rho = 0.1, 0.01, 0.2, 0.013, -0.5
    param_only = G2Process(a, sigma, b, eta, rho)
    with_curve = G2Process(a, sigma, b, eta, rho, _flat_curve(0.04))
    t = 1.5
    z = np.array([0.002, -0.003])

    d1 = param_only.drift(t, z)
    d2 = with_curve.drift(t, z)
    assert abs(d1[1] - d2[1]) <= 1e-12

    # the same numerical derivative as in the process
    h = 1.0e-4
    phi_t = with_curve.phi(t)
    phi_th = with_curve.phi(t + h)
    expected = a * phi_t + (phi_th - phi_t) / h
    assert abs(d2[0] - d1[0] - expected) <= 1e-10

    assert np.abs(param_only.diffusion(t, z) - with_curve.diffusion(t, z)).max() <= 1e-14


def test_g2_process_phi_and_short_rate() -> None:
    a, sigma, b, eta, rho = 0.1, 0.01, 0.2, 0.013, -0.5
    curve = _flat_curve(0.03)
    process = G2Process(a, sigma, b, eta, rho, curve)
    tolerance = 1e-12
    for t in (0.25, 1.0, 5.0, 10.0):
        assert abs(process.phi(t) - _reference_phi(curve, t, a, sigma, b, eta, rho)) <= tolerance, t

    # the offset is a part of the first component already
    for z1 in (-0.01, 0.0, 0.005):
        for z2 in (-0.002, 0.0, 0.004):
            assert abs(process.short_rate(1.0, z1, z2) - (z1 + z2)) <= tolerance, (z1, z2)

    initial = process.initial_values()
    r0 = _reference_phi(curve, 0.0, a, sigma, b, eta, rho)
    assert abs(initial[0] + initial[1] - r0) <= 1e-12
    assert abs(process.x0() - r0) <= 1e-12
    assert abs(process.y0()) <= 1e-14


def test_g2_process_phi_matches_g2_model() -> None:
    a, sigma, b, eta, rho = 0.12, 0.011, 0.17, 0.009, -0.3
    curve = _flat_curve(0.025)
    process = G2Process(a, sigma, b, eta, rho, curve)
    dynamics = G2(curve, a, sigma, b, eta, rho).dynamics()
    for t in (0.1, 0.5, 2.0, 7.5, 20.0):
        assert abs(process.phi(t) - dynamics.short_rate(t, 0.0, 0.0)) <= 1e-12, t


def test_g2_process_expectation_consistent_with_curve() -> None:
    process = G2Process(0.1, 0.01, 0.2, 0.013, -0.4, _flat_curve(0.035))
    initial = process.initial_values()
    for t in (0.1, 0.5, 2.0, 5.0, 10.0):
        expectation = process.expectation(0.0, initial, t)
        assert abs(expectation[0] + expectation[1] - process.phi(t)) <= 1e-12, t


def test_g2_process_phi_requires_term_structure() -> None:
    process = G2Process(0.1, 0.01, 0.2, 0.013, -0.5)
    assert process.term_structure() is None
    with pytest.raises(LibraryException):
        process.phi(1.0)

    process.short_rate(1.0, 0.01, 0.01)
    assert abs(process.short_rate(1.0, 0.01, 0.02) - 0.03) <= 1e-14

    initial = process.initial_values()
    assert abs(initial[0]) <= 1e-14
    assert abs(initial[1]) <= 1e-14


def test_g2_process_observes_term_structure() -> None:
    rate = SimpleQuote(0.02)
    process = G2Process(0.1, 0.01, 0.2, 0.013, -0.5, _flat_curve(rate))
    t = 2.0
    before = process.phi(t)
    rate.set_value(0.05)
    assert abs(process.phi(t) - before - 0.03) <= 1e-10


def test_g2_process_path_generator_matches_curve() -> None:
    process = G2Process(0.1, 0.01, 0.2, 0.013, -0.3, _flat_curve(0.03))
    steps, paths = 50, 20000
    grid = TimeGrid.regular(5.0, steps)
    generator = MultiPathGenerator(
        process, grid, PseudoRandom.make_sequence_generator(process.factors() * steps, 42), False
    )
    total = np.zeros(steps + 1)
    for _ in range(paths):
        path = generator.next().value
        total += path[0].values + path[1].values

    # the standard error is well below the limit
    failures: list[str] = []
    for i in range(steps + 1):
        mean, expected = total[i] / paths, process.phi(grid[i])
        if not abs(mean - expected) <= 5e-4:
            failures.append(f"t {grid[i]}: mean {mean} instead of {expected}")
    assert not failures, "\n".join(failures)


def test_g2_forward_process_phi_and_short_rate() -> None:
    a, sigma, b, eta, rho = 0.1, 0.01, 0.2, 0.013, -0.5
    curve = _flat_curve(0.035)
    forward = G2ForwardProcess(a, sigma, b, eta, rho, curve)
    tolerance = 1e-12
    for t in (0.25, 1.0, 5.0):
        assert abs(forward.phi(t) - _reference_phi(curve, t, a, sigma, b, eta, rho)) <= tolerance, t
        assert abs(forward.short_rate(t, 0.002, -0.001) - 0.001) <= tolerance, t

    param_only = G2ForwardProcess(a, sigma, b, eta, rho)
    assert param_only.term_structure() is None
    with pytest.raises(LibraryException):
        param_only.phi(1.0)
    param_only.short_rate(1.0, 0.01, 0.01)
