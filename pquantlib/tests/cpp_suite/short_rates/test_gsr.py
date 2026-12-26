"""The process of the GSR model against the Hull-White process, and its paths.

# C++ parity: test-suite/gsr.cpp (v1.44.1).

The other cases of that file are in ``tests/models/shortrate/onefactor/test_gsr_swaptions.py``.
"""

from __future__ import annotations

import math

import numpy as np

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.math.randomnumbers.rng_traits import PseudoRandom
from pquantlib.methods.montecarlo.path_generator import PathGenerator
from pquantlib.models.shortrate.onefactor.gsr import Gsr
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.processes.gsr_process import GsrProcess
from pquantlib.processes.hull_white_forward_process import HullWhiteForwardProcess
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit


def test_gsr_process() -> None:
    """With and without steps of the constant reversion and volatility, for three forward measures."""
    tolerance = 1e-8
    reversion, volatility = 0.01, 0.01
    reference = ObservableSettings().evaluation_date_or_today()
    curve = FlatForward.from_rate(None, 0.0, Actual365Fixed(), settlement_days=0, calendar=TARGET())
    steps = [reference + Period(6 * i, TimeUnit.Months) for i in range(1, 60)]
    n = len(steps) + 1

    failures: list[str] = []
    horizon = 10.0
    while horizon <= 30.0:
        processes = {
            "no steps": Gsr(curve, [], [volatility], [reversion], horizon).state_process(),
            "steps": Gsr(curve, steps, [volatility] * n, [reversion] * n, horizon).state_process(),
        }
        hull_white = HullWhiteForwardProcess(curve, reversion, volatility)
        hull_white.set_forward_measure_time(horizon)

        t = 0.5
        while t <= horizon - 0.1:
            w = 0.0
            while True:
                x = -0.1
                while x <= 0.1:
                    expectation = hull_white.expectation_1d(w, x, t - w)
                    variance = hull_white.variance_1d(w, x, t - w)
                    for name, process in processes.items():
                        for quantity, expected, calculated in (
                            ("expectation", expectation, process.expectation_1d(w, x, t - w)),
                            ("variance", variance, process.variance_1d(w, x, t - w)),
                        ):
                            if not abs(expected - calculated) <= tolerance:
                                failures.append(
                                    f"{quantity} of x({t}) given x({w}) = {x}, T {horizon}, {name}: "
                                    f"{calculated} instead of {expected}"
                                )
                    x += 0.01
                w += t / 5.0
                if not w <= t - 0.1:
                    break
            t += horizon / 20.0
        horizon += 10.0
    assert not failures, "\n".join(failures[:20])

    varying = GsrProcess(np.array([1.0, 2.0]), np.array([0.2, 0.3, 0.4]), np.array([0.50, 0.80, 1.30]))
    varying.set_forward_measure_time(10.0)


def test_gsr_process_with_path_generator() -> None:
    """The process keeps its own copy of the arrays."""
    steps, length = 4, 2.0
    times, volatilities, reversions = np.full(1, 1.0), np.full(2, 0.005), np.full(1, 0.03)
    process = GsrProcess(times, volatilities, reversions)
    for array in (times, volatilities, reversions):
        array.fill(math.nan)
    generator = PathGenerator(process, length, steps, PseudoRandom.make_sequence_generator(steps, 42), False)

    path = generator.next().value
    assert path.length() == steps + 1
    assert path.front() == 0.0
    assert all(math.isfinite(path[i]) for i in range(path.length()))
    for n in range(10):
        path = generator.next().value
        assert all(math.isfinite(path[i]) for i in range(path.length())), n
