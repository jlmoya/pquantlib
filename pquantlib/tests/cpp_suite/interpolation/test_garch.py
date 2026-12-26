"""Calibration of the GARCH(1,1) model and its volatilities.

# C++ parity: test-suite/garch.cpp (v1.44.1).
"""

from __future__ import annotations

import math

from pquantlib.math.distributions.inverse_cumulative_normal import InverseCumulativeNormal
from pquantlib.math.optimization.end_criteria import EndCriteria, Type
from pquantlib.math.optimization.levenberg_marquardt import LevenbergMarquardt
from pquantlib.math.optimization.optimization_method import OptimizationMethod
from pquantlib.math.optimization.problem import Problem
from pquantlib.math.randomnumbers.inverse_cumulative_rng import InverseCumulativeRng
from pquantlib.math.randomnumbers.mersenne_twister import MersenneTwisterUniformRng
from pquantlib.models.volatility.garch import Garch11, Garch11Mode
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.time_series import TimeSeries


class _DummyOptimizationMethod(OptimizationMethod):
    """Calculates the function at the initial guess only."""

    def minimize(self, problem: Problem, end_criteria: EndCriteria) -> Type:
        del end_criteria
        problem.set_function_value(problem.value(problem.current_value))
        return Type.None_


def test_calibration() -> None:
    series: TimeSeries[float] = TimeSeries()
    garch = Garch11(0.2, 0.3, 0.4)
    rng = InverseCumulativeRng(MersenneTwisterUniformRng(48), InverseCumulativeNormal())
    d = Date.from_ymd(7, Month.July, 1962)
    r = v = 0.0
    for _ in range(50000):
        v = garch.forecast(r, v)
        r = rng.next().value * math.sqrt(v)
        series[d] = r
        d += 1

    failures: list[str] = []

    def check(tag: str, model: Garch11, *expected: float) -> None:
        """Alpha, beta, omega and the logarithm of the likelihood."""
        calculated = (model.alpha(), model.beta(), model.omega(), model.log_likelihood())
        if not all(abs(a - b) <= 1.0e-6 for a, b in zip(calculated, expected, strict=True)):
            failures.append(f"{tag}: {calculated} instead of {expected}")

    calibrated = (0.207592, 0.281979, 0.204647, -0.0217413)
    check("default calibration", Garch11(series), *calibrated)

    dummy = _DummyOptimizationMethod()
    few_steps = EndCriteria(3, 2, 0.0, 0.0, 0.0)
    for mode, guess in (
        (Garch11Mode.MomentMatchingGuess, (0.265749, 0.156956, 0.230964, -0.0227179)),
        (Garch11Mode.GammaGuess, (0.269896, 0.211373, 0.207534, -0.022798)),
    ):
        model = Garch11(series, mode)
        model.calibrate(series, dummy, few_steps)
        check(f"{mode.name} without optimization", model, *guess)
        model.calibrate(series)
        check(f"{mode.name} with optimization", model, *calibrated)

    model = Garch11(series, Garch11Mode.DoubleOptimization)
    model.calibrate(series)
    check("double optimization", model, *calibrated)

    # an optimization with gradients, which usually gives worse results than the simplex method
    model.calibrate(series, LevenbergMarquardt(), EndCriteria(100000, 500, 1e-8, 1e-8, 1e-8))
    check("Levenberg-Marquardt", model, 0.265196, 0.277364, 0.678812, -0.216313)
    assert not failures, "\n".join(failures)


def test_calculation() -> None:
    first = Date.from_ymd(7, Month.July, 1962)
    series = TimeSeries[float].from_first_date(first, [0.1] * 10)
    expected = (
        *(0.452769, 0.513323, 0.530141, 0.5350841, 0.536558),
        *(0.536999, 0.537132, 0.537171, 0.537183, 0.537187),
    )
    failures: list[str] = []
    for date, volatility in Garch11(0.2, 0.3, 0.4).calculate(series).items():
        serial_number = date.serial_number()
        if not 22835 <= serial_number <= 22844:
            failures.append(f"date {serial_number} is not between 22835 and 22844")
        elif not abs(volatility - expected[serial_number - 22835]) <= 1.0e-6:
            failures.append(f"at {serial_number}: {volatility} instead of {expected[serial_number - 22835]}")
    assert not failures, "\n".join(failures)
