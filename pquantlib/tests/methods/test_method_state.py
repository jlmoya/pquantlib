"""State transferred or inspected by public methods of QuantLib v1.44.1."""

from __future__ import annotations

import numpy as np

from pquantlib.experimental.math.gaussian_copula_policy import GaussianCopulaPolicy
from pquantlib.experimental.math.levy_flight_distribution import LevyFlightDistribution
from pquantlib.experimental.math.std_random import StdMt19937
from pquantlib.experimental.math.t_copula_policy import TCopulaPolicy
from pquantlib.methods.finitedifferences.operators.fdm_linear_op_layout import FdmLinearOpIterator
from pquantlib.methods.finitedifferences.tridiagonal_operator import TridiagonalOperator
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.patterns.observer import Observable
from pquantlib.testing.reference_reader import load
from pquantlib.testing.tolerance import tight

_EXPECTED = {row["name"]: row["expected"] for row in load("java/methods/public/methods")["cases"]}


def test_iterator_swap() -> None:
    left = FdmLinearOpIterator((3, 4), (2, 1), 5)
    right = FdmLinearOpIterator((5, 3), (1, 2), 11)
    left.swap(right)
    assert [left.index, list(left.coordinates), right.index, list(right.coordinates)] == _EXPECTED["iterators"]


def test_tridiagonal_swap() -> None:
    small = TridiagonalOperator(low=np.array([1., 2.]), mid=np.array([3., 4., 5.]), high=np.array([6., 7.]))
    large = TridiagonalOperator.identity(4)
    small.swap(large)
    assert [small.apply_to(np.arange(2., 6.)).tolist(), large.apply_to(np.arange(6., 9.)).tolist()] == _EXPECTED[
        "tridiagonal"
    ]


def test_copula_traits() -> None:
    weights = [[0.3]]
    student = TCopulaPolicy(weights, [5, 7])
    traits = student.get_init_traits()
    traits.clear()
    assert [GaussianCopulaPolicy(weights).get_init_traits(), student.get_init_traits()] == _EXPECTED["copulas"]


def test_levy_parameters() -> None:
    engine = StdMt19937(42)
    dist = LevyFlightDistribution(1.5, 2.5)
    original = dist.param()
    dist.set_param(LevyFlightDistribution.Parameters(3.0, 4.5))
    draw = dist(engine, original)
    dist.reset()
    result = [draw, dist(engine), dist.param().xm, dist.param().alpha, dist.max()]
    for actual, expected in zip(result, _EXPECTED["levy"], strict=True):
        tight(actual, expected)


def test_running_updates() -> None:
    settings = ObservableSettings()
    states: list[bool] = []

    class Watch:
        def update(self) -> None:
            states.append(settings.running_deferred_updates)

    watch = Watch()
    subject = Observable()
    subject.register_with(watch)
    watch.update()
    settings.disable_updates(deferred=True)
    try:
        subject.notify_observers()
    finally:
        settings.enable_updates()
    subject.notify_observers()
    assert states == _EXPECTED["updates"]
