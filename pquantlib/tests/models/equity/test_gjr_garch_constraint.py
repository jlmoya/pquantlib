"""The constraint of a GJR-GARCH model, and a calibration that draws its candidates between the bounds, against C++.

Reference: ``migration-harness/cpp/probes/java/models/equity/gjr_garch_constraint_probe.cpp``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.math.optimization.differential_evolution import Configuration, DifferentialEvolution, Strategy
from pquantlib.math.optimization.end_criteria import EndCriteria
from pquantlib.models.calibration_helper import CalibrationHelper
from pquantlib.models.equity.gjr_garch_model import GJRGARCHModel
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.processes.gjr_garch_process import GJRGARCHProcess
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing.reference_reader import load
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from tests.outcomes import check

_CASES: dict[str, dict[str, Any]] = {c["name"]: c for c in load("java/models/equity/gjr/garch/constraint")["cases"]}
_TODAY = Date.from_ymd(16, Month.September, 2015)


def _model() -> GJRGARCHModel:
    ObservableSettings().evaluation_date = _TODAY
    dc = Actual365Fixed()
    return GJRGARCHModel(
        GJRGARCHProcess(
            risk_free_rate=FlatForward.from_rate(_TODAY, 0.05, dc),
            dividend_yield=FlatForward.from_rate(_TODAY, 0.02, dc),
            s0=SimpleQuote(100.0), v0=0.04 / 365.0, omega=2.0e-6, alpha=0.024, beta=0.93, gamma=0.059, lambda_=0.1,
        )
    )  # fmt: skip


class _Distance(CalibrationHelper):
    def __init__(self, model: GJRGARCHModel, i: int, target: float) -> None:
        self._model, self._i, self._target = model, i, target

    def calibration_error(self) -> float:
        return float(self._model.params()[self._i]) - self._target


@pytest.mark.parametrize("name", [name for name in _CASES if name.startswith("constraint")])
def test_constraint(name: str) -> None:
    params = np.array(_CASES[name]["inputs"]["params"])
    constraint = _model().constraint
    actual = {
        "test": constraint.test(params),
        "upper": constraint.upper_bound(params),
        "lower": constraint.lower_bound(params),
    }
    check(actual, _CASES[name]["expected"], name)


def test_calibration_between_the_bounds() -> None:
    model = _model()
    helpers = [_Distance(model, 1, 0.3), _Distance(model, 2, 0.6), _Distance(model, 3, -0.8)]
    configuration = (
        Configuration()
        .with_bounds(True)
        .with_crossover_probability(0.35)
        .with_population_members(20)
        .with_stepsize_weight(0.7)
        .with_strategy(Strategy.BestMemberWithJitter)
        .with_seed(42)
    )
    end = EndCriteria(30, 10, 1.0e-8, 1.0e-8, 1.0e-8)
    model.calibrate(
        helpers, DifferentialEvolution(configuration), end, fix_parameters=[True, False, False, False, True, True]
    )
    check({"params": model.params(), "end": int(model.end_criteria)}, _CASES["calibration"]["expected"], "calibration")
