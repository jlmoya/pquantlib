"""GlobalBootstrap with traits that have neither a guess for the whole curve nor transforms, against C++.

Reference: migration-harness/references/java/termstructures/credit/global/bootstrap.json
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.math.array import Array
from pquantlib.math.optimization.end_criteria import EndCriteria, Type
from pquantlib.math.optimization.levenberg_marquardt import LevenbergMarquardt
from pquantlib.math.optimization.optimization_method import OptimizationMethod
from pquantlib.math.optimization.problem import Problem
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.bootstrap_helper import BootstrapHelper
from pquantlib.termstructures.credit.default_probability_term_structure import DefaultProbabilityTermStructure
from pquantlib.termstructures.credit.piecewise_default_curve import PiecewiseDefaultCurve
from pquantlib.termstructures.credit.probability_traits import DefaultDensity, HazardRate, SurvivalProbability
from pquantlib.termstructures.global_bootstrap import GlobalBootstrap
from pquantlib.testing.reference_reader import load
from pquantlib.testing.tolerance import tight
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

_TODAY = Date.from_ymd(16, Month.September, 2015)
_ACCURACY = 1.0e-12
_TRAITS = {
    "hazard_rate": HazardRate,
    "survival_probability": SurvivalProbability,
    "default_density": DefaultDensity,
}


class _Recorder(OptimizationMethod):
    """Levenberg-Marquardt that keeps the point each minimization starts from."""

    def __init__(self) -> None:
        self.guesses: list[Array] = []
        self._lm = LevenbergMarquardt(_ACCURACY, _ACCURACY, _ACCURACY)

    def minimize(self, problem: Problem, end_criteria: EndCriteria) -> Type:
        self.guesses.append(np.array(problem.current_value))
        return self._lm.minimize(problem, end_criteria)


class _ProbabilityHelper(BootstrapHelper[DefaultProbabilityTermStructure]):
    """Quotes the probability of a default until its pillar."""

    def __init__(self, quote: SimpleQuote, pillar: Date) -> None:
        super().__init__(quote)
        self._earliest_date = _TODAY
        self._latest_date = self._latest_relevant_date = self._maturity_date = self._pillar_date = pillar

    def implied_quote(self) -> float:
        assert self._term_structure is not None
        return self._term_structure.default_probability(self.latest_date())


@pytest.mark.parametrize(
    "case", load("java/termstructures/credit/global/bootstrap")["cases"], ids=lambda c: c["name"]
)
def test_guess_and_solution(case: dict[str, Any]) -> None:
    ObservableSettings().evaluation_date = _TODAY
    inputs = case["inputs"]
    quotes = [SimpleQuote(p) for p in inputs["probabilities"]]
    helpers = [
        _ProbabilityHelper(q, _TODAY + Period(years, TimeUnit.Years))
        for q, years in zip(quotes, inputs["years"], strict=True)
    ]
    traits, recorder = _TRAITS[case["name"]], _Recorder()
    curve = PiecewiseDefaultCurve(
        traits, _TODAY, helpers, Actual365Fixed(), bootstrap=GlobalBootstrap(traits, _ACCURACY, recorder)
    )
    for step in case["expected"]:
        for q in quotes:
            q.set_value(q.value() + step["shift"])
        data = curve.data()
        assert len(recorder.guesses) == step["bootstraps"]
        for actual, expected in ((recorder.guesses[-1], step["guess"]), (data, step["data"])):
            for a, e in zip(actual, expected, strict=True):
                tight(float(a), e, reason=f"shift {step['shift']}")
