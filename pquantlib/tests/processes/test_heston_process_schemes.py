"""Drift, diffusion and one step of HestonProcess for its nine schemes against C++.

Reference: migration-harness/references/java/processes/heston/process.json
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.processes.heston_process import Discretization, HestonProcess
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.yield_.interpolated_zero_curve import InterpolatedZeroCurve
from pquantlib.testing import reference_reader, tolerance
from pquantlib.time.date import Date
from pquantlib.time.month import Month

_TODAY = Date.from_ymd(15, Month.January, 2026)
_DATES = [_TODAY, _TODAY + 365, _TODAY + 1095]


_CASES = reference_reader.load("java/processes/heston/process")["cases"]


def _process(scheme: str) -> HestonProcess:
    return HestonProcess(
        risk_free_rate=InterpolatedZeroCurve(_DATES, [0.02, 0.04, 0.05], Actual365Fixed()),
        dividend_yield=InterpolatedZeroCurve(_DATES, [0.01, 0.02, 0.01], Actual365Fixed()),
        s0=SimpleQuote(100.0),
        v0=0.04,
        kappa=1.2,
        theta=0.05,
        sigma=0.3,
        rho=-0.6,
        discretization=Discretization[scheme],
    )


@pytest.mark.parametrize(
    "case", [c for c in _CASES if c["name"] in Discretization.__members__], ids=lambda c: c["name"]
)
def test_drift_diffusion_and_steps_match_cpp(case: dict[str, Any]) -> None:
    ObservableSettings().evaluation_date = _TODAY
    process = _process(case["name"])
    assert process.factors() == case["inputs"]["factors"]

    draws = ((0.3, -0.8, 0.4), (-1.2, 1.5, -0.7), (0.9, -2.2, 1.3))
    for variance, expected in zip(case["inputs"]["variances"], case["expected"], strict=True):
        x = np.array([95.0, variance])
        actual = [*process.drift(0.3, x), *process.diffusion(0.3, x).ravel()]
        wanted = [*expected["drift"], *expected["diffusion"]]
        for dw, step in zip(draws, expected["steps"], strict=True):
            actual += [*process.evolve(0.3, x, 0.25, np.array(dw[: process.factors()]))]
            wanted += step
        for a, e in zip(actual, wanted, strict=True):
            tolerance.tight(a, e)


@pytest.mark.parametrize("scheme", Discretization.__members__)
def test_nothing_after_the_end_of_the_curves(scheme: str) -> None:
    expected = next(c for c in _CASES if c["name"] == "after the end of the curves")["expected"][scheme]
    assert expected == {"drift": True, "step": True}
    process = _process(scheme)
    x, dw = np.array([95.0, 0.04]), np.array([0.3, -0.8, 0.4][: process.factors()])
    with pytest.raises(LibraryException, match="is past max curve time"):
        process.drift(3.1, x)
    with pytest.raises(LibraryException, match="is past max curve time"):
        process.evolve(2.9, x, 0.25, dw)
