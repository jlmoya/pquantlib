"""The Heston process keeps the forward rates of its steps only as long as its curves do not change."""

from __future__ import annotations

import numpy as np
import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.math import ieee
from pquantlib.processes.heston_process import Discretization, HestonProcess
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing.tolerance import tight
from pquantlib.time.date import Date
from pquantlib.time.month import Month


@pytest.mark.parametrize(
    "scheme", [Discretization.FullTruncation, Discretization.QuadraticExponentialMartingale]
)
def test_a_step_follows_the_curves(scheme: Discretization) -> None:
    today = Date.from_ymd(16, Month.September, 2015)
    r, q = SimpleQuote(0.05), SimpleQuote(0.02)
    dc = Actual365Fixed()
    process = HestonProcess(
        risk_free_rate=FlatForward(reference_date=today, forward=r, day_counter=dc),
        dividend_yield=FlatForward(reference_date=today, forward=q, day_counter=dc),
        s0=SimpleQuote(100.0),
        v0=0.04,
        kappa=1.2,
        theta=0.05,
        sigma=0.3,
        rho=-0.6,
        discretization=scheme,
    )
    x0, dw = np.array([100.0, 0.04]), np.array([0.3, -0.2])
    first = process.evolve(0.5, x0, 0.25, dw)
    r.set_value(0.09)
    second = process.evolve(0.5, x0, 0.25, dw)
    q.set_value(0.0)
    third = process.evolve(0.5, x0, 0.25, dw)
    assert first[1] == second[1] == third[1]
    tight(second[0], first[0] * ieee.exp(0.04 * 0.25))
    tight(third[0], second[0] * ieee.exp(0.02 * 0.25))
