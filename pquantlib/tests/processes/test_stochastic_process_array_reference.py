"""Five correlated processes against C++, to the last digit.

Reference: migration-harness/cpp/probes/java/processes/stochastic_process_array_probe.cpp
"""

from __future__ import annotations

from typing import Any

import numpy as np

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.processes.black_scholes_merton_process import BlackScholesMertonProcess
from pquantlib.processes.stochastic_process_array import StochasticProcessArray
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.equity_fx.black_constant_vol import BlackConstantVol
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing import reference_reader
from pquantlib.time.calendars.null_calendar import NullCalendar
from pquantlib.time.date import Date
from pquantlib.time.month import Month

_CASE: dict[str, Any] = reference_reader.load("java/processes/stochastic/process/array")["cases"][0]


def _process() -> StochasticProcessArray:
    today = Date.from_ymd(16, Month.September, 2015)
    dc = Actual365Fixed()
    inputs = _CASE["inputs"]
    return StochasticProcessArray(
        [
            BlackScholesMertonProcess(
                x0=SimpleQuote(spot),
                dividend_ts=FlatForward.from_rate(today, q, dc),
                risk_free_ts=FlatForward.from_rate(today, inputs["r"], dc),
                black_vol_ts=BlackConstantVol(
                    reference_date=today, calendar=NullCalendar(), day_counter=dc, volatility=vol
                ),
            )
            for spot, q, vol in zip(inputs["spots"], inputs["q"], inputs["vols"], strict=True)
        ],
        inputs["correlation"],
    )


def test_steps_match_cpp() -> None:
    process = _process()
    grid = _CASE["inputs"]["grid"]
    x = process.initial_values()
    states: list[list[float]] = []
    for i, dw in enumerate(_CASE["inputs"]["dw"]):
        x = process.evolve(grid[i], x, grid[i + 1] - grid[i], np.array(dw))
        states.append(x.tolist())
    assert states == _CASE["expected"]["evolve"]


def test_covariance_and_correlation_match_cpp() -> None:
    process = _process()
    covariance = process.covariance(0.25, process.initial_values(), 0.5)
    assert covariance.tolist() == _CASE["expected"]["covariance"]
    assert process.correlation().tolist() == _CASE["expected"]["correlation"]
