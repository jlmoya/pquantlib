"""Nodes and probabilities of the binomial trees, also for parameters that some trees refuse."""

from __future__ import annotations

import math
from typing import Any

import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.methods.lattices import binomial_tree
from pquantlib.methods.lattices.binomial_tree import BinomialTree
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.processes.black_scholes_merton_process import BlackScholesMertonProcess
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.equity_fx.black_constant_vol import BlackConstantVol
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing.reference_reader import load
from pquantlib.testing.tolerance import tight
from pquantlib.time.calendars.null_calendar import NullCalendar
from pquantlib.time.date import Date
from pquantlib.time.month import Month

_TODAY = Date.from_ymd(15, Month.June, 2026)


def _tree(inputs: dict[str, Any]) -> BinomialTree:
    dc = Actual365Fixed()
    process = BlackScholesMertonProcess(
        x0=SimpleQuote(100.0),
        dividend_ts=FlatForward.from_rate(reference_date=_TODAY, forward_rate=inputs["q"], day_counter=dc),
        risk_free_ts=FlatForward.from_rate(reference_date=_TODAY, forward_rate=inputs["r"], day_counter=dc),
        black_vol_ts=BlackConstantVol(
            reference_date=_TODAY, calendar=NullCalendar(), day_counter=dc, volatility=inputs["vol"]
        ),
    )
    return getattr(binomial_tree, inputs["tree"])(process, inputs["end"], inputs["steps"], inputs["strike"])


def _check(actual: float, expected: Any, what: str) -> None:
    if isinstance(expected, str):
        cpp = float(expected)
        assert math.isnan(actual) if math.isnan(cpp) else actual == cpp, f"{what}: {actual!r}, C++ {expected}"
    else:
        tight(actual, expected, reason=what)


def test_matches_cpp(subtests: pytest.Subtests) -> None:
    ObservableSettings().evaluation_date = _TODAY
    for case in load("java/methods/lattices/binomial/trees")["cases"]:
        with subtests.test(case["name"]):
            inputs, expected = case["inputs"], case["expected"]
            if "throws" in expected:
                with pytest.raises(LibraryException):
                    _tree(inputs)
                continue
            tree = _tree(inputs)
            _check(tree.probability(0, 0, 0), expected["down"], "down")
            _check(tree.probability(0, 0, 1), expected["up"], "up")
            nodes = [tree.underlying(i, j) for i in range(inputs["steps"] + 1) for j in range(tree.size(i))]
            assert len(nodes) == len(expected["nodes"])
            for actual, cpp in zip(nodes, expected["nodes"], strict=True):
                _check(actual, cpp, "node")
