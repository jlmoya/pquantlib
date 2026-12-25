"""``BinomialDoubleBarrierEngine`` with every tree, both discretizations, and all barriers and exercises against C++.

Reference: ``migration-harness/cpp/probes/java/experimental/barrieroption/binomial_double_barrier_probe.cpp``.
"""

from __future__ import annotations

import math
from typing import Any

import pytest

from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.exercise import AmericanExercise, BermudanExercise, EuropeanExercise, Exercise
from pquantlib.experimental.barrieroption.binomial_double_barrier_engine import BinomialDoubleBarrierEngine
from pquantlib.experimental.barrieroption.discretized_double_barrier_option import (
    DiscretizedDermanKaniDoubleBarrierOption,
    DiscretizedDoubleBarrierOption,
)
from pquantlib.experimental.lattices.extended_binomial_tree import ExtendedCoxRossRubinstein
from pquantlib.instruments.double_barrier_option import DoubleBarrierOption, DoubleBarrierType
from pquantlib.methods.lattices.binomial_tree import (
    AdditiveEQPBinomialTree,
    CoxRossRubinstein,
    JarrowRudd,
    Joshi4,
    LeisenReimer,
    Tian,
    Trigeorgis,
)
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.payoffs import OptionType, PlainVanillaPayoff
from pquantlib.processes.generalized_black_scholes_process import GeneralizedBlackScholesProcess
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.equity_fx.black_constant_vol import BlackConstantVol
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing import tolerance
from pquantlib.testing.reference_reader import load
from pquantlib.time.calendars.null_calendar import NullCalendar
from pquantlib.time.date import Date
from pquantlib.time.month import Month

_CASES: list[dict[str, Any]] = load("java/experimental/barrieroption/binomial/double/barrier")["cases"]
_TODAY = Date.from_ymd(16, Month.September, 2015)
_TREES = {
    tree.__name__: tree
    for tree in (
        JarrowRudd,
        CoxRossRubinstein,
        AdditiveEQPBinomialTree,
        Trigeorgis,
        Tian,
        LeisenReimer,
        Joshi4,
        ExtendedCoxRossRubinstein,
    )
}
_DISCRETIZATIONS = {
    asset.__name__: asset
    for asset in (DiscretizedDoubleBarrierOption, DiscretizedDermanKaniDoubleBarrierOption)
}


def _exercise(name: str) -> Exercise:
    last = _TODAY + 400
    if name == "European":
        return EuropeanExercise(last)
    if name == "American":
        return AmericanExercise(earliest_date=_TODAY + 100, latest_date=last)
    return BermudanExercise([_TODAY + 90, _TODAY + 200, last])


def _option(case: dict[str, Any]) -> DoubleBarrierOption:
    inputs = case["inputs"]
    no_volatility = case["name"].startswith("no volatility")
    process = GeneralizedBlackScholesProcess(
        x0=SimpleQuote(100.0),
        dividend_ts=FlatForward.from_rate(_TODAY, 0.02, Actual365Fixed()),
        risk_free_ts=FlatForward.from_rate(_TODAY, 0.05, Actual360()),
        black_vol_ts=BlackConstantVol(
            reference_date=_TODAY,
            calendar=NullCalendar(),
            day_counter=Actual365Fixed(),
            volatility=0.0 if no_volatility else 0.25,
        ),
    )
    exercise = inputs.get("exercise", "European" if case["name"].startswith("no ") else "American")
    option = DoubleBarrierOption(
        DoubleBarrierType[inputs["barrier"]],
        80.0,
        125.0,
        3.0,
        PlainVanillaPayoff(OptionType.Call, 98.0),
        _exercise(exercise),
    )
    option.set_pricing_engine(
        BinomialDoubleBarrierEngine(
            process,
            inputs.get("steps", 60),
            tree=_TREES[inputs.get("tree", "CoxRossRubinstein")],
            discretization=_DISCRETIZATIONS[inputs.get("discretization", "DiscretizedDoubleBarrierOption")],
        )
    )
    return option


@pytest.mark.parametrize("case", _CASES, ids=[f"{c['name']} {c['inputs'].get('steps', '')}" for c in _CASES])
def test_matches_cpp(case: dict[str, Any]) -> None:
    ObservableSettings().evaluation_date = _TODAY
    expected = case["expected"]
    if isinstance(expected, str):
        with pytest.raises(LibraryException) as refused:
            _option(case).npv()
        assert str(refused.value) == expected
        return
    option = _option(case)
    for actual, value in zip((option.npv(), option.delta(), option.gamma(), option.theta()), expected, strict=True):
        if value is None:
            assert math.isnan(actual)
        else:
            tolerance.tight(actual, value)
