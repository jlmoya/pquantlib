"""Binomial engines without volatility, where nodes of a tree can coincide, against C++.

Reference: ``migration-harness/cpp/probes/java/pricingengines/binomial_no_volatility_probe.cpp``.
"""

from __future__ import annotations

import math
from typing import Any

import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.exercise import AmericanExercise
from pquantlib.instruments.barrier_option import BarrierOption, BarrierType
from pquantlib.instruments.one_asset_option import OneAssetOption
from pquantlib.instruments.vanilla_option import VanillaOption
from pquantlib.methods.lattices import binomial_tree
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.payoffs import OptionType, PlainVanillaPayoff
from pquantlib.pricingengines.barrier.binomial_barrier_engine import BinomialBarrierEngine
from pquantlib.pricingengines.barrier.discretized_barrier_option import (
    DiscretizedBarrierOption,
    DiscretizedDermanKaniBarrierOption,
)
from pquantlib.pricingengines.vanilla.binomial_engine import BinomialVanillaEngine, TreeBuilder
from pquantlib.processes.black_scholes_merton_process import BlackScholesMertonProcess
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.equity_fx.black_constant_vol import BlackConstantVol
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing import tolerance
from pquantlib.testing.reference_reader import load
from pquantlib.time.calendars.null_calendar import NullCalendar
from pquantlib.time.date import Date
from pquantlib.time.month import Month

_TODAY = Date.from_ymd(16, Month.September, 2015)
_DISCRETIZATIONS = {"barrier": DiscretizedBarrierOption, "Derman-Kani": DiscretizedDermanKaniBarrierOption}


def _option(kind: str, inputs: dict[str, Any]) -> OneAssetOption:
    process = BlackScholesMertonProcess(
        x0=SimpleQuote(100.0),
        dividend_ts=FlatForward.from_rate(_TODAY, inputs["q"], Actual365Fixed()),
        risk_free_ts=FlatForward.from_rate(_TODAY, inputs["r"], Actual365Fixed()),
        black_vol_ts=BlackConstantVol(
            reference_date=_TODAY, calendar=NullCalendar(), day_counter=Actual365Fixed(), volatility=0.0
        ),
    )
    payoff = PlainVanillaPayoff(OptionType.Call, inputs["strike"])
    exercise = AmericanExercise(_TODAY, _TODAY + 365)
    if kind == "vanilla":
        vanilla = VanillaOption(payoff, exercise)
        vanilla.set_pricing_engine(BinomialVanillaEngine(process, 11, TreeBuilder[inputs["tree"]]))
        return vanilla
    barrier = BarrierOption(BarrierType.DownOut, 80.0, 1.0, payoff, exercise)
    barrier.set_pricing_engine(
        BinomialBarrierEngine(
            process, 11, tree=getattr(binomial_tree, inputs["tree"]), discretization=_DISCRETIZATIONS[kind]
        )
    )
    return barrier


@pytest.mark.parametrize("case", load("java/pricingengines/binomial/no/volatility")["cases"], ids=lambda c: c["name"])
def test_matches_cpp(case: dict[str, Any]) -> None:
    ObservableSettings().evaluation_date = _TODAY
    option = _option(case["name"].partition(",")[0], case["inputs"])
    expected = case["expected"]
    if isinstance(expected, str):
        with pytest.raises(LibraryException) as refused:
            option.npv()
        assert str(refused.value) == expected
        return
    for result, cpp in zip((option.npv, option.delta, option.gamma, option.theta), expected, strict=True):
        if isinstance(cpp, str):
            with pytest.raises(LibraryException) as absent:
                result()
            assert str(absent.value) == cpp
        elif cpp is None:
            assert not math.isfinite(result())
        else:
            tolerance.tight(result(), cpp)
