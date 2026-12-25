"""The exercise times of DiscretizedVanillaOption and its values on the way back through a binomial lattice."""

from __future__ import annotations

import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exercise import AmericanExercise, BermudanExercise, EuropeanExercise, Exercise
from pquantlib.methods.lattices.binomial_tree import CoxRossRubinstein
from pquantlib.methods.lattices.bsm_lattice import BlackScholesLattice
from pquantlib.option import OptionArguments
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.payoffs import OptionType, PlainVanillaPayoff
from pquantlib.pricingengines.vanilla.discretized_vanilla_option import DiscretizedVanillaOption
from pquantlib.processes.black_scholes_merton_process import BlackScholesMertonProcess
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.equity_fx.black_constant_vol import BlackConstantVol
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing.reference_reader import load
from pquantlib.testing.tolerance import tight
from pquantlib.time.calendars.null_calendar import NullCalendar
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.time_grid import TimeGrid

_TODAY = Date.from_ymd(15, Month.June, 2026)
_R = 0.06
_STEPS = 5


def _exercise(kind: str, dates: list[Date]) -> Exercise:
    if kind == "european":
        return EuropeanExercise(dates[0])
    if kind.startswith("american"):
        return AmericanExercise(dates[0], dates[1])
    return BermudanExercise(dates)


def test_matches_cpp(subtests: pytest.Subtests) -> None:
    ObservableSettings().evaluation_date = _TODAY
    dc = Actual365Fixed()
    process = BlackScholesMertonProcess(
        x0=SimpleQuote(100.0),
        dividend_ts=FlatForward.from_rate(reference_date=_TODAY, forward_rate=0.02, day_counter=dc),
        risk_free_ts=FlatForward.from_rate(reference_date=_TODAY, forward_rate=_R, day_counter=dc),
        black_vol_ts=BlackConstantVol(
            reference_date=_TODAY, calendar=NullCalendar(), day_counter=dc, volatility=0.25
        ),
    )
    grid = TimeGrid.regular(end=1.0, steps=_STEPS)
    for case in load("java/pricingengines/vanilla/discretized/vanilla/option")["cases"]:
        with subtests.test(case["name"]):
            inputs, expected = case["inputs"], case["expected"]
            args = OptionArguments()
            args.payoff = PlainVanillaPayoff(OptionType.Put, 105.0)
            args.exercise = _exercise(case["name"], [_TODAY + d for d in inputs["days"]])
            option = DiscretizedVanillaOption(args, process, grid if inputs["grid"] else None)
            times = option.mandatory_times()
            assert len(times) == len(expected["times"])
            for actual, cpp in zip(times, expected["times"], strict=True):
                tight(actual, cpp, reason="time")
            if not inputs["grid"]:
                continue
            tree = CoxRossRubinstein(process, 1.0, _STEPS, 105.0)
            option.initialize(BlackScholesLattice(tree, _R, 1.0, _STEPS), 1.0)
            values: list[float] = []
            for i in range(_STEPS, -1, -1):
                option.rollback(grid[i])
                values += [float(v) for v in option.values]
            assert len(values) == len(expected["values"])
            for actual, cpp in zip(values, expected["values"], strict=True):
                tight(actual, cpp, reason="value")
