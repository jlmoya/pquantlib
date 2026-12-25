"""ContinuousArithmeticAsianVecerEngine against C++.

References: migration-harness/references/v143/pe/vecer.json and migration-harness/references/cluster/w4b.json
"""

from __future__ import annotations

from typing import Any

import pytest

from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.exercise import AmericanExercise, EuropeanExercise, Exercise
from pquantlib.instruments.asian_option import AverageType, ContinuousAveragingAsianOption
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.payoffs import OptionType, PlainVanillaPayoff
from pquantlib.pricingengines.asian.continuous_arithmetic_asian_vecer_engine import (
    ContinuousArithmeticAsianVecerEngine,
)
from pquantlib.processes.generalized_black_scholes_process import GeneralizedBlackScholesProcess
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.equity_fx.black_constant_vol import BlackConstantVol
from pquantlib.termstructures.volatility.equity_fx.black_variance_curve import BlackVarianceCurve
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing import reference_reader, tolerance
from pquantlib.time.calendars.null_calendar import NullCalendar
from pquantlib.time.date import Date
from pquantlib.time.month import Month

_TODAY = Date.from_ymd(15, Month.January, 2026)
_REF: dict[str, Any] = reference_reader.load("v143/pe/vecer")


@pytest.fixture(autouse=True)
def _evaluation_date() -> None:  # pyright: ignore[reportUnusedFunction]
    ObservableSettings().evaluation_date = _TODAY


def _process(market: str, short_volatility_curve: bool = False) -> GeneralizedBlackScholesProcess:
    r, q, vol, age = _REF["markets"][market]
    reference = _TODAY - int(age)
    volatility = (
        BlackVarianceCurve(
            reference_date=_TODAY,
            dates=[_TODAY + 100, _TODAY + 200],
            black_vol_curve=[0.2, 0.2],
            day_counter=Actual365Fixed(),
        )
        if short_volatility_curve
        else BlackConstantVol(
            reference_date=reference, calendar=NullCalendar(), volatility=vol, day_counter=Actual365Fixed()
        )
    )
    return GeneralizedBlackScholesProcess(
        x0=SimpleQuote(100.0),
        dividend_ts=FlatForward.from_rate(reference, q, Actual365Fixed()),
        risk_free_ts=FlatForward.from_rate(reference, r, Actual360()),
        black_vol_ts=volatility,
    )


def _price(
    process: GeneralizedBlackScholesProcess,
    option_type: OptionType,
    strike: float,
    start: int = 0,
    grid: tuple[int, int] = (25, 40),
    bounds: tuple[float, float] = (-1.0, 1.0),
    average: AverageType = AverageType.Arithmetic,
    exercise: Exercise | None = None,
) -> float:
    option = ContinuousAveragingAsianOption(
        average,
        PlainVanillaPayoff(option_type, strike),
        exercise if exercise is not None else EuropeanExercise(_TODAY + 365),
    )
    option.set_pricing_engine(
        ContinuousArithmeticAsianVecerEngine(process, SimpleQuote(0.0), _TODAY + start, *grid, *bounds)
    )
    return option.npv()


@pytest.mark.parametrize("market", list(_REF["markets"]))
def test_prices_match_cpp(market: str) -> None:
    process = _process(market)
    cases = [c for c in _REF["prices"] if c["market"] == market]
    assert len(cases) == 18
    for case in cases:
        tolerance.custom(
            _price(process, OptionType[case["type"]], case["strike"], case["start"]),
            case["npv"],
            abs_tol=1e-12,
            rel_tol=1e-12,
            reason=f"the terms are as large as the spot, 100; {case}",
        )


def test_other_grids_match_cpp() -> None:
    process = _process("plain")
    tolerance.tight(_price(process, OptionType.Call, 100.0, grid=(100, 100)), _REF["default_grid"])
    tolerance.tight(
        _price(process, OptionType.Put, 95.0, 30, (30, 55), (-0.7, 1.3)), _REF["other_bounds"]
    )


@pytest.mark.parametrize("name", [n for n in _REF["errors"] if n != "none"])
def test_refusals_match_cpp(name: str) -> None:
    arguments: dict[str, dict[str, Any]] = {
        "geometric": {"average": AverageType.Geometric},
        "american": {"exercise": AmericanExercise(_TODAY, _TODAY + 365)},
        "seasoned": {"start": -1},
        "strike_not_on_grid": {"bounds": (0.5, 1.0)},
        "spot_not_on_grid": {"bounds": (-0.01, 0.01)},
        "short_volatility_curve": {},
    }
    process = _process("plain", name == "short_volatility_curve")
    with pytest.raises(LibraryException) as error:
        _price(process, OptionType.Call, 100.0, **arguments[name])
    if name == "short_volatility_curve":
        # the port writes dates in another format
        assert "is past max curve date" in str(error.value)
    else:
        assert str(error.value) == _REF["errors"][name]


@pytest.mark.parametrize("option_type", [OptionType.Call, OptionType.Put])
def test_standard_grid_matches_the_older_reference(option_type: OptionType) -> None:
    today = Date.from_ymd(15, Month.June, 2026)
    ObservableSettings().evaluation_date = today
    dc = Actual365Fixed()
    process = GeneralizedBlackScholesProcess(
        x0=SimpleQuote(100.0),
        dividend_ts=FlatForward.from_rate(today, 0.02, dc),
        risk_free_ts=FlatForward.from_rate(today, 0.05, dc),
        black_vol_ts=BlackConstantVol(
            reference_date=today, calendar=NullCalendar(), volatility=0.20, day_counter=dc
        ),
    )
    option = ContinuousAveragingAsianOption(
        AverageType.Arithmetic, PlainVanillaPayoff(option_type, 100.0), EuropeanExercise(today + 365)
    )
    option.set_pricing_engine(
        ContinuousArithmeticAsianVecerEngine(process, SimpleQuote(100.0), today, 100, 100, -1.0, 1.0)
    )
    expected = reference_reader.load("cluster/w4b")["asian_vecer"]
    tolerance.tight(
        option.npv(), expected["call_npv" if option_type == OptionType.Call else "put_npv"]
    )
