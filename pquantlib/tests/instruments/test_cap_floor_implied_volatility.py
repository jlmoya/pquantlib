"""CapFloor.atm_rate and CapFloor.implied_volatility, with the errors of the solver."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.indexes.ibor.euribor import Euribor
from pquantlib.instruments.cap_floor import Cap, CapFloor, CapFloorType
from pquantlib.instruments.make_cap_floor import MakeCapFloor
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.termstructures.volatility.volatility_type import VolatilityType
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing.reference_reader import load
from pquantlib.testing.tolerance import tight
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

_REF = load("v143/inst/capfloorimplied")
_TODAY = Date.from_ymd(15, Month.January, 2024)
_CURVE = FlatForward.from_rate(_TODAY, 0.031, Actual365Fixed())


def _check(function: Callable[[], float], expected: Any) -> None:
    if isinstance(expected, str):
        with pytest.raises(LibraryException) as e:
            function()
        assert str(e.value).partition(" f[")[0] == expected.partition(" f[")[0]
    else:
        tight(function(), expected)


@pytest.fixture
def leg() -> list[Any]:
    ObservableSettings().evaluation_date = _TODAY
    return (
        MakeCapFloor(
            CapFloorType.Cap, Period(3, TimeUnit.Years), Euribor(Period(6, TimeUnit.Months), _CURVE), 0.03
        )
        .with_effective_date(_TODAY + 3, False)
        .with_nominal(100.0)
        .build()
        .floating_leg()
    )


def test_implied_volatility_matches_cpp(leg: list[Any], subtests: pytest.Subtests) -> None:
    for case in _REF["cases"]:
        cap = CapFloor(CapFloorType(case["type"]), leg, [case["strike"]], [case["strike"] - 0.004])
        kind = VolatilityType.Normal if case["normal"] else VolatilityType.ShiftedLognormal
        args = (case["target"], _CURVE)
        shift = case["displacement"]
        results: dict[str, Callable[[], float]] = {
            "tight": lambda a=args, c=cap, g=case["guess"], k=kind, d=shift: c.implied_volatility(
                *a, g, 1.0e-10, 100, 1.0e-7, 4.0, k, d
            ),
            "loose": lambda a=args, c=cap, g=case["guess"], k=kind, d=shift: c.implied_volatility(
                *a, g, 1.0e-4, 20, 1.0e-4, 3.0, k, d
            ),
            "four_evaluations": lambda a=args, c=cap, g=case["guess"], k=kind, d=shift: c.implied_volatility(
                *a, g, 1.0e-10, 4, 1.0e-7, 4.0, k, d
            ),
            "defaults": lambda a=args, c=cap: c.implied_volatility(*a, 0.3),
        }
        for name, function in results.items():
            with subtests.test(f"{case}: {name}"):
                _check(function, case[name])


def test_atm_rate_and_errors_match_cpp(leg: list[Any]) -> None:
    single = _REF["single"]
    cap = Cap(leg, [0.03])
    tight(cap.atm_rate(_CURVE), single["same_curve"])
    tight(cap.atm_rate(FlatForward.from_rate(_TODAY + 200, 0.035, Actual365Fixed())), single["later_curve"])
    _check(lambda: cap.implied_volatility(1000.0, _CURVE, 0.2), single["unreachable"])
    ObservableSettings().evaluation_date = Date.from_ymd(15, Month.January, 2030)
    _check(lambda: cap.implied_volatility(1.0, _CURVE, 0.2), single["expired"])
