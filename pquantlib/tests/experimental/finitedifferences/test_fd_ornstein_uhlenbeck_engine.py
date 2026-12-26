"""Options on an Ornstein-Uhlenbeck process: every exercise, dividends, grids, damping steps and schemes."""

from __future__ import annotations

from typing import Any, Final

import pytest

from pquantlib.cashflows.dividend import Dividend, FixedDividend, FractionalDividend
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.exercise import AmericanExercise, BermudanExercise, EuropeanExercise
from pquantlib.experimental.finitedifferences.fd_ornstein_uhlenbeck_vanilla_engine import (
    FdOrnsteinUhlenbeckVanillaEngine,
)
from pquantlib.instruments.vanilla_option import VanillaOption
from pquantlib.methods.finitedifferences.schemes.fdm_scheme_desc import FdmSchemeDesc
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.payoffs import CashOrNothingPayoff, FloatingTypePayoff, OptionType, PlainVanillaPayoff
from pquantlib.processes.ornstein_uhlenbeck_process import OrnsteinUhlenbeckProcess
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing.reference_reader import load
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from tests.outcomes import check

_CASES: Final[dict[str, Any]] = {
    c["name"]: c["expected"]
    for c in load("java/experimental/finitedifferences/fd/ornstein/uhlenbeck/engine")["cases"]
}
_TODAY: Final = Date.from_ymd(16, Month.September, 2015)


def _engine(name: str) -> FdOrnsteinUhlenbeckVanillaEngine:
    ObservableSettings().evaluation_date = _TODAY
    curve = FlatForward.from_rate(_TODAY, 0.05, Actual365Fixed())
    process = OrnsteinUhlenbeckProcess(1.0, 20.0, 100.0, 105.0)
    dividends: list[Dividend] = [
        FixedDividend(4.0, _TODAY + 182), FractionalDividend(0.02, _TODAY + 270, 100.0), FixedDividend(4.0, _TODAY + 400)
    ]
    match name:
        case "as given":
            return FdOrnsteinUhlenbeckVanillaEngine(process, curve)
        case "dividends":
            return FdOrnsteinUhlenbeckVanillaEngine(process, curve, dividends=dividends)
        case "dividends and grid":
            return FdOrnsteinUhlenbeckVanillaEngine(process, curve, 50, 60, 3, 0.001, dividends=dividends)
        case _:
            return FdOrnsteinUhlenbeckVanillaEngine(process, curve, 40, 80, 2, 1.0e-5, FdmSchemeDesc.hundsdorfer())


@pytest.mark.parametrize("name", _CASES)
def test_match_cpp(name: str) -> None:
    exercise, payoff, engine = name.split("/")
    option = VanillaOption(
        {
            "call": PlainVanillaPayoff(OptionType.Call, 100.0),
            "put": PlainVanillaPayoff(OptionType.Put, 95.0),
            "digital": CashOrNothingPayoff(OptionType.Put, 98.0, 10.0),
        }[payoff],
        {
            "european": EuropeanExercise(_TODAY + 365),
            "american": AmericanExercise(_TODAY, _TODAY + 365),
            "bermudan": BermudanExercise([_TODAY + 100, _TODAY + 230, _TODAY + 365]),
        }[exercise],
    )
    option.set_pricing_engine(_engine(engine))
    check([option.npv(), option.delta(), option.gamma(), option.theta()], _CASES[name], name)


def test_a_payoff_without_a_strike_is_refused() -> None:
    """C++ goes on with a null pointer."""
    option = VanillaOption(FloatingTypePayoff(OptionType.Call), EuropeanExercise(_TODAY + 365))  # pyright: ignore[reportArgumentType]
    option.set_pricing_engine(_engine("as given"))
    with pytest.raises(LibraryException, match="non-striked payoff given"):
        option.npv()
