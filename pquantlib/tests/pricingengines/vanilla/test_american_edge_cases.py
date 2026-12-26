"""American approximations where a formula degenerates, and the cases of C++'s test-suite/americanoption.cpp about them.

Reference: ``migration-harness/cpp/probes/java/pricingengines/vanilla/american_edge_cases_probe.cpp``.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import pytest

from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.day_counter import DayCounter
from pquantlib.exceptions import LibraryException
from pquantlib.exercise import AmericanExercise, EuropeanExercise, Exercise
from pquantlib.instruments.vanilla_option import VanillaOption
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.payoffs import OptionType, PlainVanillaPayoff
from pquantlib.pricingengines.pricing_engine import PricingEngine
from pquantlib.pricingengines.vanilla.analytic_european_engine import AnalyticEuropeanEngine
from pquantlib.pricingengines.vanilla.barone_adesi_whaley_engine import BaroneAdesiWhaleyApproximationEngine
from pquantlib.pricingengines.vanilla.bjerksund_stensland_engine import BjerksundStenslandApproximationEngine
from pquantlib.pricingengines.vanilla.ju_quadratic_engine import JuQuadraticApproximationEngine
from pquantlib.pricingengines.vanilla.qd_fp_american_engine import QdFpAmericanEngine
from pquantlib.pricingengines.vanilla.qd_plus_american_engine import QdPlusAmericanEngine
from pquantlib.processes.black_scholes_merton_process import BlackScholesMertonProcess
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.equity_fx.black_constant_vol import BlackConstantVol
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing import tolerance
from pquantlib.testing.reference_reader import load
from pquantlib.time.calendars.null_calendar import NullCalendar
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

from ._option_results import check_number, check_option

_CASES: list[dict[str, Any]] = load("java/pricingengines/vanilla/american/edge/cases")["cases"]
_ENGINES: dict[str, Callable[[BlackScholesMertonProcess], PricingEngine]] = {
    "baw": BaroneAdesiWhaleyApproximationEngine,
    "ju": JuQuadraticApproximationEngine,
    "bjerksund": BjerksundStenslandApproximationEngine,
    "qdplus": QdPlusAmericanEngine,
    "qdfp": QdFpAmericanEngine,
}
_CALL, _PUT = OptionType.Call, OptionType.Put
_QUADRATIC = pytest.mark.parametrize("engine", ["baw", "ju"])


def _process(
    today: Date, spot: float, q: float, r: float, vol: float, day_counter: DayCounter
) -> BlackScholesMertonProcess:
    return BlackScholesMertonProcess(
        x0=SimpleQuote(spot),
        dividend_ts=FlatForward.from_rate(today, q, day_counter),
        risk_free_ts=FlatForward.from_rate(today, r, day_counter),
        black_vol_ts=BlackConstantVol(
            volatility=vol, day_counter=day_counter, reference_date=today, calendar=NullCalendar()
        ),
    )


def _option(
    option_type: OptionType, strike: float, exercise: Exercise, engine: PricingEngine
) -> VanillaOption:
    option = VanillaOption(PlainVanillaPayoff(option_type, strike), exercise)
    option.set_pricing_engine(engine)
    return option


@pytest.mark.parametrize("engine", _ENGINES)
def test_matches_cpp(engine: str, subtests: pytest.Subtests) -> None:
    today = Date.from_ymd(16, Month.September, 2015)
    ObservableSettings().evaluation_date = today
    for case in _CASES:
        i, expected = case["inputs"], dict(case["expected"])
        if i["engine"] != engine:
            continue
        with subtests.test(case["name"]):
            day_counter = Actual360() if i["actual360"] else Actual365Fixed()
            option = _option(
                OptionType(i["side"]),
                i["strike"],
                AmericanExercise(today, today + i["days"]),
                _ENGINES[engine](_process(today, i["spot"], i["q"], i["r"], i["vol"], day_counter)),
            )
            if "error" in expected:
                with pytest.raises(LibraryException) as error:
                    option.npv()
                assert str(error.value) == expected["error"]
                continue
            if "exercise_type" in expected:
                assert option.result("exerciseType") == expected.pop("exercise_type")
                check_number(option.result("strikeGamma"), expected.pop("strike_gamma"), case["name"])
            check_option(option, expected, case["name"])


@pytest.mark.parametrize("spot", [70.0, 85.0, 100.0, 115.0, 130.0])
@pytest.mark.parametrize("q", [0.0, 0.04])
@pytest.mark.parametrize("r", [0.0, -1.0e-10, -0.05])
def test_barone_adesi_whaley_values_at_non_positive_rate(r: float, q: float, spot: float) -> None:
    """# C++ parity: test-suite/americanoption.cpp, testBaroneAdesiWhaleyValuesAtNonPositiveRate."""
    today = Date.from_ymd(19, Month.August, 2026)
    ObservableSettings().evaluation_date = today
    process = _process(today, spot, q, r, 0.30, Actual360())
    maturity = today + Period(1, TimeUnit.Years)
    expected = _option(_PUT, 100.0, EuropeanExercise(maturity), AnalyticEuropeanEngine(process)).npv()
    calculated = _option(
        _PUT, 100.0, AmericanExercise(today, maturity), BaroneAdesiWhaleyApproximationEngine(process)
    ).npv()
    tolerance.tight(calculated, expected)


@pytest.mark.parametrize("spot", [70.0, 85.0, 100.0, 115.0, 130.0])
@pytest.mark.parametrize("q", [0.04, 0.0])
@pytest.mark.parametrize("option_type", [_CALL, _PUT])
def test_ju_values_at_zero_rate(option_type: OptionType, q: float, spot: float) -> None:
    """# C++ parity: test-suite/americanoption.cpp, testJuValuesAtZeroRate."""
    today = Date.from_ymd(19, Month.August, 2026)
    ObservableSettings().evaluation_date = today
    exercise = AmericanExercise(today, today + Period(1, TimeUnit.Years))

    def value(r: float) -> float:
        engine = JuQuadraticApproximationEngine(_process(today, spot, q, r, 0.30, Actual360()))
        return _option(option_type, 100.0, exercise, engine).npv()

    assert abs(value(0.0) - value(1.0e-10)) <= 1.0e-6


@_QUADRATIC
@pytest.mark.parametrize("vol", [1.0e-3, 5.0e-4, 0.0])
@pytest.mark.parametrize("spot", [80.0, 100.0, 120.0])
@pytest.mark.parametrize("option_type", [_PUT, _CALL])
def test_barone_adesi_whaley_and_ju_at_low_volatility(
    option_type: OptionType, spot: float, vol: float, engine: str
) -> None:
    """# C++ parity: test-suite/americanoption.cpp, testBaroneAdesiWhaleyAndJuAtLowVolatility."""
    today = Date.from_ymd(15, Month.May, 2026)
    ObservableSettings().evaluation_date = today
    process = _process(today, spot, 0.02, 0.05, vol, Actual365Fixed())
    maturity = today + 180
    european = _option(option_type, 100.0, EuropeanExercise(maturity), AnalyticEuropeanEngine(process)).npv()
    floor = max(european, PlainVanillaPayoff(option_type, 100.0)(spot))
    calculated = _option(
        option_type, 100.0, AmericanExercise(today, maturity), _ENGINES[engine](process)
    ).npv()
    assert floor - 1.0e-6 <= calculated <= floor + 1.0e-2


@pytest.mark.parametrize(
    ("option_type", "strike", "r", "q", "vol", "years"),
    [
        (_CALL, 60.0, 0.03, 0.02, 0.10, 3),
        (_CALL, 60.0, 0.06, 0.04, 0.10, 10),
        (_PUT, 140.0, 0.03, 0.04, 0.03, 10),
    ],
)
def test_ju_not_below_exercise_value(
    option_type: OptionType, strike: float, r: float, q: float, vol: float, years: int
) -> None:
    """# C++ parity: test-suite/americanoption.cpp, testJuNotBelowExerciseValue."""
    today = Date.from_ymd(15, Month.August, 2026)
    ObservableSettings().evaluation_date = today
    exercise = AmericanExercise(today, today + Period(years, TimeUnit.Years))
    engine = JuQuadraticApproximationEngine(_process(today, 100.0, q, r, vol, Actual365Fixed()))
    assert _option(option_type, strike, exercise, engine).npv() >= PlainVanillaPayoff(option_type, strike)(
        100.0
    )


def test_barone_adesi_whaley_negative_rates() -> None:
    """# C++ parity: test-suite/americanoption.cpp, testBaroneAdesiWhaleyNegativeRates."""
    today = Date.from_ymd(16, Month.September, 2015)
    ObservableSettings().evaluation_date = today
    one_year = today + Period(1, TimeUnit.Years)
    exercise = AmericanExercise(today, one_year)

    # with r <= 0 and q >= r the put takes the European shortcut, not the critical price
    process = _process(today, 36.0, 0.0, -0.012, 0.20, Actual360())
    european = _option(_PUT, 40.0, EuropeanExercise(one_year), AnalyticEuropeanEngine(process)).npv()
    for engine in (BaroneAdesiWhaleyApproximationEngine, JuQuadraticApproximationEngine):
        tolerance.tight(_option(_PUT, 40.0, exercise, engine(process)).npv(), european)

    process = _process(today, 36.0, 0.06, -0.012, 0.20, Actual360())
    call = _option(_CALL, 40.0, exercise, BaroneAdesiWhaleyApproximationEngine(process))
    with pytest.raises(LibraryException, match="negative interest rates"):
        call.npv()

    # with r < q <= 0 early exercise is optimal, so the European shortcut must not be taken
    process = _process(today, 100.0, 0.0, -0.05, 0.03, Actual360())
    three_years = AmericanExercise(today, today + Period(3, TimeUnit.Years))
    for engine in (BaroneAdesiWhaleyApproximationEngine, JuQuadraticApproximationEngine):
        with pytest.raises(LibraryException, match="negative interest rates"):
            _option(_CALL, 80.0, three_years, engine(process)).npv()


@pytest.mark.parametrize("option_type", [_CALL, _PUT])
def test_bjerksund_stensland_at_unit_beta(option_type: OptionType) -> None:
    """# C++ parity: test-suite/americanoption.cpp, testBjerksundStenslandAtUnitBeta."""
    today = Date.from_ymd(15, Month.August, 2026)
    ObservableSettings().evaluation_date = today
    exercise = AmericanExercise(today, today + Period(5, TimeUnit.Years))

    def option(small: float) -> VanillaOption:
        q, r = (small, -0.005) if option_type == _CALL else (-0.005, small)
        engine = BjerksundStenslandApproximationEngine(_process(today, 100.0, q, r, 0.20, Actual365Fixed()))
        return _option(option_type, 100.0, exercise, engine)

    at_one, bumped = option(0.0), option(1.0e-6)
    for name in ("npv", "delta", "gamma", "rho", "dividend_rho", "vega"):
        calculated, expected = getattr(at_one, name)(), getattr(bumped, name)()
        assert abs(calculated - expected) <= 1.0e-3 * max(1.0, abs(expected)), name


def test_bjerksund_stensland_at_the_kink_of_beta() -> None:
    """# C++ parity: test-suite/americanoption.cpp, testBjerksundStenslandAtUnitBeta."""
    today = Date.from_ymd(15, Month.August, 2026)
    ObservableSettings().evaluation_date = today
    exercise = AmericanExercise(today, today + Period(5, TimeUnit.Years))
    engine = BjerksundStenslandApproximationEngine(_process(today, 100.0, 0.0, -0.02, 0.20, Actual360()))
    assert math.isfinite(_option(_CALL, 100.0, exercise, engine).npv())


@pytest.mark.parametrize("engine", ["qdplus", "qdfp"])
@pytest.mark.parametrize(
    ("option_type", "strike", "r", "q", "vol"),
    [(_CALL, 60.0, -0.10, 0.06, 0.40), (_CALL, 80.0, -0.05, 0.06, 0.20), (_PUT, 140.0, 0.06, 0.0, 0.20)],
)
def test_qd_engines_not_below_exercise_value(
    option_type: OptionType, strike: float, r: float, q: float, vol: float, engine: str
) -> None:
    """# C++ parity: test-suite/americanoption.cpp, testQdEnginesNotBelowExerciseValue."""
    today = Date.from_ymd(15, Month.August, 2026)
    ObservableSettings().evaluation_date = today
    exercise = AmericanExercise(today, today + Period(10, TimeUnit.Years))
    option = _option(
        option_type, strike, exercise, _ENGINES[engine](_process(today, 100.0, q, r, vol, Actual365Fixed()))
    )
    assert option.npv() >= PlainVanillaPayoff(option_type, strike)(100.0)
