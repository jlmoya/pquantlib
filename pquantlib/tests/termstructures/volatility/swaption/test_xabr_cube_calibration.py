"""The calibration of the SABR, no-arbitrage SABR and ZABR swaption volatility cubes against C++.

The reference holds the settings of each cube together with its results, so the test builds the same cube.

The optimizer stops at 1e-8, so the last bits of a swap rate already show in the parameters. The cube of this test
compares each strike at the money with C++, and then goes on with the one of C++.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.indexes.swap.euribor_swap_ifr_fix import EuriborSwapIfrFix
from pquantlib.indexes.swap.euribor_swap_isda_fix_a import EuriborSwapIsdaFixA
from pquantlib.indexes.swap_index import SwapIndex
from pquantlib.math.interpolations.zabr_formula import ZabrEvaluation
from pquantlib.math.matrix import Matrix
from pquantlib.math.optimization.end_criteria import EndCriteria
from pquantlib.math.optimization.levenberg_marquardt import LevenbergMarquardt
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.swaption.no_arb_sabr_swaption_volatility_cube import (
    NoArbSabrSwaptionVolatilityCube,
)
from pquantlib.termstructures.volatility.swaption.sabr_swaption_volatility_cube import (
    SabrSwaptionVolatilityCube,
)
from pquantlib.termstructures.volatility.swaption.swaption_constant_vol import (
    ConstantSwaptionVolatility,
)
from pquantlib.termstructures.volatility.swaption.swaption_volatility_matrix import (
    SwaptionVolatilityMatrix,
)
from pquantlib.termstructures.volatility.swaption.swaption_volatility_structure import (
    SwaptionVolatilityStructure,
)
from pquantlib.termstructures.volatility.swaption.xabr_swaption_volatility_cube import (
    XabrSwaptionVolatilityCube,
)
from pquantlib.termstructures.volatility.swaption.zabr_swaption_volatility_cube import (
    ZabrSwaptionVolatilityCube,
)
from pquantlib.termstructures.volatility.volatility_type import VolatilityType
from pquantlib.termstructures.yield_.interpolated_zero_curve import InterpolatedZeroCurve
from pquantlib.testing import reference_reader, tolerance
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

_REF: dict[str, Any] = reference_reader.load("v143/ts/xabrcalibration")
_TODAY = Date.from_ymd(15, Month.January, 2024)
_UNITS = {"M": TimeUnit.Months, "Y": TimeUnit.Years}

# (exogenous discount, short index, option date, swap tenor) -> strike at the money
_STRIKES: dict[tuple[bool, str, int, Period], float] = {}


class _ComparedStrikes(XabrSwaptionVolatilityCube):
    indexes: tuple[bool, str]

    def atm_strike(self, option: Date | Period, swap_tenor: Period) -> float:
        strike = super().atm_strike(option, swap_tenor)
        if isinstance(option, Period):
            return strike
        expected = _STRIKES.get((*self.indexes, option.serial, swap_tenor), strike)
        tolerance.tight(strike, expected, reason=f"strike of {option} into {swap_tenor}")
        return expected


class _Sabr(_ComparedStrikes, SabrSwaptionVolatilityCube):
    pass


class _Zabr(_ComparedStrikes, ZabrSwaptionVolatilityCube):
    pass


class _NoArbitrage(_ComparedStrikes, NoArbSabrSwaptionVolatilityCube):
    pass


def _period(s: str) -> Period:
    return Period(int(s[:-1]), _UNITS[s[-1]])


def _periods(names: Sequence[str]) -> list[Period]:
    return [_period(s) for s in names]


def _curve(spread: float) -> InterpolatedZeroCurve:
    dates = [
        _TODAY,
        Date.from_ymd(15, Month.January, 2025),
        Date.from_ymd(15, Month.January, 2027),
        Date.from_ymd(15, Month.January, 2030),
        Date.from_ymd(16, Month.January, 2034),
        Date.from_ymd(15, Month.January, 2050),
    ]
    rates = [r + spread for r in (0.020, 0.023, 0.027, 0.031, 0.034, 0.036)]
    return InterpolatedZeroCurve(dates, rates, Actual365Fixed())


def _quotes(rows: Sequence[Sequence[float]]) -> list[list[SimpleQuote]]:
    return [[SimpleQuote(x) for x in row] for row in rows]


def _collect_strikes() -> None:
    for case in _REF["cases"].values():
        indexes = (case["settings"]["exogenous_discount"], case["settings"]["short_index"])
        for step in case["steps"]:
            strikes: list[tuple[int, str, float]] = step["state"]["strikes"] if step["state"] else []
            for date, tenor, strike in strikes:
                _STRIKES[*indexes, date, _period(tenor)] = strike


_collect_strikes()


class _Market:
    """The cube of one case and the quotes behind it."""

    def __init__(self, c: dict[str, Any]) -> None:
        ObservableSettings().evaluation_date = Date(c["evaluation_date"])
        self.atm_quote = SimpleQuote(c["atm"].get("volatility", 0.0))
        self.spreads = _quotes(c["vol_spreads"])
        self.guesses = _quotes(c["guess"])

        forwarding = _curve(0.0)
        discounting = _curve(-0.004) if c["exogenous_discount"] else None
        short: SwapIndex
        if c["short_index"] == "ifr 2Y":
            short = EuriborSwapIfrFix(_period("2Y"), forwarding, discounting)
        else:
            short = EuriborSwapIsdaFixA(
                _period(c["short_index"].removeprefix("isda ")), forwarding, discounting
            )

        n_swaps = len(c["swap_tenors"])
        # A case with the wrong number of rows has to get as far as the check of the volatilities.
        guess = [self.guesses[i : i + n_swaps] for i in range(0, len(self.guesses), n_swaps)]
        guess += [guess[0]] * (len(c["option_tenors"]) - len(guess))
        end_criteria = c["end_criteria"]
        method = c["method"]
        arguments: dict[str, Any] = {
            "atm_vol_structure": self._atm(c),
            "option_tenors": _periods(c["option_tenors"]),
            "swap_tenors": _periods(c["swap_tenors"]),
            "strike_spreads": c["strike_spreads"],
            "vol_spreads": self.spreads,
            "swap_index_base": EuriborSwapIsdaFixA(_period("5Y"), forwarding, discounting),
            "short_swap_index_base": short,
            "vega_weighted_smile_fit": c["vega_weighted"],
            "is_parameter_fixed": tuple(c["fixed"]),
            "is_atm_calibrated": c["atm_calibrated"],
            "end_criteria": None if end_criteria is None else EndCriteria(*end_criteria),
            "max_error_tolerance": c["max_error_tolerance"],
            "optimization_method": None if method is None else LevenbergMarquardt(*method),
            "error_accept": c["error_accept"],
            "use_max_error": c["use_max_error"],
            "max_guesses": c["max_guesses"],
            "backward_flat": c["backward_flat"],
            "cutoff_strike": c["cutoff_strike"],
            "single_pass_calibration": c["single_pass"],
        }
        self.cube: _ComparedStrikes
        if c["model"] == "sabr":
            self.cube = _Sabr(**arguments, sabr_initial_guess=guess)
        elif c["model"] == "noarb":
            self.cube = _NoArbitrage(**arguments, no_arb_sabr_initial_guess=guess)
        elif c["model"] == "zabr local":
            self.cube = _Zabr(
                **arguments,
                zabr_initial_guess=guess,
                zabr_evaluation=ZabrEvaluation.LocalVolatility,
            )
        else:
            self.cube = _Zabr(**arguments, zabr_initial_guess=guess)
        self.cube.indexes = (c["exogenous_discount"], c["short_index"])

    def _atm(self, c: dict[str, Any]) -> SwaptionVolatilityStructure:
        atm = c["atm"]
        if atm["kind"] == "constant":
            return ConstantSwaptionVolatility(
                business_day_convention=BusinessDayConvention.Following,
                volatility=self.atm_quote,
                calendar=TARGET(),
                day_counter=Actual365Fixed(),
                settlement_days=0,
            )
        return SwaptionVolatilityMatrix(
            business_day_convention=BusinessDayConvention.Following,
            option_tenors=_periods(c["atm_option_tenors"]),
            swap_tenors=_periods(c["atm_swap_tenors"]),
            volatilities=atm["volatilities"],
            calendar=TARGET(),
            day_counter=Actual365Fixed(),
            reference_date=_TODAY,
            volatility_type=(
                VolatilityType.Normal if atm["normal"] else VolatilityType.ShiftedLognormal
            ),
            shifts=atm.get("shifts"),
        )

    def act(self, action: dict[str, Any]) -> None:
        what = action["what"]
        if what == "recalibration":
            swap_tenor = _period(action["swap_tenor"])
            if "tenors" in action:
                self.cube.recalibration_from_tenors(
                    _periods(action["tenors"]), action["beta"], swap_tenor
                )
            else:
                self.cube.recalibration(action["beta"], swap_tenor)
        elif what == "update":
            self.cube.update_after_recalibration()
        elif what == "date":
            ObservableSettings().evaluation_date = Date(action["value"])
        elif what == "atm":
            self.atm_quote.set_value(action["value"])
        else:
            rows = self.spreads if what == "spread" else self.guesses
            flat = [q for row in rows for q in row]
            flat[int(action["index"])].set_value(action["value"])


def _compare_table(actual: Matrix, expected: list[list[float]], what: str) -> None:
    assert actual.shape == np.shape(expected), what
    for i, row in enumerate(expected):
        for j, x in enumerate(row):
            tolerance.tight(float(actual[i, j]), x, reason=f"{what}[{i}][{j}]")


def _compare_smiles(cube: XabrSwaptionVolatilityCube, expected: list[dict[str, Any]]) -> None:
    meta = _REF["meta"]
    pairs = [
        (o, s) for o in _periods(meta["queried_options"]) for s in _periods(meta["queried_swaps"])
    ]
    for (o, s), e in zip(pairs, expected, strict=True):
        where = f"{o} into {s}"
        smile = cube.smile_section(o, s, True)
        atm = smile.atm_level()
        tolerance.tight(atm, e["atm_level"], reason=f"{where}: level at the money")
        tolerance.tight(smile.exercise_time(), e["exercise_time"], reason=where)
        tolerance.tight(smile.shift(), e["shift"], reason=f"{where}: shift of the smile")
        assert (smile.volatility_type() == VolatilityType.Normal) == e["normal"], where
        tolerance.tight(cube.shift(o, s, True), e["cube_shift"], reason=f"{where}: shift")
        tolerance.tight(cube.atm_strike(o, s), e["atm_strike"], reason=f"{where}: strike")
        for x, vol, variance in zip(
            meta["queried_spreads"], e["volatilities"], e["variances"], strict=True
        ):
            tolerance.tight(cube.volatility(o, s, atm + x, True), vol, reason=f"{where}: {x}")
            tolerance.tight(smile.variance(atm + x), variance, reason=f"{where}: variance {x}")


@pytest.mark.parametrize("name", list(_REF["cases"]))
def test_cube_matches_cpp_after_each_step(name: str, subtests: pytest.Subtests) -> None:
    case = _REF["cases"][name]
    market = _Market(case["settings"])
    cube = market.cube
    for i, step in enumerate(case["steps"]):
        if step["action"] is not None:
            market.act(step["action"])
        state = step["state"]
        if state is None:
            continue
        with subtests.test("market", step=i):
            _compare_table(cube.market_vol_cube(), state["market"], "market")
            assert [d.serial for d in cube.option_dates()] == state["option_dates"]
            for t, e in zip(cube.option_times(), state["option_times"], strict=True):
                tolerance.tight(t, e)
        with subtests.test("calibrated to the money", step=i):
            _compare_table(cube.vol_cube_atm_calibrated(), state["atm_calibrated"], "calibrated")
        with subtests.test("sparse", step=i):
            _compare_table(cube.sparse_xabr_parameters(), state["sparse"], "sparse")
        if "dense" in state:
            with subtests.test("dense", step=i):
                _compare_table(cube.dense_xabr_parameters(), state["dense"], "dense")
        with subtests.test("smiles", step=i):
            _compare_smiles(cube, state["smiles"])


@pytest.mark.parametrize("name", list(_REF["failures"]))
def test_failures_match_cpp(name: str) -> None:
    case = _REF["failures"][name]
    if case["construction"] is not None:
        with pytest.raises(LibraryException) as error:
            _Market(case["settings"])
        assert str(error.value) == case["construction"]
        return
    cube = _Market(case["settings"]).cube
    if case["calculation"] is None:
        cube.sparse_xabr_parameters()
    else:
        with pytest.raises(LibraryException) as error:
            cube.sparse_xabr_parameters()
        assert str(error.value) == case["calculation"]
    with pytest.raises(LibraryException) as error:
        cube.smile_section(_period("1Y"), _period("2Y"))
    assert str(error.value) == case["smile"]


@pytest.mark.parametrize("name", list(_REF["recalibration_failures"]))
def test_recalibration_failures_match_cpp(name: str) -> None:
    case = _REF["recalibration_failures"][name]
    cube = _Market(case["settings"]).cube
    if case["calculated"]:
        cube.sparse_xabr_parameters()
    with pytest.raises(LibraryException) as error:
        cube.recalibration(case["beta"], _period(case["swap_tenor"]))
    assert str(error.value) == case["error"]


def test_smile_section_checks_the_range_like_cpp(subtests: pytest.Subtests) -> None:
    cube = _Market(_REF["cases"]["defaults"]["settings"]).cube
    for case in _REF["ranges"]:
        option, swap, extrapolate = _period(case["option"]), _period(case["swap"]), case["extrapolate"]
        with subtests.test(option=case["option"], swap=case["swap"], extrapolate=extrapolate):
            if case["throws"]:
                with pytest.raises(LibraryException, match="is past max"):
                    cube.smile_section(option, swap, extrapolate)
            else:
                cube.smile_section(option, swap, extrapolate)
