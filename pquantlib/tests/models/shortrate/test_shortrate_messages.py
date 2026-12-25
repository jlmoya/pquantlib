"""Checks, calibration of parts, traces and swaption helpers of the short rate models, against C++."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from typing import Any, Final

import pytest

from pquantlib.cashflows.rate_averaging import RateAveraging
from pquantlib.currencies.europe import EURCurrency
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.thirty_360 import Convention, Thirty360
from pquantlib.indexes.ibor.eonia import Eonia
from pquantlib.indexes.ibor.euribor import Euribor
from pquantlib.indexes.overnight_indexed_swap_index import OvernightIndexedSwapIndex
from pquantlib.indexes.swap.euribor_swap_isda_fix_a import EuriborSwapIsdaFixA
from pquantlib.math.optimization.end_criteria import EndCriteria
from pquantlib.math.optimization.levenberg_marquardt import LevenbergMarquardt
from pquantlib.models.calibration_helper import CalibrationErrorType
from pquantlib.models.shortrate.onefactor.cox_ingersoll_ross import CoxIngersollRoss
from pquantlib.models.shortrate.onefactor.extended_cox_ingersoll_ross import ExtendedCoxIngersollRoss
from pquantlib.models.shortrate.onefactor.gsr import Gsr
from pquantlib.models.shortrate.onefactor.hull_white import HullWhite
from pquantlib.models.shortrate.onefactor.markov_functional import (
    Adjustments,
    CustomSmileFactory,
    CustomSmileSection,
    MarkovFunctional,
    MarkovFunctionalSettings,
)
from pquantlib.models.swaption_helper import SwaptionHelper
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.payoffs import OptionType
from pquantlib.pricingengines.swaption.gaussian1d_jamshidian_swaption_engine import (
    Gaussian1dJamshidianSwaptionEngine,
)
from pquantlib.pricingengines.swaption.jamshidian_swaption_engine import JamshidianSwaptionEngine
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.optionlet.constant_optionlet_vol import ConstantOptionletVolatility
from pquantlib.termstructures.volatility.smile_section import SmileSection
from pquantlib.termstructures.volatility.swaption.swaption_constant_vol import ConstantSwaptionVolatility
from pquantlib.termstructures.volatility.volatility_type import VolatilityType
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing.reference_reader import load
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit
from tests.outcomes import check, outcome

_TODAY: Final = Date.from_ymd(16, Month.September, 2015)
_CASES: Final[dict[str, Any]] = {
    c["name"]: c for c in load("java/models/shortrate/shortrate/messages")["cases"]
}
_YEARS: Final = [Period(n, TimeUnit.Years) for n in range(6)]


def _expected(name: str) -> Any:
    return _CASES[name]["expected"]


def _names(start: str) -> list[str]:
    return [name for name in _CASES if name.startswith(start)]


def _flat(rate: float) -> FlatForward:
    return FlatForward(_TODAY, SimpleQuote(rate), Actual365Fixed())


def _step_dates() -> list[Date]:
    return [_TODAY + _YEARS[1], _TODAY + _YEARS[2]]


@pytest.mark.parametrize("name", _names("gsr, fixed parameters"))
def test_gsr_fixed_parameters(name: str) -> None:
    reversions: list[float] = _CASES[name]["inputs"]["reversions"]
    model = Gsr(_flat(0.03), _step_dates(), [0.01, 0.011, 0.012], reversions)
    actual = {
        "fixed reversions": model.fixed_reversions(),
        "fixed volatilities": model.fixed_volatilities(),
        "move volatility": model.move_volatility(1),
        "move reversion": model.move_reversion(0),
        "no volatility": outcome(lambda: model.move_volatility(3)),
        "no reversion": outcome(lambda: model.move_reversion(3)),
    }
    check(actual, _expected(name))


def test_gsr_messages() -> None:
    curve, steps, vols = _flat(0.03), _step_dates(), [0.01, 0.011, 0.012]
    actual = [
        outcome(lambda: Gsr(curve, steps, [0.01, 0.02], 0.01)),
        outcome(lambda: Gsr(curve, steps, vols, [0.01, 0.02])),
        outcome(lambda: Gsr(curve, [_TODAY, steps[0]], vols, 0.01)),
        outcome(lambda: Gsr(curve, [steps[0], steps[0]], vols, 0.01)),
    ]
    check(actual, _expected("gsr, messages"))


def test_gsr_calibrated_one_parameter_after_the_other() -> None:
    curve = _flat(0.03)
    model = Gsr(curve, _step_dates(), [0.01, 0.011, 0.012], [0.02, 0.02, 0.02])
    engine = Gaussian1dJamshidianSwaptionEngine(model)
    index = Euribor(Period(6, TimeUnit.Months), curve)

    def helpers(length: int, vols: Sequence[float]) -> list[SwaptionHelper]:
        result = [
            SwaptionHelper(
                _YEARS[i + 1],
                _YEARS[length],
                SimpleQuote(vol),
                index,
                _YEARS[1],
                Thirty360(Convention.European),
                Actual365Fixed(),
                curve,
            )
            for i, vol in enumerate(vols)
        ]
        for helper in result:
            helper.set_pricing_engine(engine)
        return result

    method, criteria = LevenbergMarquardt(), EndCriteria(1000, 10, 1e-8, 1e-8, 1e-8)
    states: list[dict[str, list[float]]] = []
    model.calibrate_volatilities_iterative(helpers(5, [0.35, 0.33, 0.31]), method, criteria)
    states.append({"volatility": list(model.volatility()), "reversion": list(model.reversion())})
    model.calibrate_reversions_iterative(helpers(1, [0.36, 0.35]), method, criteria)
    states.append({"volatility": list(model.volatility()), "reversion": list(model.reversion())})
    check(states, _expected("gsr, one parameter after the other"))


def test_swap_rate_of_an_overnight_index() -> None:
    curve, other = _flat(0.03), _flat(0.02)
    model = Gsr(curve, [], [0.01], 0.02)
    fixing = TARGET().adjust(_TODAY + _YEARS[1])
    actual: list[list[float]] = []
    for forwarding in (None, curve, other):
        index = OvernightIndexedSwapIndex("test", _YEARS[3], 2, EURCurrency(), Eonia(forwarding))
        actual += [
            [
                model.swap_rate(fixing, _YEARS[3], fixing, y, index),
                model.swap_annuity(fixing, _YEARS[3], fixing, y, index),
            ]
            for y in (0.0, 1.0)
        ]
    check(actual, _expected("swap rate of an overnight index"))


def test_evaluation_date_passes_the_fixing() -> None:
    today, fixing = Date.from_ymd(15, Month.January, 2026), Date.from_ymd(27, Month.January, 2026)
    settings = ObservableSettings()
    settings.evaluation_date = today
    curve = FlatForward(today, SimpleQuote(0.03), Actual365Fixed())
    ibor = Euribor(Period(6, TimeUnit.Months), curve)
    swap = EuriborSwapIsdaFixA(_YEARS[5], curve)
    ibor.add_fixing(fixing, 0.051, True)
    swap.add_fixing(fixing, 0.052, True)
    model = Gsr(curve, [], [0.01], 0.02)
    steps: list[dict[str, object]] = []

    def step(name: str) -> None:
        forward_rate = model.forward_rate(fixing, None, 0.0, ibor)
        swap_rate = model.swap_rate(fixing, _YEARS[5], None, 0.0, swap)
        steps.append({"name": name, "forwardRate": forward_rate, "swapRate": swap_rate})

    try:
        step("before")
        model.freeze()
        settings.evaluation_date = Date.from_ymd(10, Month.February, 2026)
        step("frozen")
        model.unfreeze()
        step("thawed")
        settings.evaluation_date = fixing
        step("on the fixing date")
        settings.enforces_todays_historic_fixings = True
        step("today's fixing enforced")
        model.recalculate()
        step("recalculated")
    finally:
        ibor.clear_fixings()
        swap.clear_fixings()
    check(steps, load("java/model/shortrate/gaussian1d/evaluation/date")["cases"][0]["expected"])


def _markov(expiries: list[Date], tenors: list[Period], settings: MarkovFunctionalSettings) -> MarkovFunctional:
    surface = ConstantSwaptionVolatility(
        reference_date=_TODAY,
        calendar=TARGET(),
        business_day_convention=BusinessDayConvention.Following,
        volatility=0.2,
        day_counter=Actual365Fixed(),
    )
    index = EuriborSwapIsdaFixA(_YEARS[1])
    return MarkovFunctional(_flat(0.03), 0.01, [], [0.01], surface, expiries, tenors, index, settings)


def _expiries() -> list[Date]:
    return [TARGET().adjust(_TODAY + _YEARS[1]), TARGET().adjust(_TODAY + _YEARS[2])]


class _Wave(CustomSmileSection):
    """Rates that go up and down with the digital price."""

    def __init__(self, source: SmileSection, atm: float) -> None:
        super().__init__(
            exercise_date=source.exercise_date(),
            day_counter=source.day_counter(),
            reference_date=source.reference_date(),
        )
        self._source = source
        self._atm = atm

    def min_strike(self) -> float:
        return self._source.min_strike()

    def max_strike(self) -> float:
        return self._source.max_strike()

    def atm_level(self) -> float:
        return self._atm

    def _volatility_impl(self, strike: float) -> float:
        return self._source.volatility(strike)

    def inverse_digital_call(self, price: float, discount: float = 1.0) -> float:
        return self._atm * (1.5 + math.sin(6.0 * price / discount))


class _WaveFactory(CustomSmileFactory):
    def smile_section(self, source: SmileSection, atm: float) -> CustomSmileSection:
        return _Wave(source, atm)


def test_markov_functional_messages() -> None:
    expiries, tenors = _expiries(), [_YEARS[2], _YEARS[1]]
    small = MarkovFunctionalSettings(y_grid_points=8, gauss_hermite_points=8)
    three = Adjustments.KahaleSmile | Adjustments.SabrSmile | Adjustments.CustomSmile

    def caplets(dates: list[Date]) -> MarkovFunctional:
        surface = ConstantOptionletVolatility(
            reference_date=_TODAY,
            calendar=TARGET(),
            business_day_convention=BusinessDayConvention.Following,
            volatility=0.2,
            day_counter=Actual365Fixed(),
        )
        index = Euribor(Period(6, TimeUnit.Months))
        return MarkovFunctional.from_caplets(_flat(0.03), 0.01, [], [0.01], surface, dates, index, small)

    settings = [
        MarkovFunctionalSettings(adjustments=three),
        MarkovFunctionalSettings(y_grid_points=0),
        MarkovFunctionalSettings(y_std_devs=-1.5),
        MarkovFunctionalSettings(gauss_hermite_points=0),
        MarkovFunctionalSettings(digital_gap=0.0),
        MarkovFunctionalSettings(market_rate_accuracy=-1e-7),
        MarkovFunctionalSettings(lower_rate_bound=0.01),
        MarkovFunctionalSettings(adjustments=0, lower_rate_bound=3.0),
        MarkovFunctionalSettings(adjustments=Adjustments.CustomSmile),
    ]
    actual = [
        outcome(lambda: _markov(expiries, [_YEARS[1]], small)),
        outcome(lambda: _markov([], [], small)),
        outcome(lambda: caplets([])),
        outcome(lambda: _markov([expiries[0], expiries[0]], tenors, small)),
        outcome(lambda: caplets([expiries[0], expiries[0]])),
        *[outcome(lambda s=s: _markov(expiries, tenors, s)) for s in settings],
    ]
    check(actual, _expected("markov functional, messages"))


_NUMBER: Final = re.compile(r"[-+]?\d+\.?\d*(?:e[-+]?\d+)?")


def _check_trace(actual: str, expected: str, *, rel_tol: float = 1e-12, abs_tol: float = 1e-14) -> None:
    """Texts are equal; numbers with 16 digits are close."""
    lines, wanted = actual.split("\n"), expected.split("\n")
    assert len(lines) == len(wanted)
    for line, other in zip(lines, wanted, strict=True):
        cells, others = line.split(";"), other.split(";")
        numeric = len(others) > 2 and all(_NUMBER.fullmatch(cell) for cell in others[2:])
        if not numeric or other.startswith("Smile moneyness"):
            assert line == other
            continue
        assert len(cells) == len(others)
        dated = other[0].isalpha()
        for i, (cell, value) in enumerate(zip(cells, others, strict=True)):
            if not _NUMBER.fullmatch(value):
                assert cell == value
                continue
            # The last number of a line with a date is a difference of two rates in basis points.
            scale = 1e4 if dated and i == len(others) - 1 else 1.0
            close = math.isclose(float(cell), float(value), rel_tol=rel_tol, abs_tol=scale * abs_tol)
            assert close, f"{cell} != {value} in {other}"


@pytest.mark.parametrize("name", _names("markov functional, trace,"))
def test_markov_functional_trace(name: str) -> None:
    inputs = _CASES[name]["inputs"]
    settings = MarkovFunctionalSettings(
        y_grid_points=inputs["grid"],
        y_std_devs=inputs["std devs"],
        gauss_hermite_points=8,
        digital_gap=inputs["gap"],
        upper_rate_bound=inputs["upper"],
        adjustments=inputs["adjustments"],
        smile_moneyness_checkpoints=inputs["checkpoints"],
        custom_smile_factory=_WaveFactory() if name.endswith("custom") else None,
    )
    expected: dict[str, str] = _expected(name)
    actual = outcome(lambda: str(_markov(_expiries(), [_YEARS[2], _YEARS[1]], settings).model_outputs()))
    if "message" in expected:  # C++ refuses this smile on this platform
        assert actual == expected["message"]
        return
    trace = expected["trace"]
    if name.endswith("kahale"):
        # Rates come from digital prices, differences of two calls over 1e-5: rounding of the calls moves the
        # rates by up to 2.3e-11 (relative) and the premiums by up to 9.3e-13.
        _check_trace(actual, trace, rel_tol=4e-11, abs_tol=1e-12)
    else:
        _check_trace(actual, trace)


def test_markov_functional_trace_of_old_outputs() -> None:
    settings = MarkovFunctionalSettings(y_grid_points=8, gauss_hermite_points=8)
    outputs = _markov(_expiries(), [_YEARS[2], _YEARS[1]], settings).model_outputs()
    outputs.dirty = True
    assert outcome(lambda: str(outputs)) == _expected("markov functional, trace of old outputs")


@pytest.mark.parametrize("name", _names("swaption helper"))
def test_swaption_helper(name: str) -> None:
    inputs = _CASES[name]["inputs"]
    curve, discount = _flat(0.03), _flat(0.02)
    index = Eonia(curve) if inputs["overnight"] else Euribor(Period(6, TimeUnit.Months), curve)
    months = [Period(n, TimeUnit.Months) for n in (18, 60)]
    exercise, end = [TARGET().adjust(_TODAY + p) for p in months]
    maturity: Period | Date
    length: Period | Date
    maturity, length = {
        0: (_YEARS[1], _YEARS[3]),
        1: (exercise, _YEARS[3]),
        2: (exercise, end),
        3: (Date.from_ymd(17, Month.September, 2016), _YEARS[3]),
    }[inputs["dates"]]
    vol = SimpleQuote(0.2)
    helper = SwaptionHelper(
        maturity,
        length,
        vol,
        index,
        _YEARS[1],
        Thirty360(Convention.European),
        Actual365Fixed(),
        discount,
        CalibrationErrorType.RelativePriceError,
        inputs["strike"],
        100.0,
        VolatilityType.ShiftedLognormal,
        0.0,
        settlement_days=inputs["settlement"],
        averaging_method=RateAveraging.Simple if inputs["simple"] else RateAveraging.Compound,
    )
    actual: dict[str, object] = {
        "market value": helper.market_value(),
        "no engine": outcome(helper.model_value),
        "swaption": outcome(lambda: helper.swaption().npv()),
        "black price": helper.black_price(0.3),
    }
    swap = helper.underlying_swap()
    times: list[float] = []
    helper.add_times_to(times)
    actual |= {
        "start": swap.start_date().serial_number(),
        "maturity": swap.maturity_date().serial_number(),
        "fixed rate": swap.fixed_rate(),
        "fair rate": swap.fair_rate(),
        "type": int(swap.swap_type()),
        "coupons": len(swap.floating_leg()),
        "times": [len(times), times[0], times[-1], sum(times)],
    }
    helper.set_pricing_engine(JamshidianSwaptionEngine(HullWhite(discount, 0.05, 0.01)))
    actual |= {"model value": helper.model_value(), "error": helper.calibration_error()}
    vol.set_value(0.0)
    actual |= {"market value at 0": helper.market_value(), "error at 0": helper.calibration_error()}
    check(actual, _expected(name), name)


@pytest.mark.parametrize("name", ["CIR", "extended CIR"])
def test_options_of_cox_ingersoll_ross(name: str) -> None:
    model = CoxIngersollRoss(0.05, 0.1, 0.1, 0.1)
    if name != "CIR":
        model = ExtendedCoxIngersollRoss(_flat(0.05), 0.1, 0.1, 0.1, 0.05)
    options = [
        (0.9, 1.0, 2.0),
        (0.9, 0.0, 2.0),
        (0.9, 1.0, 1.0),
        (1.0, 1.0, 1.0),
        (1.1, 1.0, 1.0),
        (0.9, 0.0, 0.0),
        (1e-3, 1.0, 5.0),
        (2.0, 1.0, 5.0),
    ]
    actual = {
        "values": [
            outcome(lambda t=t, o=o: model.discount_bond_option(t, *o))
            for t in (OptionType.Call, OptionType.Put)
            for o in options
        ],
        "message": outcome(lambda: model.discount_bond_option(OptionType.Call, 0.0, 1.0, 2.0)),
    }
    check(actual, _expected(f"{name}, options"))


class _Flag:
    def __init__(self) -> None:
        self.count = 0

    def update(self) -> None:
        self.count += 1


def test_models_and_their_curve() -> None:
    rate = SimpleQuote(0.05)
    curve = FlatForward(_TODAY, rate, Actual365Fixed())
    extended, hull_white = ExtendedCoxIngersollRoss(curve, 0.1, 0.1, 0.1, 0.05), HullWhite(curve)
    flags = _Flag(), _Flag()
    extended.register_with(flags[0])
    hull_white.register_with(flags[1])
    before = extended.discount_bond_option(OptionType.Call, 0.9, 1.0, 2.0)
    rate.set_value(0.06)
    actual = {
        "extended CIR": flags[0].count,
        "before": before,
        "after": extended.discount_bond_option(OptionType.Call, 0.9, 1.0, 2.0),
    }
    expected = _expected("models and their curve")
    check(actual, {key: expected[key] for key in actual})
    assert flags[1].count > 0
    assert expected["Hull-White"] > 0
