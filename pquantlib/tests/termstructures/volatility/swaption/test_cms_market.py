"""CmsMarket and CmsMarketCalibration against C++.

An optimizer that only visits given points shows the objective functions of the calibration
without the noise of a fit. Reference:
``migration-harness/cpp/probes/java/termstructures/volatility/cms_market_probe.cpp``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, cast

import numpy as np
import pytest

from pquantlib.cashflows.cms_coupon_pricer import CmsCouponPricer
from pquantlib.cashflows.floating_rate_coupon import FloatingRateCoupon
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.indexes.ibor.euribor import Euribor
from pquantlib.indexes.swap.euribor_swap_isda_fix_a import EuriborSwapIsdaFixA
from pquantlib.math.optimization.end_criteria import EndCriteria, Type
from pquantlib.math.optimization.levenberg_marquardt import LevenbergMarquardt
from pquantlib.math.optimization.optimization_method import OptimizationMethod
from pquantlib.math.optimization.problem import Problem
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.pricingengines.conundrum_pricer import AnalyticHaganPricer, YieldCurveModel
from pquantlib.quotes.quote import Quote
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.swaption.cms_market import CmsMarket
from pquantlib.termstructures.volatility.swaption.cms_market_calibration import (
    CalibrationType,
    CmsMarketCalibration,
)
from pquantlib.termstructures.volatility.swaption.sabr_swaption_volatility_cube import (
    SabrSwaptionVolatilityCube,
)
from pquantlib.termstructures.volatility.swaption.swaption_constant_vol import ConstantSwaptionVolatility
from pquantlib.termstructures.volatility.swaption.swaption_volatility_matrix import SwaptionVolatilityMatrix
from pquantlib.termstructures.yield_.interpolated_zero_curve import InterpolatedZeroCurve
from pquantlib.testing import tolerance
from pquantlib.testing.reference_reader import load
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

_CASES: dict[str, Any] = {
    c["name"]: c["expected"] for c in load("java/termstructures/volatility/cms/market")["cases"]
}
_REFUSED = [name.removeprefix("refused: ") for name in _CASES if name.startswith("refused: ")]
_CALIBRATIONS = [name.removeprefix("calibration: ") for name in _CASES if name.startswith("calibration: ")]
_TODAY = Date.from_ymd(16, Month.September, 2015)
_END = EndCriteria(100, 10, 1e-8, 1e-8, 1e-8)
_GRID = [[0.5, 0.6], [0.45, 0.55], [0.4, 0.65]]
_CURVE = [[0.5], [0.7], [0.3]]
_CURVES = [[0.5, 0.6], [0.7, 0.45], [0.3, 0.2]]


def _years(*numbers: int) -> list[Period]:
    return [Period(n, TimeUnit.Years) for n in numbers]


def _curve(spread: float) -> InterpolatedZeroCurve:
    dates = [
        _TODAY,
        Date.from_ymd(16, Month.September, 2016),
        Date.from_ymd(17, Month.September, 2018),
        Date.from_ymd(16, Month.September, 2021),
        Date.from_ymd(16, Month.September, 2025),
        Date.from_ymd(16, Month.September, 2041),
    ]
    rates = [r + spread for r in (0.020, 0.023, 0.027, 0.031, 0.034, 0.036)]
    return InterpolatedZeroCurve(dates, rates, Actual365Fixed())


class _Visits(OptimizationMethod):
    """Visits the guess and points around it, and stays at the last one."""

    def __init__(self) -> None:
        self.visited: list[dict[str, Any]] = []

    def minimize(self, problem: Problem, end_criteria: EndCriteria) -> Type:
        del end_criteria
        x = problem.current_value.copy()
        for _ in range(3):
            value = problem.value(x)
            self.visited.append({"x": x.tolist(), "value": value, "values": problem.values(x).tolist()})
            problem.set_current_value(x.copy())
            x = x + 0.01 * np.arange(1, x.size + 1)
        return Type.StationaryPoint


class _Plain(CmsCouponPricer):
    """A pricer that does not know mean reversion."""

    def initialize(self, coupon: FloatingRateCoupon) -> None:
        del coupon

    def swaplet_price(self) -> float:
        return 0.0

    def swaplet_rate(self) -> float:
        return 0.0

    def caplet_price(self, effective_cap: float) -> float:
        del effective_cap
        return 0.0

    def caplet_rate(self, effective_cap: float) -> float:
        del effective_cap
        return 0.0

    def floorlet_price(self, effective_floor: float) -> float:
        del effective_floor
        return 0.0

    def floorlet_rate(self, effective_floor: float) -> float:
        del effective_floor
        return 0.0


class _Setup:
    def __init__(
        self,
        swap_tenors: Sequence[int] = (2, 5),
        atm_calibrated: bool = False,
        mids: Sequence[float] = (),
        swap_lengths: Sequence[int] = (1, 2, 3),
    ) -> None:
        ObservableSettings().evaluation_date = _TODAY
        tenors, lengths = _years(*swap_tenors), _years(*swap_lengths)
        forwarding = _curve(0.0)
        constant = ConstantSwaptionVolatility(
            business_day_convention=BusinessDayConvention.Following,
            volatility=SimpleQuote(0.3),
            calendar=TARGET(),
            day_counter=Actual365Fixed(),
            settlement_days=0,
        )
        self.pricers: list[CmsCouponPricer] = [
            AnalyticHaganPricer(constant, YieldCurveModel.NonParallelShifts, SimpleQuote(0.01)) for _ in tenors
        ]
        self.spreads: list[list[SimpleQuote]] = []
        self.weights: list[list[float]] = []
        for i in range(len(lengths)):
            row: list[SimpleQuote] = []
            for j in range(len(tenors)):
                bid = mids[i * len(tenors) + j] - 0.0001 if mids else 0.0010 + 0.0008 * j + 0.0003 * i
                row += [SimpleQuote(bid), SimpleQuote(bid + 0.0002 + 0.0001 * (i * j))]
            self.spreads.append(row)
            self.weights.append([1.0 + 0.5 * i + 0.25 * j for j in range(len(tenors))])
        self.market = CmsMarket(
            lengths,
            [EuriborSwapIsdaFixA(p, forwarding) for p in tenors],
            Euribor(Period(6, TimeUnit.Months), forwarding),
            self.spreads,
            self.pricers,
            _curve(-0.004),
        )
        atm = SwaptionVolatilityMatrix(
            business_day_convention=BusinessDayConvention.Following,
            option_tenors=[Period(6, TimeUnit.Months), *_years(1, 2, 3)],
            swap_tenors=_years(1, 2, 3, 5),
            volatilities=[
                [0.31, 0.30, 0.285, 0.27],
                [0.30, 0.29, 0.275, 0.262],
                [0.28, 0.272, 0.26, 0.25],
                [0.262, 0.255, 0.246, 0.238],
            ],
            calendar=TARGET(),
            day_counter=Actual365Fixed(),
            reference_date=_TODAY,
        )
        vol_spreads = [
            [0.071, 0.024, 0.001, -0.009, -0.007],
            [0.064, 0.022, 0.0, -0.008, -0.006],
            [0.052, 0.019, 0.0, -0.007, -0.0065],
            [0.047, 0.017, -0.001, -0.0065, -0.006],
        ]
        # With fixed parameters the cube is a function of the betas without the noise of a fit.
        self.cube = SabrSwaptionVolatilityCube(
            atm_vol_structure=atm,
            option_tenors=_years(1, 3),
            swap_tenors=_years(2, 5),
            strike_spreads=[-0.015, -0.0075, 0.0, 0.0075, 0.015],
            vol_spreads=[[SimpleQuote(x) for x in row] for row in vol_spreads],
            swap_index_base=EuriborSwapIsdaFixA(Period(5, TimeUnit.Years), forwarding),
            short_swap_index_base=EuriborSwapIsdaFixA(Period(1, TimeUnit.Years), forwarding),
            sabr_initial_guess=[
                [[0.05, 0.5, 0.45, -0.1], [0.045, 0.55, 0.4, -0.15]],
                [[0.048, 0.45, 0.35, -0.05], [0.04, 0.5, 0.3, -0.2]],
            ],
            is_parameter_fixed=(True, True, True, True),
            is_atm_calibrated=atm_calibrated,
            max_error_tolerance=10.0,
        )
        self.cube.enable_extrapolation()
        self.cube.sparse_xabr_parameters()

    def calibration(self, calibration_type: CalibrationType = CalibrationType.OnSpread) -> CmsMarketCalibration:
        return CmsMarketCalibration(self.cube, self.market, self.weights, calibration_type)


def _compare(actual: object, expected: Any, where: str) -> None:
    if isinstance(expected, list):
        assert isinstance(actual, list | np.ndarray)
        values = cast(Sequence[object], actual)
        items = cast(list[Any], expected)
        assert len(values) == len(items), where
        for i, (a, e) in enumerate(zip(values, items, strict=True)):
            _compare(a, e, f"{where}[{i}]")
    else:
        assert isinstance(actual, float | int)
        tolerance.tight(float(actual), expected, reason=where)


def _check_market(s: _Setup, name: str) -> None:
    expected = _CASES[f"market: {name}"]
    weights = np.array(s.weights)
    _compare(s.market.browse(), expected["browse"], "browse")
    _compare(s.market.implied_cms_spreads(), expected["spreads"], "spreads")
    _compare(s.market.spread_errors(), expected["spread_errors"], "spread errors")
    errors = [
        s.market.weighted_spread_error(weights),
        s.market.weighted_spot_npv_error(weights),
        s.market.weighted_fwd_npv_error(weights),
    ]
    _compare(errors, expected["errors"], "errors")
    weighted = [
        s.market.weighted_spread_errors(weights),
        s.market.weighted_spot_npv_errors(weights),
        s.market.weighted_fwd_npv_errors(weights),
    ]
    _compare(weighted, expected["weighted"], "weighted errors")


def test_market_matches_cpp_after_each_change() -> None:
    s = _Setup()
    _check_market(s, "as built")
    s.market.reprice(s.cube, 0.03)
    _check_market(s, "repriced with mean reversion")
    s.market.reprice(s.cube, None)
    _check_market(s, "repriced without mean reversion")
    s.spreads[0][0].set_value(0.0030)
    _check_market(s, "another bid")


type _Calibrate = Callable[[CmsMarketCalibration, OptimizationMethod], object]

_ON_SPREAD, _ON_PRICE, _ON_FORWARD = CalibrationType
_CALIBRATE: dict[str, tuple[Callable[[], _Setup], CalibrationType, _Calibrate]] = {
    "a beta per tenor": (_Setup, _ON_SPREAD, lambda c, m: c.compute(_END, m, [0.5, 0.6, 0.02], False)),
    "a beta per tenor, fixed mean reversion": (
        _Setup, _ON_PRICE, lambda c, m: c.compute(_END, m, [0.5, 0.6, 0.02], True),
    ),
    "a beta per tenor, no mean reversion": (
        lambda: _Setup(atm_calibrated=True), _ON_FORWARD, lambda c, m: c.compute(_END, m, [0.5, 0.6], True),
    ),
    "a beta per tenor and length": (
        _Setup, _ON_FORWARD, lambda c, m: c.compute_by_length(_END, m, _GRID, False, 0.02),
    ),
    "a beta per tenor and length, fixed mean reversion": (
        _Setup, _ON_SPREAD, lambda c, m: c.compute_by_length(_END, m, _GRID, True, 0.02),
    ),
    "a beta per tenor and length, no mean reversion": (
        _Setup, _ON_PRICE, lambda c, m: c.compute_by_length(_END, m, _GRID, True),
    ),
    "one tenor, free mean reversion": (
        lambda: _Setup((5,)), _ON_SPREAD,
        lambda c, m: c.compute_by_length(_END, m, [[0.5], [0.45], [0.4]], False, 0.02),
    ),
    "parametric betas, fixed mean reversion": (
        lambda: _Setup((5,)), _ON_SPREAD, lambda c, m: c.compute_parametric(_END, m, _CURVE, True, 0.02),
    ),
    "parametric betas, no mean reversion": (
        lambda: _Setup((5,)), _ON_PRICE, lambda c, m: c.compute_parametric(_END, m, _CURVE, True),
    ),
    "parametric betas, free mean reversion": (
        lambda: _Setup((5,)), _ON_SPREAD, lambda c, m: c.compute_parametric(_END, m, _CURVE, False, 0.02),
    ),
    "two curves of betas, fixed mean reversion": (
        _Setup, _ON_FORWARD, lambda c, m: c.compute_parametric(_END, m, _CURVES, True, 0.02),
    ),
    "two curves of betas, no mean reversion": (
        _Setup, _ON_SPREAD, lambda c, m: c.compute_parametric(_END, m, _CURVES, True),
    ),
    "two curves of betas, free mean reversion": (
        _Setup, _ON_PRICE, lambda c, m: c.compute_parametric(_END, m, _CURVES, False, 0.02),
    ),
    "two curves of betas, four swap lengths": (
        lambda: _Setup(swap_lengths=(1, 2, 3, 5)), _ON_SPREAD,
        lambda c, m: c.compute_parametric(_END, m, _CURVES, False, 0.02),
    ),
}


@pytest.mark.parametrize("name", _CALIBRATIONS)
def test_calibration_matches_cpp(name: str) -> None:
    expected = _CASES[f"calibration: {name}"]
    make, calibration_type, calibrate = _CALIBRATE[name]
    c = make().calibration(calibration_type)
    visits = _Visits()
    result = calibrate(c, visits)
    for actual, e in zip(visits.visited, expected["visited"], strict=True):
        for key in ("x", "values", "value"):
            _compare(actual[key], e[key], key)
    _compare(result, expected["result"], "result")
    _compare(c.error, expected["error"], "error")
    assert c.end_criteria == expected["end_criteria"]
    _compare(c.sparse_sabr_parameters, expected["sparse"], "sparse")
    _compare(c.dense_sabr_parameters, expected["dense"], "dense")
    _compare(c.browse_cms_market, expected["browse"], "browse")


def test_fit_matches_cpp() -> None:
    expected = _CASES["fit"]
    s = _Setup(mids=[0.004195, 0.00844, 0.00403, 0.00782, 0.003535, 0.00693])
    c = s.calibration()
    result = c.compute(_END, LevenbergMarquardt(1e-8, 1e-10, 1e-10), [0.7, 0.7, 0.02], True)
    _compare(result, expected["result"], "result")
    _compare(c.error, expected["error"], "error")
    assert c.end_criteria == expected["end_criteria"]
    _compare(c.browse_cms_market, expected["browse"], "browse")


def _market(s: _Setup, rows: int, columns: int, pricers: list[CmsCouponPricer]) -> CmsMarket:
    del s
    forwarding = _curve(0.0)
    spreads: list[list[Quote]] = [[SimpleQuote(0.001) for _ in range(columns)] for _ in range(rows)]
    return CmsMarket(
        _years(1, 2),
        [EuriborSwapIsdaFixA(p, forwarding) for p in _years(2, 5)],
        Euribor(Period(6, TimeUnit.Months), forwarding),
        spreads,
        pricers,
        forwarding,
    )


def _calibration(s: _Setup, rows: int, columns: int) -> CmsMarketCalibration:
    return CmsMarketCalibration(s.cube, s.market, np.ones((rows, columns)), CalibrationType.OnSpread)


def _halves(rows: int, columns: int) -> list[list[float]]:
    return [[0.5] * columns] * rows


_REFUSE: dict[str, Callable[[_Setup], object]] = {
    "columns of spreads": lambda s: _market(s, 3, 3, s.pricers[:1]),
    "rows of spreads": lambda s: _market(s, 3, 4, s.pricers[:1]),
    "pricers": lambda s: _market(s, 2, 4, s.pricers[:1]),
    "mean reversion of another pricer": lambda s: _market(s, 2, 4, [s.pricers[0], _Plain()]).reprice(s.cube, 0.02),
    "rows of weights": lambda s: _calibration(s, 2, 3),
    "columns of weights": lambda s: _calibration(s, 3, 3),
    "no guess of the mean reversion": lambda s: s.calibration().compute(_END, _Visits(), [0.5] * 2, False),
    "size of the guess": lambda s: s.calibration().compute(_END, _Visits(), [0.5] * 4, True),
    "grid without guess of the mean reversion": lambda s: s.calibration().compute_by_length(
        _END, _Visits(), _halves(3, 2), False
    ),
    "columns of the grid": lambda s: s.calibration().compute_by_length(_END, _Visits(), _halves(2, 3), True),
    "rows of the grid": lambda s: s.calibration().compute_by_length(_END, _Visits(), _halves(2, 2), True),
    "parametric without guess of the mean reversion": lambda s: s.calibration().compute_parametric(
        _END, _Visits(), _halves(3, 2), False
    ),
    "columns of the parameters": lambda s: s.calibration().compute_parametric(_END, _Visits(), _halves(2, 3), True),
    "rows of the parameters": lambda s: s.calibration().compute_parametric(_END, _Visits(), _halves(2, 2), True),
}


@pytest.mark.parametrize("name", _REFUSED)
def test_refusals_match_cpp(name: str) -> None:
    s = _Setup()
    with pytest.raises(LibraryException) as refused:
        _REFUSE[name](s)
    assert str(refused.value) == _CASES[f"refused: {name}"]
