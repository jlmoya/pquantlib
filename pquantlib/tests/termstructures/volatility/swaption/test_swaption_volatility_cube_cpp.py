"""The cases that v1.44.1 added to test-suite/swaptionvolatilitycube.cpp, with its market data and its checks."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.indexes.swap.euribor_swap_isda_fix_a import EuriborSwapIsdaFixA
from pquantlib.math import ieee
from pquantlib.math.closeness import close_enough
from pquantlib.math.matrix import Matrix
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.sabr_smile_section import SabrSmileSection
from pquantlib.termstructures.volatility.swaption.sabr_swaption_volatility_cube import (
    SabrSwaptionVolatilityCube,
)
from pquantlib.termstructures.volatility.swaption.swaption_volatility_matrix import (
    SwaptionVolatilityMatrix,
)
from pquantlib.termstructures.volatility.volatility_type import VolatilityType
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.termstructures.yield_.interpolated_zero_curve import InterpolatedZeroCurve
from pquantlib.termstructures.yield_term_structure import YieldTermStructure
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.null_calendar import NullCalendar
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

_TODAY = Date.from_ymd(16, Month.September, 2015)
_ATM_OPTIONS = [
    Period(1, TimeUnit.Months),
    Period(6, TimeUnit.Months),
    Period(1, TimeUnit.Years),
    Period(5, TimeUnit.Years),
    Period(10, TimeUnit.Years),
    Period(30, TimeUnit.Years),
]
_ATM_SWAPS = [Period(n, TimeUnit.Years) for n in (1, 5, 10, 30)]
_ATM_VOLS: Matrix = np.array(
    [
        [0.1300, 0.1560, 0.1390, 0.1220],
        [0.1440, 0.1580, 0.1460, 0.1260],
        [0.1600, 0.1590, 0.1470, 0.1290],
        [0.1640, 0.1470, 0.1370, 0.1220],
        [0.1400, 0.1300, 0.1250, 0.1100],
        [0.1130, 0.1090, 0.1070, 0.0930],
    ],
    dtype=np.float64,
)
_OPTIONS = [Period(n, TimeUnit.Years) for n in (1, 10, 30)]
_SWAPS = [Period(n, TimeUnit.Years) for n in (2, 10, 30)]
_SECTIONS = len(_OPTIONS) * len(_SWAPS)
_STRIKE_SPREADS = [-0.020, -0.005, 0.000, 0.005, 0.020]
_VOL_SPREADS = [
    [0.0599, 0.0049, 0.0000, -0.0001, 0.0127],
    [0.0729, 0.0086, 0.0000, -0.0024, 0.0098],
    [0.0738, 0.0102, 0.0000, -0.0039, 0.0065],
    [0.0465, 0.0063, 0.0000, -0.0032, -0.0010],
    [0.0558, 0.0084, 0.0000, -0.0050, -0.0057],
    [0.0576, 0.0083, 0.0000, -0.0043, -0.0014],
    [0.0437, 0.0059, 0.0000, -0.0030, -0.0006],
    [0.0533, 0.0078, 0.0000, -0.0045, -0.0046],
    [0.0545, 0.0079, 0.0000, -0.0042, -0.0020],
]


@pytest.fixture(autouse=True)
def _today() -> None:  # pyright: ignore[reportUnusedFunction]
    ObservableSettings().evaluation_date = _TODAY


def _atm_matrix(
    volatilities: Matrix,
    volatility_type: VolatilityType,
    shifts: Matrix | None = None,
) -> SwaptionVolatilityMatrix:
    return SwaptionVolatilityMatrix(
        business_day_convention=BusinessDayConvention.ModifiedFollowing,
        option_tenors=_ATM_OPTIONS,
        swap_tenors=_ATM_SWAPS,
        volatilities=[[SimpleQuote(float(v)) for v in row] for row in volatilities],
        calendar=TARGET(),
        day_counter=Actual365Fixed(),
        settlement_days=0,
        volatility_type=volatility_type,
        shifts=None if shifts is None else [[float(s) for s in row] for row in shifts],
    )


def _cube(
    atm: SwaptionVolatilityMatrix,
    vol_spreads: Sequence[Sequence[float]],
    curve: YieldTermStructure,
    *,
    is_atm_calibrated: bool,
    **arguments: Any,
) -> SabrSwaptionVolatilityCube:
    guess = [[SimpleQuote(p) for p in (0.05, 0.5, 0.4, 0.0)] for _ in range(_SECTIONS)]
    return SabrSwaptionVolatilityCube(
        atm_vol_structure=atm,
        option_tenors=_OPTIONS,
        swap_tenors=_SWAPS,
        strike_spreads=_STRIKE_SPREADS,
        vol_spreads=[[SimpleQuote(v) for v in row] for row in vol_spreads],
        swap_index_base=EuriborSwapIsdaFixA(Period(2, TimeUnit.Years), curve),
        short_swap_index_base=EuriborSwapIsdaFixA(Period(1, TimeUnit.Years), curve),
        vega_weighted_smile_fit=False,
        sabr_initial_guess=[guess[i : i + len(_SWAPS)] for i in range(0, _SECTIONS, len(_SWAPS))],
        is_parameter_fixed=(False, True, False, False),
        is_atm_calibrated=is_atm_calibrated,
        **arguments,
    )


def _sabr_smile(
    option_time: float, row: Sequence[float], shift: float, volatility_type: VolatilityType
) -> SabrSmileSection:
    """The smile of one row of the parameters of a cube."""
    alpha, beta, nu, rho, forward = row[2:7]
    return SabrSmileSection(
        exercise_time=option_time,
        forward=forward,
        sabr_params=(alpha, beta, nu, rho),
        shift=shift,
        volatility_type=volatility_type,
    )


def _find_row(matrix: Matrix, option_time: float, swap_length: float) -> int:
    for i, row in enumerate(matrix):
        if close_enough(float(row[0]), swap_length) and close_enough(float(row[1]), option_time):
            return i
    raise AssertionError("parameter row not found")


def test_sabr_normal_two_pass_uses_strike_spread_moneyness() -> None:
    """``testSabrNormalTwoPassUsesStrikeSpreadMoneyness`` (swaptionvolatilitycube.cpp:194-314)."""
    dates = [_TODAY, *(TARGET().advance(_TODAY, n, TimeUnit.Years) for n in (1, 5, 15, 70))]
    curve = InterpolatedZeroCurve(
        dates, [0.01, 0.015, 0.025, 0.035, 0.045], Actual365Fixed(), TARGET()
    )
    atm = _atm_matrix(0.05 * _ATM_VOLS, VolatilityType.Normal)
    cube = _cube(atm, [[0.03 * v for v in row] for row in _VOL_SPREADS], curve, is_atm_calibrated=True)

    target_option = target_swap = Period(5, TimeUnit.Years)
    target_time = atm.time_from_reference(atm.option_date_from_tenor(target_option))
    target_length = atm.swap_length(target_swap)
    target_forward = cube.atm_strike(target_option, target_swap)
    target_strike_spread = 0.02
    target_strike = target_forward + target_strike_spread

    sparse = cube.sparse_xabr_parameters()
    option_nodes = [
        atm.time_from_reference(atm.option_date_from_tenor(Period(n, TimeUnit.Years))) for n in (1, 10)
    ]
    swap_nodes = [atm.swap_length(Period(n, TimeUnit.Years)) for n in (2, 10)]

    def interpolated_spread(source_strike: Callable[[float], float]) -> float:
        corner = [[0.0, 0.0], [0.0, 0.0]]
        for i, t in enumerate(option_nodes):
            for j, length in enumerate(swap_nodes):
                row = [float(x) for x in sparse[_find_row(sparse, t, length)]]
                forward = row[6]
                smile = _sabr_smile(t, row, 0.0, VolatilityType.Normal)
                corner[i][j] = smile.volatility(source_strike(forward)) - atm.volatility(
                    t, length, forward, True
                )
        v = (target_time - option_nodes[0]) / (option_nodes[1] - option_nodes[0])
        w = (target_length - swap_nodes[0]) / (swap_nodes[1] - swap_nodes[0])
        return (1.0 - v) * ((1.0 - w) * corner[0][0] + w * corner[0][1]) + v * (
            (1.0 - w) * corner[1][0] + w * corner[1][1]
        )

    dense = cube.vol_cube_atm_calibrated()
    actual = float(dense[_find_row(dense, target_time, target_length), 6])
    target_atm = atm.volatility(target_time, target_length, target_forward, True)
    assert __import__('tolspy3').under((actual), (target_atm + interpolated_spread(lambda f: f + target_strike_spread)), (1.0e-12), True, 'pquantlib/tests/termstructures/volatility/swaption/test_swaption_volatility_cube_cpp.py:185')
    ratio = target_atm + interpolated_spread(lambda f: f * target_strike / target_forward)
    assert abs(actual - ratio) > 1.0e-8


@pytest.mark.parametrize(
    ("volatility_type", "smile_spreads"),
    [
        (VolatilityType.ShiftedLognormal, [0.045, 0.015, 0.0, 0.010, 0.030]),
        (VolatilityType.Normal, [0.00135, 0.00045, 0.0, 0.00030, 0.00090]),
    ],
)
def test_sabr_atm_calibration_with_asymmetric_smile(
    volatility_type: VolatilityType, smile_spreads: list[float]
) -> None:
    """``testSabrAtmCalibrationWithAsymmetricSmile`` (swaptionvolatilitycube.cpp:316-501)."""
    normal = volatility_type == VolatilityType.Normal
    if normal:
        atm = _atm_matrix(0.05 * _ATM_VOLS, volatility_type)
    else:
        shifts: Matrix = np.array(
            [[0.001 * (i + 2 * j) for j in range(len(_ATM_SWAPS))] for i in range(len(_ATM_OPTIONS))]
        )
        atm = _atm_matrix(_ATM_VOLS, volatility_type, shifts)
    curve = FlatForward(None, SimpleQuote(0.05), Actual365Fixed(), settlement_days=0, calendar=NullCalendar())
    vol_spreads = [smile_spreads] * _SECTIONS

    def distances_to_the_money(cube: SabrSwaptionVolatilityCube) -> list[float]:
        distances: list[float] = []
        for option in _OPTIONS:
            for swap in _SWAPS:
                strike = cube.atm_strike(option, swap)
                expected = atm.volatility(option, swap, strike, True)
                distances.append(abs(cube.volatility(option, swap, strike, True) - expected))
        return distances

    cube = _cube(atm, vol_spreads, curve, is_atm_calibrated=True, single_pass_calibration=True)
    assert max(distances_to_the_money(cube)) < 1.0e-10
    for option in _OPTIONS:
        for swap in _SWAPS:
            smile = cube.smile_section(option, swap)
            assert isinstance(smile, SabrSmileSection)
            assert __import__('tolspy3').under((smile.beta()), (0.5), (1.0e-12), True, 'pquantlib/tests/termstructures/volatility/swaption/test_swaption_volatility_cube_cpp.py:227')

    parameters = cube.dense_xabr_parameters()
    market_vols = cube.vol_cube_atm_calibrated()
    has_ratio_moneyness_adjustment = False
    for row, vols in zip(parameters.tolist(), market_vols.tolist(), strict=True):
        swap_length, option_time = row[:2]
        forward, rms_error, max_error = row[6:9]
        smile = _sabr_smile(option_time, row, atm.shift(option_time, swap_length), volatility_type)
        errors = [smile.volatility(forward + x) - v for x, v in zip(_STRIKE_SPREADS, vols[2:], strict=True)]
        rms = ieee.sqrt(sum(e * e for e in errors) / (len(errors) - 1))
        assert __import__('tolspy3').under((rms_error), (rms), (1.0e-12), True, 'pquantlib/tests/termstructures/volatility/swaption/test_swaption_volatility_cube_cpp.py:238')
        assert __import__('tolspy3').under((max_error), (max(abs(e) for e in errors)), (1.0e-12), True, 'pquantlib/tests/termstructures/volatility/swaption/test_swaption_volatility_cube_cpp.py:239')

        atm_vol = atm.volatility(option_time, swap_length, forward, True)
        moves = [abs(v - atm_vol - s) for v, s in zip(vols[2:], smile_spreads, strict=True)]
        if normal:
            assert max(moves) < 1.0e-12
        has_ratio_moneyness_adjustment |= max(moves) > 1.0e-10
    assert has_ratio_moneyness_adjustment != normal

    two_passes = _cube(atm, vol_spreads, curve, is_atm_calibrated=True)
    assert max(distances_to_the_money(two_passes)) > 1.0e-8

    unanchored = _cube(atm, vol_spreads, curve, is_atm_calibrated=False, single_pass_calibration=True)
    assert max(distances_to_the_money(unanchored)) > 1.0e-8

    if not normal:
        largest_calibration_error = float(unanchored.dense_xabr_parameters()[:, 7].max())
        largest_anchored_error = float(parameters[:, 7].max())
        assert largest_anchored_error > largest_calibration_error
        _cube(
            atm,
            vol_spreads,
            curve,
            is_atm_calibrated=True,
            max_error_tolerance=0.5 * (largest_calibration_error + largest_anchored_error),
            error_accept=0.0020,
            single_pass_calibration=True,
        ).dense_xabr_parameters()
