"""The cases of the calibration in test-suite/cms.cpp, with its market data and its checks.

# C++ parity: test-suite/cms.cpp (v1.44.1).

The other cases of the file are in ``tests/cpp_suite/cashflows/test_cms.py``.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.indexes.ibor.euribor import Euribor
from pquantlib.indexes.swap.euribor_swap_isda_fix_a import EuriborSwapIsdaFixA
from pquantlib.math.optimization.end_criteria import EndCriteria
from pquantlib.math.optimization.levenberg_marquardt import LevenbergMarquardt
from pquantlib.math.optimization.simplex import Simplex
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.pricingengines.conundrum_pricer import AnalyticHaganPricer, YieldCurveModel
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.swaption.cms_market import CmsMarket
from pquantlib.termstructures.volatility.swaption.cms_market_calibration import (
    CalibrationType,
    CmsMarketCalibration,
)
from pquantlib.termstructures.volatility.swaption.sabr_swaption_volatility_cube import (
    SabrSwaptionVolatilityCube,
)
from pquantlib.termstructures.volatility.swaption.swaption_volatility_matrix import (
    SwaptionVolatilityMatrix,
)
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit


def _years(*numbers: int) -> list[Period]:
    return [Period(n, TimeUnit.Years) for n in numbers]


class _CommonVars:
    """``CommonVars`` (cms.cpp:55-249), as far as the calibration needs it."""

    def __init__(self) -> None:
        today = Date.from_ymd(16, Month.September, 2015)
        ObservableSettings().evaluation_date = today
        self.term_structure = FlatForward(today, SimpleQuote(0.05), Actual365Fixed())
        self.ibor_index = Euribor(Period(6, TimeUnit.Months), self.term_structure)
        self.atm_vol = SwaptionVolatilityMatrix(
            business_day_convention=BusinessDayConvention.Following,
            option_tenors=[Period(1, TimeUnit.Months), Period(6, TimeUnit.Months), *_years(1, 5, 10, 30)],
            swap_tenors=_years(1, 5, 10, 30),
            volatilities=[
                [0.1300, 0.1560, 0.1390, 0.1220],
                [0.1440, 0.1580, 0.1460, 0.1260],
                [0.1600, 0.1590, 0.1470, 0.1290],
                [0.1640, 0.1470, 0.1370, 0.1220],
                [0.1400, 0.1300, 0.1250, 0.1100],
                [0.1130, 0.1090, 0.1070, 0.0930],
            ],
            calendar=TARGET(),
            day_counter=Actual365Fixed(),
            settlement_days=0,
        )
        vol_spreads = [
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
        self.sabr_vol_cube = SabrSwaptionVolatilityCube(
            atm_vol_structure=self.atm_vol,
            option_tenors=_years(1, 10, 30),
            swap_tenors=_years(2, 10, 30),
            strike_spreads=[-0.020, -0.005, 0.000, 0.005, 0.020],
            vol_spreads=[[SimpleQuote(v) for v in row] for row in vol_spreads],
            swap_index_base=EuriborSwapIsdaFixA(Period(10, TimeUnit.Years), self.term_structure),
            short_swap_index_base=EuriborSwapIsdaFixA(Period(2, TimeUnit.Years), self.term_structure),
            vega_weighted_smile_fit=False,
            sabr_initial_guess=[[[0.2, 0.5, 0.4, 0.0]] * 3] * 3,
            is_parameter_fixed=(False, True, False, False),
            is_atm_calibrated=False,
        )
        self.sabr_vol_cube.enable_extrapolation()
        self.analytic_pricer = AnalyticHaganPricer(self.atm_vol, YieldCurveModel.Standard, SimpleQuote(0.0))


def test_cms_market_calibration() -> None:
    """# C++ parity: test-suite/cms.cpp, testCmsMarketCalibration."""
    common = _CommonVars()
    cube = common.sabr_vol_cube
    calibration_tenor = _years(2)[0]
    market = CmsMarket(
        _years(1, 5, 10, 20),
        [EuriborSwapIsdaFixA(calibration_tenor, common.term_structure)],
        common.ibor_index,
        [
            [SimpleQuote(bid), SimpleQuote(ask)]
            for bid, ask in ((0.01, 0.011), (0.012, 0.013), (0.014, 0.015), (0.016, 0.017))
        ],
        [common.analytic_pricer],
        common.term_structure,
    )
    weights = np.ones((4, 1))
    end = EndCriteria(20, 10, 1e-6, 1e-6, 1e-6)
    method = LevenbergMarquardt(1e-8, 1e-8, 1e-8)

    c = CmsMarketCalibration
    assert math.isclose(c.beta_transform_direct(c.beta_transform_inverse(0.5)), 0.5, rel_tol=1e-14)
    assert c.beta_transform_direct(20.0) == 0.000001
    assert c.beta_transform_direct(-20.0) == 0.000001
    assert math.isclose(c.reversion_transform_direct(c.reversion_transform_inverse(0.01)), 0.01, rel_tol=1e-14)

    for calibration_type in CalibrationType:
        calibration = CmsMarketCalibration(cube, market, weights, calibration_type)
        result = calibration.compute(end, method, [0.5, 0.01], False)
        assert result.shape == (2,)
        assert 0.0 < result[0] < 1.0
        assert result[1] >= 0.0
        assert math.isfinite(calibration.error)
        assert calibration.error < 1.0

    fixed = CmsMarketCalibration(cube, market, weights, CalibrationType.OnSpread)
    result = fixed.compute(end, method, [0.5, 0.01], True)
    assert result.shape == (2,)
    assert result[1] == 0.01

    grid = np.full((4, 1), 0.5)
    by_length = fixed.compute_by_length(end, method, grid, True, 0.01)
    assert by_length.shape == (4, 2)
    assert by_length[0, 1] == 0.01
    assert fixed.compute_by_length(end, Simplex(0.1), grid, False, 0.01).shape == (4, 2)

    curve = [[0.5], [0.5], [0.1]]
    parametric = fixed.compute_parametric(end, method, curve, True, 0.01)
    assert parametric.shape == (3, 2)
    assert parametric[0, 1] == 0.01
    parametric = fixed.compute_parametric(end, method, curve, False, 0.01)
    assert parametric.shape == (3, 2)
    assert parametric[0, 1] >= 0.0

    refused: list[Callable[[], object]] = [
        lambda: CmsMarketCalibration(cube, market, np.ones((2, 1)), CalibrationType.OnSpread),
        lambda: CmsMarketCalibration(cube, market, np.ones((1, 2)), CalibrationType.OnSpread),
        lambda: fixed.compute(end, method, [0.5], False),
        lambda: fixed.compute_by_length(end, method, np.full((5, 1), 0.5), True, 0.01),
        lambda: fixed.compute_parametric(end, method, np.full((2, 1), 0.5), True, 0.01),
    ]
    for f in refused:
        with pytest.raises(LibraryException):
            f()


def test_sabr_cube_recalibration_initializes_lazily() -> None:
    """# C++ parity: test-suite/cms.cpp, testSabrCubeRecalibrationInitializesLazily."""
    cube = _CommonVars().sabr_vol_cube
    cube.recalibration([0.5] * 3, _years(2)[0])
