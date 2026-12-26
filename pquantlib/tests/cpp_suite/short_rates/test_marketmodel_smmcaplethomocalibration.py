"""The max homogeneity caplet calibration and its periodic form, in the log-normal market model of coterminal swap rates.

# C++ parity: test-suite/marketmodel_smmcaplethomocalibration.cpp (v1.44.1).
"""

from __future__ import annotations

import numpy as np

from pquantlib.daycounters.simple_day_counter import SimpleDayCounter
from pquantlib.math import ieee
from pquantlib.math.matrix import Matrix, matrix_product
from pquantlib.math.optimization.sphere_cylinder import SphereCylinderOptimizer
from pquantlib.models.marketmodels.correlations.cot_swap_from_fwd_correlation import CotSwapFromFwdCorrelation
from pquantlib.models.marketmodels.correlations.exp_correlations import ExponentialForwardCorrelation
from pquantlib.models.marketmodels.curvestates.lmm_curve_state import LMMCurveState
from pquantlib.models.marketmodels.evolution_description import EvolutionDescription
from pquantlib.models.marketmodels.market_model import MarketModel
from pquantlib.models.marketmodels.models.caplet_coterminal_max_homogeneity import (
    CTSMMCapletMaxHomogeneityCalibration,
)
from pquantlib.models.marketmodels.models.caplet_coterminal_periodic import (
    caplet_swaption_periodic_calibration,
)
from pquantlib.models.marketmodels.models.cot_swap_to_fwd_adapter import CotSwapToFwdAdapter
from pquantlib.models.marketmodels.models.fwd_period_adapter import FwdPeriodAdapter
from pquantlib.models.marketmodels.models.fwd_to_cot_swap_adapter import FwdToCotSwapAdapter
from pquantlib.models.marketmodels.models.piecewise_constant_abcd_variance import (
    PiecewiseConstantAbcdVariance,
)
from pquantlib.models.marketmodels.models.pseudo_root_facade import PseudoRootFacade
from pquantlib.models.marketmodels.models.volatility_interpolation_specifier_abcd import (
    VolatilityInterpolationSpecifierabcd,
)
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.null_calendar import NullCalendar
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.frequency import Frequency
from pquantlib.time.period import Period
from pquantlib.time.schedule import Schedule
from pquantlib.time.time_unit import TimeUnit

_CAPLET_VOLS = [0.1640, 0.1740, 0.1840, 0.1940, 0.1840, 0.1740, 0.1640, 0.1540, 0.1440, 0.1340376439125532]
_DISPLACEMENT = 0.0
_FACTORS = 3


class _Setup:
    """``setup()``, whose results are global variables in C++, and what each case makes of them."""

    def __init__(self) -> None:
        today = ObservableSettings().evaluation_date_or_today()
        dates = Schedule.from_rule(
            today,
            today + Period(66, TimeUnit.Months),
            Period.from_frequency(Frequency.Semiannual),
            NullCalendar(),
            BusinessDayConvention.Following,
            BusinessDayConvention.Following,
            DateGeneration.Backward,
            False,
        )
        day_counter = SimpleDayCounter()
        self.rate_times = [day_counter.year_fraction(today, dates[i]) for i in range(1, len(dates))]
        self.rates = len(self.rate_times) - 1
        self.evolution = EvolutionDescription(self.rate_times)
        self.state = LMMCurveState(self.rate_times)
        self.state.set_on_forward_rates([0.03 + 0.0025 * i for i in range(self.rates)])
        long_term_correlation = 0.5
        beta = 0.2
        forward_correlation = ExponentialForwardCorrelation(self.rate_times, long_term_correlation, beta)
        self.correlation = CotSwapFromFwdCorrelation(forward_correlation, self.state, _DISPLACEMENT)

    def swap_variances(self, rates: int, rate_times: list[float]) -> list[PiecewiseConstantAbcdVariance]:
        return [PiecewiseConstantAbcdVariance(0.0, 0.17, 1.0, 0.10, i, rate_times) for i in range(rates)]

    def forward_model(self, swap_pseudo_roots: list[Matrix]) -> MarketModel:
        swap_model = PseudoRootFacade(
            swap_pseudo_roots, self.rate_times, self.state.coterminal_swap_rates(), [_DISPLACEMENT] * self.rates
        )
        return CotSwapToFwdAdapter(swap_model)

    def wrong_caplets(self, forward_model: MarketModel) -> list[str]:
        covariance = forward_model.total_covariance(self.rates - 1)
        wrong: list[str] = []
        for i, expected in enumerate(_CAPLET_VOLS):
            volatility = ieee.sqrt(float(covariance[i, i]) / self.rate_times[i])
            if not abs(volatility - expected) <= 1e-4:
                wrong.append(f"caplet {i}: volatility {volatility} instead of {expected}")
        return wrong

    def wrong_swaptions(
        self, swap_pseudo_roots: list[Matrix], variances: list[PiecewiseConstantAbcdVariance]
    ) -> list[str]:
        """The fit of the swaptions is perfect."""
        covariance = np.zeros((self.rates, self.rates))
        wrong: list[str] = []
        for i, (root, variance) in enumerate(zip(swap_pseudo_roots, variances, strict=True)):
            covariance += matrix_product(root, root.T)
            expected = variance.total_volatility(i)
            volatility = ieee.sqrt(float(covariance[i, i]) / self.rate_times[i])
            if not abs(volatility - expected) <= 1e-14:
                wrong.append(f"swaption {i}: volatility {volatility} instead of {expected}")
        return wrong


def test_function() -> None:
    s = _Setup()
    variances = s.swap_variances(s.rates, s.rate_times)
    calibrator = CTSMMCapletMaxHomogeneityCalibration(s.evolution, s.correlation, variances, _CAPLET_VOLS, s.state, _DISPLACEMENT, 1.0)
    # calibrate
    assert calibrator.calibrate(_FACTORS, 10, 1e-4, 100, 1e-8)
    roots = calibrator.swap_pseudo_roots()
    forward_model = s.forward_model(roots)
    wrong = s.wrong_swaptions(roots, variances) + s.wrong_caplets(forward_model)
    # C++ only makes it.
    assert FwdPeriodAdapter(forward_model, 2, 0, []).number_of_rates() == s.rates // 2
    assert not wrong, "\n".join(wrong)


def test_period_function() -> None:
    s = _Setup()
    period = 2
    offset = s.rates % period
    big_rates = s.rates // period
    big_rate_times = [s.rate_times[i * period + offset] for i in range(big_rates + 1)]
    variances = s.swap_variances(big_rates, big_rate_times)
    interpolator = VolatilityInterpolationSpecifierabcd(period, offset, variances, s.rate_times)
    calibration = caplet_swaption_periodic_calibration(
        s.evolution,
        s.correlation,
        interpolator,
        _CAPLET_VOLS,
        s.state,
        _DISPLACEMENT,
        caplet0_swaption1_priority=1.0,
        number_of_factors=_FACTORS,
        period=period,
        max1d_iterations=100,
        tolerance1d=1e-8,
        max_unperiodic_iterations=10,
        tolerance_unperiodic=1e-5,
        max_period_iterations=30,
        period_tolerance=1e-5,
    )
    forward_model = s.forward_model(calibration.swap_covariance_pseudo_roots)
    wrong = s.wrong_caplets(forward_model)

    adapted = FwdToCotSwapAdapter(
        FwdPeriodAdapter(forward_model, period, offset, [_DISPLACEMENT] * big_rates)
    )
    covariance = adapted.total_covariance(adapted.number_of_steps() - 1)
    for i, variance in enumerate(variances):
        expected = variance.total_volatility(i)
        volatility = ieee.sqrt(float(covariance[i, i]) / adapted.evolution().rate_times()[i])
        if not abs(volatility - expected) <= 2e-5:
            wrong.append(f"swaption {i}: volatility {volatility} instead of {expected}")
    assert not wrong, "\n".join(wrong)


def test_sphere_cylinder() -> None:
    wrong: list[str] = []

    def check(name: str, point: tuple[float, ...], expected: tuple[float, ...], tolerance: float) -> None:
        if not all(abs(x - y) <= tolerance for x, y in zip(point, expected, strict=True)):
            wrong.append(f"{name}: {point} instead of {expected}")

    z = 1.0 / ieee.sqrt(3.0)
    optimizer = SphereCylinderOptimizer(1.0, 0.5, 1.5, z, z, z)
    check("closest point", optimizer.find_closest(100, 1e-8), (1.0, 0.0, 0.0), 1e-12)
    check("projection", optimizer.find_by_projection(), (1.0, 0.0, 0.0), 1e-12)

    optimizer = SphereCylinderOptimizer(5.0, 1.0, 1.0, 1.0, 2.0, ieee.sqrt(20.0))
    check("second closest point", optimizer.find_closest(100, 1e-8), (1.03306, 0.999453, 4.78893), 1e-4)
    check("second projection", optimizer.find_by_projection(), (1.0, 1.0, ieee.sqrt(23.0)), 1e-4)
    assert not wrong, "\n".join(wrong)
