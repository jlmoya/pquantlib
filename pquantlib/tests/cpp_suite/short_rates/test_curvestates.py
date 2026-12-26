"""The states of the curve in the three market models, and the drifts that belong to them.

# C++ parity: test-suite/curvestates.cpp (v1.44.1).
"""

from __future__ import annotations

import numpy as np

from pquantlib.daycounters.simple_day_counter import SimpleDayCounter
from pquantlib.math.matrix import Matrix
from pquantlib.models.marketmodels.curvestates.cm_swap_curve_state import CMSwapCurveState
from pquantlib.models.marketmodels.curvestates.coterminal_swap_curve_state import CoterminalSwapCurveState
from pquantlib.models.marketmodels.curvestates.lmm_curve_state import LMMCurveState
from pquantlib.models.marketmodels.driftcomputation.cms_mm_drift_calculator import CMSMMDriftCalculator
from pquantlib.models.marketmodels.driftcomputation.lmm_drift_calculator import LMMDriftCalculator
from pquantlib.models.marketmodels.driftcomputation.smm_drift_calculator import SMMDriftCalculator
from pquantlib.models.marketmodels.evolution_description import EvolutionDescription
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.null_calendar import NullCalendar
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.frequency import Frequency
from pquantlib.time.period import Period
from pquantlib.time.schedule import Schedule
from pquantlib.time.time_unit import TimeUnit

_TOLERANCE = 1.0e-4

_DRIFTS = [
    -0.0825792, -0.0787625, -0.0748546, -0.0708555, -0.0667655, -0.0625846, -0.0583128,
    -0.0539504, -0.0494972, -0.0449536, -0.0403194, -0.0355949, -0.0307801, -0.025875,
    -0.0208799, -0.0157948, -0.0106197, -0.00535471, 0.0,
]  # fmt: skip
_DISCOUNT_RATIOS = [
    1.58379, 1.55274, 1.52154, 1.49025, 1.45888, 1.42748, 1.39607, 1.36468, 1.33335, 1.3021,
    1.27096, 1.23996, 1.20913, 1.17848, 1.14806, 1.11788, 1.08796, 1.05833, 1.029,
]  # fmt: skip
_FORWARD_RATES = [
    0.04, 0.041, 0.042, 0.043, 0.044, 0.045, 0.046, 0.047, 0.048, 0.049,
    0.05, 0.051, 0.052, 0.053, 0.054, 0.055, 0.056, 0.057, 0.058,
]  # fmt: skip
_SWAP_ANNUITIES = [
    0.776368, 0.760772, 0.745125, 0.729442, 0.713739, 0.698034, 0.68234,
    0.666673, 0.651048, 0.635479, 0.619979, 0.604563, 0.589242, 0.574031,
    0.558939, 0.54398, 0.529163, 0.5145, 0.5,
]  # fmt: skip
_COTERMINAL_DRIFTS = [
    -0.0472372, -0.0447452, -0.042233, -0.0397016, -0.0371516, -0.034584, -0.0319995, -0.0293991,
    -0.0267836, -0.0241539, -0.0215109, -0.0188555, -0.0161887, -0.0135113, -0.0108244,
    -0.00812878, -0.00542554, -0.00271562, 0.0,
]  # fmt: skip
_COTERMINAL_DISCOUNT_RATIOS = [
    1.58379, 1.55274, 1.52154, 1.49025, 1.45888, 1.42748, 1.39607, 1.36468, 1.33335, 1.3021,
    1.27096, 1.23996, 1.20913, 1.17848, 1.14806, 1.11788, 1.08796, 1.05833, 1.029,
]  # fmt: skip
_COTERMINAL_SWAP_ANNUITIES = [
    12.0934, 11.317, 10.5563, 9.81115, 9.08171, 8.36797, 7.66994, 6.9876, 6.32092, 5.66988,
    5.0344, 4.41442, 3.80986, 3.22061, 2.64658, 2.08764, 1.54366, 1.0145, 0.5,
]  # fmt: skip


class _CommonVars:
    def __init__(self) -> None:
        today = ObservableSettings().evaluation_date_or_today()
        dates = Schedule.from_rule(
            today,
            today + Period(10, TimeUnit.Years),
            Period.from_frequency(Frequency.Semiannual),
            NullCalendar(),
            BusinessDayConvention.Following,
            BusinessDayConvention.Following,
            DateGeneration.Backward,
            False,
        )
        day_counter = SimpleDayCounter()
        self.rate_times = [day_counter.year_fraction(today, dates[i]) for i in range(1, len(dates))]
        n = len(self.rate_times) - 1
        self.n = n
        self.numeraire = n
        self.accruals = [self.rate_times[i + 1] - self.rate_times[i] for i in range(n)]
        self.pseudo: Matrix = np.full((n, n), 0.1)
        self.todays_forwards = [0.04 + 0.0010 * i for i in range(n)]
        self.displacements = [0.0] * n
        self.todays_discounts = [0.95]
        for forward, accrual in zip(self.todays_forwards, self.accruals, strict=True):
            self.todays_discounts.append(self.todays_discounts[-1] / (1.0 + forward * accrual))
        evolution = EvolutionDescription(self.rate_times, self.rate_times[:-1])
        self.taus = evolution.rate_taus()
        self.first_alive_rate = evolution.first_alive_rate()[0]


def _check(what: str, calculated: list[float], expected: list[float]) -> None:
    assert len(calculated) == len(expected), what
    wrong = [
        f"{what} {i}: {c} instead of {e}"
        for i, (c, e) in enumerate(zip(calculated, expected, strict=True))
        if not abs(c - e) <= _TOLERANCE
    ]
    assert not wrong, "\n".join(wrong)


def test_lmm_curve_state() -> None:
    v = _CommonVars()
    calculator = LMMDriftCalculator(v.pseudo, v.displacements, v.taus, v.numeraire, v.first_alive_rate)
    state = LMMCurveState(v.rate_times)
    state.set_on_forward_rates(v.todays_forwards)
    drifts = [0.0] * v.n
    calculator.compute(state, drifts)
    _check("drift", drifts, _DRIFTS)
    _check("discount ratio", [state.discount_ratio(i, v.n) for i in range(v.n)], _DISCOUNT_RATIOS)
    _check("forward rate", [state.forward_rate(i) for i in range(v.n)], _FORWARD_RATES)


def test_coterminal_swap_curve_state() -> None:
    v = _CommonVars()
    n = v.n
    swap_rates = [0.0] * n
    annuity = 0.0
    for i in reversed(range(n)):
        annuity += v.accruals[i] * v.todays_discounts[i + 1]
        swap_rates[i] = (v.todays_discounts[i] - v.todays_discounts[n]) / annuity

    calculator = SMMDriftCalculator(v.pseudo, v.displacements, v.taus, v.numeraire, v.first_alive_rate)
    state = CoterminalSwapCurveState(v.rate_times)
    state.set_on_coterminal_swap_rates(swap_rates)
    drifts = [0.0] * n
    calculator.compute(state, drifts)
    _check("drift", drifts, _COTERMINAL_DRIFTS)
    _check("discount ratio", [state.discount_ratio(i, n) for i in range(n)], _COTERMINAL_DISCOUNT_RATIOS)
    _check("forward rate", [state.forward_rate(i) for i in range(n)], _FORWARD_RATES)
    _check("swap rate", [state.coterminal_swap_rate(i) for i in range(n)], swap_rates)
    _check(
        "swap annuity",
        [state.coterminal_swap_annuity(v.numeraire, i) for i in range(n)],
        _COTERMINAL_SWAP_ANNUITIES,
    )


def test_cm_swap_curve_state() -> None:
    """With swaps of one period, so that they are the forward rates."""
    v = _CommonVars()
    spanning = 1
    calculator = CMSMMDriftCalculator(
        v.pseudo, v.displacements, v.taus, v.numeraire, v.first_alive_rate, spanning
    )
    state = CMSwapCurveState(v.rate_times, spanning)
    state.set_on_cm_swap_rates(v.todays_forwards)
    drifts = [0.0] * v.n
    calculator.compute(state, drifts)
    _check("drift", drifts, _DRIFTS)
    _check("discount ratio", [state.discount_ratio(i, v.n) for i in range(v.n)], _DISCOUNT_RATIOS)
    _check("forward rate", [state.forward_rate(i) for i in range(v.n)], _FORWARD_RATES)
    _check("swap rate", [state.cm_swap_rate(i, spanning) for i in range(v.n)], _FORWARD_RATES)
    _check(
        "swap annuity",
        [state.cm_swap_annuity(v.numeraire, i, spanning) for i in range(v.n)],
        _SWAP_ANNUITIES,
    )
