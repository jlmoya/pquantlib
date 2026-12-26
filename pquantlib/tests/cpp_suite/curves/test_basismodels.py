"""Cash flows and volatilities with a deterministic basis between tenors.

# C++ parity: test-suite/basismodels.cpp (v1.44.1).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from pquantlib.cashflows.ibor_coupon import IborCoupon
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.thirty_360 import Convention, Thirty360
from pquantlib.exercise import EuropeanExercise
from pquantlib.experimental.basismodels.swaption_cfs import SwaptionCashFlows
from pquantlib.experimental.basismodels.tenor_optionlet_vts import TenorOptionletVTS, TwoParameterCorrelation
from pquantlib.experimental.basismodels.tenor_swaption_vts import TenorSwaptionVTS
from pquantlib.indexes.ibor.euribor import Euribor3M, Euribor6M
from pquantlib.indexes.ibor_index import IborIndex
from pquantlib.instruments.swap import SwapType
from pquantlib.instruments.swaption import SettlementType, Swaption
from pquantlib.instruments.vanilla_swap import VanillaSwap
from pquantlib.math.interpolations.cubic_interpolation import Cubic
from pquantlib.math.interpolations.linear import LinearInterpolation
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.pricingengines.swap.discounting_swap_engine import DiscountingSwapEngine
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.optionlet.optionlet_volatility_structure import (
    OptionletVolatilityStructure,
)
from pquantlib.termstructures.volatility.optionlet.stripped_optionlet import StrippedOptionlet
from pquantlib.termstructures.volatility.optionlet.stripped_optionlet_adapter import StrippedOptionletAdapter
from pquantlib.termstructures.volatility.swaption.swaption_volatility_matrix import SwaptionVolatilityMatrix
from pquantlib.termstructures.volatility.swaption.swaption_volatility_structure import (
    SwaptionVolatilityStructure,
)
from pquantlib.termstructures.volatility.volatility_type import VolatilityType
from pquantlib.termstructures.yield_.interpolated_zero_curve import InterpolatedZeroCurve
from pquantlib.termstructures.yield_term_structure import YieldTermStructure
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.null_calendar import NullCalendar
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.period import Period
from pquantlib.time.schedule import Schedule
from pquantlib.time.time_unit import TimeUnit

_FOLLOWING = BusinessDayConvention.Following
_MODIFIED_FOLLOWING = BusinessDayConvention.ModifiedFollowing


def _years(n: int) -> Period:
    return Period(n, TimeUnit.Years)


# 61 years avoid extrapolation issues with 30y caplets.
_TERMS = [Period(0, TimeUnit.Days), *(_years(n) for n in (1, 2, 3, 5, 7, 10, 15, 20, 61))]
_DISC_RATES = [
    -0.00147407, -0.001761684, -0.001736745, -0.00119244, 0.000896055, 0.003537077, 0.007213824, 0.011391278,
    0.013334611, 0.013982809,
]  # fmt: skip
_PROJ_3M_RATES = [
    -0.000483439, -0.000578569, -0.000383832, 0.000272656, 0.002478699, 0.005100113, 0.008750643, 0.012788095,
    0.014534052, 0.014942896,
]  # fmt: skip
_PROJ_6M_RATES = [
    0.000233608, 0.000218862, 0.000504018, 0.001240556, 0.003554415, 0.006153921, 0.009688264, 0.013521628,
    0.015136391, 0.015377704,
]  # fmt: skip

_CAPLET_TERMS = [_years(n) for n in (1, 2, 3, 5, 7, 10, 15, 20, 25, 30)]
_CAPLET_STRIKES = [-0.0050, 0.0000, 0.0050, 0.0100, 0.0150, 0.0200, 0.0300, 0.0500]
_CAPLET_VOLS = [
    [0.003010094, 0.002628065, 0.00456118, 0.006731268, 0.008678572, 0.010570881, 0.014149552, 0.021000638],
    [0.004173715, 0.003727039, 0.004180263, 0.005726083, 0.006905876, 0.008263514, 0.010555395, 0.014976523],
    [0.005870143, 0.005334526, 0.005599775, 0.006633987, 0.007773317, 0.009036581, 0.011474391, 0.016277549],
    [0.007458597, 0.007207522, 0.007263995, 0.007308727, 0.007813586, 0.008274858, 0.009743988, 0.012555171],
    [0.007711531, 0.007608826, 0.007572816, 0.007684107, 0.007971932, 0.008283118, 0.009268828, 0.011574083],
    [0.007619605, 0.007639059, 0.007719825, 0.007823373, 0.00800813, 0.008113384, 0.008616374, 0.009785436],
    [0.007312199, 0.007352993, 0.007369116, 0.007468333, 0.007515657, 0.00767695, 0.008020447, 0.009072769],
    [0.006905851, 0.006966315, 0.007056413, 0.007116494, 0.007259661, 0.00733308, 0.007667563, 0.008419696],
    [0.006529553, 0.006630731, 0.006749022, 0.006858027, 0.007001959, 0.007139097, 0.007390404, 0.008036255],
    [0.006225482, 0.006404012, 0.00651594, 0.006642273, 0.006640887, 0.006885713, 0.007093024, 0.00767373],
]

_SWAPTION_TERMS = [_years(n) for n in (1, 5, 10, 20, 30)]
_SWAPTION_VOLS = [
    [0.002616, 0.00468, 0.0056, 0.005852, 0.005823],
    [0.006213, 0.00643, 0.006622, 0.006124, 0.005958],
    [0.006658, 0.006723, 0.006602, 0.005802, 0.005464],
    [0.005728, 0.005814, 0.005663, 0.004689, 0.004276],
    [0.005041, 0.005059, 0.004746, 0.003927, 0.003608],
]


def _curve(rates: Sequence[float], spread: float = 0.0) -> YieldTermStructure:
    today = ObservableSettings().evaluation_date_or_today()
    dates = [NullCalendar().advance_period(today, term, BusinessDayConvention.Unadjusted) for term in _TERMS]
    return InterpolatedZeroCurve(
        dates,
        [rate + spread for rate in rates],
        Actual365Fixed(),
        NullCalendar(),
        interpolator=Cubic().interpolate,
    )


def _optionlet_vols() -> OptionletVolatilityStructure:
    today = ObservableSettings().evaluation_date_or_today()
    stripped = StrippedOptionlet(
        settlement_days=2,
        calendar=TARGET(),
        business_day_convention=_FOLLOWING,
        ibor_index=Euribor3M(_curve(_PROJ_3M_RATES)),
        optionlet_dates=[TARGET().advance_period(today, term, _FOLLOWING) for term in _CAPLET_TERMS],
        strikes=_CAPLET_STRIKES,
        optionlet_volatilities=[[SimpleQuote(vol) for vol in row] for row in _CAPLET_VOLS],
        day_counter=Actual365Fixed(),
        volatility_type=VolatilityType.Normal,
        displacement=0.0,
    )
    return StrippedOptionletAdapter(stripped)


def _swaption_vols() -> SwaptionVolatilityStructure:
    return SwaptionVolatilityMatrix(
        calendar=TARGET(),
        business_day_convention=_FOLLOWING,
        settlement_days=0,
        option_tenors=_SWAPTION_TERMS,
        swap_tenors=_SWAPTION_TERMS,
        volatilities=[[SimpleQuote(vol) for vol in row] for row in _SWAPTION_VOLS],
        day_counter=Actual365Fixed(),
        flat_extrapolation=True,
        volatility_type=VolatilityType.Normal,
    )


def _check_swaption_cash_flows(cont_tenor_spread: bool) -> None:
    discount_curve = _curve(_DISC_RATES)
    forward_curve = _curve(_PROJ_6M_RATES)
    euribor6m = Euribor6M(forward_curve)
    calendar = TARGET()
    today = ObservableSettings().evaluation_date_or_today()
    swap_start = calendar.advance_period(today, _years(5), _FOLLOWING)
    swap_end = calendar.advance_period(swap_start, _years(10), _FOLLOWING)
    exercise_date = calendar.advance(swap_start, -2, TimeUnit.Days, BusinessDayConvention.Preceding)

    def schedule(tenor: Period) -> Schedule:
        return Schedule.from_rule(
            swap_start, swap_end, tenor, calendar, _MODIFIED_FOLLOWING, _MODIFIED_FOLLOWING, DateGeneration.Backward,
            False,
        )  # fmt: skip

    swap = VanillaSwap(
        SwapType.Payer, 10000.0, schedule(_years(1)), 0.03, Thirty360(Convention.BondBasis),
        schedule(Period(6, TimeUnit.Months)), euribor6m, 0.0, euribor6m.day_counter(),
    )  # fmt: skip
    swap.set_pricing_engine(DiscountingSwapEngine(discount_curve))
    exercise = EuropeanExercise(exercise_date)
    swaption = Swaption(swap, exercise, SettlementType.Physical)
    cash_flows = SwaptionCashFlows(swaption, discount_curve, cont_tenor_spread)

    # Model time is always Actual/365 (Fixed).
    exercise_time = Actual365Fixed().year_fraction(discount_curve.reference_date(), exercise.dates()[0])
    assert exercise_time == cash_flows.exercise_times()[0]

    def npv(weights: Sequence[float], times: Sequence[float]) -> float:
        return sum(weight * discount_curve.discount(t) for weight, t in zip(weights, times, strict=True))

    tolerance = 1.0e-8
    # The swap pays the fixed leg.
    assert abs(npv(cash_flows.fixed_weights(), cash_flows.fixed_times()) + swap.fixed_leg_npv()) <= tolerance
    assert abs(npv(cash_flows.float_weights(), cash_flows.float_times()) - swap.floating_leg_npv()) <= tolerance

    # With a single curve there are no spread coupons. With indexed coupons the floating leg is not at par, and only
    # large errors can be seen.
    spread_tolerance = tolerance if IborCoupon.Settings().using_at_par_coupons() else 0.02
    weights = SwaptionCashFlows(swaption, forward_curve, cont_tenor_spread).float_weights()
    assert len(weights) > 2
    errors = [f"{k}: {w}" for k, w in enumerate(weights[1:-1], 1) if not abs(w) <= spread_tolerance]
    assert not errors, "\n".join(errors)


def test_swaptioncfs_cont_comp_spread() -> None:
    _check_swaption_cash_flows(True)


def test_swaptioncfs_simple_comp_spread() -> None:
    _check_swaption_cash_flows(False)


def test_tenoroptionletvts() -> None:
    spread = 0.01
    euribor3m = Euribor6M(_curve(_PROJ_3M_RATES))
    euribor6m = Euribor6M(_curve(_PROJ_3M_RATES, spread))
    vols_3m = _optionlet_vols()
    errors: list[str] = []

    def transformed(rho_inf: float, beta: float) -> TenorOptionletVTS:
        times = np.array([0.0, 50.0])
        correlation = TwoParameterCorrelation(
            LinearInterpolation(times, np.array([rho_inf, rho_inf])), LinearInterpolation(times, np.array([beta, beta]))
        )
        return TenorOptionletVTS(vols_3m, euribor3m, euribor6m, correlation)

    # Without perfect correlation the volatility of the larger tenor is smaller, up to 1bp for the simplified
    # calculation of the spread.
    vols_6m = transformed(0.3, 0.9)
    for term in _CAPLET_TERMS:
        for strike in _CAPLET_STRIKES:
            vol_3m = vols_3m.volatility(term, strike, True)
            vol_6m_shifted = vols_6m.volatility(term, strike + spread, True)
            if not vol_6m_shifted - vol_3m <= 0.0001:
                errors.append(f"{term}, strike {strike}: 6m vol {vol_6m_shifted} larger than 3m vol {vol_3m}")

    # With perfect correlation they are the same, up to 10bp for small tenors and 1bp for larger ones.
    vols_6m = transformed(0.0, 0.0)
    for i, term in enumerate(_CAPLET_TERMS):
        for strike in _CAPLET_STRIKES:
            vol_3m = vols_3m.volatility(term, strike, True)
            vol_6m_shifted = vols_6m.volatility(term, strike + spread, True)
            if not abs(vol_6m_shifted - vol_3m) <= (0.001 if i < 3 else 0.0001):
                errors.append(f"{term}, strike {strike}: 6m vol {vol_6m_shifted}, 3m vol {vol_3m}")
    assert not errors, "\n".join(errors)


def test_tenorswaptionvts() -> None:
    discount_curve = _curve(_DISC_RATES)
    euribor3m = Euribor6M(_curve(_PROJ_3M_RATES))
    euribor6m = Euribor6M(_curve(_PROJ_3M_RATES, 0.01))
    vols_6m = _swaption_vols()
    errors: list[str] = []

    def transformed(base: SwaptionVolatilityStructure, from_: IborIndex, to: IborIndex) -> TenorSwaptionVTS:
        day_counter = Thirty360(Convention.BondBasis)
        return TenorSwaptionVTS(base, discount_curve, from_, to, _years(1), _years(1), day_counter, day_counter)

    vols_3m = transformed(vols_6m, euribor6m, euribor3m)
    vols_6m_to_6m = transformed(vols_6m, euribor6m, euribor6m)
    vols_6m_to_3m_to_6m = transformed(vols_3m, euribor3m, euribor6m)
    for option_term in _SWAPTION_TERMS:
        for swap_term in _SWAPTION_TERMS:
            vol_6m = vols_6m.volatility(option_term, swap_term, 0.01, True)
            # The basis makes the 6m volatility slightly larger.
            vol_3m = vols_3m.volatility(option_term, swap_term, 0.01, True)
            if not vol_3m <= vol_6m:
                errors.append(f"{option_term} into {swap_term}: 3m vol {vol_3m} larger than 6m vol {vol_6m}")
            for name, vols in (("6m to 6m", vols_6m_to_6m), ("6m to 3m to 6m", vols_6m_to_3m_to_6m)):
                vol = vols.volatility(option_term, swap_term, 0.01, True)
                if not abs(vol - vol_6m) <= 1.0e-8:
                    errors.append(f"{option_term} into {swap_term}: {name} vol {vol}, 6m vol {vol_6m}")
    assert not errors, "\n".join(errors)
