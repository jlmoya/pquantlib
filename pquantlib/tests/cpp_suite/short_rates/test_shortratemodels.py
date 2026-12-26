"""Hull-White and extended Cox-Ingersoll-Ross: calibration, swaps, convexity of futures and bonds.

# C++ parity: test-suite/shortratemodels.cpp (v1.44.1).

``testHullWhiteUpdatesR0WhenTermStructureRelinks``, ``testExtendedCoxIngersollRossUpdatesWhenTermStructureRelinks`` and
``testVasicekDiscountFactorForSmallMeanReversion`` are in ``tests/models/shortrate/onefactor/test_short_rate_models_v143.py``.
"""

from __future__ import annotations

import numpy as np
import pytest

from pquantlib.cashflows.ibor_coupon import IborCoupon
from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.thirty_360 import Convention, Thirty360
from pquantlib.indexes.ibor.euribor import Euribor6M
from pquantlib.indexes.ibor_index import IborIndex
from pquantlib.instruments.swap import SwapType
from pquantlib.instruments.vanilla_swap import VanillaSwap
from pquantlib.math.optimization.end_criteria import EndCriteria
from pquantlib.math.optimization.levenberg_marquardt import LevenbergMarquardt
from pquantlib.models.shortrate.onefactor.extended_cox_ingersoll_ross import ExtendedCoxIngersollRoss
from pquantlib.models.shortrate.onefactor.hull_white import HullWhite
from pquantlib.models.swaption_helper import SwaptionHelper
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.pricingengines.swap.discounting_swap_engine import DiscountingSwapEngine
from pquantlib.pricingengines.swap.tree_swap_engine import TreeVanillaSwapEngine
from pquantlib.pricingengines.swaption.jamshidian_swaption_engine import JamshidianSwaptionEngine
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.yield_.interpolated_discount_curve import InterpolatedDiscountCurve
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.frequency import Frequency
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import Schedule
from pquantlib.time.time_unit import TimeUnit
from tests.cpp_suite.utilities import flat_rate

# start, length, volatility
_SWAPTIONS = [(1, 5, 0.1148), (2, 4, 0.1108), (3, 3, 0.1070), (4, 2, 0.1021), (5, 1, 0.1000)]

_both_coupon_settings = pytest.mark.parametrize("at_par", [True, False], ids=["at par", "indexed"])


def _use(at_par: bool) -> None:
    """C++ chooses this when it is built, and its cached values depend on it."""
    if at_par:
        IborCoupon.Settings().create_at_par_coupons()
    else:
        IborCoupon.Settings().create_indexed_coupons()


def _check_calibration(
    cached: tuple[float, float],
    tolerance: float,
    method: LevenbergMarquardt,
    end_criteria: EndCriteria,
    *,
    start: tuple[float, float] | None = None,
    fixed_reversion: bool = False,
    zero_fixing_days: bool = False,
) -> None:
    ObservableSettings().evaluation_date = Date.from_ymd(15, Month.February, 2002)
    settlement = Date.from_ymd(19, Month.February, 2002)
    curve = flat_rate(0.04875825, Actual365Fixed(), settlement)
    model = HullWhite(curve) if start is None else HullWhite(curve, *start)
    index: IborIndex = Euribor6M(curve)
    if zero_fixing_days:
        index = IborIndex(
            index.family_name(),
            index.tenor(),
            0,
            index.currency(),
            index.fixing_calendar(),
            index.business_day_convention(),
            index.end_of_month(),
            index.day_counter(),
            curve,
        )
    engine = JamshidianSwaptionEngine(model)
    swaptions: list[SwaptionHelper] = []
    for first, length, volatility in _SWAPTIONS:
        helper = SwaptionHelper(
            Period(first, TimeUnit.Years),
            Period(length, TimeUnit.Years),
            SimpleQuote(volatility),
            index,
            Period(1, TimeUnit.Years),
            Thirty360(Convention.BondBasis),
            Actual360(),
            curve,
        )
        helper.set_pricing_engine(engine)
        swaptions.append(helper)

    model.calibrate(
        swaptions,
        method,
        end_criteria,
        fix_parameters=HullWhite.fixed_reversion() if fixed_reversion else None,
    )

    calculated = model.params()
    f_calculated = model.value(calculated, swaptions)
    f_cached = model.value(np.array(cached), swaptions)
    difference = np.abs(calculated - np.array(cached))
    assert difference.max() <= tolerance, (
        f"calculated a, sigma = {calculated}, f = {f_calculated}; "
        f"cached {cached}, f = {f_cached}; end criteria {model.end_criteria!r}"
    )


@_both_coupon_settings
def test_cached_hull_white(at_par: bool) -> None:
    """With swaptions that start after a delay."""
    _use(at_par)
    _check_calibration(
        (0.0464041, 0.00579912) if at_par else (0.0463679, 0.00579831),
        1.3e-5,
        LevenbergMarquardt(1.0e-8, 1.0e-8, 1.0e-8),
        EndCriteria(10000, 100, 1e-6, 1e-8, 1e-8),
    )


@_both_coupon_settings
def test_cached_hull_white_fixed_reversion(at_par: bool) -> None:
    _use(at_par)
    _check_calibration(
        (0.05, 0.00585858) if at_par else (0.05, 0.00585835),
        1.0e-5,
        LevenbergMarquardt(),
        EndCriteria(1000, 500, 1e-8, 1e-8, 1e-8),
        start=(0.05, 0.01),
        fixed_reversion=True,
    )


@_both_coupon_settings
def test_cached_hull_white2(at_par: bool) -> None:
    """Without a delay between exercise and start, as an older version of the engine assumed it."""
    _use(at_par)
    _check_calibration(
        (0.0482063, 0.00582687) if at_par else (0.0481608, 0.00582493),
        1.0e-5,
        LevenbergMarquardt(1.0e-8, 1.0e-8, 1.0e-8),
        EndCriteria(10000, 100, 1e-6, 1e-8, 1e-8),
        zero_fixing_days=True,
    )


@_both_coupon_settings
def test_swaps(at_par: bool) -> None:
    _use(at_par)
    calendar = TARGET()
    settings = ObservableSettings()
    today = calendar.adjust(settings.evaluation_date_or_today())
    settings.evaluation_date = today
    settlement = calendar.advance(today, 2, TimeUnit.Days)

    curve = InterpolatedDiscountCurve(
        [
            settlement,
            calendar.advance(settlement, 1, TimeUnit.Weeks),
            calendar.advance(settlement, 1, TimeUnit.Months),
            calendar.advance(settlement, 3, TimeUnit.Months),
            calendar.advance(settlement, 6, TimeUnit.Months),
            calendar.advance(settlement, 9, TimeUnit.Months),
            calendar.advance(settlement, 1, TimeUnit.Years),
            calendar.advance(settlement, 2, TimeUnit.Years),
            calendar.advance(settlement, 3, TimeUnit.Years),
            calendar.advance(settlement, 5, TimeUnit.Years),
            calendar.advance(settlement, 10, TimeUnit.Years),
            calendar.advance(settlement, 15, TimeUnit.Years),
        ],
        [
            1.0,
            0.999258,
            0.996704,
            0.990809,
            0.981798,
            0.972570,
            0.963430,
            0.929532,
            0.889267,
            0.803693,
            0.596903,
            0.433022,
        ],
        Actual365Fixed(),
    )
    model = HullWhite(curve)
    euribor = Euribor6M(curve)
    tree = TreeVanillaSwapEngine(model, 120)
    discounting = DiscountingSwapEngine(curve)
    tolerance = 1.0e-8 if at_par else 4.0e-3

    unadjusted, following = BusinessDayConvention.Unadjusted, BusinessDayConvention.Following
    failures: list[str] = []
    # C++ loops over the lengths too, but takes the length that belongs to the start.
    for start, length in zip((-3, 0, 3), (2, 5, 10), strict=True):
        start_date = calendar.advance(settlement, start, TimeUnit.Months)
        if start_date < today:
            euribor.add_fixing(calendar.advance(start_date, -2, TimeUnit.Days), 0.03)
        maturity = calendar.advance(start_date, length, TimeUnit.Years)
        fixed = Schedule.from_rule(
            start_date,
            maturity,
            Period.from_frequency(Frequency.Annual),
            calendar,
            unadjusted,
            unadjusted,
            DateGeneration.Forward,
            False,
        )
        floating = Schedule.from_rule(
            start_date,
            maturity,
            Period.from_frequency(Frequency.Semiannual),
            calendar,
            following,
            following,
            DateGeneration.Forward,
            False,
        )
        for rate in (0.02, 0.04, 0.06):
            swap = VanillaSwap(
                SwapType.Payer,
                1000000.0,
                fixed,
                rate,
                Thirty360(Convention.BondBasis),
                floating,
                euribor,
                0.0,
                Actual360(),
            )
            swap.set_pricing_engine(discounting)
            expected = swap.npv()
            swap.set_pricing_engine(tree)
            calculated = swap.npv()
            error = abs((expected - calculated) / expected)
            if not error <= tolerance:
                failures.append(f"start {start}, rate {rate}: {calculated} instead of {expected}, error {error}")
    assert not failures, "\n".join(failures)


def test_futures_convexity_bias() -> None:
    """G. Kirikos, D. Novak, "Convexity Conundrums", Risk Magazine, March 1997."""
    future_quote, sigma, t = 94.0, 0.015, 5.0
    failures: list[str] = []
    for maturity, a, expected in (
        (5.25, 0.03, 0.0573037),
        (5.25, 1e-4, 0.0568627),
        (5.25, 0.0, 0.0568611),
        (5.001, 0.03, 0.0575736),
        (5.0, 0.03, 0.0575747),
    ):
        implied = (100.0 - future_quote) / 100.0
        calculated = implied - HullWhite.convexity_bias(future_quote, t, maturity, sigma, a)
        if not abs(calculated - expected) < 0.0000001:
            failures.append(f"T {maturity}, a {a}: {calculated} instead of {expected}")
    assert not failures, "\n".join(failures)


def test_extended_cox_ingersoll_ross_discount_factor() -> None:
    today = ObservableSettings().evaluation_date_or_today()
    rate = 0.1
    curve = flat_rate(rate, Actual365Fixed(), today)
    now, maturity = 1.5, 2.5
    model = ExtendedCoxIngersollRoss(curve, rate, 1.0, 1e-4, rate)
    expected = curve.discount(maturity) / curve.discount(now)
    calculated = model.discount_bond(now, maturity, rate)
    assert abs(expected - calculated) <= 1e-6, (calculated, expected)
