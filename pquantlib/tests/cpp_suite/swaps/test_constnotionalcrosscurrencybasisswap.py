"""Cross-currency basis swaps with constant notionals.

# C++ parity: test-suite/constnotionalcrosscurrencybasisswap.cpp (v1.44.1).
"""

from __future__ import annotations

from pquantlib.cashflows.rate_averaging import RateAveraging
from pquantlib.currencies.america import USDCurrency
from pquantlib.currencies.europe import GBPCurrency
from pquantlib.indexes.ibor.gbp_libor import GBPLibor
from pquantlib.indexes.ibor.sofr import Sofr
from pquantlib.indexes.ibor.sonia import Sonia
from pquantlib.indexes.ibor.usd_libor import USDLibor
from pquantlib.instruments.const_notional_cross_currency_basis_swap import ConstNotionalCrossCurrencyBasisSwap
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.pricingengines.swap.discounting_const_notional_cross_currency_swap_engine import (
    DiscountingConstNotionalCrossCurrencySwapEngine,
)
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.joint_calendar import JointCalendar
from pquantlib.time.calendars.united_kingdom import UnitedKingdom
from pquantlib.time.calendars.united_states import UnitedStates
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import Schedule
from pquantlib.time.time_unit import TimeUnit
from tests.cpp_suite.swaps.cross_currency_curves import (
    gbp_discount_curve,
    gbp_projection_curve,
    usd_discount_curve,
    usd_projection_curve,
)

_GBP_NOMINAL = 10000000.0


def _schedule() -> Schedule:
    calendar = JointCalendar([UnitedStates(UnitedStates.Market.Settlement), UnitedKingdom()])
    reference_date = calendar.adjust(ObservableSettings().evaluation_date_or_today())
    start = calendar.advance(reference_date, 2, TimeUnit.Days)
    return Schedule.from_rule(
        start,
        start + Period(5, TimeUnit.Years),
        Period(3, TimeUnit.Months),
        calendar,
        BusinessDayConvention.ModifiedFollowing,
        BusinessDayConvention.ModifiedFollowing,
        DateGeneration.Backward,
        False,
    )


def _make_basis_swap(spot_fx: float, gbp_spread: float) -> ConstNotionalCrossCurrencyBasisSwap:
    schedule = _schedule()
    tenor = Period(3, TimeUnit.Months)
    return ConstNotionalCrossCurrencyBasisSwap(
        _GBP_NOMINAL,
        GBPCurrency(),
        schedule,
        GBPLibor(tenor, gbp_projection_curve()),
        gbp_spread,
        1.0,
        _GBP_NOMINAL * spot_fx,
        USDCurrency(),
        schedule,
        USDLibor(tenor, usd_projection_curve()),
        0.0,
        1.0,
    )


def _make_overnight_basis_swap(spot_fx: float, gbp_spread: float) -> ConstNotionalCrossCurrencyBasisSwap:
    schedule = _schedule()
    return ConstNotionalCrossCurrencyBasisSwap(
        _GBP_NOMINAL,
        GBPCurrency(),
        schedule,
        Sonia(gbp_projection_curve()),
        gbp_spread,
        1.0,
        _GBP_NOMINAL * spot_fx,
        USDCurrency(),
        schedule,
        Sofr(usd_projection_curve()),
        0.0,
        1.0,
        pay_payment_lag=0,
        rec_payment_lag=0,
        pay_compound_spread=False,
        pay_lookback_days=0,
        pay_observation_shift=False,
        pay_lockout_days=3,
        pay_averaging_method=RateAveraging.Compound,
        rec_compound_spread=False,
        rec_lookback_days=0,
        rec_observation_shift=False,
        rec_lockout_days=2,
        rec_averaging_method=RateAveraging.Compound,
        telescopic_value_dates=False,
    )


def _check(swap: ConstNotionalCrossCurrencyBasisSwap, spot_fx: float, npv: float, bps: float) -> None:
    swap.set_pricing_engine(
        DiscountingConstNotionalCrossCurrencySwapEngine(
            USDCurrency(), usd_discount_curve(), GBPCurrency(), gbp_discount_curve(), SimpleQuote(spot_fx)
        )
    )
    assert abs(swap.npv() - npv) <= 0.01
    assert abs(swap.leg_bps(0) - bps) <= 0.01


def test_basis_xccy_swap_pricing() -> None:
    ObservableSettings().evaluation_date = Date.from_ymd(11, Month.September, 2018)
    _check(_make_basis_swap(1.0, 0.0), 1.0, 0.0, -4670.170509677384)


def test_basis_onxccy_swap_pricing() -> None:
    ObservableSettings().evaluation_date = Date.from_ymd(11, Month.September, 2018)
    _check(_make_overnight_basis_swap(1.0, 0.0), 1.0, 0.26367734931409, -4670.170509677384)
