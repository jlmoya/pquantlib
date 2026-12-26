"""The price of a bond on a consumer price index, and its leg with a base date in place of the base fixing.

# C++ parity: test-suite/inflationcpibond.cpp (v1.44.1).
"""

from __future__ import annotations

from pquantlib.cashflows.cash_flows import CashFlows
from pquantlib.cashflows.cpi_coupon import CPILeg
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.actual_actual import ActualActual
from pquantlib.daycounters.actual_actual import Convention as ActualActualConvention
from pquantlib.indexes.inflation.cpi import CPI
from pquantlib.instruments.bonds.cpi_bond import CPIBond
from pquantlib.pricingengines.bond.discounting_bond_engine import DiscountingBondEngine
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.united_kingdom import UnitedKingdom
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import MakeSchedule, Schedule
from pquantlib.time.time_unit import TimeUnit
from tests.cpp_suite.bonds._tools import Checks, date
from tests.instruments.test_cpi_swap_cpp import CommonVars

_MODIFIED = BusinessDayConvention.ModifiedFollowing
_NOTIONAL = 1000000.0
_BASE_CPI = 206.1
_LAG = Period(3, TimeUnit.Months)
_RATES = [0.1]
_SETTLEMENT_DAYS = 3
_TOLERANCE = 1.0e-8


def _nominal_curve(evaluation_date: Date) -> FlatForward:
    return FlatForward.from_rate(evaluation_date, 0.05, ActualActual(ActualActualConvention.ISDA))


def _schedule() -> Schedule:
    return (
        MakeSchedule()
        .from_date(date(2, Month.October, 2007))
        .to(date(2, Month.October, 2052))
        .with_tenor(Period(6, TimeUnit.Months))
        .with_calendar(UnitedKingdom())
        .with_convention(BusinessDayConvention.Unadjusted)
        .backwards()
        .build()
    )


def test_clean_price() -> None:
    market = CommonVars()
    bond = CPIBond(
        _SETTLEMENT_DAYS,
        _NOTIONAL,
        _BASE_CPI,
        _LAG,
        market.index,
        CPI.Flat,
        _schedule(),
        _RATES,
        Actual365Fixed(),
        _MODIFIED,
    )
    bond.set_pricing_engine(DiscountingBondEngine(_nominal_curve(market.today)))
    with Checks() as check:
        check.close(bond.dirty_price(), 396.47045891, _TOLERANCE, "dirty price")
        check.close(bond.clean_price(), 394.79676679, _TOLERANCE, "clean price")


def test_cpi_leg_without_base_cpi() -> None:
    market = CommonVars()
    curve = _nominal_curve(market.today)
    calendar = UnitedKingdom()
    settlement = calendar.advance(market.today, _SETTLEMENT_DAYS, TimeUnit.Days, _MODIFIED)

    def clean_price(base_cpi: float | None) -> float:
        builder = (
            CPILeg(_schedule(), market.index, base_cpi, _LAG)
            .with_subtract_inflation_nominal(False)
            .with_notionals(_NOTIONAL)
            .with_fixed_rates(_RATES)
            .with_payment_day_counter(Actual365Fixed())
            .with_observation_interpolation(CPI.Flat)
            .with_payment_adjustment(_MODIFIED)
            .with_payment_calendar(calendar)
        )
        if base_cpi is None:
            builder = builder.with_base_date(date(1, Month.July, 2007))
        leg = builder.build()
        npv = CashFlows.npv_curve(leg, curve, False, settlement, settlement)
        return (npv - CashFlows.accrued_amount(leg, False, settlement)) * 100.0 / _NOTIONAL

    with_base_date = clean_price(None)
    with Checks() as check:
        check.close(with_base_date, clean_price(_BASE_CPI), _TOLERANCE, "base date and base fixing")
        check.close(with_base_date, 394.79676680, _TOLERANCE, "stored price")
