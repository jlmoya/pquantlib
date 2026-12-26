"""The cases of the C++ test suite for the optionlet strippers.

# C++ parity: test-suite/optionletstripper.cpp (v1.44.1), with its inputs, checks and
# tolerances.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import numpy as np
import pytest

from pquantlib.cashflows.cash_flow import CashFlow
from pquantlib.cashflows.ibor_coupon import IborLeg
from pquantlib.cashflows.overnight_indexed_coupon import OvernightLeg
from pquantlib.cashflows.overnight_indexed_coupon_pricer import CompoundingOvernightIndexedCouponPricer
from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.indexes.ibor.euribor import Euribor6M
from pquantlib.indexes.ibor.sofr import Sofr
from pquantlib.indexes.index_manager import IndexManager
from pquantlib.instruments.cap_floor import Cap, CapFloor, CapFloorType
from pquantlib.instruments.make_cap_floor import MakeCapFloor
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.pricingengines.capfloor.black_capfloor_engine import (
    BachelierCapFloorEngine,
    BlackCapFloorEngine,
    BlackStyleCapFloorEngine,
)
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.capfloor.cap_floor_term_vol_curve import CapFloorTermVolCurve
from pquantlib.termstructures.volatility.capfloor.cap_floor_term_vol_surface import CapFloorTermVolSurface
from pquantlib.termstructures.volatility.optionlet.constant_optionlet_vol import ConstantOptionletVolatility
from pquantlib.termstructures.volatility.optionlet.optionlet_stripper import OptionletStripper
from pquantlib.termstructures.volatility.optionlet.optionlet_stripper_1 import OptionletStripper1
from pquantlib.termstructures.volatility.optionlet.optionlet_stripper_2 import OptionletStripper2
from pquantlib.termstructures.volatility.optionlet.stripped_optionlet_adapter import StrippedOptionletAdapter
from pquantlib.termstructures.volatility.volatility_type import VolatilityType
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.termstructures.yield_.interpolated_zero_curve import InterpolatedZeroCurve
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.calendars.united_states import UnitedStates
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import Schedule
from pquantlib.time.time_unit import TimeUnit

_Y = TimeUnit.Years
_M = TimeUnit.Months
_ACCURACY = 1.0e-6
_TOLERANCE = 2.5e-8
_DAY_COUNTER = Actual365Fixed()

# (serial numbers of the dates, continuous zero rates) of setRealTermStructure
_DISCOUNT_DATES = [
    42124, 42129, 42143, 42221, 42254, 42282, 42313, 42345, 42374, 42405, 42465, 42495, 42587,
    42681, 42772, 42860, 43227, 43956, 44321, 44686, 45051, 45418, 45782, 46147, 46512, 47609,
    49436, 51263, 53087, 56739, 60392,
]
_DISCOUNT_RATES = [
    -0.00292, -0.00292, -0.001441, -0.00117, -0.001204, -0.001212, -0.001223, -0.001236,
    -0.001221, -0.001238, -0.001262, -0.00125, -0.001256, -0.001233, -0.00118, -0.001108,
    -0.000619, 0.000833, 0.001617, 0.002414, 0.003183, 0.003883, 0.004514, 0.005074, 0.005606,
    0.006856, 0.00813, 0.008709, 0.009136, 0.009601, 0.009384,
]
_FORWARD_DATES = [
    42124, 42313, 42436, 42556, 42618, 42800, 42830, 42860, 43227, 43591, 43956, 44321, 44686,
    45051, 45418, 45782, 46147, 46512, 46878, 47245, 47609, 47973, 48339, 48704, 49069, 49436,
    49800, 50165, 50530, 50895, 51263, 51627, 51991, 52356, 52722, 53087, 54913, 56739, 60392,
    64045,
]
_FORWARD_RATES = [
    0.000649, 0.000649, 0.000684, 0.000717, 0.000745, 0.000872, 0.000905, 0.000954, 0.001532,
    0.002319, 0.003147, 0.003949, 0.004743, 0.00551, 0.006198, 0.006798, 0.007339, 0.007832,
    0.008242, 0.008614, 0.008935, 0.009205, 0.009443, 0.009651, 0.009818, 0.009952, 0.010054,
    0.010146, 0.010206, 0.010266, 0.010315, 0.010365, 0.010416, 0.010468, 0.010519, 0.010571,
    0.010757, 0.010806, 0.010423, 0.010217,
]
_LONG_TENORS = [
    Period(1, _Y), Period(18, _M),
    *(Period(n, _Y) for n in (2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 20, 25, 30)),
]
# setCapFloorTermVolCurve
_ATM_VOLS = [
    0.090304, 0.1218, 0.13077, 0.14832, 0.1557, 0.15816, 0.15932, 0.16035, 0.15951, 0.15855,
    0.15754, 0.15459, 0.15163, 0.14575, 0.14175, 0.13889,
]
# setCapFloorTermVolSurface
_STRIKES = [0.015, 0.0175, 0.02, 0.0225, 0.025, 0.03, 0.035, 0.04, 0.05, 0.06, 0.07, 0.08, 0.1]
_VOLS = [
    [0.287, 0.274, 0.256, 0.245, 0.227, 0.148, 0.096, 0.09, 0.11, 0.139, 0.166, 0.19, 0.214],
    [0.303, 0.258, 0.22, 0.203, 0.19, 0.153, 0.126, 0.118, 0.147, 0.165, 0.18, 0.192, 0.212],
    [0.303, 0.257, 0.216, 0.196, 0.182, 0.154, 0.134, 0.127, 0.149, 0.166, 0.18, 0.192, 0.212],
    [0.305, 0.266, 0.226, 0.203, 0.19, 0.167, 0.151, 0.144, 0.16, 0.172, 0.183, 0.193, 0.209],
    [0.294, 0.261, 0.216, 0.201, 0.19, 0.171, 0.158, 0.151, 0.163, 0.172, 0.181, 0.188, 0.201],
    [0.276, 0.248, 0.212, 0.199, 0.189, 0.172, 0.16, 0.155, 0.162, 0.17, 0.177, 0.183, 0.195],
    [0.26, 0.237, 0.21, 0.198, 0.188, 0.172, 0.161, 0.156, 0.161, 0.167, 0.173, 0.179, 0.19],
    [0.25, 0.231, 0.208, 0.196, 0.187, 0.172, 0.162, 0.156, 0.16, 0.165, 0.17, 0.175, 0.185],
    [0.244, 0.226, 0.206, 0.195, 0.186, 0.171, 0.161, 0.156, 0.158, 0.162, 0.166, 0.171, 0.18],
    [0.239, 0.222, 0.204, 0.193, 0.185, 0.17, 0.16, 0.155, 0.156, 0.159, 0.163, 0.168, 0.177],
    [0.235, 0.219, 0.202, 0.192, 0.183, 0.169, 0.159, 0.154, 0.154, 0.156, 0.16, 0.164, 0.173],
    [0.227, 0.212, 0.197, 0.187, 0.179, 0.166, 0.156, 0.151, 0.149, 0.15, 0.153, 0.157, 0.165],
    [0.22, 0.206, 0.192, 0.183, 0.175, 0.162, 0.153, 0.147, 0.144, 0.144, 0.147, 0.151, 0.158],
    [0.211, 0.197, 0.185, 0.176, 0.168, 0.156, 0.147, 0.142, 0.138, 0.138, 0.14, 0.144, 0.151],
    [0.204, 0.192, 0.18, 0.171, 0.164, 0.152, 0.143, 0.138, 0.134, 0.134, 0.137, 0.14, 0.148],
    [0.2, 0.187, 0.176, 0.167, 0.16, 0.148, 0.14, 0.135, 0.131, 0.132, 0.135, 0.139, 0.146],
]
# setRealCapFloorTermVolSurface, normal volatilities in percent
_REAL_STRIKES = [-0.005, -0.0025, -0.00125, 0.0, 0.00125, 0.0025, 0.005, 0.01, 0.015, 0.02, 0.03, 0.05, 0.1]
_REAL_VOLS = [
    [0.49, 0.39, 0.34, 0.31, 0.34, 0.37, 0.5, 0.75, 0.99, 1.21, 1.64, 2.44, 4.29],
    [0.44, 0.36, 0.33, 0.31, 0.33, 0.35, 0.45, 0.65, 0.83, 1.0, 1.32, 1.93, 3.3],
    [0.4, 0.35, 0.33, 0.31, 0.33, 0.34, 0.41, 0.55, 0.69, 0.82, 1.08, 1.56, 2.68],
    [0.42, 0.39, 0.38, 0.37, 0.38, 0.39, 0.43, 0.54, 0.64, 0.74, 0.94, 1.31, 2.18],
    [0.46, 0.43, 0.42, 0.41, 0.42, 0.43, 0.47, 0.56, 0.66, 0.75, 0.93, 1.28, 2.07],
    [0.49, 0.47, 0.46, 0.45, 0.46, 0.47, 0.51, 0.59, 0.68, 0.76, 0.93, 1.25, 1.99],
    [0.51, 0.49, 0.49, 0.48, 0.49, 0.5, 0.54, 0.62, 0.7, 0.78, 0.94, 1.24, 1.94],
    [0.52, 0.51, 0.51, 0.51, 0.52, 0.53, 0.56, 0.63, 0.71, 0.79, 0.94, 1.23, 1.89],
    [0.53, 0.52, 0.52, 0.52, 0.53, 0.54, 0.57, 0.65, 0.72, 0.79, 0.94, 1.21, 1.83],
    [0.55, 0.54, 0.54, 0.54, 0.55, 0.56, 0.59, 0.66, 0.72, 0.79, 0.91, 1.15, 1.71],
    [0.56, 0.56, 0.56, 0.56, 0.57, 0.58, 0.61, 0.67, 0.72, 0.78, 0.89, 1.09, 1.59],
    [0.59, 0.58, 0.58, 0.59, 0.59, 0.6, 0.63, 0.68, 0.73, 0.78, 0.86, 1.03, 1.45],
    [0.61, 0.61, 0.61, 0.61, 0.62, 0.62, 0.64, 0.69, 0.73, 0.77, 0.85, 1.02, 1.44],
    [0.62, 0.62, 0.63, 0.63, 0.64, 0.64, 0.65, 0.69, 0.72, 0.76, 0.82, 0.96, 1.32],
    [0.62, 0.63, 0.63, 0.63, 0.65, 0.66, 0.66, 0.68, 0.72, 0.74, 0.8, 0.93, 1.25],
    [0.62, 0.62, 0.62, 0.62, 0.66, 0.67, 0.67, 0.67, 0.72, 0.72, 0.78, 0.9, 1.25],
]
# setSofrHandle: (day, month, year, zero rate in percent)
_SOFR_CURVE = [
    (15, 4, 2025, 3.039872), (16, 4, 2025, 3.082092), (28, 4, 2025, 3.67902),
    (21, 5, 2025, 3.791077), (21, 7, 2025, 4.147655), (21, 10, 2025, 4.498917),
    (21, 4, 2026, 4.688082), (21, 4, 2027, 4.486636), (19, 4, 2028, 4.228873),
    (22, 4, 2030, 3.949601), (21, 4, 2032, 3.814579), (19, 4, 2035, 3.731412),
    (21, 4, 2037, 3.718794), (19, 4, 2040, 3.704788), (19, 4, 2045, 3.599069),
    (20, 4, 2050, 3.401666), (21, 4, 2055, 3.221372),
]

_FLAT_TENORS = [Period(n, _Y) for n in range(1, 11)]
_FLAT_STRIKES = [j / 100.0 for j in range(1, 11)]


@pytest.fixture(autouse=True)
def _settings() -> Iterator[None]:  # pyright: ignore[reportUnusedFunction]
    ObservableSettings().evaluation_date = Date.from_ymd(28, Month.October, 2013)
    yield
    IndexManager().clear_histories()
    ObservableSettings().evaluation_date = None


# --- CommonVars ---------------------------------------------------------------


@dataclass
class _Surface:
    tenors: list[Period]
    strikes: list[float]
    vols: list[list[float]]

    def build(self, settlement_days: int = 0) -> CapFloorTermVolSurface:
        return CapFloorTermVolSurface(
            settlement_days=settlement_days,
            calendar=TARGET(),
            business_day_convention=BusinessDayConvention.Following,
            option_tenors=self.tenors,
            strikes=self.strikes,
            volatilities=np.array(self.vols),
            day_counter=_DAY_COUNTER,
        )


_FLAT = _Surface(_FLAT_TENORS, _FLAT_STRIKES, [[0.18] * 10 for _ in range(10)])
_SMILE = _Surface(_LONG_TENORS, _STRIKES, _VOLS)
_REAL = _Surface(_LONG_TENORS, _REAL_STRIKES, [[v / 100 for v in row] for row in _REAL_VOLS])


def _flat_curve() -> FlatForward:
    return FlatForward(None, SimpleQuote(0.04), _DAY_COUNTER, settlement_days=0, calendar=TARGET())


def _real_curve(dates: Sequence[int], rates: Sequence[float]) -> InterpolatedZeroCurve:
    return InterpolatedZeroCurve([Date(d) for d in dates], rates, _DAY_COUNTER, TARGET())


def _atm_curve(
    tenors: Sequence[Period], vols: Sequence[float], settlement_days: int = 0
) -> CapFloorTermVolCurve:
    return CapFloorTermVolCurve(
        settlement_days=settlement_days,
        calendar=TARGET(),
        business_day_convention=BusinessDayConvention.Following,
        option_tenors=tenors,
        vols=[SimpleQuote(v) for v in vols],
        day_counter=_DAY_COUNTER,
    )


def _adapter(stripper: OptionletStripper) -> StrippedOptionletAdapter:
    result = StrippedOptionletAdapter(stripper)
    result.enable_extrapolation(True)
    return result


def _stripper2(stripper1: OptionletStripper1, curve: CapFloorTermVolCurve) -> OptionletStripper2:
    return OptionletStripper2(optionlet_stripper_1=stripper1, atm_cap_floor_term_vol_curve=curve)


def _small(value: float, tolerance: float) -> None:
    assert abs(value) <= tolerance, value


# --- CommonVarsON -------------------------------------------------------------


class _Overnight:
    """The SOFR data; the volatilities are those of a flat surface unless given."""

    today = Date.from_ymd(15, Month.April, 2025)
    start = Date.from_ymd(17, Month.April, 2025)
    tenor = Period(3, _M)
    calendar = UnitedStates(UnitedStates.Market.FederalReserve)
    convention = BusinessDayConvention.ModifiedFollowing
    day_counter = Actual360()
    strikes = (0.03, 0.035, 0.04)

    def __init__(self, vols: list[list[float]] | None = None) -> None:
        ObservableSettings().evaluation_date = self.today
        self.curve = InterpolatedZeroCurve(
            [Date.from_ymd(d, Month(m), y) for d, m, y, _ in _SOFR_CURVE],
            [r / 100.0 for *_, r in _SOFR_CURVE],
            _DAY_COUNTER,
            self.calendar,
        )
        self.vols = vols if vols is not None else [[30.0 / 10000.0] * 3 for _ in range(10)]
        self.surface = CapFloorTermVolSurface(
            settlement_days=2,
            calendar=self.calendar,
            business_day_convention=self.convention,
            option_tenors=_FLAT_TENORS,
            strikes=list(self.strikes),
            volatilities=np.array(self.vols),
            day_counter=self.day_counter,
        )
        self.index = Sofr(self.curve)
        self.index.add_fixing(Date.from_ymd(15, Month.April, 2025), 3.04 / 100.0)

    @staticmethod
    def with_mild_smile() -> _Overnight:
        """A mild, smoothly varying surface, so that no optionlet price is negative."""
        skew = (4.0, 2.0, 0.0)
        return _Overnight(
            [[(25.0 + 1.5 * (i + 1) + s) / 10000.0 for s in skew] for i in range(10)]
        )

    def stripper(self, payment_lag: int, *, dont_throw: bool = False) -> OptionletStripper1:
        return OptionletStripper1(
            self.surface,
            self.index,
            accuracy=1e-6,
            discount_curve=self.curve,
            volatility_type=VolatilityType.Normal,
            dont_throw=dont_throw,
            optionlet_frequency=self.tenor,
            payment_lag=payment_lag,
        )

    def leg(self, length: Period, payment_lag: int, *, payment_calendar: bool) -> list[CashFlow]:
        end = self.calendar.advance_period(self.start, length, self.convention)
        schedule = Schedule.from_rule(
            self.start,
            end,
            self.tenor,
            self.calendar,
            self.convention,
            self.convention,
            DateGeneration.Forward,
            False,
        )
        leg = (
            OvernightLeg(schedule, self.index)
            .with_notionals(1.0)
            .with_payment_adjustment(self.convention)
            .with_payment_lag(payment_lag)
            .with_coupon_pricer(CompoundingOvernightIndexedCouponPricer())
        )
        if payment_calendar:
            leg = leg.with_payment_calendar(self.calendar)
        return leg.build()

    def atm_curve(self, vols: Sequence[float]) -> CapFloorTermVolCurve:
        return CapFloorTermVolCurve(
            settlement_days=2,
            calendar=self.calendar,
            business_day_convention=self.convention,
            option_tenors=_FLAT_TENORS,
            vols=[SimpleQuote(v) for v in vols],
            day_counter=self.day_counter,
        )


# --- the first stripper -------------------------------------------------------


def _check_stripping(
    surface: _Surface,
    index: Euribor6M,
    stripped: BlackStyleCapFloorEngine,
    constant: list[list[BlackStyleCapFloorEngine]],
) -> None:
    """The caps have the same price with the stripped volatilities as with the quoted ones."""
    for i, tenor in enumerate(surface.tenors):
        for j, strike in enumerate(surface.strikes):
            cap = MakeCapFloor(CapFloorType.Cap, tenor, index, strike).with_pricing_engine(stripped).build()
            price = cap.npv()
            cap.set_pricing_engine(constant[i][j])
            _small(price - cap.npv(), _TOLERANCE)


def _check_lognormal_stripping(surface: _Surface) -> None:
    curve = _flat_curve()
    index = Euribor6M(curve)
    vol = _adapter(OptionletStripper1(surface.build(), index, accuracy=_ACCURACY))
    _check_stripping(
        surface,
        index,
        BlackCapFloorEngine(curve, vol),
        [[BlackCapFloorEngine(curve, v) for v in row] for row in surface.vols],
    )


def test_flat_term_volatility_stripping1() -> None:
    _check_lognormal_stripping(_FLAT)


def test_term_volatility_stripping1() -> None:
    _check_lognormal_stripping(_SMILE)


def test_term_volatility_stripping_normal_vol() -> None:
    ObservableSettings().evaluation_date = Date.from_ymd(30, Month.April, 2015)
    discount = _real_curve(_DISCOUNT_DATES, _DISCOUNT_RATES)
    index = Euribor6M(_real_curve(_FORWARD_DATES, _FORWARD_RATES))
    vol = _adapter(
        OptionletStripper1(
            _REAL.build(),
            index,
            accuracy=_ACCURACY,
            discount_curve=discount,
            volatility_type=VolatilityType.Normal,
        )
    )
    _check_stripping(
        _REAL,
        index,
        BachelierCapFloorEngine(discount, vol),
        [[BachelierCapFloorEngine(discount, v) for v in row] for row in _REAL.vols],
    )


def test_term_volatility_stripping_shifted_log_normal_vol() -> None:
    shift = 0.03
    ObservableSettings().evaluation_date = Date.from_ymd(30, Month.April, 2015)
    discount = _real_curve(_DISCOUNT_DATES, _DISCOUNT_RATES)
    index = Euribor6M(_real_curve(_FORWARD_DATES, _FORWARD_RATES))
    vol = _adapter(
        OptionletStripper1(
            _REAL.build(),
            index,
            accuracy=_ACCURACY,
            discount_curve=discount,
            displacement=shift,
            dont_throw=True,
        )
    )
    _check_stripping(
        _REAL,
        index,
        BlackCapFloorEngine(discount, vol),
        [
            [BlackCapFloorEngine(discount, v, _DAY_COUNTER, shift) for v in row]
            for row in _REAL.vols
        ],
    )


def test_switch_strike() -> None:
    """testSwitchStrike, where the curve moves by its quote. The coupons are at par here."""
    rate = SimpleQuote(0.03)
    index = Euribor6M(FlatForward(None, rate, _DAY_COUNTER, settlement_days=0, calendar=TARGET()))
    stripper = OptionletStripper1(_SMILE.build(), index, accuracy=_ACCURACY)
    _small(stripper.switch_strike() - 0.02981223, _TOLERANCE)
    rate.set_value(0.05)
    _small(stripper.switch_strike() - 0.0499371, _TOLERANCE)


def _check_sofr_stripping(data: _Overnight, payment_lag: int) -> None:
    """checkSofrOptionletStripping: legs made here give the same prices as those of the stripper."""
    vol = StrippedOptionletAdapter(data.stripper(payment_lag))
    stripped = BachelierCapFloorEngine(data.curve, vol)
    for i, length in enumerate(_FLAT_TENORS):
        leg = data.leg(length, payment_lag, payment_calendar=False)
        for j, strike in enumerate(data.strikes):
            stripped_cap = Cap(leg, [strike])
            stripped_cap.set_pricing_engine(stripped)
            quoted = ConstantOptionletVolatility(
                reference_date=data.surface.reference_date(),
                calendar=data.calendar,
                business_day_convention=data.convention,
                volatility=SimpleQuote(data.vols[i][j]),
                day_counter=data.day_counter,
                volatility_type=VolatilityType.Normal,
            )
            cap = Cap(leg, [strike])
            cap.set_pricing_engine(BachelierCapFloorEngine(data.curve, quoted))
            _small(cap.npv() - stripped_cap.npv(), 2.5e-8)


def test_flat_term_volatility_stripping1_sofr_payment_lag() -> None:
    _check_sofr_stripping(_Overnight(), 2)


def test_term_volatility_stripping1_sofr_payment_lag() -> None:
    _check_sofr_stripping(_Overnight.with_mild_smile(), 2)


def _ibor_leg(index: Euribor6M, length: Period, payment_lag: int) -> list[CashFlow]:
    calendar, convention = index.fixing_calendar(), index.business_day_convention()
    start = index.value_date(calendar.adjust(ObservableSettings().evaluation_date_or_today()))
    schedule = Schedule.from_rule(
        start,
        start + length,
        index.tenor(),
        calendar,
        convention,
        convention,
        DateGeneration.Backward,
        False,
    )
    return (
        IborLeg(schedule, index)
        .with_notionals(1.0)
        .with_payment_day_counter(index.day_counter())
        .with_payment_adjustment(convention)
        .with_payment_lag(payment_lag)
        .build()
    )


def _check_ibor_stripping(surface: _Surface, payment_lag: int) -> None:
    """checkIborOptionletStripping, with the first coupon in the leg."""
    curve = _flat_curve()
    index = Euribor6M(curve)
    stripped = BlackCapFloorEngine(
        curve,
        _adapter(
            OptionletStripper1(surface.build(), index, accuracy=_ACCURACY, payment_lag=payment_lag)
        ),
    )
    for i, length in enumerate(surface.tenors):
        leg = _ibor_leg(index, length, payment_lag)
        for j, strike in enumerate(surface.strikes):
            stripped_cap = CapFloor.from_strikes(CapFloorType.Cap, leg, [strike])
            stripped_cap.set_pricing_engine(stripped)
            cap = CapFloor.from_strikes(CapFloorType.Cap, leg, [strike])
            cap.set_pricing_engine(BlackCapFloorEngine(curve, surface.vols[i][j]))
            _small(stripped_cap.npv() - cap.npv(), _TOLERANCE)


def test_flat_term_volatility_stripping1_ibor_payment_lag() -> None:
    _check_ibor_stripping(_FLAT, 2)


def test_term_volatility_stripping1_ibor_payment_lag() -> None:
    _check_ibor_stripping(_SMILE, 2)


def test_ibor_reference_date_compatibility() -> None:
    """The caps are priced from the evaluation date, not from the date of the surface."""
    curve = _flat_curve()
    index = Euribor6M(curve)
    surface = _FLAT.build(settlement_days=2)
    stripper1 = OptionletStripper1(surface, index, accuracy=_ACCURACY)
    quote = SimpleQuote()
    engine = BlackCapFloorEngine(curve, quote, _DAY_COUNTER)
    prices = stripper1.cap_floor_prices()
    length = index.tenor() + index.tenor()
    for i in range(len(prices)):
        for j, strike in enumerate(_FLAT.strikes):
            quote.set_value(surface.volatility(length, strike, True))
            kind = CapFloorType.Floor if strike < stripper1.switch_strike() else CapFloorType.Cap
            cap = MakeCapFloor(kind, length, index, strike).with_pricing_engine(engine).build()
            _small(float(prices[i][j]) - cap.npv(), 1.0e-12)
        length = length + index.tenor()

    stripper2 = _stripper2(stripper1, _atm_curve(_FLAT.tenors, [0.18] * 10, 2))
    strikes, targets = stripper2.atm_cap_floor_strikes(), stripper2.atm_cap_floor_prices()
    quote.set_value(0.18)
    for tenor, strike, target in zip(_FLAT.tenors, strikes, targets, strict=True):
        cap = MakeCapFloor(CapFloorType.Cap, tenor, index, strike).with_pricing_engine(engine).build()
        _small(target - cap.npv(), 1.0e-12)


# --- the second stripper ------------------------------------------------------


def _check_stripping2(surface: _Surface, atm_vols: Sequence[float]) -> None:
    """Both strippers have the same volatilities at the quoted strikes."""
    stripper1 = OptionletStripper1(surface.build(), Euribor6M(_flat_curve()), accuracy=_ACCURACY)
    curve = _atm_curve(surface.tenors, atm_vols)
    vol1, vol2 = _adapter(stripper1), _adapter(_stripper2(stripper1, curve))
    for strike in surface.strikes:
        for tenor in surface.tenors:
            _small(
                vol1.volatility(tenor, strike, True) - vol2.volatility(tenor, strike, True),
                _TOLERANCE,
            )


def test_flat_term_volatility_stripping2() -> None:
    _check_stripping2(_FLAT, [0.18] * 10)


def test_term_volatility_stripping2() -> None:
    ObservableSettings().evaluation_date = Date.from_ymd(30, Month.April, 2015)
    _check_stripping2(_SMILE, _ATM_VOLS)


def test_term_volatility_stripping2_ibor_payment_lag() -> None:
    curve = _flat_curve()
    index = Euribor6M(curve)
    stripper1 = OptionletStripper1(_FLAT.build(), index, accuracy=_ACCURACY, payment_lag=2)
    stripper2 = _stripper2(stripper1, _atm_curve(_FLAT.tenors, [0.18] * 10))
    for spread in stripper2.spreads_vol():
        _small(spread, 1.0e-12)
    engine = BlackCapFloorEngine(curve, _adapter(stripper2))
    strikes, targets = stripper2.atm_cap_floor_strikes(), stripper2.atm_cap_floor_prices()
    for tenor, strike, target in zip(_FLAT.tenors, strikes, targets, strict=True):
        cap = CapFloor.from_strikes(CapFloorType.Cap, _ibor_leg(index, tenor, 2)[1:], [strike])
        cap.set_pricing_engine(engine)
        _small(cap.npv() - target, _TOLERANCE)


def _check_sofr_stripping2(data: _Overnight, spread: float, payment_lag: int) -> OptionletStripper2:
    """checkSofrOptionletStripping2; the at-the-money volatilities are the middle ones plus ``spread``."""
    stripper2 = _stripper2(
        data.stripper(payment_lag), data.atm_curve([row[1] + spread for row in data.vols])
    )
    engine = BachelierCapFloorEngine(data.curve, _adapter(stripper2))
    strikes, targets = stripper2.atm_cap_floor_strikes(), stripper2.atm_cap_floor_prices()
    for length, strike, target in zip(_FLAT_TENORS, strikes, targets, strict=True):
        cap = CapFloor.from_strikes(
            CapFloorType.Cap, data.leg(length, payment_lag, payment_calendar=True), [strike]
        )
        cap.set_pricing_engine(engine)
        _small(cap.npv() - target, 1.0e-6)
    return stripper2


def test_flat_term_volatility_stripping2_sofr_payment_lag() -> None:
    stripper2 = _check_sofr_stripping2(_Overnight(), 0.0, 2)
    # the adjustment of the first year ends with its last optionlet
    one_year = stripper2.atm_cap_floor_strikes()[0]
    assert all(abs(strike - one_year) >= 1.0e-12 for strike in stripper2.optionlet_strikes(4))


def test_term_volatility_stripping2_sofr_payment_lag() -> None:
    _check_sofr_stripping2(_Overnight.with_mild_smile(), 0.0001, 2)


def test_term_volatility_stripping2_ibor_front_stub() -> None:
    curve = _flat_curve()
    index = Euribor6M(curve)
    stripper1 = OptionletStripper1(_FLAT.build(), index, accuracy=_ACCURACY)
    tenors = [Period(9, _M), Period(1, _Y)]
    stripper2 = _stripper2(stripper1, _atm_curve(tenors, [0.19, 0.19]))
    targets = stripper2.atm_cap_floor_prices()
    assert all(math.isfinite(spread) for spread in stripper2.spreads_vol())
    engine = BlackCapFloorEngine(curve, _adapter(stripper2))
    strike = stripper2.atm_cap_floor_strikes()[0]
    cap = MakeCapFloor(CapFloorType.Cap, tenors[0], index, strike).with_pricing_engine(engine).build()
    _small(cap.npv() - targets[0], _TOLERANCE)


def test_optionlet_stripper2_rejects_empty_ibor_cap() -> None:
    stripper1 = OptionletStripper1(_FLAT.build(), Euribor6M(_flat_curve()), accuracy=_ACCURACY)
    stripper2 = _stripper2(stripper1, _atm_curve([Period(6, _M), Period(1, _Y)], [0.18, 0.18]))
    with pytest.raises(LibraryException, match="6M does not contain any optionlets"):
        stripper2.atm_cap_floor_prices()


def test_optionlet_stripper2_tolerates_mismatched_reference_date() -> None:
    stripper1 = OptionletStripper1(_FLAT.build(), Euribor6M(_flat_curve()), accuracy=_ACCURACY)
    stripper2 = _stripper2(stripper1, _atm_curve(_FLAT.tenors, [0.18] * 10, 2))
    assert len(stripper2.atm_cap_floor_prices()) == 10


def test_optionlet_stripper2_adjusts_zero_base_volatility() -> None:
    data = _Overnight([[0.0] * 3 for _ in range(10)])
    stripper2 = _stripper2(data.stripper(2, dont_throw=True), data.atm_curve([0.05] * 10))
    assert all(spread > 0.0 for spread in stripper2.spreads_vol())
