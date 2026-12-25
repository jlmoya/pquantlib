"""Which results each swap gives, and their values, while it is alive, after it expired and when it is alive again.

C++ probe: migration-harness/cpp/probes/java/instruments/swap_result_availability_probe.cpp. A result that C++ refuses is
"not available" in the reference; "nan" and "inf" are what its divisions by zero give.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import pytest

from pquantlib.cashflows.cash_flow import CashFlow
from pquantlib.cashflows.fixed_rate_coupon import FixedRateLeg
from pquantlib.cashflows.ibor_coupon import IborLeg
from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.thirty_360 import Convention, Thirty360
from pquantlib.exceptions import LibraryException
from pquantlib.indexes.bma_index import BMAIndex
from pquantlib.indexes.ibor.euribor import Euribor
from pquantlib.indexes.ibor.sofr import Sofr
from pquantlib.indexes.ibor.usd_libor import USDLibor
from pquantlib.indexes.inflation.cpi import InterpolationType
from pquantlib.indexes.inflation.inflation_index import YoYInflationIndex
from pquantlib.indexes.inflation.uk_rpi import UKRPI
from pquantlib.instruments.asset_swap import AssetSwap
from pquantlib.instruments.bma_swap import BMASwap
from pquantlib.instruments.bonds.fixed_rate_bond import FixedRateBond
from pquantlib.instruments.cpi_swap import CPISwap
from pquantlib.instruments.fixed_vs_floating_swap import FixedVsFloatingSwap
from pquantlib.instruments.float_float_swap import FloatFloatSwap
from pquantlib.instruments.instrument import Instrument
from pquantlib.instruments.irregular_swap import IrregularSwap
from pquantlib.instruments.make_yoy_inflation_cap_floor import yoy_inflation_leg
from pquantlib.instruments.multiple_resets_swap import MultipleResetsSwap
from pquantlib.instruments.overnight_indexed_swap import OvernightIndexedSwap
from pquantlib.instruments.swap import Swap, SwapType
from pquantlib.instruments.vanilla_swap import VanillaSwap
from pquantlib.instruments.variance_swap import VarianceSwap
from pquantlib.instruments.year_on_year_inflation_swap import YearOnYearInflationSwap
from pquantlib.instruments.zero_coupon_inflation_swap import ZeroCouponInflationSwap
from pquantlib.instruments.zero_coupon_swap import ZeroCouponSwap
from pquantlib.models.shortrate.onefactor.hull_white import HullWhite
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.position import PositionType
from pquantlib.pricingengines.swap.discounting_swap_engine import DiscountingSwapEngine
from pquantlib.pricingengines.swap.tree_swap_engine import TreeVanillaSwapEngine
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing import tolerance
from pquantlib.testing.reference_reader import load
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.calendars.united_kingdom import UnitedKingdom
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import Schedule
from pquantlib.time.time_unit import TimeUnit

_EXPECTED: dict[str, dict[str, float | str]] = {
    c["name"]: c["expected"] for c in load("java/instruments/swap/result/availability")["cases"]
}
_TODAY = Date.from_ymd(3, Month.March, 2025)
_START = Date.from_ymd(17, Month.March, 2025)
_END = Date.from_ymd(17, Month.March, 2027)
_LATER = Date.from_ymd(17, Month.September, 2027)
_MODIFIED = BusinessDayConvention.ModifiedFollowing
_THIRTY360 = Thirty360(Convention.BondBasis)

type _Accessors = dict[str, Callable[[], float]]


def _schedule(start: Date, end: Date, months: int) -> Schedule:
    return Schedule.from_rule(
        start, end, Period(months, TimeUnit.Months), TARGET(), _MODIFIED, _MODIFIED, DateGeneration.Backward, False
    )


_ANNUAL = _schedule(_START, _END, 12)
_SEMIANNUAL = _schedule(_START, _END, 6)
_QUARTERLY = _schedule(_START, _END, 3)
_MONTHLY = _schedule(_START, _END, 1)
_EARLIER = _schedule(Date.from_ymd(18, Month.December, 2023), Date.from_ymd(18, Month.December, 2024), 6)


def _flat(rate: float) -> FlatForward:
    return FlatForward.from_rate(_TODAY, rate, Actual365Fixed())


def _euribor(months: int) -> Euribor:
    return Euribor(Period(months, TimeUnit.Months), _flat(0.03))


def _engine() -> DiscountingSwapEngine:
    return DiscountingSwapEngine(_flat(0.02))


def _later_engine() -> DiscountingSwapEngine:
    """The NPV refers to a later date than the start of the curve."""
    return DiscountingSwapEngine(_flat(0.02), npv_date=Date.from_ymd(10, Month.March, 2025))


@pytest.fixture(autouse=True)
def _evaluation_date() -> None:  # pyright: ignore[reportUnusedFunction]
    ObservableSettings().evaluation_date = _TODAY


def _with(s: Swap, own: _Accessors) -> _Accessors:
    """The results every swap has, and those of its own class."""
    result = {
        **own,
        "NPV": s.npv,
        "errorEstimate": s.error_estimate,
        "npvDateDiscount": s.npv_date_discount,
    }
    for i in (0, 1):
        result[f"legNPV {i}"] = lambda i=i: s.leg_npv(i)
        result[f"legBPS {i}"] = lambda i=i: s.leg_bps(i)
        result[f"startDiscounts {i}"] = lambda i=i: s.start_discounts(i)
        result[f"endDiscounts {i}"] = lambda i=i: s.end_discounts(i)
    return result


def _fixed_vs_floating(s: FixedVsFloatingSwap | IrregularSwap) -> _Accessors:
    return _with(
        s,
        {
            "fairRate": s.fair_rate,
            "fairSpread": s.fair_spread,
            "fixedLegBPS": s.fixed_leg_bps,
            "fixedLegNPV": s.fixed_leg_npv,
            "floatingLegBPS": s.floating_leg_bps,
            "floatingLegNPV": s.floating_leg_npv,
        },
    )


def _read(f: Callable[[], float]) -> float | str:
    try:
        x = f()
    except LibraryException:
        return "not available"
    if math.isnan(x):
        return "nan"
    if math.isinf(x):
        return "inf" if x > 0.0 else "-inf"
    return x


def _check(name: str, accessors: _Accessors) -> None:
    expected = _EXPECTED[name]
    assert set(accessors) == set(expected)
    actual = {key: _read(f) for key, f in accessors.items()}
    for key, value in expected.items():
        result = actual[key]
        if isinstance(value, str) or isinstance(result, str):
            assert result == value, f"{name}: {key}"
        else:
            tolerance.tight(result, value, reason=f"{name}: {key}")


def _check_expired(name: str, instrument: Instrument, accessors: _Accessors) -> None:
    ObservableSettings().evaluation_date = _LATER
    instrument.update()
    _check(name + "/expired", accessors)
    ObservableSettings().evaluation_date = _TODAY


def _check_life_cycle(name: str, instrument: Instrument, accessors: _Accessors) -> None:
    """An instrument must not keep results of the other state."""
    _check(name + "/alive", accessors)
    _check_expired(name, instrument, accessors)
    instrument.update()
    _check(name + "/alive again", accessors)


def _vanilla(swap_type: SwapType, nominal: float, fixed: Schedule) -> VanillaSwap:
    return VanillaSwap(
        swap_type, nominal, fixed, 0.025, _THIRTY360, _SEMIANNUAL, _euribor(6), 0.001, Actual360()
    )


def test_vanilla_swap() -> None:
    engine = _engine()
    swap = _vanilla(SwapType.Payer, 100.0, _ANNUAL)
    swap.set_pricing_engine(engine)
    _check_life_cycle("VanillaSwap", swap, _fixed_vs_floating(swap))

    # the second swap must not change what the first one has read
    other = _vanilla(SwapType.Receiver, 700.0, _ANNUAL)
    other.set_pricing_engine(engine)
    swap.npv()
    other.npv()
    _check("VanillaSwap/first of two with one engine", _fixed_vs_floating(swap))
    _check("VanillaSwap/second of two with one engine", _fixed_vs_floating(other))

    over = _vanilla(SwapType.Payer, 100.0, _EARLIER)
    over.set_pricing_engine(engine)
    _check("VanillaSwap/fixed leg over", _fixed_vs_floating(over))

    swap.set_pricing_engine(TreeVanillaSwapEngine(HullWhite(_flat(0.02), 0.1, 0.01), 20))
    tree = _fixed_vs_floating(swap)
    del tree["NPV"]
    _check("VanillaSwap/engine without leg results", tree)


def test_overnight_indexed_swap() -> None:
    def ois(fixed: Schedule) -> OvernightIndexedSwap:
        swap = OvernightIndexedSwap(
            SwapType.Payer, 100.0, fixed, 0.025, Actual360(), Sofr(_flat(0.03)), overnight_schedule=_ANNUAL
        )
        swap.set_pricing_engine(_engine())
        return swap

    swap = ois(_ANNUAL)
    _check_life_cycle("OvernightIndexedSwap", swap, _fixed_vs_floating(swap))
    _check("OvernightIndexedSwap/fixed leg over", _fixed_vs_floating(ois(_EARLIER)))


def test_multiple_resets_swap() -> None:
    swap = MultipleResetsSwap(SwapType.Payer, 100.0, _ANNUAL, 0.025, _THIRTY360, _MONTHLY, _euribor(1), 3)
    swap.set_pricing_engine(_engine())
    _check_life_cycle("MultipleResetsSwap", swap, _fixed_vs_floating(swap))


def test_bma_swap() -> None:
    swap = BMASwap(
        SwapType.Payer,
        100.0,
        _QUARTERLY,
        0.75,
        0.001,
        USDLibor(Period(3, TimeUnit.Months), _flat(0.03)),
        Actual360(),
        _QUARTERLY,
        BMAIndex(_flat(0.03)),
        Actual360(),
    )
    swap.set_pricing_engine(_engine())
    own: _Accessors = {
        "liborLegBPS": swap.libor_leg_bps,
        "liborLegNPV": swap.libor_leg_npv,
        "fairLiborFraction": swap.fair_libor_fraction,
        "fairLiborSpread": swap.fair_libor_spread,
        "bmaLegBPS": swap.bma_leg_bps,
        "bmaLegNPV": swap.bma_leg_npv,
    }
    _check_expired("BMASwap", swap, _with(swap, own))


def test_irregular_swap() -> None:
    fixed = FixedRateLeg(_ANNUAL).with_notionals(100.0).with_coupon_rates(0.025, _THIRTY360).build()
    floating: list[CashFlow] = (
        IborLeg(_SEMIANNUAL, _euribor(6)).with_notionals(100.0).with_payment_day_counter(Actual360()).build()
    )
    swap = IrregularSwap(SwapType.Payer, fixed, floating)
    swap.set_pricing_engine(_engine())
    _check_life_cycle("IrregularSwap", swap, _fixed_vs_floating(swap))


def test_float_float_swap() -> None:
    swap = FloatFloatSwap(
        SwapType.Payer, 100.0, 100.0, _SEMIANNUAL, _euribor(6), Actual360(), _QUARTERLY, _euribor(3), Actual360()
    )
    swap.set_pricing_engine(_engine())
    own: _Accessors = {"fairSpread1": swap.fair_spread1, "fairSpread2": swap.fair_spread2}
    _check_life_cycle("FloatFloatSwap", swap, _with(swap, own))


def test_zero_coupon_swap() -> None:
    swap = ZeroCouponSwap(SwapType.Payer, 100.0, _START, _END, 5.0, _euribor(6), TARGET())
    swap.set_pricing_engine(_engine())
    own: _Accessors = {
        "fixedLegNPV": swap.fixed_leg_npv,
        "floatingLegNPV": swap.floating_leg_npv,
        "fairFixedPayment": swap.fair_fixed_payment,
    }
    _check_life_cycle("ZeroCouponSwap", swap, _with(swap, own))


@pytest.mark.parametrize("par", [True, False])
def test_asset_swap(par: bool) -> None:
    issue = Date.from_ymd(18, Month.March, 2024)
    bond = FixedRateBond(2, 100.0, _schedule(issue, _END, 12), [0.04], _THIRTY360, _MODIFIED, 100.0, issue)
    swap = AssetSwap(
        True, bond, 98.5, _euribor(6), 0.001, floating_day_count=Actual360(), par_asset_swap=par
    )
    swap.set_pricing_engine(_engine())
    accessors = _with(
        swap,
        {
            "fairSpread": swap.fair_spread,
            "floatingLegBPS": swap.floating_leg_bps,
            "floatingLegNPV": swap.floating_leg_npv,
            "fairCleanPrice": swap.fair_clean_price,
            "fairNonParRepayment": swap.fair_non_par_repayment,
        },
    )
    name = "AssetSwap par" if par else "AssetSwap market"
    _check_life_cycle(name, swap, accessors)
    swap.set_pricing_engine(_later_engine())
    _check(name + "/later npv date", accessors)


def test_cpi_swap() -> None:
    swap = CPISwap(
        type_=SwapType.Payer,
        nominal=100.0,
        subtract_inflation_nominal=True,
        spread=0.001,
        float_day_count=Actual360(),
        float_schedule=_SEMIANNUAL,
        float_payment_roll=_MODIFIED,
        fixing_days=2,
        float_index=_euribor(6),
        fixed_rate=0.01,
        base_cpi=290.0,
        fixed_day_count=Actual365Fixed(),
        fixed_schedule=_ANNUAL,
        fixed_payment_roll=_MODIFIED,
        observation_lag=Period(3, TimeUnit.Months),
        fixed_index=UKRPI(),
    )
    swap.set_pricing_engine(_engine())
    own: _Accessors = {
        "fairRate": swap.fair_rate,
        "fairSpread": swap.fair_spread,
        "fixedLegNPV": swap.fixed_leg_npv,
        "floatLegNPV": swap.float_leg_npv,
    }
    _check_expired("CPISwap", swap, _with(swap, own))


def test_year_on_year_inflation_swap() -> None:
    index = YoYInflationIndex.from_underlying(UKRPI())
    lag = Period(3, TimeUnit.Months)
    swap = YearOnYearInflationSwap(
        type_=SwapType.Payer,
        nominal=100.0,
        fixed_schedule=_ANNUAL,
        fixed_rate=0.025,
        fixed_day_count=Actual365Fixed(),
        yoy_leg=yoy_inflation_leg(
            _ANNUAL,
            UnitedKingdom(),
            index,
            lag,
            InterpolationType.Flat,
            notional=100.0,
            payment_day_counter=Actual365Fixed(),
            payment_adjustment=_MODIFIED,
            spread=0.001,
        ),
        yoy_index=index,
        observation_lag=lag,
        interpolation=InterpolationType.Flat,
        spread=0.001,
        yoy_day_count=Actual365Fixed(),
        payment_calendar=UnitedKingdom(),
    )
    swap.set_pricing_engine(_engine())
    own: _Accessors = {
        "fairRate": swap.fair_rate,
        "fairSpread": swap.fair_spread,
        "fixedLegNPV": swap.fixed_leg_npv,
        "yoyLegNPV": swap.yoy_leg_npv,
    }
    _check_expired("YearOnYearInflationSwap", swap, _with(swap, own))


@pytest.mark.parametrize("rate", [0.03, 0.0])
def test_zero_coupon_inflation_swap(rate: float) -> None:
    index = UKRPI()
    index.add_fixing(Date.from_ymd(1, Month.March, 2020), 292.6)
    index.add_fixing(Date.from_ymd(1, Month.February, 2025), 394.0)
    swap = ZeroCouponInflationSwap(
        type_=SwapType.Payer,
        nominal=100.0,
        start_date=Date.from_ymd(16, Month.June, 2020),
        maturity=Date.from_ymd(16, Month.May, 2025),
        fix_calendar=UnitedKingdom(),
        fix_convention=_MODIFIED,
        day_counter=Actual365Fixed(),
        fixed_rate=rate,
        index=index,
        observation_lag=Period(3, TimeUnit.Months),
        observation_interpolation=InterpolationType.Flat,
    )
    swap.set_pricing_engine(_engine())
    accessors = _with(
        swap,
        {
            "fairRate": swap.fair_rate,
            "fixedLegBPS": swap.fixed_leg_bps,
            "fixedLegNPV": swap.fixed_leg_npv,
            "inflationLegNPV": swap.inflation_leg_npv,
        },
    )
    name = "ZeroCouponInflationSwap without rate" if rate == 0.0 else "ZeroCouponInflationSwap"
    _check_life_cycle(name, swap, accessors)
    swap.set_pricing_engine(_later_engine())
    _check(name + "/later npv date", accessors)


def test_variance_swap() -> None:
    swap = VarianceSwap(PositionType.Long, 0.04, 50000.0, _START, _END)
    _check_expired("VarianceSwap", swap, {"NPV": swap.npv, "variance": swap.variance})


def test_the_reference_is_complete() -> None:
    assert len(_EXPECTED) == 43
