"""Whether instruments whose last date is yesterday, today or tomorrow are expired.

References: ``java/instruments/expiry`` and ``v143/inst/expiry``, with the default settings and with
``include_reference_date_events``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence

import numpy as np
import numpy.typing as npt
import pytest

from pquantlib.currencies.america import USDCurrency
from pquantlib.currencies.europe import EURCurrency
from pquantlib.currencies.money import Money
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exercise import BermudanExercise, EuropeanExercise
from pquantlib.experimental.commodities.commodity_index import CommodityIndex
from pquantlib.experimental.commodities.commodity_type import NullCommodityType
from pquantlib.experimental.commodities.energy_swap import EnergySwap
from pquantlib.experimental.commodities.energy_vanilla_swap import EnergyVanillaSwap
from pquantlib.experimental.commodities.petroleum_units_of_measure import BarrelUnitOfMeasure
from pquantlib.experimental.commodities.pricing_period import PricingPeriod
from pquantlib.experimental.commodities.quantity import Quantity
from pquantlib.experimental.credit.risky_asset_swap import RiskyAssetSwap
from pquantlib.experimental.credit.risky_asset_swap_option import RiskyAssetSwapOption
from pquantlib.experimental.finitedifferences.swing_exercise import SwingExercise
from pquantlib.experimental.finitedifferences.vanilla_storage_option import VanillaStorageOption
from pquantlib.experimental.finitedifferences.vanilla_swing_option import VanillaSwingOption
from pquantlib.experimental.finitedifferences.vanilla_vpp_option import VanillaVPPOption
from pquantlib.experimental.mcbasket.path_multi_asset_option import PathMultiAssetOption
from pquantlib.experimental.mcbasket.path_payoff import PathPayoff
from pquantlib.experimental.varianceoption.variance_option import VarianceOption
from pquantlib.indexes.ibor.euribor import Euribor
from pquantlib.indexes.ibor.sofr import Sofr
from pquantlib.instruments.barrier_option import BarrierType
from pquantlib.instruments.basket_option import BasketOption, MaxBasketPayoff
from pquantlib.instruments.bond_forward import BondForward, BondForwardPosition
from pquantlib.instruments.bonds.zero_coupon_bond import ZeroCouponBond
from pquantlib.instruments.cds_option import CdsOption
from pquantlib.instruments.credit_default_swap import CreditDefaultSwap, ProtectionSide
from pquantlib.instruments.float_float_swap import FloatFloatSwap
from pquantlib.instruments.float_float_swaption import FloatFloatSwaption
from pquantlib.instruments.forward_rate_agreement import ForwardRateAgreement
from pquantlib.instruments.fx_forward import FxForward
from pquantlib.instruments.irregular_swap import IrregularSwap
from pquantlib.instruments.irregular_swaption import IrregularSwaption
from pquantlib.instruments.nonstandard_swap import NonstandardSwap
from pquantlib.instruments.nonstandard_swaption import NonstandardSwaption
from pquantlib.instruments.overnight_index_future import OvernightIndexFuture
from pquantlib.instruments.swap import SwapType
from pquantlib.instruments.swaption import Swaption
from pquantlib.instruments.two_asset_barrier_option import TwoAssetBarrierOption
from pquantlib.instruments.vanilla_option import VanillaOption
from pquantlib.instruments.vanilla_swap import VanillaSwap
from pquantlib.instruments.variance_swap import VarianceSwap
from pquantlib.instruments.writer_extensible_option import WriterExtensibleOption
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.payoffs import OptionType, PlainVanillaPayoff
from pquantlib.position import PositionType
from pquantlib.termstructures.credit.flat_hazard_rate import FlatHazardRate
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.termstructures.yield_term_structure import YieldTermStructure
from pquantlib.testing import reference_reader
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.null_calendar import NullCalendar
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import Schedule
from pquantlib.time.time_unit import TimeUnit

_TODAY = Date.from_ymd(12, Month.May, 2025)
_START = _TODAY - 30
_DC = Actual365Fixed()
_CALENDAR = NullCalendar()
_UNADJUSTED = BusinessDayConvention.Unadjusted
_PAYOFF = PlainVanillaPayoff(OptionType.Call, 100.0)

# (settings and days, instrument) -> expired in C++
_EXPECTED: dict[tuple[bool, int, str], bool] = {
    (c["inputs"]["includeReferenceDateEvents"], c["inputs"]["days"], name): expired
    for c in reference_reader.load("java/instruments/expiry")["cases"]
    for name, expired in c["expected"].items()
} | {
    (c["include_reference_date_events"], c["days"], name): expired
    for c in reference_reader.load("v143/inst/expiry")["cases"]
    for name, expired in c["expired"].items()
}


class _NoPayoff(PathPayoff):
    def name(self) -> str:
        return "none"

    def description(self) -> str:
        return "none"

    def basis_system_dimension(self) -> int:
        return 0

    def value(
        self,
        path: npt.NDArray[np.float64],
        forward_term_structures: Sequence[YieldTermStructure],
        payments: npt.NDArray[np.float64],
        exercises: npt.NDArray[np.float64],
        states: list[npt.NDArray[np.float64]],
    ) -> None:
        raise NotImplementedError


@pytest.fixture(autouse=True)
def _settings() -> Iterator[None]:  # pyright: ignore[reportUnusedFunction]
    settings = ObservableSettings()
    saved = settings.evaluation_date, settings.include_reference_date_events
    settings.evaluation_date = _TODAY
    yield
    settings.evaluation_date, settings.include_reference_date_events = saved


def _curve() -> FlatForward:
    return FlatForward.from_rate(_TODAY, 0.02, _DC)


def _schedule() -> Schedule:
    return Schedule.from_rule(
        Date.from_ymd(11, Month.June, 2025),
        Date.from_ymd(11, Month.June, 2027),
        Period(6, TimeUnit.Months),
        _CALENDAR,
        _UNADJUSTED,
        _UNADJUSTED,
        DateGeneration.Forward,
        False,
    )


def _index() -> Euribor:
    return Euribor(Period(6, TimeUnit.Months), _curve())


def _swap() -> VanillaSwap:
    return VanillaSwap(SwapType.Payer, 100.0, _schedule(), 0.02, _DC, _schedule(), _index(), 0.0, _DC)


def _bermudan(last: Date) -> BermudanExercise:
    return BermudanExercise([_START, last])


def _bond_forward(last: Date, settlement_days: int) -> BondForward:
    bond = ZeroCouponBond(0, _CALENDAR, 100.0, _TODAY + 1000)
    return BondForward(
        _START, last, BondForwardPosition.Long, 100.0, settlement_days, _DC, _CALENDAR, _UNADJUSTED, bond, _curve()
    )


def _cds() -> CreditDefaultSwap:
    return CreditDefaultSwap(ProtectionSide.Buyer, 100.0, 0.01, _schedule(), _UNADJUSTED, _DC)


def _nonstandard_swap() -> NonstandardSwap:
    n: Sequence[float] = [100.0] * 4
    return NonstandardSwap(SwapType.Payer, n, n, _schedule(), [0.02] * 4, _DC, _schedule(), _index())


def _asset_swap() -> RiskyAssetSwap:
    return RiskyAssetSwap(
        fixed_payer=True,
        nominal=100.0,
        fixed_schedule=_schedule(),
        float_schedule=_schedule(),
        fixed_day_counter=_DC,
        float_day_counter=_DC,
        spread=0.01,
        recovery_rate=0.4,
        yield_ts=_curve(),
        default_ts=FlatHazardRate.from_rate(_TODAY, 0.02, _DC),
    )


def _energy_swap(period_end: Date, payment: Date) -> EnergyVanillaSwap:
    usd, barrel, kind = USDCurrency(), BarrelUnitOfMeasure(), NullCommodityType()
    period = PricingPeriod(_TODAY - 60, period_end, payment, Quantity(kind, barrel, 1000.0))
    index = CommodityIndex("expiry", kind, usd, barrel, _CALENDAR, 1.0, None)
    ts = _curve()
    return EnergyVanillaSwap(
        True, _CALENDAR, Money(usd, 30.0), barrel, index, usd, usd, [period], kind, None, ts, ts, ts
    )


_EXPIRED: dict[str, Callable[[Date], bool]] = {
    "vanilla": lambda d: VanillaOption(_PAYOFF, EuropeanExercise(d)).is_expired(),
    "basket": lambda d: BasketOption(MaxBasketPayoff(_PAYOFF), EuropeanExercise(d)).is_expired(),
    "writerExtensible": lambda d: WriterExtensibleOption(
        _PAYOFF, EuropeanExercise(_START), _PAYOFF, EuropeanExercise(d)
    ).is_expired(),
    "varianceSwap": lambda d: VarianceSwap(PositionType.Long, 0.04, 100.0, _START, d).is_expired(),
    "swing": lambda d: VanillaSwingOption(_PAYOFF, SwingExercise([_START, d]), 0, 1).is_expired(),
    "storage": lambda d: VanillaStorageOption(_bermudan(d), 50, 0, 1).is_expired(),
    "twoAssetBarrier": lambda d: TwoAssetBarrierOption(
        BarrierType.DownOut, 90.0, _PAYOFF, EuropeanExercise(d)
    ).is_expired(),
    "vpp": lambda d: VanillaVPPOption(2.5, 8, 40, 6, 2, 20, 100, SwingExercise([_START, d])).is_expired(),
    "overnightFuture": lambda d: OvernightIndexFuture(Sofr(), _START, d).is_expired(),
    "bondForward": lambda d: _bond_forward(d, 0).is_expired(),
    "bondForwardTwoDays": lambda d: _bond_forward(d + 2, 2).is_expired(),
    "swaption": lambda d: Swaption(_swap(), _bermudan(d)).is_expired(),
    "nonstandard_swaption": lambda d: NonstandardSwaption(_nonstandard_swap(), _bermudan(d)).is_expired(),
    "float_float_swaption": lambda d: FloatFloatSwaption(
        FloatFloatSwap(SwapType.Payer, 100.0, 100.0, _schedule(), _index(), _DC, _schedule(), _index(), _DC),
        _bermudan(d),
    ).is_expired(),
    "irregular_swaption": lambda d: IrregularSwaption(
        IrregularSwap(SwapType.Payer, _swap().fixed_leg(), _swap().floating_leg()), _bermudan(d)
    ).is_expired(),
    "cds_option": lambda d: CdsOption(_cds(), _bermudan(d)).is_expired(),
    "risky_asset_swap_option": lambda d: RiskyAssetSwapOption(_asset_swap(), d, 0.01, 0.4).is_expired(),
    "forward_rate_agreement": lambda d: ForwardRateAgreement(
        _index(), d, PositionType.Long, 0.02, 100.0, discount_curve=_curve()
    ).is_expired(),
    "fx_forward": lambda d: FxForward(100.0, EURCurrency(), 110.0, USDCurrency(), d, True).is_expired(),
    "variance_option": lambda d: VarianceOption(_PAYOFF, 100.0, _START, d).is_expired(),
    "path_multi_asset_option": lambda d: PathMultiAssetOption(_NoPayoff(), [_START, d]).is_expired(),
    "energy_vanilla_swap": lambda d: _energy_swap(d, d + 10).is_expired(),
    # C++ EnergySwap takes the payment date, EnergyVanillaSwap the end of the period
    "energy_swap": lambda d: EnergySwap.is_expired(_energy_swap(d - 10, d)),
}


@pytest.mark.parametrize("name", list(_EXPIRED))
@pytest.mark.parametrize("include", [False, True])
@pytest.mark.parametrize("days", [-1, 0, 1])
def test_expired_as_in_cpp(name: str, include: bool, days: int) -> None:
    ObservableSettings().include_reference_date_events = include
    assert _EXPIRED[name](_TODAY + days) is _EXPECTED[include, days, name]


def test_every_instrument_of_the_references_is_tested() -> None:
    assert {name for _, _, name in _EXPECTED} == set(_EXPIRED)
