"""Every input of an engine or an instrument reaches it, as in C++.

Reference: ``migration-harness/cpp/probes/java/pricingengines/engine_observers_probe.cpp``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from pquantlib.currencies.america import USDCurrency
from pquantlib.currencies.europe import EURCurrency
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exercise import EuropeanExercise
from pquantlib.experimental.credit.basket import Basket
from pquantlib.experimental.credit.default_probability_key import NorthAmericaCorpDefaultKey
from pquantlib.experimental.credit.default_type import Seniority
from pquantlib.experimental.credit.issuer import Issuer
from pquantlib.experimental.credit.nth_to_default import NthToDefault
from pquantlib.experimental.credit.pool import Pool
from pquantlib.experimental.finitedifferences.fd_ornstein_uhlenbeck_vanilla_engine import (
    FdOrnsteinUhlenbeckVanillaEngine,
)
from pquantlib.experimental.inflation.cpi_cap_floor_engines import InterpolatingCPICapFloorEngine
from pquantlib.experimental.inflation.interpolated_cpi_cap_floor_term_price_surface import (
    InterpolatedCPICapFloorTermPriceSurface,
)
from pquantlib.indexes.ibor.euribor import Euribor
from pquantlib.indexes.inflation.cpi import InterpolationType
from pquantlib.indexes.inflation.eu_hicp import EUHICP
from pquantlib.indexes.inflation.inflation_index import YoYInflationIndex
from pquantlib.instruments.bond_forward import BondForward, BondForwardPosition
from pquantlib.instruments.bonds.zero_coupon_bond import ZeroCouponBond
from pquantlib.instruments.cat_risk import BetaRisk
from pquantlib.instruments.composite_instrument import CompositeInstrument
from pquantlib.instruments.credit_default_swap import ProtectionSide
from pquantlib.instruments.european_option import EuropeanOption
from pquantlib.instruments.forward_rate_agreement import ForwardRateAgreement
from pquantlib.instruments.fx_forward import FxForward
from pquantlib.instruments.instrument import Instrument
from pquantlib.instruments.make_vanilla_swap import MakeVanillaSwap
from pquantlib.instruments.stock import Stock
from pquantlib.instruments.swaption import Swaption
from pquantlib.instruments.variance_swap import VarianceSwap
from pquantlib.models.shortrate.onefactor.gsr import Gsr
from pquantlib.models.shortrate.onefactor.hull_white import HullWhite
from pquantlib.models.shortrate.twofactor.g2 import G2
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.patterns.observer import Observable
from pquantlib.payoffs import OptionType, PlainVanillaPayoff
from pquantlib.position import PositionType
from pquantlib.pricingengines.bond.black_callable_bond_engine import BlackCallableFixedRateBondEngine
from pquantlib.pricingengines.bond.discounting_bond_engine import DiscountingBondEngine
from pquantlib.pricingengines.bond.risky_bond_engine import RiskyBondEngine
from pquantlib.pricingengines.bond.tree_callable_bond_engine import TreeCallableFixedRateBondEngine
from pquantlib.pricingengines.capfloor.analytic_capfloor_engine import AnalyticCapFloorEngine
from pquantlib.pricingengines.capfloor.black_capfloor_engine import (
    BachelierCapFloorEngine,
    BlackCapFloorEngine,
)
from pquantlib.pricingengines.capfloor.gaussian1d_capfloor_engine import Gaussian1dCapFloorEngine
from pquantlib.pricingengines.capfloor.tree_capfloor_engine import TreeCapFloorEngine
from pquantlib.pricingengines.conundrum_pricer import AnalyticHaganPricer, NumericHaganPricer, YieldCurveModel
from pquantlib.pricingengines.credit.integral_cds_engine import IntegralCdsEngine
from pquantlib.pricingengines.credit.isda_cds_engine import IsdaCdsEngine
from pquantlib.pricingengines.credit.midpoint_cds_engine import MidPointCdsEngine
from pquantlib.pricingengines.forward.discounting_fx_forward_engine import DiscountingFxForwardEngine
from pquantlib.pricingengines.forward.mc_variance_swap_engine import MakeMCVarianceSwapEngine
from pquantlib.pricingengines.forward.replicating_variance_swap_engine import ReplicatingVarianceSwapEngine
from pquantlib.pricingengines.futures.discounting_perpetual_futures_engine import (
    DiscountingPerpetualFuturesEngine,
)
from pquantlib.pricingengines.inflation.yoy_inflation_capfloor_engine import (
    YoYInflationBlackCapFloorEngine,
)
from pquantlib.pricingengines.monte_carlo_cat_bond_engine import MonteCarloCatBondEngine
from pquantlib.pricingengines.swap.cva_swap_engine import CounterpartyAdjSwapEngine
from pquantlib.pricingengines.swap.discounting_const_notional_cross_currency_swap_engine import (
    DiscountingConstNotionalCrossCurrencySwapEngine,
)
from pquantlib.pricingengines.swap.discounting_swap_engine import DiscountingSwapEngine
from pquantlib.pricingengines.swap.tree_swap_engine import TreeVanillaSwapEngine
from pquantlib.pricingengines.swaption.black_swaption_engine import (
    BachelierSwaptionEngine,
    BlackSwaptionEngine,
)
from pquantlib.pricingengines.swaption.fd_g2_swaption_engine import FdG2SwaptionEngine
from pquantlib.pricingengines.swaption.fd_hull_white_swaption_engine import (
    FdHullWhiteSwaptionEngine,
)
from pquantlib.pricingengines.swaption.g2_swaption_engine import G2SwaptionEngine
from pquantlib.pricingengines.swaption.gaussian1d_floatfloat_swaption_engine import (
    Gaussian1dFloatFloatSwaptionEngine,
)
from pquantlib.pricingengines.swaption.gaussian1d_jamshidian_swaption_engine import (
    Gaussian1dJamshidianSwaptionEngine,
)
from pquantlib.pricingengines.swaption.gaussian1d_nonstandard_swaption_engine import (
    Gaussian1dNonstandardSwaptionEngine,
)
from pquantlib.pricingengines.swaption.gaussian1d_swaption_engine import Gaussian1dSwaptionEngine
from pquantlib.pricingengines.swaption.hagan_irregular_swaption_engine import (
    HaganIrregularSwaptionEngine,
)
from pquantlib.pricingengines.swaption.jamshidian_swaption_engine import JamshidianSwaptionEngine
from pquantlib.pricingengines.swaption.tree_swaption_engine import TreeSwaptionEngine
from pquantlib.processes.black_scholes_process import BlackScholesProcess
from pquantlib.processes.ornstein_uhlenbeck_process import OrnsteinUhlenbeckProcess
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.credit.flat_hazard_rate import FlatHazardRate
from pquantlib.termstructures.inflation.interpolated_zero_inflation_curve import (
    InterpolatedZeroInflationCurve,
)
from pquantlib.termstructures.volatility.equity_fx.black_constant_vol import BlackConstantVol
from pquantlib.termstructures.volatility.inflation.constant_yoy_optionlet_volatility import (
    ConstantYoYOptionletVolatility,
)
from pquantlib.termstructures.volatility.optionlet.constant_optionlet_vol import (
    ConstantOptionletVolatility,
)
from pquantlib.termstructures.volatility.swaption.swaption_constant_vol import (
    ConstantSwaptionVolatility,
)
from pquantlib.termstructures.volatility.volatility_type import VolatilityType
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing.reference_reader import load
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.frequency import Frequency
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import MakeSchedule
from pquantlib.time.time_unit import TimeUnit

_CASES: dict[str, Any] = {
    c["name"]: c["expected"] for c in load("java/pricingengines/engine/observers")["cases"]
}
_TODAY = Date.from_ymd(16, Month.September, 2015)
_FOLLOWING = BusinessDayConvention.Following


class _Ear:
    def __init__(self) -> None:
        self.heard = False

    def update(self) -> None:
        self.heard = True


def _heard(listener: Observable, subjects: dict[str, Observable]) -> dict[str, bool]:
    """What the listener forwards of the notifications of its subjects."""
    ear = _Ear()
    listener.register_with(ear)
    result: dict[str, bool] = {}
    for name, subject in subjects.items():
        ear.heard = False
        subject.notify_observers()
        result[name] = ear.heard
    return result


def _flat() -> FlatForward:
    return FlatForward.from_rate(_TODAY, 0.03, Actual365Fixed())


def _listeners() -> dict[str, tuple[Observable, dict[str, Observable]]]:
    dc, cal = Actual365Fixed(), TARGET()
    curve, foreign, own = _flat(), _flat(), _flat()
    vol, oas, fx = SimpleQuote(0.2), SimpleQuote(0.001), SimpleQuote(1.1)
    hazard = FlatHazardRate.from_rate(_TODAY, 0.01, dc)
    own_hazard = FlatHazardRate.from_rate(_TODAY, 0.02, dc)
    hull_white = HullWhite(own, 0.05, 0.01)
    gsr = Gsr(own, [], [0.01], 0.05)
    g2 = G2(own)
    swaption_vol = ConstantSwaptionVolatility(
        reference_date=_TODAY,
        calendar=cal,
        business_day_convention=_FOLLOWING,
        volatility=0.2,
        day_counter=dc,
    )

    def optionlet_vol(kind: VolatilityType) -> ConstantOptionletVolatility:
        return ConstantOptionletVolatility(
            reference_date=_TODAY,
            calendar=cal,
            business_day_convention=_FOLLOWING,
            volatility=0.2,
            day_counter=dc,
            volatility_type=kind,
        )

    lognormal = optionlet_vol(VolatilityType.ShiftedLognormal)
    normal = optionlet_vol(VolatilityType.Normal)
    yoy_vol = ConstantYoYOptionletVolatility(
        vol=0.01,
        settlement_days=0,
        calendar=cal,
        business_day_convention=_FOLLOWING,
        day_counter=dc,
        observation_lag=Period(3, TimeUnit.Months),
        frequency=Frequency.Monthly,
        index_is_interpolated=False,
    )
    yoy_index = YoYInflationIndex.from_underlying(EUHICP())
    inner = BlackSwaptionEngine(foreign, 0.2)
    by_model: dict[str, Observable] = {"model": hull_white, "curve": curve}
    by_quote: dict[str, Observable] = {"curve": curve, "volatility": vol}
    by_swaption_vol: dict[str, Observable] = {"curve": curve, "volatility": swaption_vol}
    by_gsr: dict[str, Observable] = {"model": gsr, "spread": oas, "curve": curve}
    by_defaults: dict[str, Observable] = {"curve": curve, "defaults": hazard}
    listeners: dict[str, tuple[Observable, dict[str, Observable]]] = {
        "AnalyticCapFloorEngine": (AnalyticCapFloorEngine(hull_white, curve), by_model),
        "TreeCapFloorEngine": (TreeCapFloorEngine(hull_white, 10, curve), by_model),
        "BlackCapFloorEngine": (BlackCapFloorEngine(curve, vol), by_quote),
        "BlackCapFloorEngine structure": (
            BlackCapFloorEngine(curve, lognormal),
            {"curve": curve, "volatility": lognormal},
        ),
        "BachelierCapFloorEngine": (BachelierCapFloorEngine(curve, vol), by_quote),
        "BachelierCapFloorEngine structure": (
            BachelierCapFloorEngine(curve, normal),
            {"curve": curve, "volatility": normal},
        ),
        "YoYInflationBlackCapFloorEngine": (
            YoYInflationBlackCapFloorEngine(yoy_index, yoy_vol, curve),
            {"index": yoy_index, "volatility": yoy_vol, "curve": curve},
        ),
        "DiscountingSwapEngine": (DiscountingSwapEngine(curve), {"curve": curve}),
        "TreeVanillaSwapEngine": (TreeVanillaSwapEngine(hull_white, 10, curve), by_model),
        "CounterpartyAdjSwapEngine quote": (
            CounterpartyAdjSwapEngine(curve, vol, hazard, 0.4, own_hazard, 0.4),
            {**by_quote, "counterparty": hazard, "investor": own_hazard},
        ),
        "CounterpartyAdjSwapEngine engine": (
            CounterpartyAdjSwapEngine(curve, inner, hazard, 0.4, own_hazard, 0.4),
            {"curve": curve, "engine": inner, "counterparty": hazard, "investor": own_hazard},
        ),
        "DiscountingConstNotionalCrossCurrencySwapEngine": (
            DiscountingConstNotionalCrossCurrencySwapEngine(
                EURCurrency(), curve, USDCurrency(), foreign, fx
            ),
            {"domestic": curve, "foreign": foreign, "spot": fx},
        ),
        "DiscountingFxForwardEngine": (
            DiscountingFxForwardEngine(curve, foreign, fx),
            {"source": curve, "target": foreign, "spot": fx},
        ),
        "DiscountingPerpetualFuturesEngine": (
            DiscountingPerpetualFuturesEngine(
                curve, foreign, fx, [0.0, 1.0], [0.01, 0.01], [0.0, 0.0]
            ),
            {"domestic": curve, "foreign": foreign, "spot": fx},
        ),
        "TreeSwaptionEngine": (TreeSwaptionEngine(hull_white, 10, curve), by_model),
        "JamshidianSwaptionEngine": (JamshidianSwaptionEngine(hull_white, curve), by_model),
        "BlackSwaptionEngine": (BlackSwaptionEngine(curve, vol), by_quote),
        "BlackSwaptionEngine structure": (
            BlackSwaptionEngine(curve, swaption_vol),
            by_swaption_vol,
        ),
        "BachelierSwaptionEngine": (BachelierSwaptionEngine(curve, vol), by_quote),
        "HaganIrregularSwaptionEngine": (
            HaganIrregularSwaptionEngine(swaption_vol, curve),
            by_swaption_vol,
        ),
        "Gaussian1dSwaptionEngine": (
            Gaussian1dSwaptionEngine(gsr, 64, 7.0, True, False, curve),
            {"model": gsr, "curve": curve},
        ),
        "Gaussian1dNonstandardSwaptionEngine": (
            Gaussian1dNonstandardSwaptionEngine(gsr, 64, 7.0, True, False, oas, curve),
            by_gsr,
        ),
        "Gaussian1dFloatFloatSwaptionEngine": (
            Gaussian1dFloatFloatSwaptionEngine(gsr, 64, 7.0, True, False, oas, curve),
            by_gsr,
        ),
        "Gaussian1dCapFloorEngine": (
            Gaussian1dCapFloorEngine(gsr, 64, 7.0, True, False, curve),
            {"model": gsr, "curve": curve},
        ),
        "Gaussian1dJamshidianSwaptionEngine": (
            Gaussian1dJamshidianSwaptionEngine(gsr),
            {"model": gsr},
        ),
        "G2SwaptionEngine": (G2SwaptionEngine(g2, 6.0, 16), {"model": g2}),
        "FdG2SwaptionEngine": (FdG2SwaptionEngine(g2), {"model": g2}),
        "FdHullWhiteSwaptionEngine": (
            FdHullWhiteSwaptionEngine(hull_white),
            {"model": hull_white},
        ),
        "DiscountingBondEngine": (DiscountingBondEngine(curve), {"curve": curve}),
        "RiskyBondEngine": (RiskyBondEngine(hazard, 0.4, curve), by_defaults),
        "BlackCallableFixedRateBondEngine": (
            BlackCallableFixedRateBondEngine(vol, curve),
            by_quote,
        ),
        "TreeCallableFixedRateBondEngine": (
            TreeCallableFixedRateBondEngine(hull_white, 10, curve),
            by_model,
        ),
        "MonteCarloCatBondEngine": (
            MonteCarloCatBondEngine(BetaRisk(100.0, 100.0, 10.0, 15.0), curve),
            {"curve": curve},
        ),
        "MidPointCdsEngine": (MidPointCdsEngine(hazard, 0.4, curve), by_defaults),
        "IntegralCdsEngine": (
            IntegralCdsEngine(Period(1, TimeUnit.Months), hazard, 0.4, curve),
            by_defaults,
        ),
        "IsdaCdsEngine": (IsdaCdsEngine(hazard, 0.4, curve), by_defaults),
    }

    spot = SimpleQuote(100.0)
    process = BlackScholesProcess(
        x0=spot,
        risk_free_ts=curve,
        black_vol_ts=BlackConstantVol(reference_date=_TODAY, calendar=cal, day_counter=dc, volatility=0.2),
    )
    by_process: dict[str, Observable] = {"process": process, "spot": spot}
    reverting = OrnsteinUhlenbeckProcess(1.0, 0.2, 3.0, 3.0)
    nodes = [Date.from_ymd(1, Month.June, 2015), _TODAY + 5000]
    hicp = EUHICP(InterpolatedZeroInflationCurve(_TODAY, nodes, [0.02, 0.02], Frequency.Monthly, dc))
    hicp.add_fixing(nodes[0], 100.0, force_overwrite=True)
    prices = InterpolatedCPICapFloorTermPriceSurface(
        1.0,
        0.02,
        Period(3, TimeUnit.Months),
        cal,
        BusinessDayConvention.ModifiedFollowing,
        dc,
        hicp,
        InterpolationType.Flat,
        curve,
        [0.02, 0.03],
        [0.01, 0.02],
        [Period(1, TimeUnit.Years), Period(3, TimeUnit.Years)],
        np.full((2, 2), 10.0),
        np.full((2, 2), 10.0),
    )
    listeners |= {
        "ReplicatingVarianceSwapEngine": (
            ReplicatingVarianceSwapEngine(process, 5.0, [100.0, 105.0], [95.0, 100.0]),
            by_process,
        ),
        "MCVarianceSwapEngine": (
            MakeMCVarianceSwapEngine(process).with_steps_per_year(10).with_samples(10).engine(),
            by_process,
        ),
        "FdOrnsteinUhlenbeckVanillaEngine": (
            FdOrnsteinUhlenbeckVanillaEngine(reverting, curve),
            {"process": reverting, "curve": curve},
        ),
        "InterpolatingCPICapFloorEngine": (InterpolatingCPICapFloorEngine(prices), {"prices": prices}),
    }

    reversion = SimpleQuote(0.03)
    by_reversion: dict[str, Observable] = {"mean reversion": reversion, "volatility": swaption_vol}
    listeners["NumericHaganPricer"] = NumericHaganPricer(swaption_vol, YieldCurveModel.Standard, reversion), by_reversion
    listeners["AnalyticHaganPricer"] = AnalyticHaganPricer(swaption_vol, YieldCurveModel.Standard, reversion), by_reversion

    later = _TODAY + 365
    bond = ZeroCouponBond(2, cal, 100.0, _TODAY + 1000)
    stock, composite = Stock(fx), CompositeInstrument()
    composite.add(stock)
    euribor = Euribor.six_months(own)
    pool = Pool()
    key = NorthAmericaCorpDefaultKey(EURCurrency(), Seniority.SecDom, Period(), 1.0)
    for issuer in ("a", "b", "c"):
        pool.add(issuer, Issuer([(key, hazard)]), key)
    basket = Basket(_TODAY, ["a", "b", "c"], [100.0] * 3, pool)
    premiums = (
        MakeSchedule()
        .from_date(_TODAY + 1)
        .to(_TODAY + 366)
        .with_tenor(Period(3, TimeUnit.Months))
        .with_calendar(cal)
        .build()
    )
    instruments: dict[str, tuple[Instrument, dict[str, Observable]]] = {
        "Stock": (stock, {"quote": fx}),
        "CompositeInstrument": (composite, {"quote": fx}),
        "ZeroCouponBond": (bond, {}),
        "EuropeanOption": (
            EuropeanOption(PlainVanillaPayoff(OptionType.Call, 100.0), EuropeanExercise(later)),
            {},
        ),
        "VarianceSwap": (VarianceSwap(PositionType.Long, 0.04, 100.0, _TODAY, later), {}),
        "BondForward": (
            BondForward(
                _TODAY,
                _TODAY + 300,
                BondForwardPosition.Long,
                95.0,
                2,
                dc,
                cal,
                _FOLLOWING,
                bond,
                curve,
                foreign,
            ),
            {"curve": curve, "income": foreign, "bond": bond},
        ),
        "ForwardRateAgreement": (
            ForwardRateAgreement(
                euribor,
                cal.advance(_TODAY, 6, TimeUnit.Months),
                PositionType.Long,
                0.03,
                100.0,
                discount_curve=curve,
            ),
            {"curve": curve, "index": euribor},
        ),
        "NthToDefault": (
            NthToDefault(basket, 2, ProtectionSide.Buyer, premiums, 0.0, 0.01, dc, 100.0, True),
            {"basket": basket},
        ),
        "FxForward": (FxForward(100.0, EURCurrency(), 110.0, USDCurrency(), later, True), {}),
    }
    for name, (instrument, subjects) in instruments.items():
        instrument.always_forward_notifications()
        listeners[name] = instrument, {**subjects, "evaluation date": ObservableSettings()}
    return listeners


@pytest.fixture(autouse=True)
def _evaluation_date():  # pyright: ignore[reportUnusedFunction]
    settings = ObservableSettings()
    before = settings.evaluation_date
    settings.evaluation_date = _TODAY
    yield
    settings.evaluation_date = before


@pytest.mark.parametrize("name", [n for n in _CASES if n != "swaption keeps its results"])
def test_inputs_reach_the_listener(name: str) -> None:
    listener, subjects = _listeners()[name]
    assert _heard(listener, subjects) == _CASES[name]


def test_swaption_keeps_its_results() -> None:
    curve, vol = _flat(), SimpleQuote(0.2)
    swap = MakeVanillaSwap(
        Period(5, TimeUnit.Years), Euribor.six_months(_flat()), 0.03, Period(1, TimeUnit.Years)
    ).build()
    swaption = Swaption(swap, EuropeanExercise(swap.start_date()))
    swaption.set_pricing_engine(BlackSwaptionEngine(curve, vol))
    swaption.npv()
    kept = [swaption.is_calculated()]
    vol.set_value(0.21)
    kept.append(swaption.is_calculated())
    swaption.npv()
    kept.append(swaption.is_calculated())
    curve.notify_observers()
    kept.append(swaption.is_calculated())
    assert kept == _CASES["swaption keeps its results"]
