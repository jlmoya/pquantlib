"""What the library says about a choice that is not given, and about a process of the wrong class.

Where C++ is given an enumeration value without a name, the port is given ``None``.

References: ``migration-harness/cpp/probes/java/errors/unknown_choices_probe.cpp``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Final

import numpy as np
import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exercise import EuropeanExercise
from pquantlib.experimental.exoticoptions.everest_option import EverestOption
from pquantlib.experimental.exoticoptions.himalaya_option import HimalayaOption
from pquantlib.experimental.exoticoptions.pagoda_option import PagodaOption
from pquantlib.experimental.math.latent_model import LatentModel
from pquantlib.experimental.mcbasket.mc_american_path_engine import MCAmericanPathEngine
from pquantlib.experimental.mcbasket.mc_path_basket_engine import MCPathBasketEngine
from pquantlib.experimental.mcbasket.path_multi_asset_option import PathMultiAssetOption
from pquantlib.experimental.mcbasket.path_payoff import PathPayoff
from pquantlib.experimental.processes.extended_black_scholes_process import ExtendedBlackScholesMertonProcess
from pquantlib.experimental.processes.extended_ornstein_uhlenbeck_process import (
    ExtendedOrnsteinUhlenbeckProcess,
)
from pquantlib.experimental.variancegamma.variance_gamma_process import VarianceGammaProcess
from pquantlib.instruments.asian_option import ContinuousAveragingAsianOption, DiscreteAveragingAsianOption
from pquantlib.instruments.average_type import AverageType
from pquantlib.instruments.bonds.zero_coupon_bond import ZeroCouponBond
from pquantlib.instruments.cds_option import CdsOption
from pquantlib.instruments.credit_default_swap import CreditDefaultSwap, ProtectionSide
from pquantlib.instruments.european_option import EuropeanOption
from pquantlib.instruments.forward_vanilla_option import ForwardVanillaOption
from pquantlib.instruments.instrument import Instrument
from pquantlib.instruments.vanilla_option import VanillaOption
from pquantlib.methods.montecarlo.lsm_basis_system import LsmBasisSystem
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.payoffs import (
    AssetOrNothingPayoff,
    CashOrNothingPayoff,
    FloatingTypePayoff,
    GapPayoff,
    OptionType,
    PercentageStrikePayoff,
    PlainVanillaPayoff,
)
from pquantlib.pricingengines.asian.analytic_cont_geom_av_price_heston_engine import (
    AnalyticContinuousGeometricAveragePriceAsianHestonEngine,
)
from pquantlib.pricingengines.asian.analytic_discr_geom_av_price_heston_engine import (
    AnalyticDiscreteGeometricAveragePriceAsianHestonEngine,
)
from pquantlib.pricingengines.credit.black_cds_option_engine import BlackCdsOptionEngine
from pquantlib.pricingengines.exoticoptions.mc_everest_engine import MCEverestEngine
from pquantlib.pricingengines.exoticoptions.mc_himalaya_engine import MCHimalayaEngine
from pquantlib.pricingengines.exoticoptions.mc_pagoda_engine import MCPagodaEngine
from pquantlib.pricingengines.forward.analytic_heston_forward_european_engine import (
    AnalyticHestonForwardEuropeanEngine,
)
from pquantlib.pricingengines.forward.replicating_variance_swap_engine import ReplicatingVarianceSwapEngine
from pquantlib.pricingengines.pricing_engine import PricingEngine
from pquantlib.pricingengines.vanilla.fft_variance_gamma_engine import FFTVarianceGammaEngine
from pquantlib.processes.generalized_black_scholes_process import GeneralizedBlackScholesProcess
from pquantlib.processes.heston_process import HestonProcess
from pquantlib.processes.merton76_process import Merton76Process
from pquantlib.processes.stochastic_process_array import StochasticProcessArray
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.credit.flat_hazard_rate import FlatHazardRate
from pquantlib.termstructures.volatility.equity_fx.andreasen_huge_volatility_interpl import (
    AndreasenHugeVolatilityInterpl,
    CalibrationType,
    InterpolationType,
)
from pquantlib.termstructures.volatility.equity_fx.black_constant_vol import BlackConstantVol
from pquantlib.termstructures.yield_.bond_helper import BondHelper
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing.reference_reader import load
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.null_calendar import NullCalendar
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import Schedule
from pquantlib.time.time_unit import TimeUnit
from tests.outcomes import outcome

_CASES: Final[dict[str, str]] = {c["name"]: c["expected"] for c in load("java/errors/unknown/choices")["cases"]}
_TODAY: Final = Date.from_ymd(16, Month.September, 2015)
_NEXT_YEAR: Final = _TODAY + 365
_DC: Final = Actual365Fixed()
_NOT_GIVEN: Final[Any] = None
_EXERCISE: Final = EuropeanExercise(_NEXT_YEAR)
_SPOT: Final = SimpleQuote(100.0)


@pytest.fixture(autouse=True)
def _today() -> None:  # pyright: ignore[reportUnusedFunction]
    ObservableSettings().evaluation_date = _TODAY


def _rate(r: float) -> FlatForward:
    return FlatForward.from_rate(_TODAY, r, _DC)


def _vol() -> BlackConstantVol:
    return BlackConstantVol(reference_date=_TODAY, calendar=NullCalendar(), volatility=0.2, day_counter=_DC)


def _price(instrument: Instrument, engine: PricingEngine) -> float:
    instrument.set_pricing_engine(engine)
    return instrument.npv()


def _black_scholes() -> GeneralizedBlackScholesProcess:
    return GeneralizedBlackScholesProcess(
        x0=_SPOT, dividend_ts=_rate(0.01), risk_free_ts=_rate(0.03), black_vol_ts=_vol()
    )


def _heston() -> HestonProcess:
    return HestonProcess(
        risk_free_rate=_rate(0.03), dividend_yield=_rate(0.01), s0=_SPOT, v0=0.04, kappa=1.0, theta=0.04, sigma=0.3,
        rho=-0.5,
    )


def _merton() -> StochasticProcessArray:
    """A one-dimensional process with dates that is no Black-Scholes process."""
    process = Merton76Process(
        state_variable=_SPOT, dividend_ts=_rate(0.01), risk_free_ts=_rate(0.03), black_vol_ts=_vol(),
        jump_int=SimpleQuote(1.0), log_j_mean=SimpleQuote(-0.05), log_j_vol=SimpleQuote(0.1),
    )
    return StochasticProcessArray([process, process], np.array([[1.0, 0.5], [0.5, 1.0]]))


class _NoPayoff(PathPayoff):
    def name(self) -> str:
        return "none"

    def description(self) -> str:
        return "none"

    def value(self, path: Any, forward_term_structures: Any, payments: Any, exercises: Any, states: Any) -> None:
        """Nothing."""

    def basis_system_dimension(self) -> int:
        return 1


def _path_option() -> PathMultiAssetOption:
    return PathMultiAssetOption(_NoPayoff(), [_NEXT_YEAR])


def _no_type() -> PlainVanillaPayoff:
    return PlainVanillaPayoff(_NOT_GIVEN, 100.0)


def _extended_black_scholes() -> object:
    return ExtendedBlackScholesMertonProcess(
        x0=_SPOT, dividend_ts=_rate(0.01), risk_free_ts=_rate(0.03), black_vol_ts=_vol(), evol_disc=_NOT_GIVEN
    ).evolve_1d(0.0, 100.0, 0.1, 0.5)


def _cds_option() -> float:
    unadjusted = BusinessDayConvention.Unadjusted
    schedule = Schedule.from_rule(
        _TODAY, _TODAY + Period(5, TimeUnit.Years), Period(3, TimeUnit.Months), NullCalendar(), unadjusted, unadjusted,
        DateGeneration.Forward, False,
    )
    swap = CreditDefaultSwap(ProtectionSide.Buyer, 100.0, 0.01, schedule, unadjusted, _DC)
    hazard = FlatHazardRate(_TODAY, SimpleQuote(0.02), _DC)
    return _price(CdsOption(swap, _EXERCISE), BlackCdsOptionEngine(hazard, 0.4, _rate(0.03), SimpleQuote(0.3)))


def _andreasen_huge(interpolation: InterpolationType, calibration: CalibrationType) -> float:
    options = [
        (VanillaOption(PlainVanillaPayoff(OptionType.Call, k), _EXERCISE), SimpleQuote(0.2))
        for k in (90.0, 100.0, 110.0)
    ]
    return AndreasenHugeVolatilityInterpl(
        options, _SPOT, _rate(0.03), _rate(0.01), interpolation, calibration, 50
    ).option_price(0.5, 100.0, OptionType.Call)


def _bond_helper() -> float:
    helper = BondHelper(SimpleQuote(98.0), ZeroCouponBond(0, NullCalendar(), 100.0, _NEXT_YEAR), _NOT_GIVEN)
    helper.set_term_structure(_rate(0.03))
    return helper.implied_quote()


_ACTUAL: Final[dict[str, Callable[[], object]]] = {
    "process/extended Black-Scholes": _extended_black_scholes,
    "process/extended Ornstein-Uhlenbeck": lambda: ExtendedOrnsteinUhlenbeckProcess(
        1.0, 0.2, 3.0, lambda _: 3.0, _NOT_GIVEN
    ).expectation_1d(0.0, 3.0, 0.1),
    "variance swap/no process": lambda: ReplicatingVarianceSwapEngine(None, 5.0, [], []),
    "variance swap/no strikes": lambda: ReplicatingVarianceSwapEngine(_black_scholes(), 5.0, [100.0], []),
    "variance swap/put strike of zero": lambda: ReplicatingVarianceSwapEngine(
        _black_scholes(), 5.0, [100.0], [100.0, 0.0]
    ),
    "variance swap/a gap between the strikes": lambda: ReplicatingVarianceSwapEngine(
        _black_scholes(), 5.0, [105.0, 110.0], [95.0, 100.0]
    ),
    "option type/continuous asian option": lambda: _price(
        ContinuousAveragingAsianOption(AverageType.Geometric, _no_type(), _EXERCISE, _TODAY),
        AnalyticContinuousGeometricAveragePriceAsianHestonEngine(_heston()),
    ),
    "option type/discrete asian option": lambda: _price(
        DiscreteAveragingAsianOption(
            AverageType.Geometric, 1.0, 0, [_TODAY + 180, _NEXT_YEAR], _no_type(), _EXERCISE
        ),
        AnalyticDiscreteGeometricAveragePriceAsianHestonEngine(_heston()),
    ),
    "option type/forward option": lambda: _price(
        ForwardVanillaOption(1.0, _TODAY + 180, _no_type(), _EXERCISE), AnalyticHestonForwardEuropeanEngine(_heston())
    ),
    "option type/variance gamma": lambda: _price(
        EuropeanOption(_no_type(), _EXERCISE),
        FFTVarianceGammaEngine(VarianceGammaProcess(_SPOT, _rate(0.01), _rate(0.03), 0.2, 0.05, -0.1)),
    ),
    "payoff/plain vanilla": lambda: _no_type()(90.0),
    "payoff/floating": lambda: FloatingTypePayoff(_NOT_GIVEN).call(90.0, 100.0),
    "payoff/percentage strike": lambda: PercentageStrikePayoff(_NOT_GIVEN, 1.1)(90.0),
    "payoff/cash or nothing": lambda: CashOrNothingPayoff(_NOT_GIVEN, 100.0, 5.0)(90.0),
    "payoff/asset or nothing": lambda: AssetOrNothingPayoff(_NOT_GIVEN, 100.0)(90.0),
    "payoff/gap": lambda: GapPayoff(_NOT_GIVEN, 100.0, 95.0)(90.0),
    "payoff/description": lambda: _no_type().description(),
    "Black-Scholes process/everest": lambda: _price(
        EverestOption(100.0, 0.1, _EXERCISE), MCEverestEngine(_merton(), time_steps=2, required_samples=10, seed=42)
    ),
    "Black-Scholes process/himalaya": lambda: _price(
        HimalayaOption([_TODAY + 180, _NEXT_YEAR], 100.0), MCHimalayaEngine(_merton(), required_samples=10, seed=42)
    ),
    "Black-Scholes process/pagoda": lambda: _price(
        PagodaOption([_TODAY + 180, _NEXT_YEAR], 0.2, 0.6), MCPagodaEngine(_merton(), required_samples=10, seed=42)
    ),
    "Black-Scholes process/path basket": lambda: _price(
        _path_option(), MCPathBasketEngine(_merton(), 2, None, False, False, False, 10, None, None, 42)
    ),
    "Black-Scholes process/american path": lambda: _price(
        _path_option(), MCAmericanPathEngine(_merton(), 2, None, False, False, False, 10, None, None, 42, 10)
    ),
    "credit/option after the first coupon": _cds_option,
    "credit/integration of a latent model": lambda: LatentModel.IntegrationFactory.create_lm_integration(
        1, _NOT_GIVEN
    ),
    "local volatility/interpolation": lambda: _andreasen_huge(_NOT_GIVEN, CalibrationType.Call),
    "local volatility/calibration": lambda: _andreasen_huge(InterpolationType.CubicSpline, _NOT_GIVEN),
    "yield/price of a bond helper": _bond_helper,
    "regression/polynomials": lambda: LsmBasisSystem.path_basis_system(2, _NOT_GIVEN),
}


@pytest.mark.parametrize("name", _CASES)
def test_message(name: str) -> None:
    assert outcome(_ACTUAL[name]) == _CASES[name]
