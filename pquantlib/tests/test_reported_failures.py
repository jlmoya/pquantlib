"""What C++ refuses is refused here too, with the same message."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.exercise import AmericanExercise
from pquantlib.experimental.finitedifferences.fdm_dupire_1d_op import FdmDupire1dOp
from pquantlib.experimental.finitedifferences.fdm_zabr_op import FdmZabrOp
from pquantlib.indexes.ibor.euribor import Euribor
from pquantlib.instruments.vanilla_option import VanillaOption
from pquantlib.math.integrals.lobatto import GaussLobattoIntegral
from pquantlib.methods.finitedifferences.meshers.fdm_mesher_composite import FdmMesherComposite
from pquantlib.methods.finitedifferences.meshers.uniform_1d_mesher import Uniform1dMesher
from pquantlib.models.marketmodels.evolution_description import EvolutionDescription
from pquantlib.models.marketmodels.products.pathwise_product_cashrebate import MarketModelPathwiseCashRebate
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.payoffs import OptionType, PlainVanillaPayoff
from pquantlib.pricingengines.black_formula import black_formula, black_formula_implied_std_dev
from pquantlib.pricingengines.vanilla.analytic_heston_engine import Integration
from pquantlib.pricingengines.vanilla.bjerksund_stensland_engine import BjerksundStenslandApproximationEngine
from pquantlib.processes.black_scholes_merton_process import BlackScholesMertonProcess
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.capfloor.cap_floor_term_vol_surface import CapFloorTermVolSurface
from pquantlib.termstructures.volatility.equity_fx.black_constant_vol import BlackConstantVol
from pquantlib.termstructures.volatility.equity_fx.black_vol_surface_delta import BlackVolatilitySurfaceDelta
from pquantlib.termstructures.volatility.equity_fx.delta_vol_quote import AtmType, DeltaType
from pquantlib.termstructures.volatility.optionlet.optionlet_stripper_1 import OptionletStripper1
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing.reference_reader import load
from pquantlib.testing.tolerance import tight
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.null_calendar import NullCalendar
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

_CASES = {c["name"]: c for c in load("java/errors/reported/failures")["cases"]}
_TODAY = Date.from_ymd(15, Month.January, 2026)
_DC = Actual365Fixed()


def _flat(rate: float) -> FlatForward:
    return FlatForward.from_rate(_TODAY, rate, _DC)


def _american(option_type: OptionType, r: float, q: float) -> None:
    process = BlackScholesMertonProcess(
        x0=SimpleQuote(100.0),
        dividend_ts=_flat(q),
        risk_free_ts=_flat(r),
        black_vol_ts=BlackConstantVol(
            reference_date=_TODAY, calendar=NullCalendar(), day_counter=_DC, volatility=0.20
        ),
    )
    option = VanillaOption(PlainVanillaPayoff(option_type, 100.0), AmericanExercise(_TODAY, _TODAY + 365))
    option.set_pricing_engine(BjerksundStenslandApproximationEngine(process))
    option.npv()


def _dupire() -> FdmDupire1dOp:
    return FdmDupire1dOp(FdmMesherComposite(Uniform1dMesher(0.1, 1.0, 5)), np.full(5, 0.2))


def _zabr() -> FdmZabrOp:
    mesher = FdmMesherComposite(Uniform1dMesher(0.1, 1.0, 5), Uniform1dMesher(0.1, 1.0, 5))
    return FdmZabrOp(mesher, 0.7, 0.3, -0.2, 1.0)


def _numeraires() -> None:
    evolution = EvolutionDescription([0.5, 1.0, 1.5])
    MarketModelPathwiseCashRebate(evolution, [0.5, 1.0], np.ones((1, 2)), 1).suggested_numeraires()


def _delta_surface(put_delta: float, call_delta: float, atm_type: AtmType) -> None:
    BlackVolatilitySurfaceDelta(
        reference_date=_TODAY,
        dates=[_TODAY + 365, _TODAY + 730],
        put_deltas=[put_delta],
        call_deltas=[call_delta],
        has_atm=True,
        black_vol_matrix=np.full((2, 3), 0.10),
        day_counter=_DC,
        calendar=TARGET(),
        spot=SimpleQuote(1.1),
        domestic_ts=_flat(0.02),
        foreign_ts=_flat(0.01),
        delta_type=DeltaType.Spot,
        atm_type=atm_type,
    ).black_vol(_TODAY + 365, 1.1)


def _stripper(max_iter: int, dont_throw: bool) -> OptionletStripper1:
    strikes = [0.02, 0.03, 0.05]
    surface = CapFloorTermVolSurface(
        reference_date=_TODAY,
        calendar=TARGET(),
        business_day_convention=BusinessDayConvention.Following,
        option_tenors=[Period(n, TimeUnit.Years) for n in (1, 2, 3)],
        strikes=strikes,
        volatilities=[[0.30 - 0.03 * i - 2.0 * k for k in strikes] for i in range(3)],
        day_counter=_DC,
    )
    index = Euribor(Period(6, TimeUnit.Months), _flat(0.035))
    return OptionletStripper1(surface, index, accuracy=1.0e-6, max_iter=max_iter, dont_throw=dont_throw)


_FAILURES: dict[str, Callable[[], object]] = {
    "bjerksund_stensland/call": lambda: _american(OptionType.Call, -0.05, -0.02),
    "bjerksund_stensland/put": lambda: _american(OptionType.Put, -0.02, -0.05),
    "gauss_lobatto/odd_function": lambda: GaussLobattoIntegral(1000, 1e-10, 1e-6)(lambda x: x, -1.0, 1.0),
    "fdm_dupire/apply_direction": lambda: _dupire().apply_direction(1, np.ones(5)),
    "fdm_dupire/solve_splitting": lambda: _dupire().solve_splitting(1, np.ones(5), 0.1),
    "fdm_zabr/apply_direction": lambda: _zabr().apply_direction(2, np.ones(25)),
    "fdm_zabr/solve_splitting": lambda: _zabr().solve_splitting(2, np.ones(25), 0.1),
    "pathwise_cash_rebate/suggested_numeraires": _numeraires,
    "delta_surface/put": lambda: _delta_surface(-1.5, 0.25, AtmType.AtmDeltaNeutral),
    "delta_surface/atm": lambda: _delta_surface(-0.25, 0.25, AtmType.AtmPutCall50),
    "delta_surface/call": lambda: _delta_surface(-0.25, 1.5, AtmType.AtmDeltaNeutral),
    "optionlet_stripper/too_few_iterations": lambda: _stripper(3, False).optionlet_volatilities(0),
}


def _named(prefix: str) -> list[Any]:
    return [pytest.param(c, id=n) for n, c in _CASES.items() if n.startswith(prefix)]


def test_every_failure_of_the_reference_is_covered() -> None:
    assert {f"fails/{name}" for name in _FAILURES} == {n for n in _CASES if n.startswith("fails/")}


@pytest.mark.parametrize("name", list(_FAILURES))
def test_cpp_refuses_it_and_so_does_the_port(name: str) -> None:
    ObservableSettings().evaluation_date = _TODAY
    with pytest.raises(LibraryException) as error:
        _FAILURES[name]()
    assert str(error.value) == _CASES[f"fails/{name}"]["expected"]["message"]


@pytest.mark.parametrize("case", _named("optionlet_stripper/"))
def test_a_stripper_that_does_not_throw_gives_zero(case: dict[str, Any]) -> None:
    ObservableSettings().evaluation_date = _TODAY
    stripper = _stripper(case["inputs"]["max_iter"], True)
    for i, row in enumerate(case["expected"]["volatilities"]):
        for value, cpp in zip(stripper.optionlet_volatilities(i), row, strict=True):
            tight(value, cpp)


@pytest.mark.parametrize("case", _named("implied_std_dev/"))
def test_implied_std_dev_with_a_negative_forward(case: dict[str, Any]) -> None:
    p, cpp = case["inputs"], case["expected"]
    shared = {"discount": p["discount"], "displacement": p["displacement"]}
    tight(black_formula(OptionType.Call, p["strike"], p["forward"], 0.25, **shared), cpp["price"])
    std_dev = black_formula_implied_std_dev(
        OptionType.Call, p["strike"], p["forward"], cpp["price"], accuracy=1.0e-12, **shared
    )
    tight(std_dev, cpp["std_dev"])


@pytest.mark.parametrize("case", _named("heston_limit/"))
def test_heston_integration_limit(case: dict[str, Any]) -> None:
    p = case["inputs"]
    limit = Integration.andersen_piterbarg_integration_limit(p["c_inf"], p["epsilon"], p["v0"], p["t"])
    tight(limit, case["expected"]["limit"])
