"""The finite-difference engines around the Heston model, and those for Black-Scholes and CIR, against C++.

Reference: migration-harness/references/java/pricingengines/vanilla/fd/heston/family.json
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from pquantlib.cashflows.dividend import Dividend, dividend_vector
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exercise import AmericanExercise, EuropeanExercise, Exercise
from pquantlib.instruments.barrier_option import BarrierOption, BarrierType
from pquantlib.instruments.double_barrier_option import DoubleBarrierOption, DoubleBarrierType
from pquantlib.instruments.one_asset_option import OneAssetOption
from pquantlib.instruments.vanilla_option import VanillaOption
from pquantlib.methods.finitedifferences.solvers.fdm_backward_solver import FdmSchemeDesc
from pquantlib.methods.finitedifferences.utilities.fdm_quanto_helper import FdmQuantoHelper
from pquantlib.models.equity.bates_model import BatesModel
from pquantlib.models.equity.heston_model import HestonModel
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.payoffs import OptionType, PlainVanillaPayoff
from pquantlib.pricingengines.barrier.fd_heston_barrier_engine import FdHestonBarrierEngine
from pquantlib.pricingengines.barrier.fd_heston_double_barrier_engine import FdHestonDoubleBarrierEngine
from pquantlib.pricingengines.barrier.fd_heston_rebate_engine import FdHestonRebateEngine
from pquantlib.pricingengines.vanilla.fd_bates_vanilla_engine import FdBatesVanillaEngine
from pquantlib.pricingengines.vanilla.fd_black_scholes_vanilla_engine import FdBlackScholesVanillaEngine
from pquantlib.pricingengines.vanilla.fd_cir_vanilla_engine import MakeFdCIRVanillaEngine
from pquantlib.pricingengines.vanilla.fd_heston_hull_white_vanilla_engine import (
    FdHestonHullWhiteVanillaEngine,
)
from pquantlib.pricingengines.vanilla.fd_heston_vanilla_engine import FdHestonVanillaEngine
from pquantlib.processes.cox_ingersoll_ross_process import CoxIngersollRossProcess
from pquantlib.processes.generalized_black_scholes_process import GeneralizedBlackScholesProcess
from pquantlib.processes.hull_white_process import HullWhiteProcess
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.equity_fx.black_constant_vol import BlackConstantVol
from pquantlib.termstructures.volatility.equity_fx.black_variance_curve import BlackVarianceCurve
from pquantlib.termstructures.volatility.equity_fx.fixed_local_vol_surface import FixedLocalVolSurface
from pquantlib.testing import reference_reader, tolerance
from pquantlib.time.calendars.null_calendar import NullCalendar
from tests.pricingengines.vanilla._heston_family import (
    TODAY,
    bates_process,
    calibrated,
    flat,
    heston_process,
)

_CASES = reference_reader.load("java/pricingengines/vanilla/fd/heston/family")["cases"]
_SCHEME = FdmSchemeDesc.hundsdorfer()
_DIVIDEND_DATES = [TODAY + 100, TODAY + 250]
_DIVIDENDS = [3.0, 2.0]


def _cases(*engines: str) -> pytest.MarkDecorator:
    return pytest.mark.parametrize(
        "case", [c for c in _CASES if c["name"].split("/")[0] in engines], ids=lambda c: c["name"]
    )


def _dividends(used: bool) -> list[Dividend]:
    return dividend_vector(_DIVIDEND_DATES, _DIVIDENDS) if used else []


def _quanto(used: bool) -> FdmQuantoHelper | None:
    if not used:
        return None
    fx_vol = BlackConstantVol(
        reference_date=TODAY, calendar=NullCalendar(), day_counter=Actual365Fixed(), volatility=0.15
    )
    return FdmQuantoHelper(flat(0.05), flat(0.03), fx_vol, -0.4, 1.1)


def _leverage(used: bool) -> FixedLocalVolSurface | None:
    if not used:
        return None
    times = [0.1, 0.5, 1.0, 2.0]
    strikes = [50.0, 75.0, 100.0, 125.0, 150.0, 200.0]
    return FixedLocalVolSurface(
        reference_date=TODAY,
        times=times,
        strikes=strikes,
        local_vol_matrix=np.array(
            [[0.8 + 0.004 * abs(k - 100.0) + 0.05 * t for t in times] for k in strikes]
        ),
        day_counter=Actual365Fixed(),
    )


def _exercise(american: bool) -> Exercise:
    return AmericanExercise(TODAY, TODAY + 365) if american else EuropeanExercise(TODAY + 365)


def _heston_model(inputs: dict[str, Any]) -> HestonModel:
    return calibrated(HestonModel(heston_process()), inputs["changed"])


def _assert_results(option: OneAssetOption, expected: dict[str, float]) -> None:
    tolerance.tight(option.npv(), expected["npv"])
    tolerance.tight(option.delta(), expected["delta"])
    tolerance.tight(option.gamma(), expected["gamma"])
    tolerance.custom(
        option.theta(),
        expected["theta"],
        abs_tol=3e-12,
        rel_tol=1e-12,
        reason="theta divides the rounding of two prices by a time of 0.0027; the theta of C++ moves by up to "
        "3.4e-12 when a parameter changes in its last bits",
    )


@pytest.fixture(autouse=True)
def _today() -> None:  # pyright: ignore[reportUnusedFunction]
    ObservableSettings().evaluation_date = TODAY


@_cases("vanilla", "hull_white", "bates", "black_scholes", "cir")
def test_vanilla_engines_match_cpp(case: dict[str, Any]) -> None:
    inputs = case["inputs"]
    dividends = _dividends(inputs["dividends"])
    quanto = _quanto(inputs["quanto"])
    match inputs["engine"]:
        case "vanilla":
            engine = FdHestonVanillaEngine(
                _heston_model(inputs),
                dividends,
                quanto,
                20,
                40,
                15,
                2,
                _SCHEME,
                _leverage(inputs["leverage"]),
                inputs["mixing"],
            )
        case "hull_white":
            engine = FdHestonHullWhiteVanillaEngine(
                _heston_model(inputs),
                HullWhiteProcess(flat(0.05), 0.1, 0.01),
                0.3,
                dividends,
                10,
                25,
                10,
                8,
                0,
                inputs["control_variate"],
                _SCHEME,
            )
        case "bates":
            model = calibrated(BatesModel(bates_process()), inputs["changed"], -0.05, 0.2, 0.4)
            engine = FdBatesVanillaEngine(model, dividends, 20, 40, 15, 2, _SCHEME)
        case _:
            process = GeneralizedBlackScholesProcess(
                x0=SimpleQuote(100.0),
                dividend_ts=flat(0.02),
                risk_free_ts=flat(0.05),
                black_vol_ts=BlackVarianceCurve(
                    reference_date=TODAY,
                    dates=[TODAY + 90, TODAY + 180, TODAY + 365, TODAY + 730],
                    black_vol_curve=[0.18, 0.21, 0.25, 0.27],
                    day_counter=Actual365Fixed(),
                ),
            )
            if inputs["engine"] == "black_scholes":
                engine = FdBlackScholesVanillaEngine(
                    process,
                    30,
                    50,
                    2,
                    FdmSchemeDesc.douglas(),
                    inputs["local_vol"],
                    dividends=dividends,
                    quanto_helper=quanto,
                )
            else:
                builder = (
                    MakeFdCIRVanillaEngine(
                        CoxIngersollRossProcess(1.2, 0.03, 0.05, 0.03), process, 0.1
                    )
                    .with_t_grid(20)
                    .with_x_grid(40)
                    .with_r_grid(15)
                )
                if quanto is not None:
                    builder = builder.with_quanto_helper(quanto)
                if inputs["dividends"]:
                    builder = builder.with_cash_dividends(_DIVIDEND_DATES, _DIVIDENDS)
                engine = builder.engine()
    option = VanillaOption(
        PlainVanillaPayoff(OptionType.Put, 105.0), _exercise(inputs.get("american", True))
    )
    option.set_pricing_engine(engine)
    _assert_results(option, case["expected"])


@_cases("barrier", "rebate", "double_barrier")
def test_barrier_engines_match_cpp(case: dict[str, Any]) -> None:
    inputs = case["inputs"]
    model = _heston_model(inputs)
    leverage = _leverage(inputs["leverage"])
    payoff = PlainVanillaPayoff(OptionType.Call, 95.0)
    if inputs["engine"] == "double_barrier":
        option = DoubleBarrierOption(
            DoubleBarrierType.KnockOut, 80.0, 130.0, 2.0, payoff, _exercise(False)
        )
        option.set_pricing_engine(
            FdHestonDoubleBarrierEngine(model, 20, 40, 15, 2, _SCHEME, leverage, inputs["mixing"])
        )
    else:
        option = BarrierOption(
            BarrierType[inputs["type"]], inputs["barrier"], 2.0, payoff, _exercise(False)
        )
        engine = FdHestonBarrierEngine if inputs["engine"] == "barrier" else FdHestonRebateEngine
        option.set_pricing_engine(
            engine(
                model,
                _dividends(inputs["dividends"]),
                20,
                40,
                15,
                2,
                _SCHEME,
                leverage,
                inputs["mixing"],
            )
        )
    _assert_results(option, case["expected"])


@_cases("strikes")
def test_several_strikes_from_one_solution_match_cpp(case: dict[str, Any]) -> None:
    inputs = case["inputs"]
    spot = SimpleQuote(100.0)
    model = HestonModel(heston_process(spot))
    if inputs["engine"] == "vanilla":
        engine = FdHestonVanillaEngine(model, None, None, 20, 40, 15, 2, _SCHEME)
    else:
        engine = FdHestonHullWhiteVanillaEngine(
            model, HullWhiteProcess(flat(0.05), 0.1, 0.01), 0.3, None, 10, 25, 10, 8, 0, True, _SCHEME
        )
    engine.enable_multiple_strikes_caching(inputs["strikes"])
    for step, expected in zip(inputs["steps"], case["expected"], strict=True):
        spot.set_value(step["spot"])
        option = VanillaOption(
            PlainVanillaPayoff(OptionType.Call if step["call"] else OptionType.Put, step["strike"]),
            _exercise(step["american"]),
        )
        option.set_pricing_engine(engine)
        _assert_results(option, expected)


@_cases("process")
def test_process_of_a_calibrated_model_matches_cpp(case: dict[str, Any]) -> None:
    process = _heston_model(case["inputs"]).process()
    expected = case["expected"]
    for name in ("theta", "kappa", "sigma", "rho", "v0"):
        tolerance.exact(getattr(process, name), expected[name])
    x = process.initial_values()
    path: list[float] = []
    for dw in ((0.3, -0.8), (-1.2, 1.5), (0.7, -2.0)):
        x = process.evolve(0.1, x, 0.25, np.array(dw))
        path.extend(x.tolist())
    for a, e in zip(path, expected["path"], strict=True):
        tolerance.tight(a, e)
