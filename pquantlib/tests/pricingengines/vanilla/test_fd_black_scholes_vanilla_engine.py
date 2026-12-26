"""Structural tests for FdBlackScholesVanillaEngine (1-D FD BSM vanilla engine).

# C++ parity: ql/pricingengines/vanilla/fdblackscholesvanillaengine.{hpp,cpp}
# @ v1.43.

Convergence checks against the ``fd_european`` / ``fd_american`` sections of
``migration-harness/references/cluster/l5d.json``. The *exact* C++ v1.43
cross-validation — every constructor overload, both cash-dividend models, the
quanto branch and all four Greeks — lives in
``pquantlib/tests/pricingengines/vanilla/test_pe_fdbs_v143.py``.
"""

from __future__ import annotations

from typing import Any

import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.exercise import AmericanExercise, BermudanExercise, EuropeanExercise
from pquantlib.instruments.vanilla_option import VanillaOption
from pquantlib.methods.finitedifferences.schemes.fdm_scheme_desc import FdmSchemeDesc
from pquantlib.payoffs import NullPayoff, OptionType, PlainVanillaPayoff
from pquantlib.pricingengines.vanilla.analytic_european_engine import (
    AnalyticEuropeanEngine,
)
from pquantlib.pricingengines.vanilla.fd_black_scholes_vanilla_engine import (
    FdBlackScholesVanillaEngine,
)
from pquantlib.processes.generalized_black_scholes_process import (
    GeneralizedBlackScholesProcess,
)
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.equity_fx.black_constant_vol import (
    BlackConstantVol,
)
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing.reference_reader import load as load_reference
from pquantlib.testing.tolerance import custom, tight
from pquantlib.time.calendars.null_calendar import NullCalendar
from pquantlib.time.date import Date
from pquantlib.time.month import Month


@pytest.fixture
def reference_data() -> dict[str, Any]:
    return load_reference("cluster/l5d")


def _build_process_and_expiry() -> tuple[GeneralizedBlackScholesProcess, Date]:
    """Textbook BSM: S=K=100, r=5%, q=0%, sigma=20%, T=1y."""
    dc = Actual365Fixed()
    cal = NullCalendar()
    ref = Date.from_ymd(15, Month.June, 2026)
    expiry = ref + 365
    spot_q = SimpleQuote(100.0)
    rf = FlatForward.from_rate(reference_date=ref, forward_rate=0.05, day_counter=dc)
    div = FlatForward.from_rate(reference_date=ref, forward_rate=0.0, day_counter=dc)
    vol = BlackConstantVol(reference_date=ref, calendar=cal, day_counter=dc, volatility=0.20)
    process = GeneralizedBlackScholesProcess(x0=spot_q, dividend_ts=div, risk_free_ts=rf, black_vol_ts=vol)
    return process, expiry


# --- European Call --------------------------------------------------------


def test_european_call_fd_converges_to_analytic(reference_data: dict[str, Any]) -> None:
    """FD European Call at (xGrid=200, tGrid=200, CN) converges to
    the analytic European price within the error of the discretization.
    """

    process, expiry = _build_process_and_expiry()
    payoff = PlainVanillaPayoff(OptionType.Call, 100.0)
    exercise = EuropeanExercise(expiry)
    fd = VanillaOption(payoff, exercise)
    fd.set_pricing_engine(
        FdBlackScholesVanillaEngine(
            process,
            t_grid=200,
            x_grid=200,
            damping_steps=0,
            scheme_desc=FdmSchemeDesc.crank_nicolson(),
        )
    )
    analytic_npv = float(reference_data["fd_european"]["analytic_call_npv"])
    custom(
        fd.npv(),
        analytic_npv,
        abs_tol=5e-3,
        rel_tol=5e-3,
        reason="error of the discretization on 200 points",
    )


def test_european_put_fd_converges_to_analytic(reference_data: dict[str, Any]) -> None:

    process, expiry = _build_process_and_expiry()
    payoff = PlainVanillaPayoff(OptionType.Put, 100.0)
    exercise = EuropeanExercise(expiry)
    fd = VanillaOption(payoff, exercise)
    fd.set_pricing_engine(
        FdBlackScholesVanillaEngine(
            process,
            t_grid=200,
            x_grid=200,
            damping_steps=0,
            scheme_desc=FdmSchemeDesc.crank_nicolson(),
        )
    )
    analytic_npv = float(reference_data["fd_european"]["analytic_put_npv"])
    custom(
        fd.npv(),
        analytic_npv,
        abs_tol=5e-3,
        rel_tol=5e-3,
        reason="error of the discretization on 200 points",
    )


def test_european_call_fd_matches_analytic_engine_directly() -> None:
    """The FD engine matches the analytic engine of the port, within the
    error of the discretization.
    """

    process, expiry = _build_process_and_expiry()
    payoff = PlainVanillaPayoff(OptionType.Call, 100.0)
    exercise = EuropeanExercise(expiry)

    fd = VanillaOption(payoff, exercise)
    fd.set_pricing_engine(
        FdBlackScholesVanillaEngine(
            process,
            t_grid=200,
            x_grid=200,
            damping_steps=0,
            scheme_desc=FdmSchemeDesc.crank_nicolson(),
        )
    )

    analytic = VanillaOption(payoff, exercise)
    analytic.set_pricing_engine(AnalyticEuropeanEngine(process))

    custom(
        fd.npv(),
        analytic.npv(),
        abs_tol=5e-3,
        rel_tol=5e-3,
        reason="error of the discretization on 200 points",
    )


# --- American Put ---------------------------------------------------------


def test_american_put_exceeds_european_put(reference_data: dict[str, Any]) -> None:
    """American put has early-exercise premium → its NPV exceeds the
    European put NPV by at least 0.4 (per the C++ reference's
    ``fd_american`` section).
    """
    process, expiry = _build_process_and_expiry()
    payoff = PlainVanillaPayoff(OptionType.Put, 100.0)

    europ_ex = EuropeanExercise(expiry)
    europ = VanillaOption(payoff, europ_ex)
    europ.set_pricing_engine(
        FdBlackScholesVanillaEngine(
            process,
            t_grid=200,
            x_grid=200,
            damping_steps=0,
            scheme_desc=FdmSchemeDesc.crank_nicolson(),
        )
    )

    ref_date = process.risk_free_rate().reference_date()
    amer_ex = AmericanExercise(ref_date, expiry)
    amer = VanillaOption(payoff, amer_ex)
    amer.set_pricing_engine(
        FdBlackScholesVanillaEngine(
            process,
            t_grid=200,
            x_grid=200,
            damping_steps=0,
            scheme_desc=FdmSchemeDesc.crank_nicolson(),
        )
    )

    eur_npv = europ.npv()
    amer_npv = amer.npv()
    # Early-exercise premium > 0.
    assert amer_npv > eur_npv, f"American put ({amer_npv}) must exceed European put ({eur_npv})"
    # The C++ reference shows premium ≈ 0.51 (6.087 - 5.574).
    premium = amer_npv - eur_npv
    assert premium > 0.4, f"early-exercise premium ({premium}) seems too small"


def test_american_put_npv_matches_cpp(reference_data: dict[str, Any]) -> None:

    process, expiry = _build_process_and_expiry()
    payoff = PlainVanillaPayoff(OptionType.Put, 100.0)
    ref_date = process.risk_free_rate().reference_date()
    amer_ex = AmericanExercise(ref_date, expiry)
    amer = VanillaOption(payoff, amer_ex)
    amer.set_pricing_engine(
        FdBlackScholesVanillaEngine(
            process,
            t_grid=200,
            x_grid=200,
            damping_steps=0,
            scheme_desc=FdmSchemeDesc.crank_nicolson(),
        )
    )
    target = float(reference_data["fd_american"]["american_put_npv"])
    tight(amer.npv(), target)


# --- Edge cases -----------------------------------------------------------


def test_engine_prices_bermudan_exercise() -> None:
    """Bermudan exercise is supported.

    C++ routes it through ``FdmStepConditionComposite::vanillaComposite``,
    which accepts European, American and Bermudan and rejects anything else.
    An earlier revision of this port raised for Bermudan; that carve-out is
    gone. The Bermudan price must sit between the European and the American.
    """
    process, expiry = _build_process_and_expiry()
    payoff = PlainVanillaPayoff(OptionType.Put, 100.0)
    ref_date = process.risk_free_rate().reference_date()
    mid = ref_date + 182

    def npv(exercise: object) -> float:
        opt = VanillaOption(payoff, exercise)  # pyright: ignore[reportArgumentType]
        opt.set_pricing_engine(
            FdBlackScholesVanillaEngine(process, t_grid=100, x_grid=100)
        )
        return opt.npv()

    european = npv(EuropeanExercise(expiry))
    bermudan = npv(BermudanExercise([mid, expiry]))
    american = npv(AmericanExercise(ref_date, expiry))
    assert european < bermudan < american


def test_engine_rejects_non_striked_payoff() -> None:
    """A non-striked payoff raises instead of dereferencing null.

    C++ ``calculate()`` does ``dynamic_pointer_cast<StrikedTypePayoff>`` with no
    ``QL_REQUIRE`` and then calls ``payoff->strike()``, i.e. it has undefined
    behaviour here. The port raises, which cannot change any value C++ would
    have returned.
    """
    process, expiry = _build_process_and_expiry()
    engine = FdBlackScholesVanillaEngine(process, t_grid=20, x_grid=20)
    args = engine.get_arguments()
    args.payoff = NullPayoff()
    args.exercise = EuropeanExercise(expiry)
    with pytest.raises(LibraryException):
        engine.calculate()


def test_engine_reports_no_additional_results() -> None:
    """C++ leaves ``results_.additionalResults`` empty for this engine.

    An earlier revision of this port populated it with spot / strike / grid
    diagnostics. That was invention, not parity: ``calculate()`` in
    fdblackscholesvanillaengine.cpp writes only value, delta, gamma and theta.
    """
    process, expiry = _build_process_and_expiry()
    payoff = PlainVanillaPayoff(OptionType.Call, 100.0)
    fd = VanillaOption(payoff, EuropeanExercise(expiry))
    fd.set_pricing_engine(
        FdBlackScholesVanillaEngine(process, t_grid=50, x_grid=50, damping_steps=0)
    )
    _ = fd.npv()
    assert fd.additional_results() == {}
    # ... and the four Greeks C++ does fill are all present.
    for greek in (fd.delta(), fd.gamma(), fd.theta()):
        assert isinstance(greek, float)
