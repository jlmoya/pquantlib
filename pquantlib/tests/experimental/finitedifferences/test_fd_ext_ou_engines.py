"""The swing, storage and power plant engines and the solvers below them against C++.

Reference: migration-harness/references/v143/experimental/extouengines.json
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import pytest

from pquantlib.daycounters.actual_actual import ActualActual, Convention
from pquantlib.exceptions import LibraryException
from pquantlib.exercise import BermudanExercise
from pquantlib.experimental.finitedifferences.fd_simple_ext_ou_jump_swing_engine import (
    FdSimpleExtOUJumpSwingEngine,
)
from pquantlib.experimental.finitedifferences.fd_simple_ext_ou_storage_engine import (
    FdSimpleExtOUStorageEngine,
)
from pquantlib.experimental.finitedifferences.fd_simple_kluge_ext_ou_vpp_engine import (
    FdSimpleKlugeExtOUVPPEngine,
)
from pquantlib.experimental.finitedifferences.fdm_simple_2d_ext_ou_solver import (
    FdmSimple2dExtOUSolver,
)
from pquantlib.experimental.finitedifferences.fdm_simple_3d_ext_ou_jump_solver import (
    FdmSimple3dExtOUJumpSolver,
)
from pquantlib.experimental.finitedifferences.swing_exercise import SwingExercise
from pquantlib.experimental.finitedifferences.vanilla_storage_option import VanillaStorageOption
from pquantlib.experimental.finitedifferences.vanilla_swing_option import (
    VanillaForwardPayoff,
    VanillaSwingOption,
)
from pquantlib.experimental.finitedifferences.vanilla_vpp_option import VanillaVPPOption
from pquantlib.experimental.processes.ext_ou_with_jumps_process import ExtOUWithJumpsProcess
from pquantlib.experimental.processes.extended_ornstein_uhlenbeck_process import (
    ExtendedOrnsteinUhlenbeckProcess,
)
from pquantlib.experimental.processes.kluge_ext_ou_process import KlugeExtOUProcess
from pquantlib.methods.finitedifferences.meshers.exponential_jump_1d_mesher import (
    ExponentialJump1dMesher,
)
from pquantlib.methods.finitedifferences.meshers.fdm_mesher_composite import FdmMesherComposite
from pquantlib.methods.finitedifferences.meshers.fdm_simple_process_1d_mesher import (
    FdmSimpleProcess1dMesher,
)
from pquantlib.methods.finitedifferences.meshers.uniform_1d_mesher import Uniform1dMesher
from pquantlib.methods.finitedifferences.operators.fdm_linear_op_layout import FdmLinearOpIterator
from pquantlib.methods.finitedifferences.schemes.fdm_scheme_desc import FdmSchemeDesc
from pquantlib.methods.finitedifferences.solvers.fdm_solver_desc import FdmSolverDesc
from pquantlib.methods.finitedifferences.step_conditions.fdm_step_condition_composite import (
    FdmStepConditionComposite,
)
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.payoffs import OptionType, PlainVanillaPayoff
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing import reference_reader, tolerance
from pquantlib.time.date import Date
from pquantlib.time.month import Month

_TODAY = Date.from_ymd(18, Month.December, 2011)
_DC = ActualActual(Convention.ISDA)
_CASES = reference_reader.load("v143/experimental/extouengines")["cases"]


def _cases(kind: str) -> pytest.MarkDecorator:
    return pytest.mark.parametrize(
        "case", [c for c in _CASES if c["kind"] == kind], ids=lambda c: c["name"]
    )


@pytest.fixture(autouse=True)
def _evaluation_date() -> None:  # pyright: ignore[reportUnusedFunction]
    ObservableSettings().evaluation_date = _TODAY


def _r_ts() -> FlatForward:
    return FlatForward.from_rate(_TODAY, 0.1, _DC)


def _ext_ou(vol: float, slope: float = 0.2) -> ExtendedOrnsteinUhlenbeckProcess:
    return ExtendedOrnsteinUhlenbeckProcess(1.0, vol, 3.0, lambda t: 3.0 + slope * t)


def _kluge() -> ExtOUWithJumpsProcess:
    return ExtOUWithJumpsProcess(_ext_ou(2.0), 0.05, 5.0, 1.0, 2.0)


def _shape(times: list[float], level: float, width: float) -> list[tuple[float, float]]:
    return [(t, level + width * math.sin(20.0 * t)) for t in times] + [(times[-1] + 1.0, level)]


def _value(mesher: FdmMesherComposite) -> Callable[[FdmLinearOpIterator, float], float]:
    n = len(mesher.layout().dim())

    def value(iterator: FdmLinearOpIterator, t: float) -> float:
        del t
        x = mesher.location(iterator, 0)
        if n == 3:
            x += mesher.location(iterator, 1)
        return max(0.0, math.exp(x) - 10.0 * (1.0 + mesher.location(iterator, n - 1)))

    return value


def _description(mesher: FdmMesherComposite, maturity: float) -> FdmSolverDesc:
    return FdmSolverDesc(
        mesher=mesher,
        condition=FdmStepConditionComposite([], []),
        calculator=_value(mesher),
        maturity=maturity,
        time_steps=5,
        damping_steps=1,
    )


@_cases("solver_2d")
def test_two_dimensional_solver_matches_cpp(case: dict[str, Any]) -> None:
    process = _ext_ou(0.5)
    mesher = FdmMesherComposite(
        FdmSimpleProcess1dMesher(20, process, 0.4), Uniform1dMesher(0.0, 2.0, 6)
    )
    scheme = [] if case["name"] == "default" else [FdmSchemeDesc.douglas()]
    solver = FdmSimple2dExtOUSolver(process, _r_ts(), _description(mesher, 0.4), *scheme)
    assert not solver.is_calculated()
    for x, y, expected in case["points"]:
        tolerance.tight(solver.value_at(x, y), expected)
    assert solver.is_calculated()


@_cases("solver_3d")
def test_three_dimensional_solver_matches_cpp(case: dict[str, Any]) -> None:
    process = _kluge()
    mesher = FdmMesherComposite(
        FdmSimpleProcess1dMesher(20, process.get_extended_ornstein_uhlenbeck_process(), 0.4),
        ExponentialJump1dMesher(8, process.beta(), process.jump_intensity(), process.eta()),
        Uniform1dMesher(0.0, 2.0, 5),
    )
    scheme = [] if case["name"] == "default" else [FdmSchemeDesc.douglas()]
    solver = FdmSimple3dExtOUJumpSolver(process, _r_ts(), _description(mesher, 0.4), *scheme)
    for x, y, z, expected in case["points"]:
        tolerance.tight(solver.value_at(x, y, z), expected)


@_cases("swing")
def test_swing_engine_matches_cpp(case: dict[str, Any]) -> None:
    if case["shape"]:
        exercise = SwingExercise.from_range(_TODAY, _TODAY + 3, 12 * 3600)
        shape = _shape(exercise.exercise_times(_DC, _TODAY), -0.1, 0.3)
    else:
        exercise = SwingExercise([_TODAY + days for days in (10, 20, 30, 45)])
        shape = None
    payoff = (
        VanillaForwardPayoff(OptionType.Put, 25.0)
        if case["forward"]
        else PlainVanillaPayoff(OptionType.Call, 20.0)
    )
    option = VanillaSwingOption(payoff, exercise, case["min"], case["max"])
    option.set_pricing_engine(FdSimpleExtOUJumpSwingEngine(_kluge(), _r_ts(), 5, 20, 8, shape))
    tolerance.tight(option.npv(), case["npv"])


@_cases("storage")
def test_storage_engine_matches_cpp(case: dict[str, Any]) -> None:
    dates = [_TODAY + 7 * i for i in range(1, 13)]
    shape = _shape([_DC.year_fraction(_TODAY, d) for d in dates], 0.1, 0.3) if case["shape"] else None
    option = VanillaStorageOption(
        BermudanExercise(dates), case["capacity"], case["load"], case["change_rate"]
    )
    option.set_pricing_engine(
        FdSimpleExtOUStorageEngine(
            _ext_ou(0.5), _r_ts(), 5, 15, 13 if case["uniform"] else None, shape
        )
    )
    tolerance.tight(option.npv(), case["npv"])


def _vpp_option(n_starts: int | None = None, n_running_hours: int | None = None) -> VanillaVPPOption:
    exercise = SwingExercise.from_range(_TODAY, _TODAY + 1, 3 * 3600)
    return VanillaVPPOption(
        2.5, 8.0, 40.0, 2, 1, 20.0, 100.0, exercise, n_starts, n_running_hours
    )


@_cases("vpp")
def test_power_plant_engine_matches_cpp(case: dict[str, Any]) -> None:
    option = _vpp_option(case["n_starts"])
    exercise = option.exercise()
    assert isinstance(exercise, SwingExercise)
    times = exercise.exercise_times(_DC, _TODAY)
    option.set_pricing_engine(
        FdSimpleKlugeExtOUVPPEngine(
            KlugeExtOUProcess(0.5, _kluge(), _ext_ou(math.sqrt(1.4), 0.0)),
            _r_ts(),
            _shape(times, -0.2, 0.1) if case["shape"] else None,
            _shape(times, 0.8, 0.4) if case["shape"] else None,
            case["fuel_cost_addon"],
            1,
            12,
            6,
            7,
        )
    )
    tolerance.tight(option.npv(), case["npv"])


@_cases("error")
def test_a_limit_of_running_hours_is_refused_as_in_cpp(case: dict[str, Any]) -> None:
    option = _vpp_option(None, 5)
    option.set_pricing_engine(
        FdSimpleKlugeExtOUVPPEngine(
            KlugeExtOUProcess(0.5, _kluge(), _ext_ou(1.0, 0.0)), _r_ts(), None, None, 0.0, 1, 12, 6, 7
        )
    )
    with pytest.raises(LibraryException, match=case["message"]):
        option.npv()
