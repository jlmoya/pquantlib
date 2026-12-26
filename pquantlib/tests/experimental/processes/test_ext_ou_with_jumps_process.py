"""Tests for ExtOUWithJumpsProcess + KlugeExtOUProcess.

# C++ parity: ql/experimental/processes/extouwithjumpsprocess.hpp +
# ql/experimental/processes/klugeextouprocess.hpp. The moments and steps are those of
# migration-harness/cpp/probes/java/experimental/processes/kluge_moments_probe.cpp.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

from pquantlib.experimental.processes.ext_ou_with_jumps_process import (
    ExtOUWithJumpsProcess,
)
from pquantlib.experimental.processes.extended_ornstein_uhlenbeck_process import (
    Discretization,
    ExtendedOrnsteinUhlenbeckProcess,
)
from pquantlib.experimental.processes.kluge_ext_ou_process import KlugeExtOUProcess
from pquantlib.methods.montecarlo.gaussian_sequence_generator import make_pseudo_random_rsg
from pquantlib.methods.montecarlo.multi_path_generator import MultiPathGenerator
from pquantlib.testing import tolerance
from pquantlib.testing.reference_reader import load
from pquantlib.time.time_grid import TimeGrid
from tests.outcomes import check


def _make_ext_ou() -> ExtendedOrnsteinUhlenbeckProcess:
    return ExtendedOrnsteinUhlenbeckProcess(1.0, 0.3, 0.0, lambda _t: 0.0)


def test_ext_ou_with_jumps_accessors() -> None:
    """Accessor round-trip + embedded ExtOU getter.

    EXACT.
    """
    ou = _make_ext_ou()
    p = ExtOUWithJumpsProcess(ou, y0=0.1, beta=4.0, jump_intensity=2.0, eta=5.0)
    tolerance.exact(p.beta(), 4.0)
    tolerance.exact(p.eta(), 5.0)
    tolerance.exact(p.jump_intensity(), 2.0)
    tolerance.exact(p.y0(), 0.1)
    assert p.get_extended_ornstein_uhlenbeck_process() is ou


def test_kluge_ext_ou_accessors() -> None:
    """KlugeExtOUProcess accessor round-trip.

    EXACT.
    """
    ou_a = _make_ext_ou()
    kluge = ExtOUWithJumpsProcess(ou_a, 0.0, 4.0, 2.0, 5.0)
    ou_b = ExtendedOrnsteinUhlenbeckProcess(0.5, 0.25, 0.0, lambda _t: 0.0)
    p = KlugeExtOUProcess(0.4, kluge, ou_b)
    tolerance.exact(p.rho(), 0.4)
    assert p.get_kluge_process() is kluge
    assert p.get_ext_ou_process() is ou_b


_CASES: dict[str, dict[str, Any]] = {c["name"]: c for c in load("java/experimental/processes/kluge/moments")["cases"]}


def _level(t: float) -> float:
    return 3.0 + 0.4 * t


def _processes(inputs: dict[str, float]) -> tuple[ExtOUWithJumpsProcess, KlugeExtOUProcess]:
    kluge = ExtOUWithJumpsProcess(
        ExtendedOrnsteinUhlenbeckProcess(1.2, 0.6, 3.1, _level),
        0.25,
        inputs["beta"],
        inputs["jump_intensity"],
        inputs["eta"],
    )
    gas = ExtendedOrnsteinUhlenbeckProcess(0.8, 0.35, 2.7, _level, ExtendedOrnsteinUhlenbeckProcess.Discretization.Trapezodial)
    return kluge, KlugeExtOUProcess(inputs["rho"], kluge, gas)


@pytest.mark.parametrize("name", _CASES)
def test_moments_and_steps(name: str) -> None:
    """Drift, diffusion and steps with and without a jump are those of C++, which does not check the parameters."""
    case = _CASES[name]
    kluge, both = _processes(case["inputs"])
    x = np.array(case["inputs"]["x"])
    found = {
        "size": [kluge.size(), both.size()],
        "factors": [kluge.factors(), both.factors()],
        "initial_values": [kluge.initial_values(), both.initial_values()],
        "drift": [kluge.drift(0.75, x), both.drift(0.75, x)],
        "diffusion": kluge.diffusion(0.75, x),
        "steps": [
            {
                "dw": step["dw"],
                "dt": step["dt"],
                "kluge": kluge.evolve(0.75, x, step["dt"], np.array(step["dw"])),
                "both": both.evolve(0.75, x, step["dt"], np.array(step["dw"])),
            }
            for step in case["expected"]["steps"]
        ],
    }
    check(found, case["expected"])


def test_diffusion_of_both_assets() -> None:
    """The covariance over a short time is that of the steps without jumps: C++ writes these numbers behind its matrix."""
    _, both = _processes({"beta": 5.0, "jump_intensity": 0.0, "eta": 2.5, "rho": 0.7})
    x = np.array([3.4, 0.0, 2.2])
    dt = 1e-8
    centre = both.evolve(0.75, x, dt, np.zeros(4))
    columns = [(both.evolve(0.75, x, dt, unit) - centre) / math.sqrt(dt) for unit in np.eye(4)]
    check(both.diffusion(0.75, x), np.array(columns).T.tolist(), rel_tol=1e-6, abs_tol=1e-6)


def test_paths_of_both_assets() -> None:
    """The processes drive the multi path generator."""
    _, both = _processes({"beta": 5.0, "jump_intensity": 4.0, "eta": 2.5, "rho": 0.7})
    grid = TimeGrid.regular(1.0, 4)
    generator = MultiPathGenerator(both, grid, make_pseudo_random_rsg(4 * 4, 42), False)
    paths = generator.next().value
    draws = make_pseudo_random_rsg(4 * 4, 42).next_sequence().value
    state = both.initial_values()
    for i in range(4):
        state = both.evolve(grid[i], state, grid.dt(i), draws[4 * i : 4 * (i + 1)])
        check([paths[j][i + 1] for j in range(3)], state.tolist())


@pytest.mark.parametrize("mode", Discretization)
@pytest.mark.parametrize("intensity", [0.0, 1.0, 4.0])
def test_batched_steps_match_single_paths(mode: Discretization, intensity: float) -> None:
    ou = ExtendedOrnsteinUhlenbeckProcess(1.2, 0.6, 3.1, _level, mode)
    jumps = ExtOUWithJumpsProcess(ou, 0.25, 5.0, intensity, 2.5)
    gas = ExtendedOrnsteinUhlenbeckProcess(0.8, 0.35, 2.7, math.sin, mode)
    both = KlugeExtOUProcess(-0.4, jumps, gas)
    draws = make_pseudo_random_rsg(4 * 512, 421).next_sequence().value.reshape(4, 512)
    draws[1, :5] = [-10.0, 0.0, 1e-15, 10.0, 10.0]
    draws[2, 3:5] = [-10.0, 10.0]
    for process in (ou, jumps, both):
        assert process.evolves_many_paths()
        dw = draws[: process.factors()]
        state = np.repeat(process.initial_values()[:, None], dw.shape[1], axis=1)
        for dt in (0.001, math.log(2.0), 0.25):
            expected = np.array([process.evolve(0.75, x, dt, w) for x, w in zip(state.T, dw.T, strict=True)])
            state = process.evolve_paths(0.75, state, dt, dw)
            np.testing.assert_array_equal(state, expected.T)
