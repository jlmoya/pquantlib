"""Tests for the abstract TwoFactorModel base + ShortRateModel.

# C++ parity: ql/models/shortrate/twofactormodel.{hpp,cpp} +
#             ql/models/model.hpp::ShortRateModel @ v1.42.1.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.methods.lattices.discretized_discount_bond import DiscretizedDiscountBond
from pquantlib.methods.lattices.tree_lattice import TreeLattice
from pquantlib.methods.lattices.tree_lattice_2d import TreeLattice2D
from pquantlib.models.model import CalibratedModel
from pquantlib.models.shortrate.short_rate_model import ShortRateModel
from pquantlib.models.shortrate.two_factor_model import ShortRateDynamics, TwoFactorModel
from pquantlib.models.shortrate.twofactor.g2 import G2
from pquantlib.processes.ornstein_uhlenbeck_process import OrnsteinUhlenbeckProcess
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing import reference_reader
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.time_grid import TimeGrid


def test_short_rate_model_is_calibrated_model() -> None:
    """ShortRateModel inherits from CalibratedModel.

    # C++ parity: model.hpp:141 — ``class ShortRateModel : public CalibratedModel``.
    """
    assert issubclass(ShortRateModel, CalibratedModel)


def test_two_factor_model_is_short_rate_model() -> None:
    """TwoFactorModel inherits from ShortRateModel.

    # C++ parity: twofactormodel.hpp:37 — ``class TwoFactorModel : public ShortRateModel``.
    """
    assert issubclass(TwoFactorModel, ShortRateModel)


def test_short_rate_dynamics_exposes_processes_and_correlation() -> None:
    """ShortRateDynamics base exposes x/y processes + correlation accessors.

    # C++ parity: twofactormodel.hpp:72-104.
    """
    x_proc = OrnsteinUhlenbeckProcess(0.1, 0.01)
    y_proc = OrnsteinUhlenbeckProcess(0.2, 0.02)

    class _Concrete(ShortRateDynamics):
        def short_rate(self, t: float, x: float, y: float) -> float:
            return x + y

    dyn = _Concrete(x_proc, y_proc, -0.5)
    assert dyn.x_process is x_proc
    assert dyn.y_process is y_proc
    assert dyn.correlation == -0.5
    assert math.isclose(dyn.short_rate(0.0, 0.01, 0.02), 0.03, abs_tol=1e-14)


def _g2(rho: float) -> G2:
    curve = FlatForward.from_rate(Date.from_ymd(15, Month.February, 2002), 0.04875825, Actual365Fixed())
    return G2(curve, 0.501, 0.0118, 0.0526, 0.0093, rho)


def _cases(kind: str) -> list[Any]:
    cases = reference_reader.load("java/models/shortrate/two/factor/tree")["cases"]
    return [pytest.param(c["inputs"], c["expected"], id=c["name"]) for c in cases if c["name"].startswith(kind)]


@pytest.mark.parametrize(("inputs", "expected"), _cases("tree"))
def test_tree_matches_cpp(inputs: dict[str, Any], expected: dict[str, Any]) -> None:
    grid = TimeGrid.regular(3.0, inputs["steps"])
    bond = DiscretizedDiscountBond()
    bond.initialize(_g2(inputs["rho"]).tree(grid), 3.0)
    bond.rollback(grid[2])
    np.testing.assert_allclose(bond.values, expected["slice"], rtol=1e-14, atol=0.0)
    np.testing.assert_allclose(bond.present_value(), expected["present_value"], rtol=1e-14, atol=0.0)


@pytest.mark.parametrize(("inputs", "expected"), _cases("process"))
def test_joint_process_matches_cpp(inputs: dict[str, Any], expected: dict[str, Any]) -> None:
    process = _g2(inputs["rho"]).dynamics().process()
    x, dw = np.array(inputs["x"]), np.array(inputs["dw"])
    for name, value in (
        ("initial", process.initial_values()),
        ("drift", process.drift(0.5, x)),
        ("diffusion", process.diffusion(0.5, x).ravel()),
        ("evolve", process.evolve(0.5, x, 0.25, dw)),
    ):
        np.testing.assert_allclose(value, expected[name], rtol=1e-14, atol=1e-16, err_msg=name)


def test_steps_for_a_whole_slice_are_the_steps_of_its_nodes() -> None:
    tree = _g2(-0.76).tree(TimeGrid.regular(3.0, 8))
    values = np.sin(np.arange(tree.size(5), dtype=np.float64))
    assert tree.stepback(4, values).tolist() == TreeLattice.stepback(tree, 4, values).tolist()
    assert tree.discounts(4).tolist() == [tree.discount(4, j) for j in range(tree.size(4))]
    assert tree.discounts(4).tolist() == TreeLattice2D.discounts(tree, 4).tolist()
