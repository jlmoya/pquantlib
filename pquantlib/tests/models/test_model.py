"""Model abstract bases — behavioral tests, and calibrations against C++ v1.43.

Reference for ``calibrate()``:
``migration-harness/references/v143/models/calibration.json``, produced by
``migration-harness/cpp/probes/v143_models_calibration/probe.cpp``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, override

import numpy as np
import pytest

from pquantlib.exceptions import LibraryException
from pquantlib.math.optimization.constraint import BoundaryConstraint, NoConstraint
from pquantlib.math.optimization.end_criteria import EndCriteria
from pquantlib.math.optimization.levenberg_marquardt import LevenbergMarquardt
from pquantlib.models.model import (
    CalibratedModel,
    Model,
    TermStructureConsistentModel,
)
from pquantlib.models.parameter import ConstantParameter, PiecewiseConstantParameter
from pquantlib.models.shortrate.onefactor.vasicek import Vasicek
from pquantlib.testing import reference_reader, tolerance

_CPP: dict[str, Any] = reference_reader.load("v143/models/calibration")

# ---------------------------------------------------------------------
# Minimal toy model + helper for orchestration tests (CalibrationHelper-
# like duck type; the real ``CalibrationHelper`` ABC lands in Stage 4).
# ---------------------------------------------------------------------


class _ToyHelper:
    """Target for the sum of the model's parameters; duck-types ``calibration_error()``."""

    def __init__(self, model: _ToyModel, market_value: float) -> None:
        self._model: _ToyModel = model
        self._market: float = market_value

    def calibration_error(self) -> float:
        return self._market - self._model.sum_()


class _ToyModel(CalibratedModel):
    """Constant parameters whose sum is calibrated.

    The least-squares minimum is the (weighted) mean of the targets.
    """

    def __init__(self, start: Sequence[float] = (0.0,)) -> None:
        super().__init__(len(start))
        for i, value in enumerate(start):
            self.arguments[i] = ConstantParameter(value, NoConstraint())

    def sum_(self) -> float:
        total = 0.0
        for argument in self.arguments:
            total += argument(0.0)
        return total


class _BondHelper:
    """Relative error of the model's zero bond price."""

    def __init__(self, model: Vasicek, maturity: float, price: float) -> None:
        self._model: Vasicek = model
        self._maturity: float = maturity
        self._price: float = price

    def calibration_error(self) -> float:
        return self._model.discount_bond_scalar(0.0, self._maturity, self._model.r0()) / self._price - 1.0


class _TwoArgModel(CalibratedModel):
    """Two-argument model — Constant + PiecewiseConstant, used as a fixture."""

    def __init__(self) -> None:
        super().__init__(2)
        self.arguments[0] = ConstantParameter(0.1, NoConstraint())
        self.arguments[1] = PiecewiseConstantParameter([1.0, 2.0])
        self.arguments[1].set_param(0, 0.2)
        self.arguments[1].set_param(1, 0.3)
        self.arguments[1].set_param(2, 0.4)


class _TwoArgZeroModel(CalibratedModel):
    """Two-argument model with both arguments zero-initialized."""

    def __init__(self) -> None:
        super().__init__(2)
        self.arguments[0] = ConstantParameter(0.0, NoConstraint())
        self.arguments[1] = PiecewiseConstantParameter([1.0])


# ---------------------------------------------------------------------
# CalibratedModel
# ---------------------------------------------------------------------


def test_calibrated_model_params_flatten() -> None:
    m = _TwoArgModel()
    p = m.params()
    assert p.shape == (4,)
    tolerance.tight(float(p[0]), 0.1)
    tolerance.tight(float(p[1]), 0.2)
    tolerance.tight(float(p[2]), 0.3)
    tolerance.tight(float(p[3]), 0.4)


def test_calibrated_model_set_params_round_trip() -> None:
    m = _TwoArgZeroModel()
    new_params = np.array([0.5, 0.6, 0.7], dtype=np.float64)
    m.set_params(new_params)
    out = m.params()
    tolerance.exact(float(out[0]), 0.5)
    tolerance.exact(float(out[1]), 0.6)
    tolerance.exact(float(out[2]), 0.7)


def test_calibrated_model_set_params_size_mismatch_raises() -> None:
    m = _ToyModel()
    with pytest.raises(LibraryException, match="too big"):
        m.set_params(np.array([0.1, 0.2], dtype=np.float64))


def _check_calibration(
    model: CalibratedModel,
    helpers: Sequence[_ToyHelper] | Sequence[_BondHelper],
    case: dict[str, Any],
) -> None:
    assert int(model.end_criteria) == case["end_criteria"]
    assert model.function_evaluation == case["function_evaluation"]
    for got, expected in [
        *zip(model.params(), case["params"], strict=True),
        *zip(model.problem_values, case["problem_values"], strict=True),
    ]:
        tolerance.tight(float(got), expected)
    tolerance.tight(model.value(model.params(), helpers), case["value"])


@pytest.mark.parametrize("case", _CPP["toy"], ids=lambda c: c["name"])
def test_calibrate_toy_model(case: dict[str, Any]) -> None:
    model = _ToyModel(case["start"])
    helpers = [_ToyHelper(model, target) for target in case["targets"]]
    model.calibrate(
        helpers,
        LevenbergMarquardt(),
        EndCriteria(1000, 100, 1e-12, 1e-12, 1e-12),
        constraint=None if case["upper"] is None else BoundaryConstraint(-1.0, case["upper"]),
        weights=case["weights"],
        fix_parameters=[bool(f) for f in case["fixed"]],
    )
    _check_calibration(model, helpers, case)


@pytest.mark.parametrize("case", _CPP["vasicek"], ids=lambda c: c["name"])
def test_calibrate_vasicek(case: dict[str, Any]) -> None:
    model = Vasicek(case["r0"], *case["start"])
    helpers = [_BondHelper(model, t, p) for t, p in zip(case["maturities"], case["prices"], strict=True)]
    tolerance.tight(model.value(model.params(), helpers), case["start_value"])
    model.calibrate(
        helpers,
        LevenbergMarquardt(),
        EndCriteria(1000, 500, 1e-8, 1e-8, 1e-8),
        weights=case["weights"],
        fix_parameters=[bool(f) for f in case["fixed"]],
    )
    _check_calibration(model, helpers, case)


def test_calibrate_no_instruments_raises() -> None:
    m = _ToyModel()
    method = LevenbergMarquardt()
    ec = EndCriteria(1000, 100, 1e-12, 1e-12, 1e-12)
    with pytest.raises(LibraryException, match="no instruments"):
        m.calibrate([], method, ec)


def test_calibrate_weights_mismatch_raises() -> None:
    m = _ToyModel()
    helpers = [_ToyHelper(m, 0.10), _ToyHelper(m, 0.20)]
    method = LevenbergMarquardt()
    ec = EndCriteria(1000, 100, 1e-12, 1e-12, 1e-12)
    with pytest.raises(LibraryException, match=r"mismatch.*weights"):
        m.calibrate(helpers, method, ec, weights=[1.0, 2.0, 3.0])


# ---------------------------------------------------------------------
# TermStructureConsistentModel
# ---------------------------------------------------------------------


def test_term_structure_consistent_model_holds_curve() -> None:
    class _DummyCurve:
        pass

    curve = _DummyCurve()
    m = TermStructureConsistentModel(curve)  # type: ignore[arg-type]
    assert m.term_structure is curve


# ---------------------------------------------------------------------
# Model abstract base
# ---------------------------------------------------------------------


def test_model_is_abstract() -> None:
    with pytest.raises(TypeError, match="Can't instantiate"):
        Model()  # type: ignore[abstract]


def test_calibrated_model_implements_model() -> None:
    m = _ToyModel()
    assert isinstance(m, Model)


def test_calibrated_model_update_notifies_observers() -> None:
    calls: list[int] = []

    class _Observer:
        def update(self) -> None:
            calls.append(1)

    obs = _Observer()
    m = _ToyModel()
    m.register_with(obs)
    m.update()
    assert len(calls) == 1


def test_generate_arguments_is_default_noop() -> None:
    class _CustomModel(CalibratedModel):
        def __init__(self) -> None:
            super().__init__(1)
            self.arguments[0] = ConstantParameter(0.0, NoConstraint())
            self.generate_args_called = 0

        @override
        def generate_arguments(self) -> None:
            self.generate_args_called += 1

    m = _CustomModel()
    m.update()
    assert m.generate_args_called == 1


def test_calibrated_model_value_is_the_root_of_the_sum_of_squares() -> None:
    m = _ToyModel([0.20])
    helpers = [_ToyHelper(m, 0.10), _ToyHelper(m, 0.20), _ToyHelper(m, 0.30)]
    # At 0.20 the residuals are [-0.10, 0.00, 0.10].
    v = m.value(np.array([0.20], dtype=np.float64), helpers)
    tolerance.tight(v, float(np.sqrt(0.02)))
