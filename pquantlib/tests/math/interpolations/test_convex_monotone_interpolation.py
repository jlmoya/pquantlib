"""Cross-validate ``ConvexMonotoneInterpolation`` against C++ v1.43.

Reference: ``migration-harness/references/v143/math/interp/cubic.json``,
``convex_monotone`` section — 86 cases: five curve shapes chosen to reach
every arm of the ``SectionHelper`` dispatch, crossed with eight
``(quadraticity, monotonicity, force_positive)`` settings and both values
of the flat-final-period flag, plus the ``ConvexMonotone`` factory defaults
and the five-step ``localInterpolate`` chain that ``LocalBootstrap`` drives.

The curve shapes and what they are for:

``rates``      increasing discrete forwards — the ordinary case.
``humped``     alternating, so ``g_prev`` and ``g_next`` change sign and the
               2/3-helper branches and the ``eta`` clamps are reached.
``near_zero``  averages that dive towards zero, so the force-positive clamp
               zeroes ``f[0]`` and the ``*MinHelper`` split regions engage.
``flat``       constant averages, i.e. the ``|g| < 1e-14`` ``ConstantGradHelper``.
``two_point``  the ``length == 2`` short-circuit.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from pquantlib.exceptions import LibraryException
from pquantlib.math.interpolations.convex_monotone_interpolation import (
    ComboHelper,
    ConstantGradHelper,
    ConvexMonotone,
    ConvexMonotone2Helper,
    ConvexMonotone3Helper,
    ConvexMonotone4Helper,
    ConvexMonotone4MinHelper,
    ConvexMonotoneInterpolation,
    EverywhereConstantHelper,
    QuadraticHelper,
    QuadraticMinHelper,
    SectionHelper,
)
from pquantlib.testing import tolerance
from tests.math.interpolations import _interp_reference as ref

_CASES: list[dict[str, Any]] = ref.load()["convex_monotone"]


def _build(case: dict[str, Any]) -> ConvexMonotoneInterpolation:
    xs, ys = ref.curve(case)
    return ConvexMonotoneInterpolation(
        xs,
        ys,
        quadraticity=float(case["quadraticity"]),
        monotonicity=float(case["monotonicity"]),
        force_positive=bool(case["force_positive"]),
        flat_final_period=bool(case["flat_final_period"]),
    )


_PARAM_CASES = [c for c in _CASES if "quadraticity" in c]


@pytest.mark.parametrize("case", _PARAM_CASES, ids=ref.names(_PARAM_CASES))
def test_convex_monotone_case_matches_cpp(case: dict[str, Any]) -> None:
    """Value and primitive match C++ at TIGHT, in and out of range."""
    f = _build(case)
    for key, evaluate in ref.evaluators(f):
        if key in ("derivative", "second_derivative"):
            continue  # C++ QL_FAILs for both
        for raw_x, raw_expected in zip(case["eval_x"], case[key], strict=True):
            tolerance.tight(evaluate(ref.num(raw_x)), ref.num(raw_expected))


def test_factory_defaults_match_cpp() -> None:
    """``ConvexMonotone()`` is ``quadraticity=0.3, monotonicity=0.7, force_positive``."""
    case = next(
        c for c in _CASES if c["name"] == "ConvexMonotone.factory.defaults"
    )
    xs, ys = ref.curve(case)
    f = ConvexMonotone().interpolate(xs, ys)
    for raw_x, raw_expected in zip(case["eval_x"], case["value"], strict=True):
        tolerance.tight(f(ref.num(raw_x), allow_extrapolation=True), ref.num(raw_expected))
    for raw_x, raw_expected in zip(case["eval_x"], case["primitive"], strict=True):
        tolerance.tight(
            f.primitive(ref.num(raw_x), allow_extrapolation=True), ref.num(raw_expected)
        )


def test_local_interpolate_chain_matches_cpp() -> None:
    """The ``LocalBootstrap`` growth path, step for step.

    Each step reuses the previous interpolation's settled section helpers and
    holds the final period flat until the curve reaches ``final_size``. A port
    that rebuilt every helper from scratch would still agree on the finished
    curve and disagree here — which is the point.
    """
    chain = [c for c in _CASES if str(c["name"]).startswith("ConvexMonotone.localInterpolate")]
    assert chain, "probe emitted no localInterpolate chain"
    factory = ConvexMonotone(0.3, 0.7, True)
    previous: ConvexMonotoneInterpolation | None = None
    for case in chain:
        xs, ys = ref.curve(case)
        current = factory.local_interpolate(
            xs, ys, int(case["localisation"]), previous, int(case["final_size"])
        )
        for raw_x, raw_expected in zip(case["eval_x"], case["value"], strict=True):
            tolerance.tight(
                current(ref.num(raw_x), allow_extrapolation=True), ref.num(raw_expected)
            )
        for raw_x, raw_expected in zip(case["eval_x"], case["primitive"], strict=True):
            tolerance.tight(
                current.primitive(ref.num(raw_x), allow_extrapolation=True),
                ref.num(raw_expected),
            )
        previous = current


# ---------------------------------------------------------------------------
# the dispatch actually reaches every helper
# ---------------------------------------------------------------------------


def _helper_types_reached() -> set[type]:
    found: set[type] = set()
    for case in _PARAM_CASES:
        f = _build(case)
        for helper in f.section_helpers:
            if helper is not None:
                found.add(type(helper))
        f_extrapolation = f._extrapolation_helper  # pyright: ignore[reportPrivateUsage]
        if f_extrapolation is not None:
            found.add(type(f_extrapolation))
    return found


def test_every_section_helper_is_exercised() -> None:
    """The probe's curve/parameter matrix reaches all nine helper shapes.

    Without this the ``*MinHelper`` classes could be present, untested and
    wrong — which is how they came to be missing in the first place: the
    plain quadratic agrees with ``QuadraticMinHelper`` bit for bit whenever
    the split region is inactive, so an ordinary forward curve cannot tell
    them apart.
    """
    reached = _helper_types_reached()
    for helper_type in (
        EverywhereConstantHelper,
        ConstantGradHelper,
        QuadraticHelper,
        QuadraticMinHelper,
        ConvexMonotone2Helper,
        ConvexMonotone3Helper,
        ConvexMonotone4Helper,
        ConvexMonotone4MinHelper,
        ComboHelper,
    ):
        assert helper_type in reached, f"{helper_type.__name__} never selected"


def test_quadratic_min_helper_splits_where_the_quadratic_would_go_negative() -> None:
    """``QuadraticMinHelper`` differs from ``QuadraticHelper`` only in the split.

    Same coefficients, same value, unless the discriminant conditions hold —
    then the min variant returns exactly 0 over the middle band.
    """
    plain = QuadraticHelper(0.0, 1.0, 0.0, 0.0155, 0.001, 0.0)
    minimal = QuadraticMinHelper(0.0, 1.0, 0.0, 0.0155, 0.001, 0.0)
    # x = 0.5 lands inside the flattened band.
    assert minimal.value(0.5) == 0.0
    assert plain.value(0.5) != 0.0
    # Both still hand back the same right-edge forward.
    tolerance.exact(minimal.f_next(), plain.f_next())


def test_convex_monotone4_min_helper_is_the_plain_helper_when_positive() -> None:
    """No split when ``A + f_average > 0`` — the two agree bit for bit."""
    args = (0.0, 1.0, -0.002, 0.003, 0.02, 0.6, 0.0)
    plain = ConvexMonotone4Helper(*args)
    minimal = ConvexMonotone4MinHelper(*args)
    for x in (0.0, 0.25, 0.6, 0.9, 1.0):
        tolerance.exact(minimal.value(x), plain.value(x))
        tolerance.exact(minimal.primitive(x), plain.primitive(x))


# ---------------------------------------------------------------------------
# construction, invariants and the C++ failure modes
# ---------------------------------------------------------------------------


def _xs_ys() -> tuple[np.ndarray, np.ndarray]:
    xs = np.array([0.0, 0.5, 1.0, 2.0, 5.0, 10.0], dtype=np.float64)
    ys = np.array([0.0, 0.018, 0.020, 0.025, 0.028, 0.030], dtype=np.float64)
    return xs, ys


def test_construction_rejects_bad_quadraticity() -> None:
    xs, ys = _xs_ys()
    with pytest.raises(LibraryException, match="Quadraticity"):
        ConvexMonotoneInterpolation(xs, ys, quadraticity=1.5)


def test_construction_rejects_bad_monotonicity() -> None:
    xs, ys = _xs_ys()
    with pytest.raises(LibraryException, match="Monotonicity"):
        ConvexMonotoneInterpolation(xs, ys, monotonicity=-0.1)


def test_construction_rejects_single_pillar() -> None:
    with pytest.raises(LibraryException):
        ConvexMonotoneInterpolation(np.array([0.0]), np.array([1.0]))


def test_too_many_pre_existing_helpers_is_rejected() -> None:
    """# C++ parity: ``QL_REQUIRE`` at convexmonotoneinterpolation.hpp:208-209."""
    xs, ys = _xs_ys()
    helpers: dict[float, SectionHelper] = {
        float(x): EverywhereConstantHelper(0.02, 0.0, 0.0) for x in xs.tolist()
    }
    with pytest.raises(LibraryException, match="Too many existing helpers"):
        ConvexMonotoneInterpolation(xs, ys, pre_existing_helpers=helpers)


def test_derivative_not_implemented() -> None:
    """C++ ``QL_FAIL`` — the derivative is not computed for this interpolation."""
    xs, ys = _xs_ys()
    interp = ConvexMonotoneInterpolation(xs, ys, quadratic_constraint=False)
    with pytest.raises(LibraryException, match=r"^Convex-monotone spline derivative not implemented$"):
        interp.derivative(1.5)


def test_second_derivative_not_implemented() -> None:
    xs, ys = _xs_ys()
    interp = ConvexMonotoneInterpolation(xs, ys, quadratic_constraint=False)
    with pytest.raises(LibraryException, match=r"^Convex-monotone spline second derivative not implemented$"):
        interp.second_derivative(1.5)


def test_returns_non_negative_when_force_positive() -> None:
    """``force_positive`` keeps the curve off the negative side."""
    xs, ys = _xs_ys()
    interp = ConvexMonotoneInterpolation(
        xs, ys, quadratic_constraint=False, force_positive=True
    )
    for x_val in np.linspace(0.1, float(xs[-1]), 50):
        x = float(x_val)
        assert interp(x) >= -1e-12, f"f({x}) = {interp(x)} < 0"


def test_extrapolation_returns_constant_beyond_last_pillar() -> None:
    """# C++ parity: the extrapolation helper is an ``EverywhereConstantHelper``."""
    xs, ys = _xs_ys()
    interp = ConvexMonotoneInterpolation(xs, ys, quadratic_constraint=False)
    interp.enable_extrapolation(True)
    tolerance.exact(interp(float(xs[-1]) + 5.0), interp(float(xs[-1])))


def test_constant_input_yields_constant_output() -> None:
    """Constant averages collapse to ``ConstantGradHelper`` everywhere."""
    xs = np.array([0.0, 1.0, 2.0, 5.0, 10.0], dtype=np.float64)
    ys = np.array([0.03, 0.03, 0.03, 0.03, 0.03], dtype=np.float64)
    interp = ConvexMonotoneInterpolation(
        xs, ys, quadratic_constraint=False, force_positive=False
    )
    for x in (0.5, 1.5, 3.0, 7.0, 9.5):
        tolerance.tight(interp(x), 0.03)


def test_quadratic_constraint_flag_selects_the_cpp_factory_defaults() -> None:
    xs, ys = _xs_ys()
    interp = ConvexMonotoneInterpolation(xs, ys, quadratic_constraint=True)
    assert interp.quadraticity == 0.3
    assert interp.monotonicity == 0.7
    other = ConvexMonotoneInterpolation(xs, ys, quadratic_constraint=False)
    assert other.quadraticity == 0.0
    assert other.monotonicity == 1.0


def test_two_point_construction_constant_helper() -> None:
    """# C++ parity: the single-period ``EverywhereConstantHelper`` short-circuit."""
    xs = np.array([0.0, 1.0], dtype=np.float64)
    ys = np.array([0.0, 0.02], dtype=np.float64)
    interp = ConvexMonotoneInterpolation(
        xs, ys, quadratic_constraint=False, force_positive=True
    )
    # y[0] is ignored; the single period takes y[1] as its constant.
    tolerance.exact(interp(0.5), 0.02)
    tolerance.exact(interp(1.0), 0.02)


def test_convex_monotone_traits_match_cpp() -> None:
    doc = ref.load()
    traits = doc["traits"]["ConvexMonotone"]
    assert ConvexMonotone.global_ is bool(traits["global"])
    assert ConvexMonotone.required_points == int(traits["required_points"])
    assert ConvexMonotone.data_size_adjustment == int(
        doc["convex_monotone_data_size_adjustment"]
    )
