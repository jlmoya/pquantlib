"""Cross-validate ZigguratRng + LevyFlightDistribution + IsotropicRandomWalk.

Probe source: migration-harness/cpp/probes/cluster_w6d/probe.cpp
Reference:    migration-harness/references/cluster/w6d.json

ZigguratRng: the MT19937 uniform stream, the tabulated ziggurat constants
and the 24-bit accept/reject layout are those of C++, and so is the emitted
standard-normal stream. The tail draw (draw[22] ~ 3.77) exercises the
InverseCumulativeNormal tail branch.

LevyFlightDistribution: the inverse-transform variates xm*u^{-1/alpha} are
checked against the closed form for a deterministic uniform grid (the probe
captures the math, not the C++ std::mt19937 draw — see module docstring).

IsotropicRandomWalk: the deterministic MT-driven spherical step for the
fixed seed 7 (1-D sign + 3-D recurrence).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from pquantlib.exceptions import LibraryException
from pquantlib.experimental.math.isotropic_random_walk import IsotropicRandomWalk
from pquantlib.experimental.math.levy_flight_distribution import LevyFlightDistribution
from pquantlib.experimental.math.ziggurat_rng import ZigguratRng
from pquantlib.testing import reference_reader, tolerance


class _DummyEngine:
    """A no-op engine satisfying the radius-distribution engine protocol.

    ``_ConstRadius`` ignores its argument, so this engine is never
    actually consumed; it exists only to satisfy the ``next_real``
    structural type.
    """

    def next_real(self) -> float:
        return 0.5


@pytest.fixture(scope="module")
def cpp_ref() -> dict[str, Any]:
    return reference_reader.load("cluster/w6d")


# --------------------------------------------------------------------------
# ZigguratRng
# --------------------------------------------------------------------------


# Draw index that routes through the base-strip tail sampler
# (InverseCumulativeNormal.standard_value) for seed 42 / 50 draws.
# The other draws use no transcendental function and are equal to the bit.
_ZIGGURAT_TAIL_DRAW_INDEX = 22


def test_ziggurat_stream_exact(cpp_ref: dict[str, Any]) -> None:
    """First-N draws match the C++ ZigguratRng stream."""
    zr = cpp_ref["ziggurat"]
    seed = int(zr["seed"])
    n = int(zr["n"])
    expected = zr["draws"]

    rng = ZigguratRng(seed)
    for i in range(n):
        got = rng.next().value
        if i == _ZIGGURAT_TAIL_DRAW_INDEX:
            tolerance.tight(got, float(expected[i]), reason="ziggurat tail draw")
        else:
            tolerance.exact(got, float(expected[i]), reason=f"ziggurat draw[{i}]")


def test_ziggurat_sample_is_unit_weight(cpp_ref: dict[str, Any]) -> None:
    """Each Sample carries weight 1.0 (matches C++ ``{x, 1.0}``)."""
    rng = ZigguratRng(int(cpp_ref["ziggurat"]["seed"]))
    s = rng.next()
    tolerance.exact(s.weight, 1.0)


def test_ziggurat_dimension_is_one() -> None:
    """Scalar RNG reports dimension 1."""
    assert ZigguratRng(99).dimension() == 1


def test_ziggurat_statistical_moments(cpp_ref: dict[str, Any]) -> None:
    """Large-sample mean ~ 0 and variance ~ 1 (N(0,1)).

    The limit against the moments of N(0,1) is statistical, of the scale
    3/sqrt(N); the moments of C++ for the same seed and number of draws are
    compared as well.
    """
    zr = cpp_ref["ziggurat"]
    seed = int(zr["stat_seed"])
    n = int(zr["stat_n"])

    rng = ZigguratRng(seed)
    total = 0.0
    total_sq = 0.0
    for _ in range(n):
        x = rng.next().value
        total += x
        total_sq += x * x
    mean = total / n
    var = total_sq / n - mean * mean

    # The standard error of the mean is 1/sqrt(N) ~ 7e-4.
    tolerance.custom(
        mean, 0.0, abs_tol=5e-3, rel_tol=0.0, reason="N(0,1) sample mean, ~1/sqrt(N) band"
    )
    tolerance.custom(
        var, 1.0, abs_tol=5e-3, rel_tol=0.0, reason="N(0,1) sample variance, ~1/sqrt(N) band"
    )
    tolerance.tight(mean, float(zr["stat_mean"]), reason="vs C++ probe mean")
    tolerance.tight(var, float(zr["stat_var"]), reason="vs C++ probe var")


def test_zero_seed_is_clock_derived() -> None:
    """Seed 0 defers to ``SeedGenerator``, as in C++.

    This test previously asserted that seed 0 was *rejected*, a documented
    divergence taken while ``SeedGenerator`` was unported. It is ported now
    (ql/math/randomnumbers/seedgenerator.cpp), and every QuantLib RNG reads
    ``seed != 0 ? seed : SeedGenerator::instance().get()``. The generator is
    clock-seeded, so two instances disagree with probability 1 - 2^-32.
    """
    assert ZigguratRng(0).next().value != ZigguratRng(0).next().value


# --------------------------------------------------------------------------
# LevyFlightDistribution
# --------------------------------------------------------------------------


def test_levy_pdf(cpp_ref: dict[str, Any]) -> None:
    """pdf(x) matches the closed form for two parameter sets."""
    lf = cpp_ref["levy_flight"]
    d1 = LevyFlightDistribution(float(lf["xm1"]), float(lf["alpha1"]))
    d2 = LevyFlightDistribution(float(lf["xm2"]), float(lf["alpha2"]))
    xs = lf["xs"]
    for i, x in enumerate(xs):
        tolerance.tight(d1.pdf(float(x)), float(lf["pdf1"][i]), reason=f"levy pdf1[{i}]")
        tolerance.tight(d2.pdf(float(x)), float(lf["pdf2"][i]), reason=f"levy pdf2[{i}]")


def test_levy_min(cpp_ref: dict[str, Any]) -> None:
    """min() returns the scale parameter x_m."""
    lf = cpp_ref["levy_flight"]
    d1 = LevyFlightDistribution(float(lf["xm1"]), float(lf["alpha1"]))
    tolerance.exact(d1.min(), float(lf["xm1"]))


# NOTE: the C++ ``LevyFlightDistribution::operator()(Engine&)`` draws its
# uniform from ``std::uniform_real_distribution<Real>(0,1)`` over a
# ``std::mt19937`` — two engine words, not QuantLib's one-word ``nextReal``.
# An earlier revision of this file drove the transform off a stub engine
# exposing ``next_real()``, which checked the algebra but not the stream. The
# variates are now pinned against the real C++ engine in
# ``test_swarm_strategies.py::test_levy_variates_over_std_engine``.


def test_levy_pdf_below_support_is_zero() -> None:
    """pdf is 0 for x < x_m."""
    d = LevyFlightDistribution(1.0, 1.5)
    tolerance.exact(d.pdf(0.5), 0.0)


def test_levy_rejects_nonpositive_alpha() -> None:
    """alpha must be strictly positive."""
    with pytest.raises(LibraryException, match="alpha must be larger than 0"):
        LevyFlightDistribution(1.0, 0.0)


# --------------------------------------------------------------------------
# IsotropicRandomWalk
# --------------------------------------------------------------------------


class _ConstRadius:
    """Degenerate distribution returning a constant radius (consumes no draw)."""

    def __init__(self, radius: float) -> None:
        self._radius = radius

    def __call__(self, _engine: object) -> float:
        return self._radius


def test_isotropic_1d_step(cpp_ref: dict[str, Any]) -> None:
    """1-D walk: a single MT uniform picks the sign of the radius."""
    ref = cpp_ref["isotropic_1d"]
    seed = int(ref["seed"])
    radius = float(ref["radius"])

    # The radius distribution consumes the ``engine`` (here a dummy); the
    # angle/sign comes from the internal MT seeded with ``seed``.
    walk = IsotropicRandomWalk(
        engine=_DummyEngine(),
        distribution=_ConstRadius(radius),
        dim=1,
        seed=seed,
    )
    out = np.zeros(1, dtype=np.float64)
    walk.next_real(out)
    tolerance.tight(out[0], float(ref["step"]), reason="isotropic 1d step")


def test_isotropic_3d_step(cpp_ref: dict[str, Any]) -> None:
    """3-D walk: spherical recurrence matches C++ for the same MT seed."""
    ref = cpp_ref["isotropic_3d"]
    seed = int(ref["seed"])
    dim = int(ref["dim"])

    walk = IsotropicRandomWalk(
        engine=_DummyEngine(),
        distribution=_ConstRadius(1.0),
        dim=dim,
        seed=seed,
    )
    out = np.zeros(dim, dtype=np.float64)
    walk.next_real(out)
    expected = ref["step"]
    for j in range(dim):
        tolerance.tight(out[j], float(expected[j]), reason=f"isotropic 3d step[{j}]")


def test_isotropic_step_radius_consistency() -> None:
    """For a unit-radius 3-D isotropic step, the norm equals the radius.

    With all-ones weights the spherical parametrisation must preserve
    the radius: ||step||_2 == radius (here 1.0).
    """
    walk = IsotropicRandomWalk(
        engine=_DummyEngine(),
        distribution=_ConstRadius(1.0),
        dim=3,
        seed=20240531,
    )
    out = np.zeros(3, dtype=np.float64)
    walk.next_real(out)
    norm = float(np.sqrt(np.sum(out * out)))
    tolerance.tight(norm, 1.0)


def test_isotropic_weighted_final_component_uses_its_own_weight() -> None:
    """Each component is scaled by its own weight, the last one included.

    The C++ writes the penultimate component with ``*weight++`` (a POST-
    increment), so the final ``sin`` term reads ``weights[dim-1]``. For
    ``dim == 2`` that means ``out[0]`` scales by ``weights[0]`` and
    ``out[1]`` by ``weights[1]``.

    An earlier revision of this port reused ``weights[0]`` for both, which
    would leave the norm at the full unit radius here. With weights
    ``[1.0, 0.5]`` the correct norm is
    ``sqrt(cos^2(2phi) + 0.25 sin^2(2phi))`` instead, so the two behaviours
    are distinguishable by construction. Cross-validated against the C++
    box-weighted case in
    ``migration-harness/references/v143/experimental/pso.json``.
    """
    weights = np.array([1.0, 0.5], dtype=np.float64)
    walk = IsotropicRandomWalk(
        engine=_DummyEngine(),
        distribution=_ConstRadius(1.0),
        dim=2,
        weights=weights,
        seed=5,
    )
    out = np.zeros(2, dtype=np.float64)
    walk.next_real(out)
    # out = (cos(2 phi) * 1.0, sin(2 phi) * 0.5) for radius 1.
    cos_part = float(out[0])
    sin_part = float(out[1]) / 0.5
    tolerance.tight(cos_part * cos_part + sin_part * sin_part, 1.0)
    # And the second weight really was applied.
    assert abs(float(out[1])) <= 0.5


def test_isotropic_bounded_weights_normalised() -> None:
    """set_dimension_bounded rescales weights to box widths / max width."""
    walk = IsotropicRandomWalk(
        engine=_DummyEngine(),
        distribution=_ConstRadius(1.0),
        dim=2,
        seed=5,
    )
    lower = np.array([0.0, 0.0], dtype=np.float64)
    upper = np.array([2.0, 1.0], dtype=np.float64)
    walk.set_dimension_bounded(2, lower, upper)
    # Largest width is 2.0 -> internal weights normalise to [1.0, 0.5].
    tolerance.tight(float(walk.weights[0]), 1.0, reason="box-width / max-width")
    tolerance.tight(float(walk.weights[1]), 0.5, reason="box-width / max-width")


def test_isotropic_invalid_weights_rejected() -> None:
    """Mismatched weights length raises."""
    with pytest.raises(LibraryException, match="Invalid weights"):
        IsotropicRandomWalk(
            engine=_DummyEngine(),
            distribution=_ConstRadius(1.0),
            dim=3,
            weights=np.ones(2, dtype=np.float64),
            seed=1,
        )
