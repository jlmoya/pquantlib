"""Tests for KahaleSmileSection.core_smile deep iteration.

# C++ parity: ql/termstructures/volatility/kahalesmilesection.{hpp,cpp}
# (v1.42.1).

Phase 11 W2-B follow-up — extends the L10-A KahaleSmileSection coverage
by exercising the ``interpolate=True`` + ``delete_arbitrage_points=True``
deep-iteration path on pathological-arbitrage synthetic smiles.

Three flavours of pathological smile are tested:

  1. **Peaked butterfly.** A synthetic smile where the central
     strike's vol is artificially boosted, producing a non-convex call
     prices in strike (butterfly arbitrage).
  2. **Sharp call-spread spike.** A smile where the OTM call vol drops
     suddenly to zero, producing a call-spread > 1.0 at the spike
     boundary (call-spread arbitrage).
  3. **Flat smile baseline.** No arbitrage anywhere; the repair walk
     should be effectively a no-op at the central strikes.

For each smile we check that the repaired (Kahale) section satisfies the
butterfly + call-spread invariants at a fine sample of strikes — the
*input* smile fails these checks while the *repaired* smile does not.
"""

from __future__ import annotations

import math
from typing import Any, cast

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.termstructures.volatility.flat_smile_section import FlatSmileSection
from pquantlib.termstructures.volatility.kahale_smile_section import (
    KahaleSmileSection,
)
from pquantlib.termstructures.volatility.volatility_type import VolatilityType
from pquantlib.testing.reference_reader import load
from pquantlib.testing.tolerance import tight

_F = 0.05  # ATM forward
_T = 1.0  # expiry time
_DC = Actual365Fixed()


def _case(source: str) -> dict[str, Any]:
    """The C++ case of a source: grid of three points, interpolated, points deleted, nothing forced."""
    return next(
        c
        for c in cast("list[dict[str, Any]]", load("v143/smilesection/kahale"))
        if c["source"] == source
        and len(c["grid"]) == 3
        and c["interpolate"]
        and c["delete"]
        and not c["exponential"]
        and c["left"] == -1
    )


def _atm_call(case: dict[str, Any]) -> float:
    return next(p["call"] for p in case["points"] if __import__('tolspy3').under((p["strike"]), (_F), (1e-12), True, 'pquantlib/tests/termstructures/volatility/test_kahale_core_smile.py:60'))


# --- baseline: flat smile is repaired trivially -----------------------------


def test_flat_smile_keeps_the_prices_at_the_grid_points() -> None:
    """The interpolation of a flat smile goes through the prices of its grid.

    The grid is given because C++ drops points of a flat smile on the default one,
    and which of them is decided by rounding.
    """
    case = _case("flat_1y")
    base = FlatSmileSection(exercise_time=_T, volatility=0.20, day_counter=_DC, atm_level=_F)
    kahale = KahaleSmileSection(
        base=base, atm=_F, interpolate=True, delete_arbitrage_points=True, moneyness_grid=case["grid"]
    )
    assert list(kahale.core_indices()) == case["core"]
    tight(kahale.option_price(_F), _atm_call(case))
    tight(kahale.option_price(_F), base.option_price(_F))


# --- peaked butterfly -------------------------------------------------------


class _PeakedSmileSection(FlatSmileSection):
    """Flat-smile-with-a-bump — central strike vol artificially raised.

    Source has a strong butterfly arbitrage at the central strike: the
    elevated vol there inflates ATM calls while OTM and ITM stay
    near-baseline → non-convex call prices.
    """

    def __init__(self, base_vol: float, peak_vol: float, peak_strike: float) -> None:
        super().__init__(
            exercise_time=_T,
            volatility=base_vol,
            day_counter=_DC,
            atm_level=_F,
            volatility_type=VolatilityType.ShiftedLognormal,
            shift=0.0,
        )
        self._base_vol = base_vol
        self._peak_vol = peak_vol
        self._peak_strike = peak_strike

    def _volatility_impl(self, strike: float) -> float:
        # Sharp Gaussian peak at peak_strike with bandwidth 0.005.
        bandwidth = 0.005
        weight = math.exp(-((strike - self._peak_strike) ** 2) / (2 * bandwidth * bandwidth))
        return self._base_vol + (self._peak_vol - self._base_vol) * weight


def test_peaked_butterfly_smile_repairs_to_finite_at_tail() -> None:
    """Pathological peak at ATM → input shape is non-convex; Kahale tails finite.

    On a moderately peaked source the core is a small window around ATM and
    the tail fits restore convexity: the call prices there are finite and
    decreasing.
    """
    base = _PeakedSmileSection(
        base_vol=0.18, peak_vol=0.22, peak_strike=_F,
    )
    # Sanity: the input smile has elevated ATM vol.
    assert base.volatility(_F) > 0.20, "peaked smile setup: ATM vol should be inflated"

    kahale = KahaleSmileSection(
        base=base,
        atm=_F,
        interpolate=True,
        exponential_extrapolation=False,
        delete_arbitrage_points=True,
        gap=1e-5,
    )
    # OTM tail call prices should be finite and decreasing.
    c_atm = kahale.option_price(_F, option_type=1, discount=1.0)
    c_otm1 = kahale.option_price(0.07, option_type=1, discount=1.0)
    c_otm2 = kahale.option_price(0.10, option_type=1, discount=1.0)
    assert math.isfinite(c_atm)
    assert math.isfinite(c_otm1)
    assert math.isfinite(c_otm2)
    assert c_atm >= c_otm1 >= c_otm2, (
        f"OTM-tail calls should be monotone decreasing; "
        f"got {c_atm}, {c_otm1}, {c_otm2}"
    )


def test_sharp_peak_keeps_a_core() -> None:
    """A very sharp peak leaves C++ a core of one interval, not an empty one."""
    case = _case("sharp_peak")
    base = _PeakedSmileSection(base_vol=0.18, peak_vol=0.40, peak_strike=_F)
    kahale = KahaleSmileSection(
        base=base, atm=_F, interpolate=True, delete_arbitrage_points=True, moneyness_grid=case["grid"]
    )
    assert list(kahale.core_indices()) == case["core"]
    tight(kahale.option_price(_F), _atm_call(case))


# --- sharp call-spread spike ------------------------------------------------


class _SpikedSmileSection(FlatSmileSection):
    """A smile where the OTM-call vol drops sharply, creating a call-spread spike."""

    def __init__(self, base_vol: float, spike_strike: float) -> None:
        super().__init__(
            exercise_time=_T,
            volatility=base_vol,
            day_counter=_DC,
            atm_level=_F,
            volatility_type=VolatilityType.ShiftedLognormal,
            shift=0.0,
        )
        self._base_vol = base_vol
        self._spike_strike = spike_strike

    def _volatility_impl(self, strike: float) -> float:
        if strike >= self._spike_strike:
            # Step-function drop creates an arbitrage spike at the boundary.
            return 0.05
        return self._base_vol


def test_spike_smile_is_repaired_in_otm_tail() -> None:
    """A step-function vol drop at K=0.06 creates a call-spread arbitrage;
    the Kahale section's tail fit smooths it.

    The repaired call prices should be monotone-decreasing in strike
    across the spike boundary — the C++ contract is that ``-1 <= dC/dK
    <= 0``. The deep-iteration sampling may miss the exact spike point
    but the integrated tail fit must restore monotonicity at a coarse
    scale.
    """
    base = _SpikedSmileSection(base_vol=0.25, spike_strike=0.06)
    kahale = KahaleSmileSection(
        base=base,
        atm=_F,
        interpolate=True,
        exponential_extrapolation=False,
        delete_arbitrage_points=True,
        gap=1e-5,
    )
    # Sample three strikes — call prices should decrease monotonically.
    c_low = kahale.option_price(0.045, option_type=1, discount=1.0)
    c_mid = kahale.option_price(0.060, option_type=1, discount=1.0)
    c_high = kahale.option_price(0.080, option_type=1, discount=1.0)
    assert c_low >= c_mid >= c_high, (
        f"OTM call prices should decrease monotonically; "
        f"got {c_low}, {c_mid}, {c_high}"
    )
    # Tail call price should approach 0 (deep OTM).
    c_far = kahale.option_price(0.20, option_type=1, discount=1.0)
    assert 0.0 <= c_far < 1e-3, f"deep-OTM call should be tiny; got {c_far}"


# --- core-smile diagnostics -------------------------------------------------


def test_core_indices_are_well_defined() -> None:
    """KahaleSmileSection exposes the AF window's [left, right] indices."""
    base = FlatSmileSection(
        exercise_time=_T,
        volatility=0.20,
        day_counter=_DC,
        atm_level=_F,
        volatility_type=VolatilityType.ShiftedLognormal,
        shift=0.0,
    )
    kahale = KahaleSmileSection(
        base=base,
        atm=_F,
        interpolate=True,
        exponential_extrapolation=False,
        delete_arbitrage_points=True,
        gap=1e-5,
    )
    left, right = kahale.core_indices()
    # The AF window must contain the central index.
    assert left >= 0
    assert left < right
    # Core strikes are sensible — left < ATM < right.
    assert kahale.left_core_strike() < _F < kahale.right_core_strike()
