"""KahaleSmileSection against C++, over sources with and without arbitrage.

Reference: migration-harness/references/v143/smilesection/kahale.json
"""

from __future__ import annotations

import math
from typing import Any, cast

import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.math.interpolations.linear import LinearInterpolation
from pquantlib.termstructures.volatility.flat_smile_section import FlatSmileSection
from pquantlib.termstructures.volatility.interpolated_smile_section import InterpolatedSmileSection
from pquantlib.termstructures.volatility.kahale_smile_section import KahaleSmileSection
from pquantlib.termstructures.volatility.sabr_smile_section import SabrSmileSection
from pquantlib.termstructures.volatility.smile_section import SmileSection
from pquantlib.testing.reference_reader import load
from pquantlib.testing.tolerance import custom, tight

_CASES = cast("list[dict[str, Any]]", load("v143/smilesection/kahale"))
_T = 2.0
_F = 0.05
_STRIKES = [0.005, 0.015, 0.025, 0.035, 0.045, 0.05, 0.055, 0.07, 0.09, 0.12, 0.20]
_VOLS = [0.60, 0.45, 0.36, 0.30, 0.26, 0.25, 0.225, 0.26, 0.28, 0.20, 0.45]


class _BrokenSmileSection(FlatSmileSection):
    """A flat section with a peak of the volatility, or with a drop from a strike on."""

    def __init__(self, vol: float, other: float, strike: float, peak: bool) -> None:
        super().__init__(exercise_time=1.0, volatility=vol, day_counter=Actual365Fixed(), atm_level=_F)
        self._vol, self._other, self._strike, self._peak = vol, other, strike, peak

    def _volatility_impl(self, strike: float) -> float:
        if self._peak:
            d = strike - self._strike
            return self._vol + (self._other - self._vol) * math.exp(-d * d / (2 * 0.005 * 0.005))
        return self._other if strike >= self._strike else self._vol


def _source(name: str) -> SmileSection:
    if name == "flat":
        return FlatSmileSection(exercise_time=_T, volatility=0.20, day_counter=Actual365Fixed(), atm_level=_F)
    if name == "flat_1y":
        return FlatSmileSection(exercise_time=1.0, volatility=0.20, day_counter=Actual365Fixed(), atm_level=_F)
    if name == "peak":
        return _BrokenSmileSection(0.18, 0.22, _F, peak=True)
    if name == "sharp_peak":
        return _BrokenSmileSection(0.18, 0.40, _F, peak=True)
    if name == "drop":
        return _BrokenSmileSection(0.25, 0.05, 0.06, peak=False)
    if name == "sabr":
        return SabrSmileSection(forward=_F, sabr_params=(0.04, 0.5, 0.4, -0.1), exercise_time=_T)
    if name == "sabr_wild":
        return SabrSmileSection(forward=_F, sabr_params=(0.15, 0.8, 0.9, -0.4), exercise_time=_T)
    if name == "shifted":
        return SabrSmileSection(forward=0.01, sabr_params=(0.03, 0.5, 0.4, -0.2), exercise_time=_T, shift=0.03)
    # C++ takes the standard deviations at the strikes and divides them by the square root of the time
    vols = [v * math.sqrt(_T) / math.sqrt(_T) for v in _VOLS]
    return InterpolatedSmileSection(
        strikes=_STRIKES, volatilities=vols, atm_level=_F, exercise_time=_T, interpolator=LinearInterpolation
    )


@pytest.mark.parametrize("source", sorted({c["source"] for c in _CASES}))
def test_kahale(source: str) -> None:
    for c in _CASES:
        # C++ decides some cores by rounding: there the last bit of the forward gives another core
        if c["source"] != source or not c["stable"]:
            continue
        name = str({k: v for k, v in c.items() if k != "points"})

        def build(c: dict[str, Any] = c) -> KahaleSmileSection:
            return KahaleSmileSection(
                base=_source(source),
                atm=_F if source == "flat" else None,
                interpolate=c["interpolate"],
                exponential_extrapolation=c["exponential"],
                delete_arbitrage_points=c["delete"],
                moneyness_grid=c["grid"],
                forced_left_index=c["left"],
                forced_right_index=c["right"],
            )

        if "error" in c:
            with pytest.raises(LibraryException) as e:
                build()
            assert str(e.value) == c["error"], name
            continue
        k = build()
        assert list(k.core_indices()) == c["core"], name
        tight(k.left_core_strike(), c["core_strikes"][0], reason=name)
        tight(k.right_core_strike(), c["core_strikes"][1], reason=name)
        tight(k.atm_level(), c["atm"], reason=name)
        tight(k.min_strike(), c["min_strike"], reason=name)
        for p in c["points"]:
            strike = p["strike"]
            where = f"{name} at {strike}"
            tight(k.option_price(strike, 1), p["call"], reason=where)
            tight(k.option_price(strike, -1, 0.9), p["put"], reason=where)
            # The implied volatility of a tiny price is ill conditioned: when the parameters of the source change in
            # their last bits, C++ moves it by 2.5e-12 at a price of 1.4e-7, 1.8e-11 at 5e-9 and 5.3e-10 further out.
            price = min(p["call"], p["put"])
            near = min(6e-10, max(1e-12, 4e-19 / price)) if price > 0.0 else 6e-10
            custom(k.volatility(strike), p["vol"], abs_tol=1e-14, rel_tol=near, reason=where)
            # Differences of prices over 1e-5, and of those over 1e-4: the last bit of the forward moves them by up to
            # 3e-11 and 5e-7 in C++.
            custom(k.digital_option_price(strike, 1, 0.9), p["digital"], abs_tol=6e-12, rel_tol=1e-12, reason=where)
            custom(k.density(strike), p["density"], abs_tol=2e-8, rel_tol=1e-12, reason=where)
