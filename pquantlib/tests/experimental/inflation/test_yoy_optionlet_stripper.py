"""Cross-validate the YoY optionlet stripper family vs the W7-D probe.

Probe source: migration-harness/cpp/probes/cluster_w7d/probe.cpp
Reference:    migration-harness/references/cluster/w7d.json

Strips YoY caplet vols from the canonical EU YoY cap/floor price surface
(test-suite/inflationvolatility.cpp) using
``InterpolatedYoYOptionletStripper`` + a UnitDisplaced-Black engine, then
reads K-slices via ``KInterpolatedYoYOptionletVolatilitySurface``.

The chain runs from the ATM swap rates of the price surface over the YoY
curve that ``YearOnYearInflationSwapHelper`` bootstraps from them to the
engine that prices the caplets, so the slices check all of these.
"""

from __future__ import annotations

import importlib.util
from collections.abc import Iterator
from pathlib import Path
from typing import Any, cast

import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.experimental.inflation.interpolated_yoy_cap_floor_term_price_surface import (
    InterpolatedYoYCapFloorTermPriceSurface,
)
from pquantlib.experimental.inflation.interpolated_yoy_optionlet_stripper import (
    InterpolatedYoYOptionletStripper,
)
from pquantlib.experimental.inflation.k_interpolated_yoy_optionlet_volatility_surface import (
    KInterpolatedYoYOptionletVolatilitySurface,
)
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.pricingengines.inflation.yoy_inflation_capfloor_engine import (
    YoYInflationUnitDisplacedBlackCapFloorEngine,
)
from pquantlib.testing import reference_reader, tolerance
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

_EVAL = Date.from_ymd(23, Month.November, 2007)

# Reuse the YoY surface builder from the surface test (same EU market).
_SURF_TEST = (
    Path(__file__).parent / "test_yoy_cap_floor_term_price_surface.py"
)


def _build_yoy_surface() -> InterpolatedYoYCapFloorTermPriceSurface:
    spec = importlib.util.spec_from_file_location("_yoy_surf_test", _SURF_TEST)
    assert spec is not None
    assert spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return cast(InterpolatedYoYCapFloorTermPriceSurface, mod._build_surface())  # type: ignore[attr-defined]


@pytest.fixture(scope="module")
def cpp() -> dict[str, Any]:
    return reference_reader.load("cluster/w7d")


@pytest.fixture(autouse=True)
def _pin_eval_date() -> Iterator[None]:  # pyright: ignore[reportUnusedFunction]
    s = ObservableSettings()
    old = s.evaluation_date
    s.evaluation_date = _EVAL
    yield
    s.evaluation_date = old


def _build_k_surface() -> KInterpolatedYoYOptionletVolatilitySurface:
    surf = _build_yoy_surface()
    idx = surf.yoy_index()
    nominal = surf.nominal_term_structure()
    stripper = InterpolatedYoYOptionletStripper()
    engine = YoYInflationUnitDisplacedBlackCapFloorEngine(idx, None, nominal)
    return KInterpolatedYoYOptionletVolatilitySurface(
        0,
        TARGET(),
        BusinessDayConvention.ModifiedFollowing,
        Actual365Fixed(),
        Period(3, TimeUnit.Months),
        surf,
        engine,
        stripper,
        -0.5,
    )


def test_stripper_runs_and_produces_full_slice() -> None:
    ksurf = _build_k_surface()
    d1 = ksurf.base_date() + Period(1, TimeUnit.Years)
    strikes, vols = ksurf.d_slice(d1)
    # 11 combined cap/floor strikes (6 floors + 5 non-overlapping caps).
    assert len(strikes) == 11
    assert len(vols) == 11
    # all vols positive and in a sensible YoY-vol band.
    assert all(0.0 < v < 0.05 for v in vols)


@pytest.mark.parametrize("years", [1, 3])
def test_stripped_slice_matches_cpp(cpp: dict[str, Any], years: int) -> None:
    ksurf = _build_k_surface()
    _, vols = ksurf.d_slice(ksurf.base_date() + Period(years, TimeUnit.Years))
    for i, vol in enumerate(vols):
        tolerance.tight(vol, cpp[f"yoy_strip_vol_y{years}_k{i}"])


def test_stripper_shape_matches_cpp(cpp: dict[str, Any]) -> None:
    # The stripped smile is U-shaped (high at the wings, low near ATM).
    # Verify both the Python and C++ slices share that qualitative shape.
    ksurf = _build_k_surface()
    d1 = ksurf.base_date() + Period(1, TimeUnit.Years)
    _, vols = ksurf.d_slice(d1)
    cpp_vols = [cpp[f"yoy_strip_vol_y1_k{i}"] for i in range(11)]
    # the deep-floor wing is higher than the mid strikes (both curves).
    assert vols[0] > vols[5]
    assert cpp_vols[0] > cpp_vols[5]
    # the deep-cap wing rises again.
    assert vols[-1] > vols[6]
    assert cpp_vols[-1] > cpp_vols[6]


def test_k_interpolated_volatility_query() -> None:
    # The K-interpolated surface returns a vol at an explicit (date, strike).
    ksurf = _build_k_surface()
    d1 = ksurf.base_date() + Period(1, TimeUnit.Years)
    ksurf.enable_extrapolation()
    v = ksurf.volatility(d1, 0.02, None, True)
    assert 0.0 < v < 0.05


def test_y3_slice_lower_than_y1() -> None:
    # Term structure: 3y caplet vols are below 1y (mean reversion of vol).
    ksurf = _build_k_surface()
    d1 = ksurf.base_date() + Period(1, TimeUnit.Years)
    d3 = ksurf.base_date() + Period(3, TimeUnit.Years)
    _, v1 = ksurf.d_slice(d1)
    _, v3 = ksurf.d_slice(d3)
    # compare the deep-floor wing.
    assert v3[0] < v1[0]
