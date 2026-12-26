"""YoY inflation Black / Bachelier / UnitDisplaced engines cross-validation.

C++ reference values live in ``migration-harness/references/cluster/l7d.json``.

The probe builds:

- a flat YoY curve at 2.5% on the index,
- a flat 3% nominal discount curve,
- a 5y annual YoY cap (or floor) at 2.5% strike on YYEUHICP,
- and prices it with each of the 3 engines (Black @ vol=20%, Bachelier
  @ vol=0.5%, UnitDisplacedBlack @ vol=20%).
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterator
from pathlib import Path
from typing import cast

import pytest

from pquantlib.cashflows.cash_flow import CashFlow
from pquantlib.cashflows.yoy_inflation_leg import YoYInflationLeg
from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.actual_actual import ActualActual
from pquantlib.daycounters.actual_actual import Convention as ActualActualConvention
from pquantlib.daycounters.day_counter import DayCounter
from pquantlib.exceptions import LibraryException
from pquantlib.indexes.inflation.cpi import InterpolationType
from pquantlib.indexes.inflation.eu_hicp import YYEUHICP
from pquantlib.instruments.yoy_inflation_capfloor import (
    YoYInflationCap,
    YoYInflationCapFloorArguments,
    YoYInflationCapFloorType,
    YoYInflationCollar,
    YoYInflationFloor,
)
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.pricingengines.inflation.yoy_inflation_capfloor_engine import (
    YoYInflationBachelierCapFloorEngine,
    YoYInflationBlackCapFloorEngine,
    YoYInflationUnitDisplacedBlackCapFloorEngine,
)
from pquantlib.termstructures.inflation.yoy_inflation_term_structure import (
    YoYInflationTermStructure,
)
from pquantlib.termstructures.protocols import YieldTermStructureProtocol
from pquantlib.termstructures.volatility.inflation.constant_yoy_optionlet_volatility import (
    ConstantYoYOptionletVolatility,
)
from pquantlib.termstructures.volatility.volatility_type import VolatilityType
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing.tolerance import tight
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.compounding import Compounding
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.frequency import Frequency
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import Schedule
from pquantlib.time.time_unit import TimeUnit

_REF_PATH = (
    Path(__file__).resolve().parents[4] / "migration-harness/references/cluster/l7d.json"
)
_EVAL_DATE = Date.from_ymd(17, Month.January, 2024)


class _FlatYoYTermStructure(YoYInflationTermStructure):
    """A year-on-year curve with one rate."""

    def __init__(self, *, base_date: Date, rate: float) -> None:
        super().__init__(
            base_date=base_date,
            base_yoy_rate=rate,
            frequency=Frequency.Monthly,
            day_counter=ActualActual(ActualActualConvention.ISDA),
            reference_date=_EVAL_DATE,
            calendar=TARGET(),
        )
        self._rate = rate

    def _yoy_rate_impl(self, t: float) -> float:
        del t
        return self._rate

    def max_date(self) -> Date:
        return Date.max_date()


def _build_yoy_leg(*, nominal: float, payment_day_counter: DayCounter) -> list[CashFlow]:
    """The 5y annual leg of the C++ probe, which starts 2 business days after the evaluation date."""
    cal = TARGET()
    start = cal.advance(_EVAL_DATE, 2, TimeUnit.Days)
    schedule = Schedule.from_rule(
        start,
        cal.advance(start, 5, TimeUnit.Years),
        Period(1, TimeUnit.Years),
        cal,
        BusinessDayConvention.ModifiedFollowing,
        BusinessDayConvention.ModifiedFollowing,
        DateGeneration.Backward,
        False,
    )
    return (
        YoYInflationLeg(schedule, cal, _yoy_index(), Period(3, TimeUnit.Months), InterpolationType.AsIndex)
        .with_notionals(nominal)
        .with_payment_day_counter(payment_day_counter)
        .build()
    )


# ---------------------------------------------------------------------------
# Fixtures + test cases.
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def cluster_refs() -> dict[str, dict[str, float]]:
    return json.loads(_REF_PATH.read_text())


@pytest.fixture(autouse=True)
def _pin_eval_date() -> Iterator[None]:  # pyright: ignore[reportUnusedFunction]
    s = ObservableSettings()
    old = s.evaluation_date
    s.evaluation_date = _EVAL_DATE
    yield
    s.evaluation_date = old


def _nominal_curve() -> YieldTermStructureProtocol:
    return cast(
        YieldTermStructureProtocol,
        FlatForward.from_rate(
            _EVAL_DATE, 0.03, Actual365Fixed(), Compounding.Continuous, Frequency.Annual
        ),
    )


def _vol_surface(vol: float, vol_type: VolatilityType, displacement: float = 0.0):
    return ConstantYoYOptionletVolatility(
        vol=vol,
        settlement_days=0,
        calendar=TARGET(),
        business_day_convention=BusinessDayConvention.ModifiedFollowing,
        day_counter=Actual360(),
        observation_lag=Period(3, TimeUnit.Months),
        frequency=Frequency.Monthly,
        index_is_interpolated=False,
        volatility_type=vol_type,
        displacement=displacement,
    )


def _yoy_index() -> YYEUHICP:
    # Build a flat YoY curve at 2.5% and attach to YYEUHICP.
    yoy_curve = _FlatYoYTermStructure(
        base_date=_EVAL_DATE - Period(3, TimeUnit.Months),
        rate=0.025,
    )
    return YYEUHICP(ts=yoy_curve)


def test_yoy_inflation_black_cap_npv(
    cluster_refs: dict[str, dict[str, float]],
) -> None:
    ref = cluster_refs["yoy_inflation_black_cap_5y_2_5pct"]
    leg = _build_yoy_leg(nominal=ref["nominal"], payment_day_counter=Actual360())
    assert len(leg) == int(ref["leg_size"])
    cap = YoYInflationCap(leg, [ref["strike"]])
    vol_surface = _vol_surface(ref["vol"], VolatilityType.ShiftedLognormal)
    eng = YoYInflationBlackCapFloorEngine(_yoy_index(), vol_surface, _nominal_curve())
    cap.set_pricing_engine(eng)
    tight(
        cap.npv(),
        ref["npv"],
    )


def test_yoy_inflation_bachelier_cap_npv(
    cluster_refs: dict[str, dict[str, float]],
) -> None:
    ref = cluster_refs["yoy_inflation_bachelier_cap_5y_2_5pct"]
    other = cluster_refs["yoy_inflation_black_cap_5y_2_5pct"]
    leg = _build_yoy_leg(nominal=other["nominal"], payment_day_counter=Actual360())
    cap = YoYInflationCap(leg, [other["strike"]])
    vol_surface = _vol_surface(ref["vol"], VolatilityType.Normal)
    eng = YoYInflationBachelierCapFloorEngine(_yoy_index(), vol_surface, _nominal_curve())
    cap.set_pricing_engine(eng)
    tight(
        cap.npv(),
        ref["npv"],
    )


def test_yoy_inflation_unit_displaced_black_cap_npv(
    cluster_refs: dict[str, dict[str, float]],
) -> None:
    ref = cluster_refs["yoy_inflation_unit_displaced_black_cap_5y_2_5pct"]
    other = cluster_refs["yoy_inflation_black_cap_5y_2_5pct"]
    leg = _build_yoy_leg(nominal=other["nominal"], payment_day_counter=Actual360())
    cap = YoYInflationCap(leg, [other["strike"]])
    vol_surface = _vol_surface(
        ref["vol"], VolatilityType.ShiftedLognormal, displacement=1.0
    )
    eng = YoYInflationUnitDisplacedBlackCapFloorEngine(
        _yoy_index(), vol_surface, _nominal_curve()
    )
    cap.set_pricing_engine(eng)
    tight(
        cap.npv(),
        ref["npv"],
    )


def test_yoy_inflation_black_floor_npv(
    cluster_refs: dict[str, dict[str, float]],
) -> None:
    ref = cluster_refs["yoy_inflation_black_floor_5y_2_5pct"]
    other = cluster_refs["yoy_inflation_black_cap_5y_2_5pct"]
    leg = _build_yoy_leg(nominal=other["nominal"], payment_day_counter=Actual360())
    floor_inst = YoYInflationFloor(leg, [other["strike"]])
    vol_surface = _vol_surface(ref["vol"], VolatilityType.ShiftedLognormal)
    eng = YoYInflationBlackCapFloorEngine(_yoy_index(), vol_surface, _nominal_curve())
    floor_inst.set_pricing_engine(eng)
    tight(
        floor_inst.npv(),
        ref["npv"],
    )


def test_yoy_collar_equals_cap_minus_floor_at_same_strike(
    cluster_refs: dict[str, dict[str, float]],
) -> None:
    """Collar(K, K) = Cap(K) - Floor(K). Pure structural identity."""
    ref = cluster_refs["yoy_inflation_black_cap_5y_2_5pct"]
    leg = _build_yoy_leg(nominal=ref["nominal"], payment_day_counter=Actual360())
    vol_surface = _vol_surface(ref["vol"], VolatilityType.ShiftedLognormal)
    nominal_curve = _nominal_curve()
    yoy_index = _yoy_index()

    cap = YoYInflationCap(leg, [ref["strike"]])
    cap.set_pricing_engine(
        YoYInflationBlackCapFloorEngine(yoy_index, vol_surface, nominal_curve)
    )

    floor_inst = YoYInflationFloor(leg, [ref["strike"]])
    floor_inst.set_pricing_engine(
        YoYInflationBlackCapFloorEngine(yoy_index, vol_surface, nominal_curve)
    )

    collar = YoYInflationCollar(leg, [ref["strike"]], [ref["strike"]])
    collar.set_pricing_engine(
        YoYInflationBlackCapFloorEngine(yoy_index, vol_surface, nominal_curve)
    )

    tight(
        collar.npv(),
        cap.npv() - floor_inst.npv(),
    )


def test_yoy_capfloor_setup_arguments_populates_fields() -> None:
    leg = _build_yoy_leg(nominal=1_000_000.0, payment_day_counter=Actual360())
    cap = YoYInflationCap(leg, [0.025])
    args = YoYInflationCapFloorArguments()
    cap.setup_arguments(args)
    args.validate()
    assert args.type == YoYInflationCapFloorType.Cap
    assert len(args.start_dates) == len(leg)
    assert len(args.cap_rates) == len(leg)
    # All floor rates are NULL (NaN) on a pure cap.
    assert all(math.isnan(r) for r in args.floor_rates)
    # cap rate is (strike - spread) / gearing = 0.025 (since spread=0, gearing=1).
    for r in args.cap_rates:
        assert math.isclose(r, 0.025, abs_tol=1e-14, rel_tol=1e-12)


def test_yoy_inflation_cap_implied_volatility(cluster_refs: dict[str, dict[str, float]]) -> None:
    """C++ v1.44.1 declares it and refuses: ql/instruments/inflationcapfloor.hpp:161-170."""
    ref = cluster_refs["yoy_inflation_black_cap_5y_2_5pct"]
    leg = _build_yoy_leg(nominal=ref["nominal"], payment_day_counter=Actual360())
    cap = YoYInflationCap(leg, [ref["strike"]])
    curve = _FlatYoYTermStructure(base_date=_EVAL_DATE - Period(3, TimeUnit.Months), rate=0.025)
    with pytest.raises(LibraryException, match="not implemented yet"):
        cap.implied_volatility(1.0, curve, 0.2)
