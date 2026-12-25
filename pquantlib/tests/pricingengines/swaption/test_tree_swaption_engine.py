"""TreeSwaptionEngine cross-validation vs Jamshidian + C++ probe.

The tree engine prices a 5y10y receiver swaption under HW(a=0.1,
sigma=0.01); the result is cross-checked against:

  * the C++ ``treeswaptionengine`` value captured in the L5-B probe
    (tight: ~ulps-level since we're running the same algorithm);
  * the closed-form Jamshidian value (loose: tree convergence at
    finite N introduces ~1e-4 relative error).
"""

from __future__ import annotations

from typing import Any

import pytest

from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.thirty_360 import Convention, Thirty360
from pquantlib.exercise import EuropeanExercise
from pquantlib.indexes.ibor.euribor import Euribor
from pquantlib.instruments.swap import SwapType
from pquantlib.instruments.swaption import (
    SettlementMethod,
    SettlementType,
    Swaption,
)
from pquantlib.instruments.vanilla_swap import VanillaSwap
from pquantlib.models.shortrate.onefactor.hull_white import HullWhite
from pquantlib.pricingengines.swap.discounting_swap_engine import DiscountingSwapEngine
from pquantlib.pricingengines.swaption.tree_swaption_engine import TreeSwaptionEngine
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing.reference_reader import load as load_reference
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


@pytest.fixture(scope="module")
def cluster_refs() -> dict[str, Any]:
    return load_reference("cluster/l5b")


def _build_swaption() -> tuple[Swaption, FlatForward]:
    """Build the same 5y10y receiver swaption as the L5-B C++ probe."""
    eval_date = Date.from_ymd(17, Month.January, 2024)
    curve = FlatForward.from_rate(
        eval_date, 0.05, Actual360(), Compounding.Continuous, Frequency.Annual
    )
    cal = TARGET()
    settle = cal.advance(eval_date, 5, TimeUnit.Years)
    end = cal.advance(settle, 10, TimeUnit.Years)
    idx = Euribor(Period(3, TimeUnit.Months), curve)
    fixed_sched = Schedule.from_rule(
        settle, end, Period(6, TimeUnit.Months), cal,
        BusinessDayConvention.ModifiedFollowing,
        BusinessDayConvention.ModifiedFollowing,
        DateGeneration.Backward, False,
    )
    float_sched = Schedule.from_rule(
        settle, end, Period(3, TimeUnit.Months), cal,
        BusinessDayConvention.ModifiedFollowing,
        BusinessDayConvention.ModifiedFollowing,
        DateGeneration.Backward, False,
    )
    swap = VanillaSwap(
        SwapType.Receiver, 1_000_000.0,
        fixed_sched, 0.03, Thirty360(Convention.BondBasis),
        float_sched, idx, 0.0, idx.day_counter(),
    )
    swap.set_pricing_engine(DiscountingSwapEngine(curve))
    return Swaption(swap, EuropeanExercise(settle)), curve


def test_tree_swaption_engine_matches_cpp_probe(
    cluster_refs: dict[str, Any],
) -> None:
    expected: dict[str, Any] = cluster_refs["tree_swaption_hw"]
    swaption, curve = _build_swaption()
    hw = HullWhite(curve, a=float(expected["hw_a"]), sigma=float(expected["hw_sigma"]))
    swaption.set_pricing_engine(
        TreeSwaptionEngine(hw, int(expected["time_steps"]), term_structure=curve)
    )
    tight(swaption.npv(), float(expected["npv"]))


def test_tree_swaption_converges_to_cpp_jamshidian(
    cluster_refs: dict[str, Any],
) -> None:
    """At 100 timesteps the tree engine converges to the (C++) Jamshidian
    closed-form to ~5% relative — typical tree discretisation error.
    """
    jamshidian_ref = float(cluster_refs["jamshidian_ref"]["npv"])

    swaption, curve = _build_swaption()
    hw = HullWhite(curve, a=0.1, sigma=0.01)

    swaption.set_pricing_engine(TreeSwaptionEngine(hw, 100, term_structure=curve))
    tree_npv = swaption.npv()

    # Tree should approach the closed form to ~5% at N=100.
    assert abs(tree_npv - jamshidian_ref) / abs(jamshidian_ref) < 0.05


def test_tree_swaption_engine_rejects_par_yield_curve_settlement() -> None:
    """ParYieldCurve cash settlement is not supported by the tree engine."""
    swaption, curve = _build_swaption()
    # Build the same swaption with a ParYieldCurve cash settlement.
    swap = swaption.underlying_swap()
    exercise = EuropeanExercise(
        TARGET().advance(Date.from_ymd(17, Month.January, 2024), 5, TimeUnit.Years)
    )
    parsed = Swaption(
        swap,
        exercise,
        SettlementType.Cash,
        SettlementMethod.ParYieldCurve,
    )
    hw = HullWhite(curve, 0.1, 0.01)
    parsed.set_pricing_engine(TreeSwaptionEngine(hw, 100, term_structure=curve))
    with pytest.raises(Exception, match="ParYieldCurve"):
        parsed.npv()
