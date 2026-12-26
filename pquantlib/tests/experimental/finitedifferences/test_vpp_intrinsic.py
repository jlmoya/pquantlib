"""The intrinsic value of a power plant, and the greeks that its engines do not give, compared with C++.

Reference: migration-harness/references/java/experimental/finitedifferences/vpp/intrinsic.json
"""

from __future__ import annotations

from typing import Any, Final

import pytest

from pquantlib.daycounters.actual_actual import ActualActual, Convention
from pquantlib.experimental.finitedifferences.dyn_prog_vpp_intrinsic_value_engine import (
    DynProgVPPIntrinsicValueEngine,
)
from pquantlib.experimental.finitedifferences.swing_exercise import SwingExercise
from pquantlib.experimental.finitedifferences.vanilla_vpp_option import VanillaVPPOption
from pquantlib.instruments.multi_asset_option import MultiAssetOptionResults
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing.reference_reader import load
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from tests.outcomes import check, outcome

_CASES: Final[list[dict[str, Any]]] = load("java/experimental/finitedifferences/vpp/intrinsic")["cases"]


@pytest.mark.parametrize("case", _CASES, ids=[c["name"] for c in _CASES])
def test_value_and_greeks(case: dict[str, Any]) -> None:
    today = Date.from_ymd(16, Month.September, 2015)
    ObservableSettings().evaluation_date = today
    engine = DynProgVPPIntrinsicValueEngine(
        [20.0 + 0.25 * (i % 7) for i in range(case["inputs"]["fuel"])],
        [30.0 + 5.0 * (i % 8) for i in range(case["inputs"]["power"])],
        3.0,
        FlatForward.from_rate(today, 0.0, ActualActual(Convention.ISDA)),
    )
    option = VanillaVPPOption(2.0, 8.0, 40.0, 2, 2, 20.0, 100.0, SwingExercise.from_range(today, today + 1, 3600))
    option.set_pricing_engine(engine)
    results = {
        "value": outcome(option.npv),
        "delta": outcome(option.delta),
        "gamma": outcome(option.gamma),
        "theta": outcome(option.theta),
        "vega": outcome(option.vega),
        "rho": outcome(option.rho),
        "dividend rho": outcome(option.dividend_rho),
        "error estimate": outcome(option.error_estimate),
    }
    check(results, case["expected"], case["name"])
    assert isinstance(engine.get_results(), MultiAssetOptionResults)
