"""Drifts of coterminal and constant-maturity swap rates for several numeraires and alive rates, against C++."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from pquantlib.models.marketmodels.curvestates.cm_swap_curve_state import CMSwapCurveState
from pquantlib.models.marketmodels.curvestates.coterminal_swap_curve_state import CoterminalSwapCurveState
from pquantlib.models.marketmodels.curvestates.lmm_curve_state import LMMCurveState
from pquantlib.models.marketmodels.driftcomputation.cms_mm_drift_calculator import CMSMMDriftCalculator
from pquantlib.models.marketmodels.driftcomputation.smm_drift_calculator import SMMDriftCalculator
from pquantlib.testing.reference_reader import load
from pquantlib.testing.tolerance import tight

_CASES = load("java/models/marketmodels/drift/calculators")["cases"]
_RATE_TIMES = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
_PSEUDO = np.array([
    [0.10, 0.05, 0.02, 0.01, 0.00],
    [0.05, 0.12, 0.04, 0.01, 0.00],
    [0.02, 0.04, 0.10, 0.03, 0.01],
    [0.01, 0.01, 0.03, 0.08, 0.02],
    [0.00, 0.00, 0.01, 0.02, 0.07],
])


@pytest.mark.parametrize("case", _CASES, ids=[c["name"] for c in _CASES])
def test_against_cpp(case: dict[str, Any]) -> None:
    p = case["inputs"]
    drifts = [0.0] * 5
    if case["name"].startswith("smm"):
        coterminal = CoterminalSwapCurveState(_RATE_TIMES)
        coterminal.set_on_coterminal_swap_rates(p["rates"])
        SMMDriftCalculator(_PSEUDO, p["displacements"], [1.0] * 5, p["numeraire"], p["alive"]).compute(
            coterminal, drifts
        )
    else:
        forwards = LMMCurveState(_RATE_TIMES)
        forwards.set_on_forward_rates(p["rates"])
        constant = CMSwapCurveState(_RATE_TIMES, 2)
        constant.set_on_cm_swap_rates([forwards.cm_swap_rate(i, 2) for i in range(5)])
        CMSMMDriftCalculator(_PSEUDO, p["displacements"], [1.0] * 5, p["numeraire"], p["alive"], 2).compute(
            constant, drifts
        )
    for i, (actual, value) in enumerate(zip(drifts, case["expected"], strict=True)):
        tight(actual, value, reason=f"drift {i}")
