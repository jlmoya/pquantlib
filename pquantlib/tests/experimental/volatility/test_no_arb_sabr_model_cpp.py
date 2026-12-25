"""NoArbSabrModel against C++, also for beta close to one.

Probe source: migration-harness/cpp/probes/v143_experimental_noarbsabrmodel/probe.cpp
Reference:    migration-harness/references/v143/experimental/noarbsabrmodel.json
"""

from __future__ import annotations

from typing import Any

import pytest

from pquantlib.experimental.volatility.no_arb_sabr import NoArbSabrModel
from pquantlib.testing import reference_reader, tolerance

_CASES: list[dict[str, Any]] = reference_reader.load("v143/experimental/noarbsabrmodel")["cases"]


@pytest.mark.parametrize("case", _CASES, ids=lambda c: f"beta {c['beta']}, {c['t']:.3g} years")
def test_model(case: dict[str, Any]) -> None:
    model = NoArbSabrModel(
        case["t"], case["forward"], case["alpha"], case["beta"], case["nu"], case["rho"]
    )
    tolerance.tight(model.absorption_probability(), case["absorption"], reason="absorption")
    tolerance.tight(model.numerical_forward(), case["numerical_forward"], reason="forward")
    for strike, price, digital, density in case["values"]:
        tolerance.tight(model.option_price(strike), price, reason=f"price at {strike}")
        tolerance.tight(model.digital_option_price(strike), digital, reason=f"digital at {strike}")
        tolerance.tight(model.density(strike), density, reason=f"density at {strike}")
