"""The factories of the adapters between forward and coterminal swap rates: models and notifications of C++.

Reference: ``migration-harness/cpp/probes/java/models/marketmodels/adapter_factories_probe.cpp``.
"""

from __future__ import annotations

from typing import Any

import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.models.marketmodels.evolution_description import EvolutionDescription
from pquantlib.models.marketmodels.market_model import MarketModelFactory
from pquantlib.models.marketmodels.models.cot_swap_to_fwd_adapter import CotSwapToFwdAdapterFactory
from pquantlib.models.marketmodels.models.flat_vol import FlatVolFactory
from pquantlib.models.marketmodels.models.fwd_to_cot_swap_adapter import FwdToCotSwapAdapterFactory
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing.reference_reader import load
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from tests.outcomes import check

_CASES: dict[str, Any] = {
    c["name"]: c["expected"] for c in load("java/models/marketmodels/adapter/factories")["cases"]
}


class _Counter:
    def __init__(self) -> None:
        self.notified = 0

    def update(self) -> None:
        self.notified += 1


def _model(factory: MarketModelFactory) -> dict[str, Any]:
    model = factory.create(EvolutionDescription([0.5, 1.0, 1.5, 2.0]), 2)
    return {
        "initial_rates": model.initial_rates(),
        "displacements": model.displacements(),
        "pseudo_roots": [model.pseudo_root(i).tolist() for i in range(model.number_of_steps())],
    }


@pytest.mark.parametrize("name", _CASES)
def test_factory(name: str) -> None:
    quote = SimpleQuote(0.04)
    curve = FlatForward(Date.from_ymd(16, Month.September, 2015), quote, Actual365Fixed())
    flat = FlatVolFactory(0.5, 0.2, [0.0, 1.0, 3.0], [0.25, 0.22, 0.18], curve, 0.01)
    factory: MarketModelFactory = {
        "forward rates": lambda: flat,
        "coterminal swap rates": lambda: FwdToCotSwapAdapterFactory(flat),
        "forward rates again": lambda: CotSwapToFwdAdapterFactory(FwdToCotSwapAdapterFactory(flat)),
    }[name]()
    counter = _Counter()
    factory.register_with(counter)
    found: dict[str, Any] = {"first": _model(factory)}
    quote.set_value(0.05)
    found["notified"] = counter.notified
    found["second"] = _model(factory)
    check(found, _CASES[name])
