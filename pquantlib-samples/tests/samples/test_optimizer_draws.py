"""GlobalOptimizer uses the standard distributions of the C++ build on each system.

References: java/samples/optimizer_draws_probe.cpp. The fireflies draw a member of the
population and a coordinate with different bounds from the same engine.
"""

from __future__ import annotations

import numpy as np

from pquantlib.testing.reference_reader import load
from pquantlib_samples import global_optimizer


def test_firefly_indices() -> None:
    class Search(global_optimizer.FireflySearch):
        def draw_index(self, lo: int, hi: int) -> int:
            return self._draw_index(lo, hi)

    case = load("java/samples/optimizer/draws")["cases"][0]
    method = Search(case["inputs"]["seed"])
    assert [[method.draw_index(110, 149), method.draw_index(0, 1)] for _ in range(8)] == case["expected"]


def test_annealing_sampler() -> None:
    case = load("java/samples/optimizer/draws")["cases"][1]
    sampler = global_optimizer.GaussianSampler(case["inputs"]["seed"])
    # A pair straddles the boundary between calls in an odd dimension.
    draws = np.empty(8)
    sampler(draws[:3], np.zeros(3), np.ones(3))
    sampler(draws[3:], np.zeros(5), np.ones(5))
    assert draws.tolist() == case["expected"]
