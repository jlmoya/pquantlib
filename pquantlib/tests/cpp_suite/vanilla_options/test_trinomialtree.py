"""The trinomial tree with a very short step between mandatory times.

# C++ parity: test-suite/trinomialtree.cpp (v1.44.1).
"""

from __future__ import annotations

import math
from typing import NamedTuple

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.methods.lattices.trinomial_tree import TrinomialTree
from pquantlib.models.shortrate.onefactor.hull_white import HullWhite
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.processes.stochastic_process_1d import StochasticProcess1D
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.time_grid import TimeGrid
from tests.cpp_suite.utilities import flat_rate


def _hull_white_process() -> StochasticProcess1D:
    today = Date.from_ymd(15, Month.January, 2026)
    ObservableSettings().evaluation_date = today
    return HullWhite(flat_rate(0.05, Actual365Fixed(), today), 0.1, 0.01).dynamics().process


def test_small_mandatory_gap_does_not_explode() -> None:
    # Without the floor of dx the short step after t = 1 would give several hundred nodes.
    grid = TimeGrid.with_mandatory([1.0, 1.0 + 1.0e-3, 2.0, 3.0])
    tree = TrinomialTree(_hull_white_process(), grid)
    max_nodes = max(tree.size(i) for i in range(grid.size()))
    # The tree grows by at most one node per side and step.
    n_steps = grid.size() - 1
    assert max_nodes <= 2 * n_steps + 1


class _Probe(NamedTuple):
    max_nodes: int
    n_steps: int
    short_step_dx: float
    # v * sqrt(3) for the short step, the value without the floor
    short_step_natural_dx: float


def _run_probe(process: StochasticProcess1D, gap_ratio: float) -> _Probe:
    dt_max = 1.0
    grid = TimeGrid.with_mandatory([1.0, 1.0 + gap_ratio * dt_max, 2.0, 3.0])
    tree = TrinomialTree(process, grid)
    short_index = 0
    for i in range(1, grid.size() - 1):
        if grid.dt(i) < grid.dt(short_index):
            short_index = i
    # The same order of operations as in the tree, so that both are equal to the last bit.
    short_natural = math.sqrt(process.variance_1d(grid[short_index], 0.0, grid.dt(short_index))) * math.sqrt(
        3.0
    )
    return _Probe(
        max(tree.size(i) for i in range(grid.size())),
        grid.size() - 1,
        tree.dx(short_index + 1),
        short_natural,
    )


def test_floor_threshold_boundary() -> None:
    """The floor of dx is on just below dt / dt_max = 0.01 and off just above."""
    process = _hull_white_process()

    below = _run_probe(process, 0.0099)
    assert below.max_nodes <= 2 * below.n_steps + 1
    assert below.short_step_dx > below.short_step_natural_dx

    above = _run_probe(process, 0.0101)
    assert above.short_step_dx == above.short_step_natural_dx
