"""Direct Asian path payoffs against QuantLib v1.44.1."""

from __future__ import annotations

import math

import numpy as np
import pytest

from pquantlib.methods.montecarlo.multi_path import MultiPath
from pquantlib.methods.montecarlo.path import Path
from pquantlib.payoffs import OptionType
from pquantlib.pricingengines.asian.mc_discr_arith_av_price_heston import ArithmeticAPOHestonPathPricer
from pquantlib.pricingengines.asian.mc_discr_geom_av_price import GeometricAPOPathPricer
from pquantlib.pricingengines.asian.mc_discr_geom_av_price_heston import GeometricAPOHestonPathPricer
from pquantlib.testing.tolerance import exact
from pquantlib.time.time_grid import TimeGrid


def _path(terminal: float) -> MultiPath:
    grid = TimeGrid.with_mandatory([1.0])
    return MultiPath([Path(grid, np.array([100.0, terminal])), Path(grid, np.array([0.04, 0.04]))])


# mc_discr_geom_av_price.cpp:48-58 and mc_discr_geom_av_price_heston.cpp:48-59.
@pytest.mark.parametrize("heston", [False, True])
@pytest.mark.parametrize(
    ("terminal", "discount", "expected"),
    [(0.0, 1.0, 100.0), (0.0, 0.95, 95.0), (120.0, 1.0, 0.0)],
)
def test_geometric_put(heston: bool, terminal: float, discount: float, expected: float) -> None:
    path = _path(terminal)
    if heston:
        value = GeometricAPOHestonPathPricer(OptionType.Put, 100.0, discount, [1])(path)
    else:
        value = GeometricAPOPathPricer(OptionType.Put, 100.0, discount)(path[0])
    exact(value, expected)


def test_arithmetic_heston_without_fixings() -> None:
    # QuantLib v1.44.1, mc_discr_arith_av_price_heston.cpp:40-48.
    pricer = ArithmeticAPOHestonPathPricer(OptionType.Put, 100.0, 0.95, [])
    assert math.isnan(pricer(_path(0.0)))


def test_geometric_heston_without_fixings() -> None:
    # mc_discr_geom_av_price_heston.cpp:44-59 raises the unit product to +infinity.
    pricer = GeometricAPOHestonPathPricer(OptionType.Put, 100.0, 0.95, [])
    exact(pricer(_path(0.0)), 94.05)


@pytest.mark.parametrize("pricer_type", [ArithmeticAPOHestonPathPricer, GeometricAPOHestonPathPricer])
def test_heston_pricer_owns_fixing_indices(
    pricer_type: type[ArithmeticAPOHestonPathPricer] | type[GeometricAPOHestonPathPricer],
) -> None:
    # mc_discr_arith_av_price_heston.cpp:23-29 and mc_discr_geom_av_price_heston.cpp:25-31.
    indices = [1]
    path = _path(120.0)
    pricer = pricer_type(OptionType.Call, 100.0, 1.0, indices)
    exact(pricer(path), 20.0)
    indices[0] = 0
    exact(pricer(path), 20.0)
