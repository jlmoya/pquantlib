"""Compare the Heston leverage slice with the element loop of both C++ operators."""

from __future__ import annotations

import numpy as np
import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.math import ieee
from pquantlib.methods.finitedifferences.meshers.fdm_mesher_composite import FdmMesherComposite
from pquantlib.methods.finitedifferences.meshers.uniform_1d_mesher import Uniform1dMesher
from pquantlib.methods.finitedifferences.operators.fdm_heston_op import (
    FdmHestonEquityPart,
    leverage_fct_slice,
)
from pquantlib.termstructures.volatility.equity_fx.fixed_local_vol_surface import FixedLocalVolSurface
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.time.date import Date
from pquantlib.time.month import Month


@pytest.mark.parametrize("extra_dimension", [False, True])
def test_leverage_slice_matches_element_loop(extra_dimension: bool) -> None:
    axes = [Uniform1dMesher(3.5, 5.5, 23), Uniform1dMesher(0.01, 0.4, 4)]
    if extra_dimension:
        axes.append(Uniform1dMesher(-0.1, 0.1, 3))
    mesher = FdmMesherComposite(*axes)
    leverage = FixedLocalVolSurface(
        reference_date=Date.from_ymd(15, Month.June, 2026),
        times=[0.0, 0.5, 1.0],
        strikes=[[100.0, 100.0, 100.0], [80.0, 95.0, 120.0], [70.0, 105.0, 140.0]],
        local_vol_matrix=np.array([[1.3, 0.7, -0.2], [1.1, 1.4, 0.9], [0.9, 0.001, 1.2]]),
        day_counter=Actual365Fixed(),
    )
    for t1, t2 in ((0.0, 0.1), (0.4, 0.6), (0.7, 0.9), (1.0, 1.4)):
        time = min(leverage.max_time(), 0.5 * (t1 + t2))
        expected = np.ones(mesher.layout().size(), dtype=np.float64)
        for point in mesher.layout().iter():
            nx = point.coordinates[0]
            if point.coordinates[1] == 0:
                x = ieee.exp(mesher.location(point, 0))
                spot = min(leverage.max_strike(), max(leverage.min_strike(), x))
                expected[nx] = max(0.01, leverage.local_vol_at_time(time, spot, True))
            else:
                expected[point.index] = expected[nx]
        actual = leverage_fct_slice(mesher, leverage, t1, t2)
        np.testing.assert_array_equal(actual.view(np.uint64), expected.view(np.uint64))
    np.testing.assert_array_equal(leverage_fct_slice(mesher, None, 0.0, 1.0), np.ones(mesher.layout().size()))


@pytest.mark.parametrize("collapsed_last", [False, True])
def test_equity_part_floors_nan_from_later_slice(collapsed_last: bool) -> None:
    # QuantLib v1.44.1 fixedlocalvolsurface.cpp:154-162 and fdmhestonop.cpp:85-93.
    ref = Date.from_ymd(15, Month.June, 2026)
    dc = Actual365Fixed()
    rate = FlatForward(ref, 0.02, dc)
    axis = Uniform1dMesher(4.0, 5.0, 3)
    regular, collapsed = [80.0, 100.0, 120.0], [100.0] * 3
    leverage = FixedLocalVolSurface(
        reference_date=ref,
        times=[0.0, 1.0],
        strikes=[regular, collapsed] if collapsed_last else [collapsed, regular],
        local_vol_matrix=np.full((3, 2), 0.2),
        day_counter=dc,
    )
    equity = FdmHestonEquityPart(FdmMesherComposite(axis, axis), rate, rate, leverage_fct=leverage)
    assert leverage.local_vol_at_time(1.0, 100.0, True) == 0.2
    equity.set_time(0.0, 1.0)
    np.testing.assert_array_equal(equity.get_L(), np.full(9, 0.01 if collapsed_last else 0.2))
