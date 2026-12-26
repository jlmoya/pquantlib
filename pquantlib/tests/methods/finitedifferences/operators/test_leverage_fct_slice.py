"""Compare the Heston leverage slice with the element loop of both C++ operators."""

from __future__ import annotations

import numpy as np
import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exercise import EuropeanExercise
from pquantlib.instruments.vanilla_option import VanillaOption
from pquantlib.math import ieee
from pquantlib.methods.finitedifferences.meshers.fdm_mesher_composite import FdmMesherComposite
from pquantlib.methods.finitedifferences.meshers.uniform_1d_mesher import Uniform1dMesher
from pquantlib.methods.finitedifferences.operators.fdm_heston_op import (
    FdmHestonEquityPart,
    leverage_fct_slice,
)
from pquantlib.payoffs import OptionType, PlainVanillaPayoff
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.equity_fx.andreasen_huge_local_vol_adapter import (
    AndreasenHugeLocalVolAdapter,
)
from pquantlib.termstructures.volatility.equity_fx.andreasen_huge_volatility_interpl import (
    AndreasenHugeVolatilityInterpl,
)
from pquantlib.termstructures.volatility.equity_fx.black_constant_vol import BlackConstantVol
from pquantlib.termstructures.volatility.equity_fx.fixed_local_vol_surface import FixedLocalVolSurface
from pquantlib.termstructures.volatility.equity_fx.local_vol_surface import LocalVolSurface
from pquantlib.termstructures.volatility.equity_fx.no_except_local_vol_surface import NoExceptLocalVolSurface
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.time.calendars.null_calendar import NullCalendar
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


def _smile(t: float, spot: float) -> float:
    return t + (0.1 if spot < 80.0 else 0.2 if spot < 120.0 else 0.3)


class _DupireSmile(LocalVolSurface):
    def _local_vol_impl(self, t: float, underlying_level: float) -> float:
        return _smile(t, underlying_level)


class _NoExceptSmile(NoExceptLocalVolSurface):
    def _local_vol_impl(self, t: float, underlying_level: float) -> float:
        return _smile(t, underlying_level)


class _AdapterSmile(AndreasenHugeLocalVolAdapter):
    def _local_vol_impl(self, t: float, underlying_level: float) -> float:
        return _smile(t, underlying_level)


@pytest.mark.parametrize("kind", ["dupire", "no_except", "adapter"])
def test_leverage_uses_overridden_smile(kind: str) -> None:
    # QuantLib v1.44.1 fdmhestonop.cpp:80-93 calls the virtual localVolImpl at each spot.
    ref = Date.from_ymd(15, Month.June, 2026)
    dc = Actual365Fixed()
    rate = FlatForward(ref, 0.02, dc)
    black = BlackConstantVol(reference_date=ref, calendar=NullCalendar(), volatility=0.2, day_counter=dc)
    if kind == "adapter":
        exercise = EuropeanExercise(ref + 365)
        calibration = [
            (VanillaOption(PlainVanillaPayoff(OptionType.Call, k), exercise), SimpleQuote(0.2))
            for k in (80.0, 100.0, 120.0)
        ]
        leverage = _AdapterSmile(AndreasenHugeVolatilityInterpl(calibration, SimpleQuote(100.0), rate, rate))
    elif kind == "no_except":
        leverage = _NoExceptSmile(
            black_ts=black, risk_free_ts=rate, dividend_ts=rate, underlying=100.0, illegal_local_vol_overwrite=0.31
        )
    else:
        leverage = _DupireSmile(black_ts=black, risk_free_ts=rate, dividend_ts=rate, underlying=100.0)
    axis = Uniform1dMesher(4.0, 5.0, 3)
    equity = FdmHestonEquityPart(FdmMesherComposite(axis, axis), rate, rate, leverage_fct=leverage)
    equity.set_time(0.0, 1.0)
    np.testing.assert_array_equal(equity.get_L(), [0.6, 0.7, 0.8] * 3)
