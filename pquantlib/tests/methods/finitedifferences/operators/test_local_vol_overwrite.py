"""Local volatility at the centre of a unit impulse on the QuantLib v1.44.1 operator grids.

See fdmblackscholesop.cpp:55-69, fdmblackscholesfwdop.cpp:55-69 and fdm2dblackscholesop.cpp:68-92.
"""

from __future__ import annotations

import numpy as np
import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.math.array import Array
from pquantlib.math.interpolations.interpolation import Interpolation
from pquantlib.methods.finitedifferences.meshers.fdm_mesher_composite import FdmMesherComposite
from pquantlib.methods.finitedifferences.meshers.uniform_1d_mesher import Uniform1dMesher
from pquantlib.methods.finitedifferences.operators.fdm_2d_black_scholes_op import Fdm2dBlackScholesOp
from pquantlib.methods.finitedifferences.operators.fdm_black_scholes_fwd_op import FdmBlackScholesFwdOp
from pquantlib.methods.finitedifferences.operators.fdm_black_scholes_op import FdmBlackScholesOp
from pquantlib.processes.generalized_black_scholes_process import GeneralizedBlackScholesProcess
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.equity_fx.black_constant_vol import BlackConstantVol
from pquantlib.termstructures.volatility.equity_fx.fixed_local_vol_surface import FixedLocalVolSurface
from pquantlib.termstructures.volatility.equity_fx.local_constant_vol import LocalConstantVol
from pquantlib.termstructures.volatility.equity_fx.local_vol_term_structure import LocalVolTermStructure
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing.tolerance import tight
from pquantlib.time.calendars.null_calendar import NullCalendar
from pquantlib.time.date import Date
from pquantlib.time.month import Month

_REF = Date.from_ymd(15, Month.June, 2026)
_DC = Actual365Fixed()
_AT_30 = {"backward": -0.38, "forward": -0.36, "2d": -0.74}
_AT_35 = {"backward": -0.51, "forward": -0.49, "2d": -1.00}
_OPERATORS = pytest.mark.parametrize("kind", list(_AT_30))


def _centre(kind: str, surface: LocalVolTermStructure, overwrite: float) -> float:
    rate = FlatForward(_REF, 0.02, _DC)
    black = BlackConstantVol(reference_date=_REF, calendar=NullCalendar(), volatility=0.2, day_counter=_DC)
    process = GeneralizedBlackScholesProcess(
        x0=SimpleQuote(100.0), dividend_ts=rate, risk_free_ts=rate, black_vol_ts=black, local_vol_ts=surface
    )
    axis = Uniform1dMesher(4.0, 5.0, 3)
    if kind == "2d":
        op = Fdm2dBlackScholesOp(FdmMesherComposite(axis, axis), process, process, 0.2, 1.0, True, overwrite)
    elif kind == "forward":
        op = FdmBlackScholesFwdOp(FdmMesherComposite(axis), process, 100.0, True, overwrite)
    else:
        op = FdmBlackScholesOp(FdmMesherComposite(axis), process, 100.0, True, overwrite)
    op.set_time(0.0, 1.0)
    impulse = np.zeros(9 if kind == "2d" else 3)
    centre = impulse.size // 2
    impulse[centre] = 1.0
    return float(op.apply(impulse)[centre])


@_OPERATORS
def test_invalid_constant_quote(kind: str) -> None:
    quote = SimpleQuote()
    surface = LocalConstantVol(reference_date=_REF, volatility=quote, day_counter=_DC)
    with pytest.raises(LibraryException, match=r"^invalid SimpleQuote$"):
        _centre(kind, surface, -1.0)
    tight(_centre(kind, surface, 0.30), _AT_30[kind], reason="overwrite before squaring")
    quote.set_value(0.30)
    for overwrite in (-1.0, 0.30):
        tight(_centre(kind, surface, overwrite), _AT_30[kind], reason="valid quote")


class _OverrideConstant(LocalConstantVol):
    def _local_vol_impl(self, t: float, underlying_level: float) -> float:
        return 0.35


class _FailingConstant(LocalConstantVol):
    def _local_vol_impl(self, t: float, underlying_level: float) -> float:
        raise RuntimeError("vol")


@_OPERATORS
@pytest.mark.parametrize("overwrite", [-1.0, 0.30])
def test_constant_scalar_override(kind: str, overwrite: float) -> None:
    surface = _OverrideConstant(reference_date=_REF, volatility=0.20, day_counter=_DC)
    tight(_centre(kind, surface, overwrite), _AT_35[kind], reason="virtual localVolImpl")


@_OPERATORS
@pytest.mark.parametrize("overwrite", [-1.0, 0.30])
def test_non_library_error_propagates(kind: str, overwrite: float) -> None:
    surface = _FailingConstant(reference_date=_REF, volatility=0.20, day_counter=_DC)
    with pytest.raises(RuntimeError, match=r"^vol$"):
        _centre(kind, surface, overwrite)


class _OverrideFixed(FixedLocalVolSurface):
    def _local_vol_impl(self, t: float, underlying_level: float) -> float:
        return 0.35


def _fixed_surface(cls: type[FixedLocalVolSurface]) -> FixedLocalVolSurface:
    return cls(
        reference_date=_REF,
        times=[0.0, 1.0],
        strikes=[80.0, 100.0, 120.0],
        local_vol_matrix=np.full((3, 2), 0.20),
        day_counter=_DC,
    )


@_OPERATORS
@pytest.mark.parametrize("overwrite", [-1.0, 0.30])
def test_fixed_scalar_override(kind: str, overwrite: float) -> None:
    surface = _fixed_surface(_OverrideFixed)
    tight(_centre(kind, surface, overwrite), _AT_35[kind], reason="virtual localVolImpl on a regular grid")


class _Restricted(Interpolation):
    def _value(self, x: float) -> float:
        if 85.0 < x < 95.0:
            raise LibraryException("missing strike")
        return 0.20


class _RestrictedFactory:
    required_points = 2

    def interpolate(self, x_seq: Array, y_seq: Array, update: bool = True) -> Interpolation:
        return _Restricted(x_seq, y_seq)


@pytest.mark.parametrize("t", [0.5, 1.0])
def test_overwrite_only_the_missing_strike(t: float) -> None:
    surface = _fixed_surface(FixedLocalVolSurface)
    surface.set_interpolation(_RestrictedFactory())
    levels = np.array([80.0, 90.0, 120.0])
    with pytest.raises(LibraryException, match=r"^missing strike$"):
        surface.local_vols_at_time(t, levels, True)
    np.testing.assert_array_equal(surface.local_vols_at_time(t, levels, True, 0.30), [0.20, 0.30, 0.20])


@_OPERATORS
def test_missing_interpolated_strike(kind: str) -> None:
    surface = _fixed_surface(FixedLocalVolSurface)
    surface.set_interpolation(_RestrictedFactory())
    with pytest.raises(LibraryException, match=r"^missing strike$"):
        _centre(kind, surface, -1.0)
    tight(_centre(kind, surface, 0.30), _AT_30[kind], reason="centre strike missing")
