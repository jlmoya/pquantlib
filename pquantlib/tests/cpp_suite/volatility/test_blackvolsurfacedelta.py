"""The Black volatility surface quoted in deltas.

# C++ parity: test-suite/blackvolsurfacedelta.cpp (v1.44.1).
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import pytest

from pquantlib.daycounters.actual_actual import ActualActual, Convention
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.payoffs import OptionType
from pquantlib.pricingengines.black_formula import black_formula
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.equity_fx.black_vol_surface_delta import (
    BlackVolatilitySurfaceDelta,
    SmileInterpolationMethod,
)
from pquantlib.termstructures.volatility.equity_fx.black_vol_time_extrapolation import (
    BlackVolTimeExtrapolation,
)
from pquantlib.termstructures.volatility.equity_fx.delta_vol_quote import AtmType, DeltaType
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

_REF_DATE = Date.from_ymd(1, Month.January, 2010)
_DC = ActualActual(Convention.ISDA)
_ATM_STRIKE = 1.18

_VOLS = [
    [0.15, 0.13, 0.135],  # 1M
    [0.14, 0.11, 0.125],  # 6M
    [0.13, 0.10, 0.12],  # 1Y
    [0.125, 0.095, 0.115],  # 2Y
]


@pytest.fixture(autouse=True)
def _evaluation_date() -> None:  # pyright: ignore[reportUnusedFunction]
    ObservableSettings().evaluation_date = _REF_DATE


def _months(n: int) -> Date:
    return _REF_DATE + Period(n, TimeUnit.Months)


def _years(n: int) -> Date:
    return _REF_DATE + Period(n, TimeUnit.Years)


def _curve(rate: float) -> FlatForward:
    return FlatForward(None, SimpleQuote(rate), _DC, settlement_days=0, calendar=TARGET())


def _surface(
    interpolation: SmileInterpolationMethod, extrapolation: BlackVolTimeExtrapolation.Type
) -> BlackVolatilitySurfaceDelta:
    return BlackVolatilitySurfaceDelta(
        reference_date=_REF_DATE,
        dates=[_months(1), _months(6), _years(1), _years(2)],
        put_deltas=[-0.25],
        call_deltas=[0.25],
        has_atm=True,
        black_vol_matrix=_VOLS,
        day_counter=_DC,
        calendar=TARGET(),
        spot=SimpleQuote(1.18),
        domestic_ts=_curve(0.02),
        foreign_ts=_curve(0.035),
        delta_type=DeltaType.Spot,
        atm_type=AtmType.AtmSpot,
        atm_delta_type=None,
        interpolation_method=interpolation,
        flat_strike_extrapolation=False,
        time_extrapolation_type=extrapolation,
    )


def _failures(checks: Sequence[tuple[str, float, float]], percent: float = 1e-8) -> list[str]:
    """The checks for which ``QL_CHECK_CLOSE`` with this tolerance in percent does not hold."""
    return [
        f"{what}: calculated {calculated!r}, expected {expected!r}"
        for what, calculated, expected in checks
        if not abs(calculated - expected) <= 0.01 * percent * min(abs(calculated), abs(expected))
    ]


def test_black_vol_surface_delta_constant_vol() -> None:
    const_vol = 0.10
    surface = BlackVolatilitySurfaceDelta(
        reference_date=_REF_DATE,
        dates=[Date.from_ymd(1, Month.January, 2011), Date.from_ymd(1, Month.January, 2012)],
        put_deltas=[-0.25],
        call_deltas=[0.25],
        has_atm=False,
        black_vol_matrix=[[const_vol, const_vol], [const_vol, const_vol]],
        day_counter=_DC,
        calendar=TARGET(),
        spot=SimpleQuote(1.0),
        domestic_ts=_curve(0.011),
        foreign_ts=_curve(0.012),
    )
    # also outside of 25 deltas and two years
    checks: list[tuple[str, float, float]] = []
    for t in (0.25, 0.5, 1.0, 1.5, 2.0, 2.5, 10.0):
        k = 0.5
        while k < 2.0:
            checks.append((f"time {t}, strike {k}", surface.black_vol_at_time(t, k), const_vol))
            k += 0.05
    failed = _failures(checks, 1e-12)
    assert not failed, "\n".join(failed)


def test_black_vol_surface_delta_non_constant_vol() -> None:
    surface = BlackVolatilitySurfaceDelta(
        reference_date=_REF_DATE,
        dates=[_months(1), _months(6), _years(1), _years(2)],
        put_deltas=[-0.25],
        call_deltas=[0.25],
        has_atm=True,
        black_vol_matrix=_VOLS,
        day_counter=_DC,
        calendar=TARGET(),
        spot=SimpleQuote(1.18),
        domestic_ts=_curve(0.02),
        foreign_ts=_curve(0.035),
    )

    def vol(date: Date, strike: float) -> float:
        return surface.black_vol_smile_at_date(date).volatility(strike)

    failed = _failures(
        [
            ("1M, of the matrix", vol(_months(1), _ATM_STRIKE), 0.13010360399),
            ("15D", vol(_REF_DATE + Period(15, TimeUnit.Days), _ATM_STRIKE), 0.13007226607),
            ("3M, interpolated in time", vol(_months(3), _ATM_STRIKE), 0.115077252583),
            ("6M, extrapolated to a low strike", vol(_months(6), 1.10), 0.1411379628132),
            ("6M, extrapolated to a high strike", vol(_months(6), 1.30), 0.136291154962),
        ]
    )
    assert not failed, "\n".join(failed)


def test_time_extrapolation() -> None:
    linear_variance = (0.09327379053, 0.11174756764, 0.11128755593)
    checks: list[tuple[str, float, float]] = []
    for extrapolation, at_three_years in (
        (BlackVolTimeExtrapolation.Type.FlatVolatility, (0.095, 0.11684859871, 0.11438709864)),
        (BlackVolTimeExtrapolation.Type.LinearVariance, linear_variance),
        (BlackVolTimeExtrapolation.Type.UseInterpolator, linear_variance),
    ):
        surface = _surface(SmileInterpolationMethod.Linear, extrapolation)
        if extrapolation == BlackVolTimeExtrapolation.Type.UseInterpolator:
            surface.enable_extrapolation()
        for date, expected in ((_years(2), (0.095, 0.11684859871, 0.11438709864)), (_years(3), at_three_years)):
            for shift, vol in zip((0.0, -0.1, 0.1), expected, strict=True):
                what = f"{extrapolation.name}, {date}, strike {_ATM_STRIKE + shift}"
                checks.append((what, surface.black_vol(date, _ATM_STRIKE + shift), vol))
    failed = _failures(checks)
    assert not failed, "\n".join(failed)


def test_smile_interpolation() -> None:
    # Values of C++ that show that the smiles are not insane and do not change unexpectedly: at the money, 0.1 below
    # and above it, 0.1 outside of the strikes and 0.5 outside of them. There the cubics give zero.
    natural = (0.11, 0.15285738778, 0.13548210924, 0.16572286711, 0.13314942082, 0.0, 0.0)
    checks: list[tuple[str, float, float]] = []
    for method, expected in (
        (
            SmileInterpolationMethod.Linear,
            (0.11, 0.14882625471, 0.13265179475, 0.17882625471, 0.14765179475, 0.33413127354, 0.23825897375),
        ),
        (SmileInterpolationMethod.NaturalCubic, natural),
        (SmileInterpolationMethod.FinancialCubic, natural),
        (
            SmileInterpolationMethod.CubicSpline,
            (0.11, 0.15226345029, 0.13619688725, 0.16765348886, 0.12948693808, 0.0, 0.0),
        ),
    ):
        surface = _surface(method, BlackVolTimeExtrapolation.Type.FlatVolatility)
        smile = surface.black_vol_smile_at_date(_months(6))
        low, high = smile.min_strike(), smile.max_strike()
        strikes = (_ATM_STRIKE, _ATM_STRIKE - 0.1, _ATM_STRIKE + 0.1, low - 0.1, high + 0.1, low - 0.5, high + 0.5)
        checks += [
            (f"{method.name}, strike {strike}", smile.volatility(strike), vol)
            for strike, vol in zip(strikes, expected, strict=True)
        ]
    failed = _failures(checks)
    assert not failed, "\n".join(failed)


def test_smile_section_with_atm_level() -> None:
    # The surface knows spot and curves, so its smile has an at-the-money level and can price options.
    spot = SimpleQuote(1.0)
    dts = FlatForward(_REF_DATE, SimpleQuote(0.011), _DC)
    fts = FlatForward(_REF_DATE, SimpleQuote(0.012), _DC)
    surface = BlackVolatilitySurfaceDelta(
        reference_date=_REF_DATE,
        dates=[Date.from_ymd(1, Month.January, 2011), Date.from_ymd(1, Month.January, 2012)],
        put_deltas=[-0.25],
        call_deltas=[0.25],
        has_atm=False,
        black_vol_matrix=[[0.10, 0.10], [0.10, 0.10]],
        day_counter=_DC,
        calendar=TARGET(),
        spot=spot,
        domestic_ts=dts,
        foreign_ts=fts,
    )
    maturity = Date.from_ymd(1, Month.July, 2011)
    smile = surface.smile_section(maturity)

    forward = spot.value() * fts.discount(maturity) / dts.discount(maturity)
    assert abs(smile.atm_level() - forward) <= 1.0e-12

    df = dts.discount(maturity)
    t = surface.time_from_reference(maturity)
    std_dev = smile.volatility(forward) * math.sqrt(t)
    expected = black_formula(OptionType.Call, forward, forward, std_dev, df)
    assert abs(smile.option_price(forward, OptionType.Call, df) - expected) <= 1.0e-12
