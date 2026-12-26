"""A smile interpolated between standard deviations.

# C++ parity: test-suite/interpolatedsmilesection.cpp (v1.44.1). ``volatilityImpl`` and ``varianceImpl``, which
# are public in this C++ class, are the same as ``volatility`` and ``variance`` here.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.math.distributions.cumulative_normal_distribution import CumulativeNormalDistribution
from pquantlib.math.distributions.normal_distribution import NormalDistribution
from pquantlib.math.interpolations.linear import LinearInterpolation
from pquantlib.payoffs import OptionType
from pquantlib.pricingengines.black_formula import black_formula
from pquantlib.quotes.quote import Quote
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.interpolated_smile_section import InterpolatedSmileSection
from pquantlib.termstructures.volatility.volatility_type import VolatilityType

_EXPIRY = 0.25  # three months
_SQRT_T = math.sqrt(_EXPIRY)
_VOL = 0.20


def _linear_interp(x: float, x1: float, y1: float, x2: float, y2: float) -> float:
    if x2 == x1:
        return y1
    return y1 + (y2 - y1) * ((x - x1) / (x2 - x1))


def _close(calculated: float, expected: float) -> bool:
    """``QL_CHECK_CLOSE`` with a tolerance of 1e-12 percent."""
    return abs(calculated - expected) <= 1e-14 * min(abs(calculated), abs(expected))


def _section(strikes: Sequence[float], std_devs: Sequence[float | Quote]) -> InterpolatedSmileSection:
    return InterpolatedSmileSection(
        exercise_time=_EXPIRY,
        strikes=strikes,
        std_devs=std_devs,
        atm_level=95.0,
        interpolator=LinearInterpolation,
        day_counter=Actual365Fixed(),
    )


def _flat_section(atm_level: float) -> InterpolatedSmileSection:
    """One year, a flat volatility of 20% and strikes 10% around the money."""
    return InterpolatedSmileSection(
        exercise_time=1.0,
        strikes=[0.9 * atm_level, atm_level, 1.1 * atm_level],
        std_devs=[_VOL, _VOL, _VOL],
        atm_level=atm_level,
        interpolator=LinearInterpolation,
        day_counter=Actual365Fixed(),
    )


def test_interpolation_and_variance() -> None:
    std_devs = [0.20 * _SQRT_T, 0.15 * _SQRT_T, 0.18 * _SQRT_T]
    section = _section([90.0, 100.0, 110.0], std_devs)
    expected = _linear_interp(95.0, 90.0, std_devs[0] / _SQRT_T, 100.0, std_devs[1] / _SQRT_T)
    assert _close(section.volatility(95.0), expected)
    assert _close(section.variance(95.0), expected * expected * _EXPIRY)


def test_extrapolation_when_allowed() -> None:
    std_devs = [0.20 * _SQRT_T, 0.15 * _SQRT_T, 0.18 * _SQRT_T]
    section = _section([90.0, 100.0, 110.0], std_devs)
    v90, v100, v110 = (s / _SQRT_T for s in std_devs)
    assert _close(section.volatility(80.0), _linear_interp(80.0, 90.0, v90, 100.0, v100))
    assert _close(section.volatility(120.0), _linear_interp(120.0, 110.0, v110, 100.0, v100))


def test_handles_update_propagates() -> None:
    q0, q1, q2 = (SimpleQuote(vol * _SQRT_T) for vol in (0.20, 0.15, 0.18))
    section = InterpolatedSmileSection(
        exercise_time=_EXPIRY,
        strikes=[80.0, 90.0, 100.0],
        std_devs=[q0, q1, q2],
        atm_level=SimpleQuote(95.0),
        interpolator=LinearInterpolation,
    )
    v100 = q2.value() / _SQRT_T
    assert _close(section.volatility(95.0), _linear_interp(95.0, 90.0, q1.value() / _SQRT_T, 100.0, v100))
    q1.set_value(0.20 * _SQRT_T)
    assert _close(section.volatility(95.0), _linear_interp(95.0, 90.0, q1.value() / _SQRT_T, 100.0, v100))


def test_flat_strike_extrapolation() -> None:
    q0, q1, q2 = (SimpleQuote(vol * _SQRT_T) for vol in (0.20, 0.15, 0.18))
    section = InterpolatedSmileSection(
        exercise_time=_EXPIRY,
        strikes=[90.0, 100.0, 110.0],
        std_devs=[q0, q1, q2],
        atm_level=SimpleQuote(95.0),
        interpolator=LinearInterpolation,
        day_counter=Actual365Fixed(),
        volatility_type=VolatilityType.ShiftedLognormal,
        shift=0.0,
        flat_strike_extrapolation=True,
    )
    assert _close(section.volatility(85.0), q0.value() / _SQRT_T)
    assert _close(section.volatility(120.0), q2.value() / _SQRT_T)

    # the volatility below the strikes follows the quote of the first one
    q0.set_value(0.21 * _SQRT_T)
    assert _close(section.volatility(85.0), q0.value() / _SQRT_T)


def test_error_throwing_when_non_sorted_strikes() -> None:
    with pytest.raises(LibraryException):
        _section([90.0, 110.0, 100.0], [0.20 * _SQRT_T, 0.15 * _SQRT_T, 0.18 * _SQRT_T])


def test_digital_option_price_at_large_strikes() -> None:
    # The digital differences the option price across a gap. Once the gap falls below the strike's own
    # precision the interval quantizes to whole ulps. At the low levels the floor of the gap never binds.
    #
    # At the money with a flat smile, P(S > F) = N(-sigma sqrt(T) / 2) at every level.
    expected = CumulativeNormalDistribution()(-0.5 * _VOL)
    failed: list[str] = []
    for atm_level in (1.0e2, 1.0e3, 1.0e6, 1.0e11):
        calculated = _flat_section(atm_level).digital_option_price(atm_level, OptionType.Call, 1.0)
        if not abs(calculated - expected) <= 1e-4:
            failed.append(f"strike {atm_level:g}: calculated {calculated}, expected {expected}")
    assert not failed, "\n".join(failed)


def test_density_at_large_strikes() -> None:
    # The density differences the digital, which itself differences the option price, so the roundoff is
    # |strike| eps / gap^2 against a density that falls like 1 / strike. With a fixed gap the relative error
    # reaches 100% around 3e4. The levels are the default gap, KOSPI, S&P 500, Nikkei 225 and beyond.
    failed: list[str] = []
    for atm_level in (1.0e2, 2.5e3, 5.0e3, 3.8e4, 1.0e6, 1.0e11):
        calculated = _flat_section(atm_level).density(atm_level, 1.0)
        # At the money with a flat smile the Black density is phi(d2) / (K sigma sqrt(T)), d2 = -sigma sqrt(T) / 2.
        expected = NormalDistribution()(-0.5 * _VOL) / (atm_level * _VOL)
        if not abs(calculated - expected) / expected <= 1e-3:
            failed.append(f"strike {atm_level:g}: calculated {calculated}, expected {expected}")
    assert not failed, "\n".join(failed)


def test_density_honours_explicit_gap() -> None:
    # A gap above the floor reaches both digitals and the divisor: the density is the central second
    # difference of the call price.
    atm_level = 1.0e11
    gap = 1.0e10
    calculated = _flat_section(atm_level).density(atm_level, 1.0, gap)

    def call(strike: float) -> float:
        return black_formula(OptionType.Call, strike, atm_level, _VOL)

    expected = (call(atm_level - gap) - 2.0 * call(atm_level) + call(atm_level + gap)) / (gap * gap)
    assert abs(calculated - expected) / expected <= 1e-8
