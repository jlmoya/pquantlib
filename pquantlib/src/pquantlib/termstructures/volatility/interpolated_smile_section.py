"""InterpolatedSmileSection — strike-vol slice with cubic interpolation.

# C++ parity: ql/termstructures/volatility/interpolatedsmilesection.hpp
# (v1.43).

The C++ template takes an ``Interpolator`` policy; here ``interpolator`` is a
factory, natural cubic spline by default. The smile is given as in C++ by
standard deviations, numbers or quotes, or directly by volatilities. It is lazy
and follows its quotes.

With ``flat_strike_extrapolation`` the volatility outside the strikes is that
of the nearest one.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from pquantlib import qassert
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.day_counter import DayCounter
from pquantlib.math.array import Array
from pquantlib.math.interpolations.cubic_interpolation import CubicNaturalSpline
from pquantlib.patterns.lazy_object import LazyObject
from pquantlib.pricingengines import _ieee_arithmetic as ieee
from pquantlib.quotes.quote import Quote
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.smile_section import SmileSection
from pquantlib.termstructures.volatility.volatility_type import VolatilityType
from pquantlib.time.date import Date

# Factory type: ``(strikes, vols) -> interpolation callable``.
# Each interpolator must be callable as ``f(strike) -> vol`` and must
# accept a single float argument. We accept the type loosely (Any)
# because pquantlib's Interpolation base implements `__call__` via a
# `_value(x)` hook + bound checks.
InterpolatorFactory = Callable[[Array, Array], Any]


def _default_interpolator(strikes: Array, vols: Array) -> CubicNaturalSpline:
    """Default factory — natural cubic spline from L9-A."""
    return CubicNaturalSpline(strikes, vols)


def _quote(value: float | Quote | None) -> Quote:
    return value if isinstance(value, Quote) else SimpleQuote(value)


class InterpolatedSmileSection(SmileSection, LazyObject):
    """Strike-vol slice with interpolation (cubic-natural by default).

    Args:
        strikes: x-axis (strikes); must be sorted ascending.
        volatilities: volatilities at the strikes, or
        std_devs: standard deviations at the strikes, as numbers or quotes.
        atm_level: ATM forward, a number or a quote; without it ``atm_level()`` fails.
        exercise_time / exercise_date / day_counter / reference_date:
            same construction modes as :class:`SmileSection`. When
            ``exercise_date`` is given without a day-counter, defaults
            to C++ Actual365Fixed.
        interpolator: factory function ``(strikes, vols) -> interp``.
            Default is :func:`_default_interpolator` (CubicNaturalSpline).
        volatility_type: ShiftedLognormal (default) or Normal.
        shift: shifted-lognormal shift; default 0.
        flat_strike_extrapolation: if True, return the nearest-pillar
            vol when strike is outside ``[min_strike, max_strike]``.
            Mirrors the C++ flag.
    """

    def __init__(
        self,
        *,
        strikes: Sequence[float],
        volatilities: Sequence[float] | None = None,
        std_devs: Sequence[float | Quote] | None = None,
        atm_level: float | Quote | None,
        exercise_time: float | None = None,
        exercise_date: Date | None = None,
        day_counter: DayCounter | None = None,
        reference_date: Date | None = None,
        interpolator: InterpolatorFactory | None = None,
        volatility_type: VolatilityType = VolatilityType.ShiftedLognormal,
        shift: float = 0.0,
        flat_strike_extrapolation: bool = False,
    ) -> None:
        if exercise_date is not None and day_counter is None:
            day_counter = Actual365Fixed()
        LazyObject.__init__(self)
        SmileSection.__init__(
            self,
            exercise_date=exercise_date,
            exercise_time=exercise_time,
            day_counter=day_counter,
            reference_date=reference_date,
            volatility_type=volatility_type,
            shift=shift,
        )

        ks = np.ascontiguousarray(strikes, dtype=np.float64)
        qassert.require(
            (volatilities is None) is not (std_devs is None),
            "either volatilities or standard deviations are needed",
        )
        self._std_devs: list[Quote] | None = None if std_devs is None else [_quote(s) for s in std_devs]
        self._vols: Array = (
            np.zeros(len(std_devs))
            if std_devs is not None
            else np.ascontiguousarray(volatilities, dtype=np.float64)
        )
        qassert.require(
            ks.size >= 2,
            "InterpolatedSmileSection needs at least 2 strike pillars",
        )
        qassert.require(
            ks.size == self._vols.size,
            "strikes and volatilities must have the same length",
        )
        qassert.require(
            bool(np.all(np.diff(ks) > 0.0)),
            "strikes must be strictly sorted in ascending order",
        )
        self._strikes: Array = ks
        self._atm_level: Quote = _quote(atm_level)
        for quote in (*(self._std_devs or ()), self._atm_level):
            quote.register_with(self)
        # as in C++ it stays that of the first evaluation date
        self._sqrt_time: float = math.sqrt(self.exercise_time())
        self._flat_strike_extrapolation: bool = flat_strike_extrapolation
        self._factory: InterpolatorFactory = interpolator if interpolator is not None else _default_interpolator
        self._interp: Any = self._factory(ks, self._vols)

    # --- LazyObject ----------------------------------------------------

    def _perform_calculations(self) -> None:
        if self._std_devs is not None:
            self._vols = np.asarray([ieee.div(q.value(), self._sqrt_time) for q in self._std_devs])
            self._interp = self._factory(self._strikes, self._vols)

    def update(self) -> None:
        SmileSection.update(self)
        LazyObject.update(self)

    # --- SmileSection overrides ---------------------------------------

    def min_strike(self) -> float:
        return float(self._strikes[0])

    def max_strike(self) -> float:
        return float(self._strikes[-1])

    def atm_level(self) -> float:
        return self._atm_level.value()

    def _volatility_impl(self, strike: float) -> float:
        self.calculate()
        if self._flat_strike_extrapolation and not self.min_strike() <= strike <= self.max_strike():
            nearest = self.min_strike() if strike < self.min_strike() else self.max_strike()
            return float(self._interp(nearest, allow_extrapolation=True))
        return max(float(self._interp(strike, allow_extrapolation=True)), 0.0)
