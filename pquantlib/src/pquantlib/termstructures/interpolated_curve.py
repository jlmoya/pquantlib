"""What the curves with nodes check before they interpolate.

# C++ parity: ql/termstructures/interpolatedcurve.hpp (v1.43) and the ``initialize`` methods of the curves.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from pquantlib import qassert
from pquantlib.daycounters.day_counter import DayCounter
from pquantlib.math.closeness import close
from pquantlib.time.date import Date


def of_interpolator(interpolator: Any, name: str, default: Any) -> Any:
    """An attribute of an interpolator, which can be a class, a factory or the ``interpolate`` of a factory."""
    return getattr(getattr(interpolator, "__self__", interpolator), name, default)


def check_nodes(dates: Sequence[Date], data: Sequence[float], interpolator: Any) -> None:
    """Refuse fewer dates than the interpolation needs, and data for other than these dates."""
    required = of_interpolator(interpolator, "required_points", 2)
    qassert.require(len(dates) >= required, "not enough input dates given")
    qassert.require(len(data) == len(dates), "dates/data count mismatch")


def curve_times(dates: Sequence[Date], reference_date: Date, day_counter: DayCounter) -> list[float]:
    """The times of the nodes. Dates must rise and have different times.

    # C++ parity: ``InterpolatedCurve::setupTimes`` (interpolatedcurve.hpp:99-116).
    """
    times = [day_counter.year_fraction(reference_date, dates[0])]
    for i in range(1, len(dates)):
        qassert.require(dates[i] > dates[i - 1], f"dates not sorted: {dates[i]} passed after {dates[i - 1]}")
        times.append(day_counter.year_fraction(reference_date, dates[i]))
        qassert.require(
            not close(times[i], times[i - 1]),
            f"two passed dates ({dates[i - 1]} and {dates[i]}) correspond to the same time "
            f"under this curve's day count convention ({day_counter.name()})",
        )
    return times


__all__ = ["check_nodes", "curve_times", "of_interpolator"]
