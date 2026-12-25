"""AbcdAtmVolCurve against C++ while its quotes and the evaluation date change.

Reference: migration-harness/references/v143/ts/abcdatmvolcurve.json
Probe:     migration-harness/cpp/probes/v143_ts_abcdatmvolcurve/probe.cpp
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Iterator
from typing import Any

import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.experimental.volatility.abcd_atm_vol_curve import AbcdAtmVolCurve
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.testing import reference_reader, tolerance
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

_REFERENCE: dict[str, Any] = reference_reader.load("v143/ts/abcdatmvolcurve")


@pytest.fixture(autouse=True)
def _restore_evaluation_date() -> Iterator[None]:  # pyright: ignore[reportUnusedFunction]
    previous = ObservableSettings().evaluation_date
    yield
    ObservableSettings().evaluation_date = previous


@pytest.mark.parametrize("case", _REFERENCE["cases"], ids=["all tenors", "without the third tenor"])
def test_curve_matches_cpp_in_every_state(case: dict[str, Any]) -> None:
    ObservableSettings().evaluation_date = Date(_REFERENCE["today"])
    quotes = [SimpleQuote(v) for v in _REFERENCE["vols"]]
    curve = AbcdAtmVolCurve(
        2,
        TARGET(),
        [Period(n, TimeUnit.Years) for n in _REFERENCE["tenors_in_years"]],
        quotes,
        case["included"],
        BusinessDayConvention.Following,
        Actual365Fixed(),
    )
    new, changed, moved, changed_again = case["states"]
    _same_state(curve, new)
    quotes[1].set_value(0.17)
    _same_state(curve, changed)
    ObservableSettings().evaluation_date = Date(_REFERENCE["later"])
    _same_state(curve, moved)
    quotes[1].set_value(0.18)
    _same_state(curve, changed_again)
    assert curve.min_strike() == -sys.float_info.max
    assert curve.max_strike() == sys.float_info.max


def _same_state(curve: AbcdAtmVolCurve, expected: dict[str, Any]) -> None:
    assert [d.serial_number() for d in curve.option_dates()] == expected["option_dates"]
    _same(curve.option_times(), expected["option_times"], "option times")
    assert len(curve.option_tenors_in_interpolation()) == expected["tenors_in_interpolation"]
    _same_fit(curve, expected["before_use"])
    _same_or_throws(lambda t: curve.atm_vol_at_time(t, True), expected["vols"])
    _same_or_throws(lambda t: curve.atm_variance_at_time(t, True), expected["variances"])
    _same_or_throws(curve.k_at_time, expected["k_at"])
    assert curve.max_date().serial_number() == expected["max_date"]
    _same_fit(curve, expected["after_use"])


def _same_fit(curve: AbcdAtmVolCurve, expected: dict[str, Any]) -> None:
    _same([curve.a(), curve.b(), curve.c(), curve.d()], expected["fitted"], "fitted")
    _same([curve.rms_error(), curve.max_error()], [expected["rms_error"], expected["max_error"]], "errors")
    _same(curve.k_values(), expected["k"], "k")
    assert int(curve.end_criteria()) == expected["end_criteria"]


def _same(actual: list[float], expected: list[float], what: str) -> None:
    for i, (a, e) in enumerate(zip(actual, expected, strict=True)):
        tolerance.tight(a, e, reason=f"{what} {i}")


def _same_or_throws(f: Callable[[float], float], expected: list[Any]) -> None:
    for t, e in zip(_REFERENCE["at"], expected, strict=True):
        if e == "throws":
            with pytest.raises(LibraryException):
                f(t)
        else:
            tolerance.tight(f(t), e, reason=f"t = {t}")
