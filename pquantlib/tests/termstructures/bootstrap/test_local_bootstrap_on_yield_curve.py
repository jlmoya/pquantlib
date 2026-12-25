"""LocalBootstrap on a piecewise forward curve with the convex-monotone spline.

Reference: migration-harness/references/v143/ts/localbootstrap.json
Probe:     migration-harness/cpp/probes/v143_ts_localbootstrap/probe.cpp
"""

from __future__ import annotations

from collections.abc import Iterator
from functools import partial
from typing import Any

import pytest

from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.thirty_360 import Convention, Thirty360
from pquantlib.exceptions import LibraryException
from pquantlib.indexes.ibor.euribor import Euribor, Euribor6M
from pquantlib.math.interpolations.convex_monotone_interpolation import ConvexMonotone
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.bootstrap.local_bootstrap import LocalBootstrap
from pquantlib.termstructures.bootstrap_helper import BootstrapHelper
from pquantlib.termstructures.yield_.deposit_rate_helper import DepositRateHelper
from pquantlib.termstructures.yield_.piecewise_yield_curve import PiecewiseYieldCurve
from pquantlib.termstructures.yield_.swap_rate_helper import SwapRateHelper
from pquantlib.termstructures.yield_.yield_traits import ForwardRate
from pquantlib.testing import reference_reader, tolerance
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.compounding import Compounding
from pquantlib.time.date import Date
from pquantlib.time.frequency import Frequency
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

_REF: dict[str, Any] = reference_reader.load("v143/ts/localbootstrap")
_TODAY = Date(_REF["evaluation_date"])


@pytest.fixture(autouse=True)
def _evaluation_date() -> Iterator[None]:  # pyright: ignore[reportUnusedFunction]
    settings = ObservableSettings()
    previous = settings.evaluation_date
    settings.evaluation_date = _TODAY
    yield
    settings.evaluation_date = previous


def _quote(percent: float | None) -> SimpleQuote:
    return SimpleQuote(None if percent is None else percent / 100)


def _helpers(case: dict[str, Any]) -> list[BootstrapHelper[Any]]:
    index = Euribor6M()
    deposits = [
        DepositRateHelper(
            _quote(rate), ibor_index=Euribor(Period(n, TimeUnit.Months)), evaluation_date=_TODAY
        )
        for n, rate in case["deposits"]
    ]
    swaps = [
        SwapRateHelper(
            _quote(rate),
            Period(n, TimeUnit.Years),
            TARGET(),
            Frequency.Annual,
            BusinessDayConvention.Unadjusted,
            Thirty360(Convention.BondBasis),
            index,
            evaluation_date=_TODAY,
        )
        for n, rate in case["swaps"]
    ]
    return [*deposits, *swaps]


def _curve(case: dict[str, Any], *, accuracy_of_curve: float | None = None) -> PiecewiseYieldCurve:
    return PiecewiseYieldCurve(
        ForwardRate,
        _TODAY,
        _helpers(case),
        Actual360(),
        interpolator=ConvexMonotone(
            case["quadraticity"], case["monotonicity"], case["force_positive_interpolation"]
        ),
        accuracy=1e-12 if accuracy_of_curve is None else accuracy_of_curve,
        bootstrap=partial(
            LocalBootstrap,
            localisation=case["localisation"],
            force_positive=case["force_positive"],
            accuracy=case["accuracy"] if accuracy_of_curve is None else None,
        ),
    )


@pytest.mark.parametrize("case", _REF["cases"], ids=lambda c: c["name"])
def test_local_bootstrap(case: dict[str, Any]) -> None:
    if case.get("constructor"):
        with pytest.raises(LibraryException) as failure:
            _curve(case)
        assert str(failure.value).startswith(case["throws"])
        return
    curve = _curve(case)
    if "throws" in case:
        # a failed bootstrap leaves no curve behind
        for message in (case["throws"], case["second"]):
            with pytest.raises(LibraryException) as failure:
                curve.discount(1.0)
            assert str(failure.value).startswith(message)
        return
    assert [d.serial_number() for d in curve.dates()] == case["dates"]
    for name, values in (("times", curve.times()), ("data", curve.data())):
        for actual, expected in zip(values, case[name], strict=True):
            tolerance.tight(actual, expected, reason=name)
    last = len(case["points"]) - 1
    for i, t in enumerate(case["points"]):
        beyond = i == last
        reason = f"t = {t}"
        tolerance.tight(curve.discount(t, beyond), case["discounts"][i], reason=reason)
        zero = curve.zero_rate(t, Compounding.Continuous, extrapolate=beyond)
        tolerance.tight(zero.rate(), case["zeros"][i], reason=reason)


@pytest.mark.parametrize(
    "case", [c for c in _REF["cases"] if c["accuracy"] is not None and "data" in c], ids=lambda c: c["name"]
)
def test_without_its_own_accuracy_it_takes_that_of_the_curve(case: dict[str, Any]) -> None:
    curve = _curve(case, accuracy_of_curve=case["accuracy"])
    for actual, expected in zip(curve.data(), case["data"], strict=True):
        tolerance.tight(actual, expected)
