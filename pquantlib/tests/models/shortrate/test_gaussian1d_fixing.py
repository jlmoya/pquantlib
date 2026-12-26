"""Rates of a Gaussian1dModel for a fixing of today, with and without the setting that wants the stored one.

Reference: ``migration-harness/cpp/probes/java/models/shortrate/gaussian1d_fixing_probe.cpp``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.indexes.ibor.euribor import Euribor
from pquantlib.indexes.swap.euribor_swap_isda_fix_a import EuriborSwapIsdaFixA
from pquantlib.models.shortrate.onefactor.gsr import Gsr
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing import tolerance
from pquantlib.testing.reference_reader import load
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

_CASES: dict[str, Any] = {
    c["name"]: c["expected"] for c in load("java/models/shortrate/gaussian1d/fixing")["cases"]
}
_YESTERDAY, _TODAY, _TOMORROW = (Date.from_ymd(d, Month.September, 2015) for d in (15, 16, 17))


def _outcome(rate: Callable[[], float]) -> float | str:
    try:
        return rate()
    except LibraryException as e:
        return str(e)


def test_matches_cpp() -> None:
    settings = ObservableSettings()
    settings.evaluation_date = _TODAY
    curve = FlatForward.from_rate(_TODAY, 0.03, Actual365Fixed())
    five_years = Period(5, TimeUnit.Years)
    ibor = Euribor(Period(6, TimeUnit.Months), curve)
    swap = EuriborSwapIsdaFixA(five_years, curve)
    model = Gsr(curve, [], [0.01], 0.02, 60.0)

    def check(name: str) -> None:
        for d, row in zip((_YESTERDAY, _TODAY, _TOMORROW), _CASES[name], strict=True):
            actual = [
                _outcome(lambda d=d: model.forward_rate(d, None, 0.0, ibor)),
                _outcome(lambda d=d: model.swap_rate(d, five_years, None, 0.0, swap)),
            ]
            for a, e in zip(actual, row, strict=True):
                if isinstance(a, str) or isinstance(e, str):
                    assert a == e, name
                else:
                    tolerance.tight(a, e, reason=name)

    check("no fixings")
    settings.enforces_todays_historic_fixings = True
    check("no fixings, enforced after the calculation")
    model.update()
    check("no fixings, enforced")
    for d in (_YESTERDAY, _TODAY):
        ibor.add_fixing(d, 0.05 if d == _TODAY else 0.04)
        swap.add_fixing(d, 0.06 if d == _TODAY else 0.07)
    check("fixings, enforced")
    settings.enforces_todays_historic_fixings = False
    model.update()
    check("fixings")
