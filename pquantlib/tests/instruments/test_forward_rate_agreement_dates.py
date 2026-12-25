"""Forward rate agreements before, on and after their value date.

Reference: ``migration-harness/cpp/probes/java/instruments/forward_rate_agreement_probe.cpp``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any

import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.indexes.ibor.euribor import Euribor
from pquantlib.indexes.index_manager import IndexManager
from pquantlib.instruments.forward_rate_agreement import ForwardRateAgreement
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.position import PositionType
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing.reference_reader import load
from pquantlib.testing.tolerance import exact, tight
from pquantlib.time.date import Date
from pquantlib.time.month import Month

_CASES: dict[str, dict[str, Any]] = {
    c["name"]: c for c in load("java/instruments/forward/rate/agreement")["cases"]
}
_START = Date.from_ymd(15, Month.May, 2026)
_VALUE_DATE = Date.from_ymd(19, Month.November, 2026)
_MATURITIES = {
    "index": None,
    "saturday": Date.from_ymd(20, Month.February, 2027),
    "same": _VALUE_DATE,
    "may": Date.from_ymd(31, Month.May, 2027),
}


@pytest.fixture(autouse=True)
def _settings() -> Iterator[None]:  # pyright: ignore[reportUnusedFunction]
    settings = ObservableSettings()
    before = settings.evaluation_date, settings.include_reference_date_events
    IndexManager().clear_histories()
    settings.evaluation_date = _START
    yield
    settings.evaluation_date, settings.include_reference_date_events = before
    IndexManager().clear_histories()


def _make(
    maturity: str, position: PositionType, strike: float, notional: float, own_curve: bool
) -> ForwardRateAgreement:
    index = Euribor.three_months(FlatForward.from_rate(_START, 0.03, Actual365Fixed()))
    index.add_fixing(index.fixing_date(_VALUE_DATE), 0.0333, True)
    return ForwardRateAgreement(
        index,
        _VALUE_DATE,
        position,
        strike,
        notional,
        _MATURITIES[maturity],
        FlatForward.from_rate(_START, 0.02, Actual365Fixed()) if own_curve else None,
    )


def _check(call: Callable[[], float], expected: float | str) -> None:
    if expected == "error":
        with pytest.raises(LibraryException):
            call()
    else:
        assert isinstance(expected, float | int)
        tight(call(), expected)


@pytest.mark.parametrize("name", [n for n in _CASES if "/" in n])
def test_values(name: str) -> None:
    given = _CASES[name]["inputs"]
    settings = ObservableSettings()
    position = PositionType.Long if given["long"] else PositionType.Short
    for key, expected in _CASES[name]["expected"].items():
        serial, included = key.split("/")
        settings.evaluation_date = Date(int(serial))
        settings.include_reference_date_events = included == "included"
        fra = _make(given["maturity"], position, 0.025, 1000000.0, given["ownCurve"])
        assert fra.is_expired() == expected["isExpired"], key
        _check(fra.npv, expected["NPV"])
        _check(lambda fra=fra: fra.forward_rate().rate(), expected["forwardRate"])
        exact(fra.fixing_date().serial_number(), expected["fixingDate"])
        if "amount" in expected:
            _check(fra.amount, expected["amount"])


@pytest.mark.parametrize(
    ("name", "maturity", "notional", "message"),
    [
        ("noNotional", "may", 0.0, "notionalAmount must be positive"),
        ("noPeriod", "same", 1.0, "valueDate must be earlier than maturityDate"),
    ],
)
def test_refusals(name: str, maturity: str, notional: float, message: str) -> None:
    assert _CASES[name]["expected"] == "error"
    with pytest.raises(LibraryException, match=message):
        _make(maturity, PositionType.Long, 0.02, notional, True)


def test_todays_fixing_is_used() -> None:
    """The fixing of today counts when the index has it (forwardrateagreement.cpp:104)."""
    index = Euribor.three_months(FlatForward.from_rate(_START, 0.03, Actual365Fixed()))
    fixing_date = index.fixing_date(_VALUE_DATE)
    index.add_fixing(fixing_date, 0.0333, True)
    ObservableSettings().evaluation_date = fixing_date
    fra = ForwardRateAgreement(index, _VALUE_DATE, PositionType.Long, 0.025, 100.0)
    exact(fra.forward_rate().rate(), 0.0333)
