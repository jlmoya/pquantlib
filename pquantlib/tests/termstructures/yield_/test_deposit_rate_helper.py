"""Tests for DepositRateHelper."""

from __future__ import annotations

from typing import Any

import pytest

from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.exceptions import LibraryException
from pquantlib.indexes.ibor.euribor import Euribor, Euribor6M
from pquantlib.indexes.index_manager import IndexManager
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.yield_.deposit_rate_helper import DepositRateHelper
from pquantlib.testing import reference_reader
from pquantlib.testing.tolerance import tight
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit
from tests.indexes._mock_curves import FlatForwardMock


@pytest.fixture(autouse=True)
def _evaluation_date() -> None:  # pyright: ignore[reportUnusedFunction]
    """The evaluation date of the C++ probe."""
    ObservableSettings().evaluation_date = Date.from_ymd(17, Month.January, 2024)


@pytest.fixture(scope="module")
def ref() -> dict[str, Any]:
    return reference_reader.load("cluster/l2c")


def _flat_curve(rate: float, eval_date: Date) -> FlatForwardMock:
    return FlatForwardMock(eval_date, rate, Actual360())


def test_deposit_rate_helper_implied_quote_round_trips(ref: dict[str, Any]) -> None:
    eval_date = Date.from_ymd(17, Month.January, 2024)
    ts = _flat_curve(0.05, eval_date)
    helper = DepositRateHelper(
        SimpleQuote(0.05),
        tenor=Period(3, TimeUnit.Months),
        fixing_days=2,
        calendar=TARGET(),
        convention=BusinessDayConvention.ModifiedFollowing,
        end_of_month=True,
        day_counter=Actual360(),
        evaluation_date=eval_date,
    )
    helper.set_term_structure(ts)
    expected = ref["deposit_rate_helper"]
    assert helper.earliest_date().serial == expected["earliest_serial"]
    assert helper.maturity_date().serial == expected["maturity_serial"]
    tight(helper.implied_quote(), float(expected["implied_quote"]))


def test_deposit_rate_helper_with_explicit_ibor_index() -> None:
    eval_date = Date.from_ymd(17, Month.January, 2024)
    ts = _flat_curve(0.05, eval_date)
    idx = Euribor.three_months()
    helper = DepositRateHelper(SimpleQuote(0.05), ibor_index=idx, evaluation_date=eval_date)
    helper.set_term_structure(ts)
    # implied_quote should match the C++-probe value (continuous-comp vs
    # simple-rate divergence is ~3bp at 5% / 3M, matching the L2-C probe).
    tight(helper.implied_quote(), 0.050317307618303497)


def test_deposit_rate_helper_requires_ts_for_implied_quote() -> None:
    helper = DepositRateHelper(
        SimpleQuote(0.05),
        tenor=Period(3, TimeUnit.Months),
        fixing_days=2,
        calendar=TARGET(),
        convention=BusinessDayConvention.ModifiedFollowing,
        end_of_month=True,
        day_counter=Actual360(),
        evaluation_date=Date.from_ymd(17, Month.January, 2024),
    )
    with pytest.raises(LibraryException, match="term structure"):
        helper.implied_quote()


def test_deposit_rate_helper_requires_either_index_or_full_args() -> None:
    with pytest.raises(LibraryException, match="provide"):
        DepositRateHelper(SimpleQuote(0.05))


def test_rejected_deposit_releases_clone_with_traceback_alive() -> None:
    settings = ObservableSettings()
    settings.evaluation_date = Date.max_date()
    index = Euribor6M()
    quote = SimpleQuote(0.01)
    history = IndexManager().notifier(index.name())
    subjects = (quote, settings, history)
    before = [subject.observers() for subject in subjects]

    with pytest.raises(LibraryException) as refused:
        DepositRateHelper(quote, ibor_index=index)
    assert str(refused.value) == (
        "Date's serial number (109575) outside allowed range [367-109574], "
        "i.e. [January 1st, 1901-December 31st, 2199]"
    )
    assert [subject.observers() for subject in subjects] == before
    settings.evaluation_date = Date.from_ymd(3, Month.January, 2025)
    quote.set_value(0.02)
    assert quote.value() == 0.02


def test_live_deposit_clone_observes_date_and_history() -> None:
    index = Euribor6M()
    history = IndexManager().notifier(index.name())
    before = history.observers()
    helper = DepositRateHelper(0.01, ibor_index=index)
    [clone] = [observer for observer in history.observers() if observer not in before]
    assert clone in ObservableSettings().observers()
    assert index in history.observers()
    assert helper in ObservableSettings().observers()
