"""Tests for ql/settings.{hpp,cpp} ``SavedSettings``.

Every expected value comes from ``migration-harness/cpp/probes/v143_root_tail/probe.cpp``
(``emitSavedSettings``) run against C++ QuantLib v1.44.1; the reference lives at
``migration-harness/references/v143/root/tail.json``.

The probe sets ``Settings::instance().evaluationDate()`` in ``emitSavedSettings``
(`Settings::instance().evaluationDate() = EVAL_DATE;`, first statement of the
"Case 1" block). Every global it touches is pinned here by the
``_pinned_settings`` autouse fixture and restored in teardown.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import nullcontext
from typing import Any

import pytest

from pquantlib.patterns.observable_settings import ObservableSettings, SavedSettings
from pquantlib.testing import reference_reader
from pquantlib.time.date import Date
from pquantlib.time.month import Month


class _Counter:
    count = 0

    def update(self) -> None:
        self.count += 1


@pytest.fixture(scope="module")
def cpp() -> dict[str, Any]:
    return reference_reader.load("v143/root/tail")


@pytest.fixture(autouse=True)
def _pinned_settings(cpp: dict[str, Any]) -> Iterator[None]:  # pyright: ignore[reportUnusedFunction]
    settings = ObservableSettings()
    saved_date = settings.evaluation_date
    saved_irde = settings.include_reference_date_events
    saved_itcf = settings.include_todays_cash_flows
    saved_ethf = settings.enforces_todays_historic_fixings
    settings.evaluation_date = Date(int(cpp["has_occurred"]["eval_date_serial"]))
    try:
        yield
    finally:
        settings.evaluation_date = saved_date
        settings.include_reference_date_events = saved_irde
        settings.include_todays_cash_flows = saved_itcf
        settings.enforces_todays_historic_fixings = saved_ethf


def test_restores_every_field(cpp: dict[str, Any]) -> None:
    """C++ ``SavedSettings`` snapshots and restores exactly four fields."""
    exp = cpp["saved_settings"]["pinned_restore"]
    settings = ObservableSettings()
    settings.evaluation_date = Date(int(cpp["has_occurred"]["eval_date_serial"]))
    settings.include_reference_date_events = False
    settings.include_todays_cash_flows = None
    settings.enforces_todays_historic_fixings = False

    with SavedSettings():
        settings.evaluation_date = Date.from_ymd(1, Month.December, 2030)
        settings.include_reference_date_events = True
        settings.include_todays_cash_flows = True
        settings.enforces_todays_historic_fixings = True

    assert settings.evaluation_date_or_today().serial_number() == exp["evaluation_date"]
    assert settings.include_reference_date_events is exp["include_reference_date_events"]
    assert settings.include_todays_cash_flows is exp["include_todays_cash_flows"]
    assert settings.enforces_todays_historic_fixings is exp["enforces_todays_historic_fixings"]


def test_optional_false_is_restored_as_false(cpp: dict[str, Any]) -> None:
    """C++ ``includeTodaysCashFlows`` is ``ext::optional<bool>``; False != unset."""
    settings = ObservableSettings()
    settings.include_todays_cash_flows = False
    with SavedSettings():
        settings.include_todays_cash_flows = None
    assert settings.include_todays_cash_flows is cpp["saved_settings"]["optional_false_restore"]


def test_optional_unset_is_restored_as_unset(cpp: dict[str, Any]) -> None:
    settings = ObservableSettings()
    settings.include_todays_cash_flows = None
    with SavedSettings():
        settings.include_todays_cash_flows = True
    assert settings.include_todays_cash_flows is cpp["saved_settings"]["optional_unset_restore"]


def test_unset_evaluation_date_comes_back_unset(cpp: dict[str, Any]) -> None:
    assert cpp["saved_settings"]["unset_entry_restores_to_unset"] is True
    settings = ObservableSettings()
    settings.reset_evaluation_date()
    with SavedSettings():
        settings.evaluation_date = Date.from_ymd(1, Month.December, 2030)
    assert settings.evaluation_date is None


def test_evaluation_date_handling() -> None:
    """# C++ parity: test-suite/settings.cpp, testEvaluationDateHandling."""
    settings = ObservableSettings()
    settings.reset_evaluation_date()

    today = Date.todays_date()
    evaluation_date = settings.evaluation_date_or_today()
    assert evaluation_date in (today, Date.todays_date())

    explicit_date = Date.from_ymd(18, Month.July, 2026)
    settings.evaluation_date = explicit_date
    assert settings.evaluation_date_or_today() == explicit_date


def test_notifications_on_date_change() -> None:
    """# C++ parity: test-suite/settings.cpp, testNotificationsOnDateChange."""
    settings = ObservableSettings()
    settings.evaluation_date = Date.from_ymd(11, Month.February, 2021)
    flag = _Counter()
    settings.register_with(flag)

    settings.evaluation_date = Date.from_ymd(11, Month.February, 2021)
    assert flag.count == 0

    settings.evaluation_date = Date.from_ymd(12, Month.February, 2021)
    assert flag.count > 0


def test_evaluation_date_after_every_kind_of_change() -> None:
    """What is left behind, and who hears of it.

    C++ probe: migration-harness/cpp/probes/v143_root_savedsettings/probe.cpp.
    """
    settings = ObservableSettings()

    def change(what: str) -> None:
        if what == "anchor":
            settings.anchor_evaluation_date()
        elif what == "reset":
            settings.reset_evaluation_date()
        elif what != "nothing":
            settings.evaluation_date = Date() if what == "unset" else dates[what]

    cases = reference_reader.load("v143/root/savedsettings")["cases"]
    assert len(cases) == 18
    for case in cases:
        dates = {
            "unset": None,
            "today": Date.todays_date(),
            "2030-12-02": Date.from_ymd(2, Month.December, 2030),
            "2031-06-03": Date.from_ymd(3, Month.June, 2031),
        }
        settings.reset_evaluation_date()
        change(case["before"])
        counter = _Counter()
        settings.register_with(counter)
        with SavedSettings():
            change(case["inside"])
            inside = counter.count
        assert settings.evaluation_date == dates[case["after"]], case
        assert inside == case["notified_inside"], case
        assert counter.count - inside == case["notified_by_restore"], case


def test_restore_is_callable_without_the_context_manager(cpp: dict[str, Any]) -> None:
    """C++ shape is an object whose destructor restores; expose that too."""
    settings = ObservableSettings()
    settings.include_reference_date_events = False
    guard = SavedSettings()
    settings.include_reference_date_events = True
    guard.restore()
    assert settings.include_reference_date_events is False


def test_anchor_and_reset_evaluation_date() -> None:
    """C++ ``Settings::anchorEvaluationDate`` / ``resetEvaluationDate``."""
    settings = ObservableSettings()
    pinned = Date.from_ymd(3, Month.March, 2025)
    settings.evaluation_date = pinned
    settings.anchor_evaluation_date()  # no-op when already set
    assert settings.evaluation_date == pinned

    settings.reset_evaluation_date()
    assert settings.evaluation_date is None
    settings.anchor_evaluation_date()
    assert settings.evaluation_date == Date.todays_date()


@pytest.mark.parametrize("body_fails", [False, True])
def test_failed_date_restore_stops_without_masking_the_body(body_fails: bool) -> None:
    settings = ObservableSettings()
    saved = Date.from_ymd(4, Month.January, 2025)
    settings.evaluation_date = saved
    settings.include_reference_date_events = False

    class RefusesRestore:
        calls = 0

        def update(self) -> None:
            self.calls += 1
            raise ValueError("refused")

    observer = RefusesRestore()
    expected = pytest.raises(LookupError, match=r"^body$") if body_fails else nullcontext()
    try:
        with expected, SavedSettings():
            settings.evaluation_date = saved - 1
            settings.include_reference_date_events = True
            settings.register_with(observer)
            if body_fails:
                raise LookupError("body")
    finally:
        settings.unregister_with(observer)
    assert observer.calls == 1
    assert settings.evaluation_date == saved
    assert settings.include_reference_date_events is True
