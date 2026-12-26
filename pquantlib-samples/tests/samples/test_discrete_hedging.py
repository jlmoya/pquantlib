"""The numbers of the DiscreteHedging sample with a fixed seed.

References: ``migration-harness/cpp/probes/java/samples/discrete_hedging_probe.cpp``.
"""

from __future__ import annotations

from typing import Any, Final

import pytest

from pquantlib.exceptions import LibraryException
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.payoffs import OptionType
from pquantlib.testing.reference_reader import load
from pquantlib.testing.tolerance import tight
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib_samples.util.replication_error import ReplicationError
from pquantlib_samples.util.replication_path_pricer import ReplicationPathPricer

_CASES: Final[dict[str, Any]] = {c["name"]: c for c in load("java/samples/discrete/hedging")["cases"]}
_MATURITY: Final = 1.0 / 12.0


def _replication_error() -> ReplicationError:
    return ReplicationError(OptionType.Call, _MATURITY, 100.0, 100.0, 0.20, 0.05)


@pytest.mark.parametrize("trades", [21, 84])
def test_profit_and_loss(trades: int, capsys: pytest.CaptureFixture[str]) -> None:
    case = _CASES[f"{trades} trades"]
    error = _replication_error()
    assert capsys.readouterr().out.splitlines() == [
        "Option value: 2.51207",
        "",
        "         |          |      P&L |      P&L | Derman&Kamal |      P&L |      P&L",
        " samples |   trades |     mean | std.dev. |      formula | skewness | kurtosis",
        "-" * 78,
    ]
    tight(error.option_value(), _CASES["option"]["expected"]["value"])
    expected = case["expected"]
    tight(error.theoretical_standard_deviation(trades), expected["formula"])
    s = error.simulate(trades, case["inputs"]["samples"], case["inputs"]["seed"])
    assert s.samples() == case["inputs"]["samples"]
    tight(s.standard_deviation(), expected["standard deviation"])
    tight(s.mean(), expected["mean"])
    tight(s.skewness(), expected["skewness"])
    tight(s.kurtosis(), expected["kurtosis"])


def test_a_row_of_the_table(capsys: pytest.CaptureFixture[str]) -> None:
    error = _replication_error()
    capsys.readouterr()
    error.compute(21, 50)
    columns = capsys.readouterr().out.rstrip("\n").split(" | ")
    assert [len(c) for c in columns] == [8, 8, 8, 8, 12, 8, 8]
    assert columns[:2] == ["      50", "      21"]
    assert columns[4] == "        0.44"


def test_the_evaluation_date_stays() -> None:
    settings = ObservableSettings()
    before, pinned = settings.evaluation_date, Date.from_ymd(16, Month.September, 2015)
    settings.evaluation_date = pinned
    try:
        _replication_error().simulate(21, 1)
        assert settings.evaluation_date == pinned
    finally:
        settings.evaluation_date = before


def test_what_is_refused() -> None:
    with pytest.raises(LibraryException, match=r"^the number of steps must be > 0$"):
        _replication_error().simulate(0, 10)
    arguments = {
        "strike": (0.0, 0.05, _MATURITY, 0.20),
        "rate": (100.0, -0.01, _MATURITY, 0.20),
        "maturity": (100.0, 0.05, 0.0, 0.20),
        "volatility": (100.0, 0.05, _MATURITY, -0.1),
    }
    seen: dict[str, str] = {}
    for name, terms in arguments.items():
        with pytest.raises(LibraryException) as error:
            ReplicationPathPricer(OptionType.Call, *terms)
        seen[name] = str(error.value)
    assert seen == _CASES["refused"]["expected"]
