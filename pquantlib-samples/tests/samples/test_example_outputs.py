"""The samples that are examples of C++ print what these print, line by line.

References: ``migration-harness/cpp/probes/java/samples/example_outputs_probe.cpp``, which runs the sources of the
examples of QuantLib v1.44.1. The lines of the FRA example with 'should be zero' and the parameters that the
BermudanSwaption example calibrates depend on the last bit of ``exp`` and ``log``: they are those of C++ on the same system.

The scenarios of DiscreteHedging are random; ``test_discrete_hedging.py`` compares it with a fixed seed. The examples that
calculate for longer are in ``test_longer_examples.py``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any, Final

import pytest

from pquantlib.indexes.index_manager import IndexManager
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.testing.reference_reader import load
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib_samples import (
    asian_options,
    bermudan_swaption,
    bonds,
    callable_bonds,
    convertible_bonds,
    cox_ross_with_hull_white,
    cvairs,
    equity_options,
    fra,
    multidim_integrals,
    replication,
    repo,
)

_CASES: Final[dict[str, Any]] = {
    case["name"]: case["expected"] for case in load("java/samples/example/outputs")["cases"]
}


@pytest.fixture(autouse=True)
def _own_market() -> Iterator[None]:  # pyright: ignore[reportUnusedFunction]
    """The examples set the evaluation date, and one of them stores fixings."""
    settings = ObservableSettings()
    before = settings.evaluation_date
    IndexManager().clear_histories()
    yield
    IndexManager().clear_histories()
    settings.evaluation_date = before


def _printed(sample: Callable[[], None], capsys: pytest.CaptureFixture[str]) -> list[str]:
    capsys.readouterr()
    sample()
    return capsys.readouterr().out.splitlines()


@pytest.mark.parametrize(
    ("example", "sample"),
    [
        ("AsianOption", asian_options.run),
        ("BermudanSwaption", bermudan_swaption.run),
        ("Bonds", bonds.run),
        ("CallableBonds", callable_bonds.run),
        ("CVAIRS", cvairs.run),
        # The example starts from the date of today; the probe takes this one instead.
        ("ConvertibleBonds", lambda: convertible_bonds.run(Date.from_ymd(16, Month.September, 2015))),
        ("EquityOption", equity_options.run),
        ("FRA", fra.run),
        ("MultidimIntegral", multidim_integrals.run),
        ("Replication", replication.run),
        ("Repo", repo.run),
    ],
)
def test_lines(example: str, sample: Callable[[], None], capsys: pytest.CaptureFixture[str]) -> None:
    assert _printed(sample, capsys) == _CASES[example]


def test_lines_of_the_extended_tree(capsys: pytest.CaptureFixture[str]) -> None:
    """A sample of JQuantLib; the numbers are those of C++."""
    european, bermudan, american, hull_white = _CASES["CoxRossWithHullWhite"]
    assert _printed(cox_ross_with_hull_white.run, capsys)[2:] == [
        f"{'Extended Cox-Ross-Rubinstein':>34} {european:13.9f} {bermudan:13.9f} {american:13.9f}",
        f"{'Black-Scholes with Hull-White':>34} {hull_white:13.9f} {'N/A':>13} {'N/A':>13}",
    ]
