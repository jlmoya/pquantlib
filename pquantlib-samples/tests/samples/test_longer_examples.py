"""The samples that calculate for longer print what the examples of C++ print, line by line.

References: ``migration-harness/cpp/probes/java/samples/longer_examples_probe.cpp``, which runs the sources of the examples
of QuantLib v1.44.1. Lines with the time that something took are left out.

BasketLosses and LatentModel simulate 100000 times, which takes minutes in Python. The probe runs these examples with the
smaller number of simulations that is among the inputs of its cases.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any, Final

import pytest

from pquantlib.indexes.index_manager import IndexManager
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.testing.reference_reader import load
from pquantlib_samples import basket_losses, latent_models

_CASES: Final[dict[str, Any]] = {case["name"]: case for case in load("java/samples/longer/examples")["cases"]}


@pytest.fixture(autouse=True)
def _own_market() -> Iterator[None]:  # pyright: ignore[reportUnusedFunction]
    """The examples set the evaluation date, and may store fixings."""
    settings = ObservableSettings()
    before = settings.evaluation_date
    IndexManager().clear_histories()
    yield
    IndexManager().clear_histories()
    settings.evaluation_date = before


def _printed(sample: Callable[[], None], capsys: pytest.CaptureFixture[str]) -> list[str]:
    capsys.readouterr()
    sample()
    return [line for line in capsys.readouterr().out.splitlines() if not line.startswith(" time to ")]


@pytest.mark.parametrize(
    ("example", "sample"), [("BasketLosses", basket_losses.run), ("LatentModel", latent_models.run)]
)
def test_fewer_simulations(
    example: str, sample: Callable[[int], None], capsys: pytest.CaptureFixture[str]
) -> None:
    case = _CASES[example]
    simulations = case["inputs"]["simulations"]
    assert _printed(lambda: sample(simulations), capsys) == case["expected"]


@pytest.mark.parametrize("sample", [basket_losses, latent_models])
def test_the_default_is_the_number_of_simulations_of_the_example(sample: Any) -> None:
    assert sample.SIMULATIONS == 100000
    assert sample.run.__defaults__ == (sample.SIMULATIONS,)
