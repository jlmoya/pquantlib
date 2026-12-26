"""Every sample runs and prints something.

``test_example_outputs.py`` compares what the examples of C++ print.
"""

from __future__ import annotations

import importlib
import pkgutil
from typing import Protocol

import pytest

import pquantlib_samples
from pquantlib_samples import all_samples, discrete_hedging, swap


class _Sample(Protocol):
    def run(self) -> None: ...


def _output(name: str, capsys: pytest.CaptureFixture[str]) -> str:
    sample: _Sample = importlib.import_module(f"pquantlib_samples.{name}")  # type: ignore[assignment]
    sample.run()
    return capsys.readouterr().out


@pytest.mark.parametrize("name", all_samples.JAVA_SAMPLES)
def test_sample_runs(name: str, capsys: pytest.CaptureFixture[str]) -> None:
    assert _output(name, capsys).strip()


def test_discrete_hedging_runs(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """With the scenarios of the C++ example it takes some minutes."""
    monkeypatch.setattr(discrete_hedging, "SCENARIOS", 500)
    assert _output("discrete_hedging", capsys).strip()


def test_every_sample_is_listed() -> None:
    modules = {m.name for m in pkgutil.iter_modules(pquantlib_samples.__path__) if not m.ispkg}
    listed = all_samples.CPP_EXAMPLES + all_samples.JAVA_SAMPLES
    assert len(listed) == len(set(listed))
    assert modules - {"all_samples"} == set(listed)


def test_swap_fair_rate_makes_npv_vanish() -> None:
    result = swap.compute()
    assert abs(result.fair_npv_check) < 1e-6
    # The coupon of 4% is above the fair rate, about 3.09%: a payer swap has a negative value.
    assert result.npv < 0.0
    assert 0.0 < result.fair_rate < result.input_fixed_rate
