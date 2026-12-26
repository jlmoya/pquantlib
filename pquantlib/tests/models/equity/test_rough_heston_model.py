"""RoughHestonModel: parameters, their constraint and the process.

Reference: migration-harness/references/java/pricingengines/vanilla/rough/heston.json
Probe:     migration-harness/cpp/probes/java/pricingengines/vanilla/rough_heston_probe.cpp

The calibrations of the C++ suite are beside the engine, in tests/pricingengines/vanilla/test_analytic_rough_heston_engine.py.
"""

from __future__ import annotations

from typing import Any, Final

import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.models.equity.rough_heston_model import RoughHestonModel
from pquantlib.processes.heston_process import HestonProcess
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing import reference_reader, tolerance
from pquantlib.time.date import Date
from pquantlib.time.month import Month

_CASES: Final[dict[str, Any]] = {
    c["name"]: c["expected"]
    for c in reference_reader.load("java/pricingengines/vanilla/rough/heston")["cases"]
}


def _process(spot: SimpleQuote | None = None) -> HestonProcess:
    today = Date.from_ymd(2, Month.July, 2026)
    return HestonProcess(
        risk_free_rate=FlatForward.from_rate(today, 0.03, Actual365Fixed()),
        dividend_yield=FlatForward.from_rate(today, 0.01, Actual365Fixed()),
        s0=spot or SimpleQuote(100.0),
        v0=0.04,
        kappa=0.3,
        theta=0.04,
        sigma=0.4,
        rho=-0.7,
    )


class _Counter:
    def __init__(self) -> None:
        self.calls = 0

    def update(self) -> None:
        self.calls += 1


def test_parameters_match_cpp() -> None:
    model = RoughHestonModel(_process(), 0.15)
    expected = _CASES["model"]
    assert model.params().tolist() == expected["params"]
    getters = [model.theta(), model.kappa(), model.sigma(), model.rho(), model.v0(), model.hurst()]
    for calculated, value in zip(getters, expected["getters"], strict=True):
        tolerance.exact(calculated, value)


def test_constraint_matches_cpp() -> None:
    model = RoughHestonModel(_process(), 0.15)
    for index, value, accepted in _CASES["model"]["constraint"]:
        params = model.params()
        params[index] = value
        assert model.constraint.test(params) is accepted, (index, value)


def test_hurst_exponent_is_checked_by_the_constructor_only() -> None:
    with pytest.raises(LibraryException) as error:
        RoughHestonModel(_process(), 0.51)
    assert str(error.value) == _CASES["model hurst"]

    assert _CASES["model params"] == "no error"
    model = RoughHestonModel(_process(), 0.15)
    params = model.params()
    params[5] = 0.51
    model.set_params(params)
    tolerance.exact(model.hurst(), 0.51)


def test_new_parameters_make_a_new_process() -> None:
    spot = SimpleQuote(100.0)
    process = _process(spot)
    model = RoughHestonModel(process, 0.15)
    assert model.process() is process

    params = model.params()
    params[:] = [0.05, 1.5, 0.2, -0.5, 0.03, 0.3]
    model.set_params(params)
    changed = model.process()
    assert changed is not process
    assert (changed.theta, changed.kappa, changed.sigma, changed.rho, changed.v0) == (0.05, 1.5, 0.2, -0.5, 0.03)
    assert changed.s0() is spot
    assert changed.risk_free_rate() is process.risk_free_rate()
    assert changed.dividend_yield() is process.dividend_yield()


def test_market_data_notifies_the_observers_of_the_model() -> None:
    spot = SimpleQuote(100.0)
    model = RoughHestonModel(_process(spot), 0.15)
    counter = _Counter()
    model.register_with(counter)
    spot.set_value(101.0)
    assert counter.calls == 1
