"""Forward rate, swap rate and annuity of a Gaussian1dModel for an index with no curve, the model's or another one."""

from __future__ import annotations

from typing import Any

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.indexes.ibor.euribor import Euribor6M
from pquantlib.indexes.swap.euribor_swap_isda_fix_a import EuriborSwapIsdaFixA
from pquantlib.indexes.swap.usd_libor_swap_isda_fix_am import UsdLiborSwapIsdaFixAm
from pquantlib.models.shortrate.onefactor.gsr import Gsr
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing.reference_reader import load
from pquantlib.testing.tolerance import tight
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

_CASES: list[dict[str, Any]] = load("java/models/shortrate/onefactormodels/gaussian1d/two/curves")["cases"]
_TODAY = Date.from_ymd(15, Month.May, 2026)
_INDEXES = {"EuriborSwapIsdaFixA": EuriborSwapIsdaFixA, "UsdLiborSwapIsdaFixAm": UsdLiborSwapIsdaFixAm}


def _flat(rate: float) -> FlatForward:
    return FlatForward.from_rate(_TODAY, rate, Actual365Fixed())


def _model(curve: FlatForward) -> Gsr:
    ObservableSettings().evaluation_date = _TODAY
    years = TimeUnit.Years
    return Gsr(curve, [_TODAY + Period(1, years), _TODAY + Period(2, years)], [0.01, 0.012, 0.015], 0.01)


def test_rates_and_annuities() -> None:
    model_curve = _flat(0.03)
    model = _model(model_curve)
    curves = {"none": None, "model": model_curve, "other": _flat(0.045)}
    for case in _CASES:
        p, expected = case["inputs"], case["expected"]
        curve = curves[p["curve"]]
        tenor = Period(p["tenor_years"], TimeUnit.Years)
        index = _INDEXES[p["index"]](tenor, curve)
        fixing = Date(p["fixing"])
        reference = fixing if p["reference_is_fixing"] else None
        name = case["name"]
        tight(model.swap_rate(fixing, tenor, reference, p["y"], index), expected["rate"], reason=name)
        tight(model.swap_annuity(fixing, tenor, reference, p["y"], index), expected["annuity"], reason=name)
        tight(model.forward_rate(fixing, reference, p["y"], Euribor6M(curve)), expected["forward"], reason=name)


def test_the_tenor_given_is_the_one_of_the_swap() -> None:
    """The tenor of the index does not count. With no curve only the fixed leg enters, so the values are the same."""
    model = _model(_flat(0.03))
    for case in _CASES:
        p, expected = case["inputs"], case["expected"]
        if p["curve"] != "none":
            continue
        index = _INDEXES[p["index"]](Period(7, TimeUnit.Years))
        fixing = Date(p["fixing"])
        reference = fixing if p["reference_is_fixing"] else None
        tenor = Period(p["tenor_years"], TimeUnit.Years)
        tight(model.swap_annuity(fixing, tenor, reference, p["y"], index), expected["annuity"], reason=case["name"])
        tight(model.swap_rate(fixing, tenor, reference, p["y"], index), expected["rate"], reason=case["name"])
