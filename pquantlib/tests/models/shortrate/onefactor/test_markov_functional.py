"""Tests for the MarkovFunctional 1-factor short-rate model, against ``cluster/w1a.json``.

# C++ parity: ql/models/shortrate/onefactormodels/markovfunctional.{hpp,cpp} (v1.43).
"""

from __future__ import annotations

from typing import Any

import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.indexes.swap.euribor_swap_isda_fix_a import EuriborSwapIsdaFixA
from pquantlib.models.shortrate.onefactor.markov_functional import (
    Adjustments,
    MarkovFunctional,
    MarkovFunctionalSettings,
)
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.swaption.swaption_constant_vol import ConstantSwaptionVolatility
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing.reference_reader import load as load_reference
from pquantlib.testing.tolerance import exact, tight
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit


@pytest.fixture
def reference_data() -> dict[str, Any]:
    return load_reference("cluster/w1a")["markov_functional_swaption"]


def _build_mf() -> MarkovFunctional:
    today = Date.from_ymd(14, Month.May, 2026)
    ObservableSettings().evaluation_date = today
    dc = Actual365Fixed()
    yts = FlatForward(today, SimpleQuote(0.03), dc)
    cal = TARGET()
    expiries = [cal.advance_period(today, Period(n, TimeUnit.Years)) for n in (1, 2, 3)]
    tenor = Period(10, TimeUnit.Years)
    return MarkovFunctional(
        yts,
        0.01,
        expiries[:2],
        [0.01] * 3,
        ConstantSwaptionVolatility(
            reference_date=today,
            calendar=cal,
            business_day_convention=BusinessDayConvention.ModifiedFollowing,
            volatility=0.20,
            day_counter=dc,
        ),
        expiries,
        [tenor] * 3,
        EuriborSwapIsdaFixA(tenor, yts, yts),
        MarkovFunctionalSettings(
            y_grid_points=32,
            y_std_devs=5.0,
            gauss_hermite_points=16,
            lower_rate_bound=0.001,
            upper_rate_bound=1.5,
            adjustments=Adjustments.NoPayoffExtrapolation,
        ),
    )


def test_markov_functional_numeraire_time(reference_data: dict[str, Any]) -> None:
    """The last payment of the last calibration point, back-filled ones included."""
    tight(_build_mf().numeraire_time(), reference_data["numeraire_time"])


def test_markov_functional_numeraire(reference_data: dict[str, Any]) -> None:
    mf = _build_mf()
    for t, y, key in [
        (0.0, 0.0, "numeraire_0_0"),
        (1.0, 0.0, "numeraire_1_0"),
        (1.0, 0.5, "numeraire_1_0p5"),
        (1.0, -0.5, "numeraire_1_m0p5"),
        (2.0, 0.0, "numeraire_2_0"),
        (3.0, 0.0, "numeraire_3_0"),
    ]:
        tight(mf.numeraire(t, y), reference_data[key], reason=key)


def test_markov_functional_zerobond(reference_data: dict[str, Any]) -> None:
    mf = _build_mf()
    for maturity, t, y, key in [
        (1.0, 0.0, 0.0, "zerobond_1_0_0"),
        (5.0, 0.0, 0.0, "zerobond_5_0_0"),
        (10.0, 0.0, 0.0, "zerobond_10_0_0"),
        (5.0, 1.0, 0.0, "zerobond_5_1_0"),
        (5.0, 1.0, 0.5, "zerobond_5_1_0p5"),
        (5.0, 1.0, -0.5, "zerobond_5_1_m0p5"),
    ]:
        tight(mf.zerobond(maturity, t, y), reference_data[key], reason=key)


def test_markov_functional_inspectors() -> None:
    """Without a calibration the parameters are the ones given."""
    mf = _build_mf()
    assert [float(v) for v in mf.volatility()] == [0.01] * 3
    exact(mf.reversion_value(), 0.01)
