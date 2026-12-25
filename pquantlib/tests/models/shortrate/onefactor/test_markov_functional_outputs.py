"""The outputs of MarkovFunctional, calibrated to swaptions and to caplets, against C++.

# C++ parity: ql/models/shortrate/onefactormodels/markovfunctional.cpp (v1.43).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.indexes.ibor.euribor import Euribor
from pquantlib.indexes.swap.euribor_swap_isda_fix_a import EuriborSwapIsdaFixA
from pquantlib.models.shortrate.onefactor.markov_functional import (
    Adjustments,
    MarkovFunctional,
    MarkovFunctionalSettings,
)
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.optionlet.constant_optionlet_vol import ConstantOptionletVolatility
from pquantlib.termstructures.volatility.swaption.swaption_constant_vol import ConstantSwaptionVolatility
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing.reference_reader import load
from pquantlib.testing.tolerance import custom, exact, tight
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

_TODAY = Date.from_ymd(14, Month.November, 2012)
_DC = Actual365Fixed()


def _years(n: int) -> Period:
    return Period(n, TimeUnit.Years)


class _Market:
    def __init__(self) -> None:
        ObservableSettings().evaluation_date = _TODAY
        self.rate = SimpleQuote(0.03)
        self.vol = SimpleQuote(0.20)
        self.curve = FlatForward(_TODAY, self.rate, _DC)

    def model(
        self,
        caplet: bool,
        settings: MarkovFunctionalSettings,
        steps: list[Date],
        volatilities: list[float],
    ) -> MarkovFunctional:
        expiries = [TARGET().advance_period(_TODAY, _years(n)) for n in (1, 2)]
        if caplet:
            optionlet_vol = ConstantOptionletVolatility(
                settlement_days=0,
                calendar=TARGET(),
                business_day_convention=BusinessDayConvention.ModifiedFollowing,
                volatility=self.vol,
                day_counter=_DC,
            )
            return MarkovFunctional.from_caplets(
                self.curve,
                0.01,
                steps,
                volatilities,
                optionlet_vol,
                expiries,
                Euribor(Period(6, TimeUnit.Months)),
                settings,
            )
        swaption_vol = ConstantSwaptionVolatility(
            settlement_days=0,
            calendar=TARGET(),
            business_day_convention=BusinessDayConvention.ModifiedFollowing,
            volatility=self.vol,
            day_counter=_DC,
        )
        return MarkovFunctional(
            self.curve,
            0.01,
            steps,
            volatilities,
            swaption_vol,
            expiries,
            [_years(3), _years(2)],
            EuriborSwapIsdaFixA(_years(1)),
            settings,
        )


_OUTPUTS = load("java/models/shortrate/onefactormodels/markov/functional/outputs")["cases"]


@pytest.mark.parametrize("caplet", [False, True])
@pytest.mark.parametrize("adjustments", sorted({c["inputs"]["adjustments"] for c in _OUTPUTS}))
def test_model_outputs(caplet: bool, adjustments: int) -> None:
    settings = MarkovFunctionalSettings(
        y_grid_points=32,
        y_std_devs=4.0,
        gauss_hermite_points=16,
        market_rate_accuracy=1e-10,
        adjustments=adjustments,
        smile_moneyness_checkpoints=[0.8, 1.0, 1.2],
    )
    o = _Market().model(caplet, settings, [], [1.0]).model_outputs()
    cases = [
        c for c in _OUTPUTS if c["inputs"]["caplet"] == caplet and c["inputs"]["adjustments"] == adjustments
    ]
    for c in cases:
        i, e = int(c["inputs"]["expiry"]), c["expected"]
        exact(len(o.expiries), e["count"])
        for name, value in (
            ("atm", o.atm[i]),
            ("annuity", o.annuity[i]),
            ("marketZerorate", o.market_zerorate[i]),
            ("modelZerorate", o.model_zerorate[i]),
        ):
            tight(value, e[name], reason=f"{c['name']} {name}")
        for name, values in (
            ("strikes", o.smile_strikes[i]),
            ("marketRawCall", o.market_raw_call_premium[i]),
            ("marketRawPut", o.market_raw_put_premium[i]),
            ("marketCall", o.market_call_premium[i]),
            ("marketPut", o.market_put_premium[i]),
            ("modelCall", o.model_call_premium[i]),
            ("modelPut", o.model_put_premium[i]),
            ("vega", o.market_vega[i]),
        ):
            assert len(values) == len(e[name])
            for actual, expected in zip(values, e[name], strict=True):
                # The last bits of the inputs move the model prices of C++ by up to 9e-14 (one of them by 6.5e-12).
                abs_tol = 1e-13 if name.startswith("model") else 1e-14
                custom(actual, expected, abs_tol=abs_tol, rel_tol=1e-12, reason=f"{c['name']} {name}")


def _near(actual: float, expected: float, where: str) -> None:
    """A digital price is a difference of two calls over 1e-5, so each rate of the table carries rounding.

    In C++ the last bits of the curve, the smile and the volatilities move the numeraires and bonds by up to 3.1e-11
    (relative) and the prices by up to 2.8e-13, everywhere at least as much as the difference here. Between macOS and
    Linux its bonds differ by up to 4.6e-11.
    """
    custom(actual, expected, abs_tol=2e-13, rel_tol=4.6e-11, reason=where)


def _check_state(model: MarkovFunctional, e: dict[str, Any], where: str, *, sabr: bool) -> None:
    exact(model.get_numeraire_date().serial_number(), e["numeraire_date"])
    tight(model.numeraire_time(), e["numeraire_time"])
    assert [list(i) for i in model.arbitrage_indices()] == e["indices"], where
    o = model.model_outputs()
    assert [d.serial_number() for d in o.expiries] == e["expiries"]
    assert [[p.length, int(p.units)] for p in o.tenors] == e["tenors"]
    for name in ("atm", "annuity"):
        for a, x in zip(getattr(o, name), e[name], strict=True):
            tight(a, x, reason=f"{where} {name}")
    if sabr:
        # The fit of a flat smile is ill conditioned: the last bit of the volatility moves the numeraires of C++
        # by 1e-7. What does not depend on it is compared.
        return
    grid = [(t, y) for t in (0.5, 1.0, 1.7, 2.4) for y in (-3.0, -0.4, 0.0, 1.3, 5.0)]
    for (t, y), numeraire, zerobond in zip(grid, e["numeraire"], e["zerobond"], strict=True):
        _near(model.numeraire(t, y), numeraire, f"{where} numeraire({t}, {y})")
        _near(model.zerobond(t + 0.8, t, y), zerobond, f"{where} zerobond({t}, {y})")
    for name in ("adjustment_factors", "digitals_adjustment_factors", "model_zerorate"):
        for a, x in zip(getattr(o, name), e[name], strict=True):
            _near(a, x, f"{where} {name}")
    for name in ("market_call", "model_call", "model_put"):
        for row, expected in zip(getattr(o, f"{name}_premium"), e[name], strict=True):
            for a, x in zip(row, expected, strict=True):
                _near(a, x, f"{where} {name}")


@pytest.mark.parametrize("case", load("v143/markov/adjustments"), ids=lambda c: f"{c['adjustments']}-{c['caplet']}")
def test_adjustments(case: dict[str, Any]) -> None:
    """The pretreatments and adjustments, before and after a change of the volatilities, indices and quotes."""
    adjustments = Adjustments(case["adjustments"])
    settings = MarkovFunctionalSettings(
        y_grid_points=24,
        y_std_devs=5.0,
        gauss_hermite_points=16,
        market_rate_accuracy=1e-12,
        adjustments=adjustments,
        smile_moneyness_checkpoints=case["money"],
    )
    market = _Market()
    step = TARGET().advance_period(_TODAY, _years(1))
    model = market.model(case["caplet"], settings, [step], [1.0, 1.1])
    sabr = Adjustments.SabrSmile in adjustments
    _check_state(model, case["initial"], "initial", sabr=sabr)
    model.set_params(np.array([1.0, 1.3]))
    _check_state(model, case["new_volatilities"], "new volatilities", sabr=sabr)
    if "forced" in case:
        model.force_arbitrage_indices([tuple(case["core"])])
        _check_state(model, case["forced"], "forced", sabr=sabr)
        model.force_arbitrage_indices([])
    market.rate.set_value(0.04)
    market.vol.set_value(0.25)
    _check_state(model, case["moved_quotes"], "moved quotes", sabr=sabr)
