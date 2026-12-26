"""SmileSectionRNDCalculator against C++ v1.44.1: thin and fat wings, shifted and normal smiles, and what it refuses.

Everything here is a difference quotient of option prices, so the last digits of a price are divided by the gap. The
reference has how far C++ itself moves when the forward, the expiry or a parameter of the smile change by up to thirty
units in their last digit; a test allows that, or the last digits of an option price where C++ happens not to move.
Reference:
``migration-harness/cpp/probes/java/methods/finitedifferences/utilities/smile_section_rnd_probe.cpp``. The four named
like tests of C++ are those of ``riskneutraldensitycalculator.cpp``.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Callable
from typing import Any

import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.experimental.volatility.svi_smile_section import SviSmileSection
from pquantlib.math import ieee
from pquantlib.math.distributions.cumulative_normal_distribution import CumulativeNormalDistribution
from pquantlib.math.distributions.inverse_cumulative_normal import InverseCumulativeNormal
from pquantlib.math.integrals.gaussian_quadrature import GaussHermiteIntegration
from pquantlib.methods.finitedifferences.utilities.smile_section_rnd_calculator import (
    SmileSectionRNDCalculator,
)
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.termstructures.volatility.flat_smile_section import FlatSmileSection
from pquantlib.termstructures.volatility.smile_section import SmileSection
from pquantlib.termstructures.volatility.volatility_type import VolatilityType
from pquantlib.testing import tolerance
from pquantlib.testing.reference_reader import load
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

_CASES: dict[str, dict[str, Any]] = {
    c["name"]: c for c in load("java/methods/finitedifferences/utilities/smile/section/rnd")["cases"]
}
_EPSILON = sys.float_info.epsilon
_PHI = CumulativeNormalDistribution()


def _flat(
    volatility: float,
    forward: float | None = 100.0,
    expiry: float = 1.0,
    shift: float = 0.0,
    volatility_type: VolatilityType = VolatilityType.ShiftedLognormal,
) -> FlatSmileSection:
    return FlatSmileSection(
        volatility=volatility,
        exercise_time=expiry,
        atm_level=math.nan if forward is None else forward,
        shift=shift,
        volatility_type=volatility_type,
    )


def _svi(*parameters: float, forward: float = 50.0, expiry: float = 1.0) -> SviSmileSection:
    a, b, sigma, rho, m = parameters
    return SviSmileSection(forward=forward, svi_params=(a, b, sigma, rho, m), exercise_time=expiry)


def _scaled(c: float, expiry: float = 1.0) -> SviSmileSection:
    return _svi(c * c * 0.1125, c * c * 0.10, 0.10, 0.525, 0.0, expiry=expiry)


def _one_year() -> float:
    today = ObservableSettings().evaluation_date_or_today()
    return Actual365Fixed().year_fraction(today, today + Period(1, TimeUnit.Years))


def _section(given: dict[str, Any]) -> SmileSection:
    if given["kind"] == "svi":
        return _svi(*given["parameters"], forward=given["forward"], expiry=given["expiry"])
    volatility, shift = given["parameters"]
    volatility_type = VolatilityType.Normal if given["kind"] == "normal" else VolatilityType.ShiftedLognormal
    return _flat(volatility, given["forward"], given["expiry"], shift, volatility_type)


@pytest.mark.parametrize("name", [n for n in _CASES if n not in ("messages", "means")])
def test_matches_cpp(name: str) -> None:
    given = _CASES[name]["inputs"]
    expected, change = _CASES[name]["expected"]["values"], _CASES[name]["expected"]["change"]
    rnd = SmileSectionRNDCalculator(_section(given), *given.get("grid", ()))
    actual = {
        "pdf": [rnd.pdf(x) for x in given["x"]],
        "cdf": [rnd.cdf(x) for x in given["x"]],
        "invcdf": [rnd.invcdf(p) for p in given["p"]],
    }
    strikes = [ieee.exp(x) for x in given["x"]]
    digits = [4.0 * _EPSILON * max(given["forward"], k) for k in strikes]
    # the probabilities are difference quotients over a gap of 2e-6 of the strike
    relative = {"pdf": 1.0e-12, "cdf": 4.0 * _EPSILON / 2.0e-6, "invcdf": 1.0e-12}
    floors = {
        "pdf": [d * k / max(1.0e-4, 1.0e-6 * k) ** 2 for d, k in zip(digits, strikes, strict=True)],
        "cdf": [0.0] * len(strikes),
        "invcdf": [0.0] * len(given["p"]),
    }
    assert actual.keys() == expected.keys()
    for key, values in actual.items():
        for i, value in enumerate(values):
            tolerance.custom(
                value,
                expected[key][i],
                abs_tol=max(1.0e-14, floors[key][i], change[key][i]) if key != "cdf" else change[key][i],
                rel_tol=relative[key],
                reason=f"{name}: {key} {i}, how far C++ moves in the last digits",
            )


def test_smile_section_rnd_quantile_range() -> None:
    # C++ parity: test-suite/riskneutraldensitycalculator.cpp, testSmileSectionRNDQuantileRange.
    volatility, n_std = 0.20, 1.0
    rnd = SmileSectionRNDCalculator(_flat(volatility), 200, n_std)
    log_mean = math.log(100.0) - 0.5 * volatility * volatility
    for sign in (-1.0, 1.0):
        assert abs(rnd.invcdf(_PHI(sign * 2.0 * n_std)) - (log_mean + sign * n_std * volatility)) <= 1.0e-6


def test_smile_section_rnd_low_vol_fat_wings() -> None:
    # C++ parity: test-suite/riskneutraldensitycalculator.cpp, testSmileSectionRNDLowVolFatWings.
    n_std = 8.0
    smile = _svi(-0.7124561725, 0.2210528950, 3.2365013812, -0.0171352352, -0.0547257886)
    rnd = SmileSectionRNDCalculator(smile, 200, n_std)
    edge = rnd.invcdf(_PHI(-n_std))
    assert abs(InverseCumulativeNormal()(rnd.cdf(edge)) + n_std) <= 1.0e-3
    # beyond the range the quantile saturates
    assert abs(rnd.invcdf(_PHI(-n_std - 1.0)) - edge) <= 1.0e-3


def _mean_of(smile: SviSmileSection) -> float:
    """The forward again, from the quantiles at the points of a Gauss-Hermite integral."""
    gh = GaussHermiteIntegration(64)
    rnd = SmileSectionRNDCalculator(smile)
    mean = 0.0
    for x, w in zip(gh.x().tolist(), gh.weights().tolist(), strict=True):
        u = min(max(_PHI(math.sqrt(2.0) * x), _EPSILON), 1.0 - _EPSILON)
        mean += w * ieee.exp(-x * x) * ieee.exp(rnd.invcdf(u))
    return mean / math.sqrt(math.pi)


def test_smile_section_rnd_martingale() -> None:
    # C++ parity: test-suite/riskneutraldensitycalculator.cpp, testSmileSectionRNDMartingale.
    for c in (0.7, 1.0, 1.5, 2.0, 2.5):
        assert abs(_mean_of(_scaled(c, _one_year())) - 50.0) / 50.0 <= 5.0e-3


def test_means_match_cpp() -> None:
    for c, expected, change in _CASES["means"]["expected"]:
        tolerance.custom(
            _mean_of(_scaled(c)), expected, abs_tol=change, rel_tol=1.0e-12, reason="how far C++ moves in the last digits"
        )


def test_smile_section_rnd_left_tail_cdf() -> None:
    # C++ parity: test-suite/riskneutraldensitycalculator.cpp, testSmileSectionRNDLeftTailCdf.
    volatility, forward, t = 0.20, 50.0, _one_year()
    std_dev = volatility * math.sqrt(t)
    flat = SmileSectionRNDCalculator(_flat(volatility, forward, t))
    for deviations in (2.0, 3.0, 4.0, 5.0, 6.0):
        x = math.log(forward) - deviations * std_dev
        expected = _PHI(-((math.log(forward) - x) / std_dev - 0.5 * std_dev))
        assert expected > 0.0
        assert abs(flat.cdf(x, t) - expected) / expected <= 1.0e-4

    smile = _scaled(1.0, t)
    rnd = SmileSectionRNDCalculator(smile)
    for offset in (-2.0, -3.0, -4.0, -5.0, -6.0):
        x = math.log(forward) + offset
        strike = math.exp(x)
        expected = smile.digital_option_price(strike, -1, 1.0, abs(strike) * 2.0e-6)
        assert expected > 0.0
        assert abs(rnd.cdf(x, t) - expected) / expected <= 1.0e-6


class _Tabulated(SmileSection):
    """The probability below a strike is given, which reaches the failures that no real smile has."""

    def __init__(self, deviation: float, quantile: Callable[[float], float]) -> None:
        super().__init__(exercise_time=1.0)
        self._deviation = deviation
        self._quantile = quantile

    def min_strike(self) -> float:
        return 0.0

    def max_strike(self) -> float:
        return sys.float_info.max

    def atm_level(self) -> float:
        return 1.0

    def _volatility_impl(self, strike: float) -> float:
        del strike
        return self._deviation

    def digital_option_price(
        self, strike: float, option_type: int = 1, discount: float = 1.0, gap: float = 1.0e-5
    ) -> float:
        del discount, gap
        z = self._quantile(math.log(strike))
        return _PHI(z if option_type == -1 else -z)


def _beyond(x: float, limit: float) -> float:
    """No probability is left further out than ``limit``."""
    return 0.0 if abs(x) <= limit else math.copysign(40.0, x)


def _with_holes(x: float) -> float:
    z = 2.0 * math.asinh(4.0 * x)
    return math.copysign(40.0, x) if 1.0 < abs(z) < 4.0 else z


_REFUSED: dict[str, Callable[[], SmileSectionRNDCalculator]] = {
    "no level": lambda: SmileSectionRNDCalculator(_flat(0.2, None)),
    "no volatility": lambda: SmileSectionRNDCalculator(_flat(0.0)),
    "negative volatility": lambda: SmileSectionRNDCalculator(_flat(-0.123456789)),
    "negative forward": lambda: SmileSectionRNDCalculator(
        _flat(0.008, -0.01, volatility_type=VolatilityType.Normal)
    ),
    "no quantile at the forward": lambda: SmileSectionRNDCalculator(_Tabulated(0.2, lambda _: -40.0)),
    "no quantile around the forward": lambda: SmileSectionRNDCalculator(_Tabulated(0.2, lambda x: _beyond(x, 0.0))),
    "no refinement": lambda: SmileSectionRNDCalculator(
        _Tabulated(0.2, lambda x: 40.0 if 1.65 < x < 1.95 else 5.0 * x)
    ),
    "no slope": lambda: SmileSectionRNDCalculator(_Tabulated(0.2, lambda x: _beyond(x, 0.999999))),
    "no nodes": lambda: SmileSectionRNDCalculator(_Tabulated(4.0, _with_holes), 4),
}


@pytest.mark.parametrize("name", _CASES["messages"]["expected"])
def test_message_matches_cpp(name: str) -> None:
    calculator = _REFUSED[name]()
    with pytest.raises(LibraryException) as refused:
        calculator.invcdf(0.4)
    assert str(refused.value) == _CASES["messages"]["expected"][name]
