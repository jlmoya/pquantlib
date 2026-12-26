"""What volatility curves, surfaces and smile sections refuse, and results at the border of what they accept."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, Final

import numpy as np
import numpy.typing as npt
import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.experimental.math.gaussian_noncentral_chisquared_polynomial import (
    GaussNonCentralChiSquaredPolynomial,
)
from pquantlib.experimental.mcbasket.path_payoff import PathPayoff
from pquantlib.experimental.shortrate.generalized_hull_white import GeneralizedHullWhite
from pquantlib.experimental.volatility.abcd_atm_vol_curve import AbcdAtmVolCurve
from pquantlib.experimental.volatility.black_atm_vol_curve import BlackAtmVolCurve
from pquantlib.experimental.volatility.black_vol_surface import BlackVolSurface
from pquantlib.experimental.volatility.equity_fx_vol_surface import EquityFXVolSurface
from pquantlib.experimental.volatility.extended_black_variance_surface import ExtendedBlackVarianceSurface
from pquantlib.experimental.volatility.no_arb_sabr_smile_section import NoArbSabrSmileSection
from pquantlib.experimental.volatility.sabr_vol_surface import SabrVolSurface
from pquantlib.experimental.volatility.svi_smile_section import SviSmileSection
from pquantlib.indexes.ibor.euribor import Euribor6M
from pquantlib.patterns.visitor import Visitor
from pquantlib.quotes.quote import Quote
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.flat_smile_section import FlatSmileSection
from pquantlib.termstructures.volatility.smile_section import SmileSection
from pquantlib.termstructures.volatility.volatility_type import VolatilityType
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.termstructures.yield_term_structure import YieldTermStructure
from pquantlib.testing.reference_reader import load
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit
from tests.outcomes import check, outcome

_EXPECTED: Final[dict[str, Any]] = {
    c["name"]: c["expected"] for c in load("java/experimental/volatility/volatility/messages")["cases"]
}
_TODAY: Final = Date.from_ymd(16, Month.September, 2015)
_ACT365: Final = Actual365Fixed()


def _years(*numbers: int) -> list[Period]:
    return [Period(n, TimeUnit.Years) for n in numbers]


def _months(*numbers: int) -> list[Period]:
    return [Period(n, TimeUnit.Months) for n in numbers]


def _quotes(n: int, value: float = 0.2) -> list[Quote]:
    return [SimpleQuote(value) for _ in range(n)]


class _AtmCurve(BlackAtmVolCurve):
    def __init__(self) -> None:
        super().__init__(reference_date=_TODAY, calendar=TARGET(), day_counter=_ACT365)

    def max_date(self) -> Date:
        return Date.max_date()

    def min_strike(self) -> float:
        return 0.0

    def max_strike(self) -> float:
        return 1.0

    def _atm_variance_impl(self, t: float) -> float:
        return 0.04 * t

    def _atm_vol_impl(self, t: float) -> float:
        return 0.2


class _Surface(BlackVolSurface):
    def __init__(self) -> None:
        super().__init__(reference_date=_TODAY, calendar=TARGET(), day_counter=_ACT365)

    def max_date(self) -> Date:
        return Date.max_date()

    def min_strike(self) -> float:
        return 0.0

    def max_strike(self) -> float:
        return 1.0

    def _smile_section_impl(self, t: float) -> SmileSection:
        return FlatSmileSection(exercise_time=t, volatility=0.2, day_counter=_ACT365, atm_level=0.03)


class _EquitySurface(_Surface, EquityFXVolSurface):
    pass


class _Payoff(PathPayoff):
    def name(self) -> str:
        return "none"

    def description(self) -> str:
        return "none"

    def value(
        self,
        path: npt.NDArray[np.float64],
        forward_term_structures: Sequence[YieldTermStructure],
        payments: npt.NDArray[np.float64],
        exercises: npt.NDArray[np.float64],
        states: list[npt.NDArray[np.float64]],
    ) -> None:
        pass

    def basis_system_dimension(self) -> int:
        return 0


class _Visitor:
    def __init__(self) -> None:
        self.seen: list[object] = []

    def visitor_of(self, _visited: type) -> Visitor[object]:
        return self.seen.append


def _abcd(tenors: Sequence[Period], n: int, flags: Sequence[bool] = (True,)) -> AbcdAtmVolCurve:
    return AbcdAtmVolCurve(0, TARGET(), tenors, _quotes(n), flags)


def _sabr(spreads: Sequence[float], columns: Sequence[int]) -> SabrVolSurface:
    return SabrVolSurface(Euribor6M(), _AtmCurve(), _years(1, 2), spreads, [_quotes(n, 0.01) for n in columns])


def _vols(section: SmileSection) -> list[Any]:
    return [outcome(lambda k=k: section.volatility(k)) for k in (-0.01, 0.0, 0.01, 0.03, 0.05)]


def _no_arb(forward: float, params: Sequence[float], shift: float = 0.0) -> Any:
    return outcome(
        lambda: _vols(NoArbSabrSmileSection(exercise_time=1.0, forward=forward, sabr_params=params, shift=shift))
    )


def _svi(t: float, forward: float, params: Sequence[float]) -> Any:
    return outcome(lambda: _vols(SviSmileSection(exercise_time=t, forward=forward, svi_params=params)))


def _curve(tenors: Sequence[Period], n: int, flags: Sequence[bool] = (True,)) -> Any:
    def limits() -> list[float]:
        c = _abcd(tenors, n, flags)
        return [c.min_strike(), c.max_strike()]

    return outcome(limits)


def _surface(spreads: Sequence[float], columns: Sequence[int]) -> Any:
    def limits() -> list[float]:
        s = _sabr(spreads, columns)
        return [s.min_strike(), s.max_strike()]

    return outcome(limits)


def _variances(dates: Sequence[Date], last_row: int) -> Any:
    return outcome(
        lambda: ExtendedBlackVarianceSurface(
            reference_date=_TODAY,
            calendar=TARGET(),
            dates=dates,
            strikes=[90.0, 100.0],
            vol_matrix=[_quotes(2), _quotes(last_row)],
            day_counter=_ACT365,
        )
    )


def test_no_arbitrage_sabr_section() -> None:
    check(
        {
            "no parameter": _no_arb(0.03, []),
            "three parameters": _no_arb(0.03, [0.025, 0.5, 0.3]),
            "three parameters and a negative forward": _no_arb(-0.03, [0.025, 0.5, 0.3]),
            "four parameters": _no_arb(0.03, [0.025, 0.5, 0.3, 0.1]),
            "five parameters": _no_arb(0.03, [0.025, 0.5, 0.3, 0.1, 7.0]),
            "a negative forward": _no_arb(-0.03, [0.025, 0.5, 0.3, 0.1]),
            "a shift": _no_arb(0.03, [0.025, 0.5, 0.3, 0.1], 0.01),
        },
        _EXPECTED["no-arbitrage SABR section"],
    )


@pytest.mark.parametrize(
    ("name", "volatility_type"), [("lognormal", VolatilityType.ShiftedLognormal), ("normal", VolatilityType.Normal)]
)
def test_no_arbitrage_sabr_section_at_far_strikes(name: str, volatility_type: VolatilityType) -> None:
    section = NoArbSabrSmileSection(
        exercise_time=1.0, forward=0.03, sabr_params=[0.01, 0.5, 0.3, 0.1], volatility_type=volatility_type
    )
    strikes = [0.0, 1.0e-12, 1.0e-6, 1.0e-4, 0.02, 0.03, 0.05, 0.1, 0.3, 3.0]
    check([section.volatility(k) for k in strikes], _EXPECTED["no-arbitrage SABR section at far strikes"][name])


def test_svi_section() -> None:
    check(
        {
            "four parameters": _svi(1.0, 0.03, [0.04, 0.1, 0.1, -0.2]),
            "six parameters": _svi(1.0, 0.03, [0.04, 0.1, 0.1, -0.2, 0.0, 1.0]),
            "no time and four parameters": _svi(0.0, 0.03, [0.04, 0.1, 0.1, -0.2]),
            "five parameters": _svi(1.0, 0.03, [0.04, 0.1, 0.1, -0.2, 0.0]),
            "a negative forward": _svi(1.0, -0.03, [0.04, 0.1, 0.1, -0.2, 0.0]),
            "a forward of zero": _svi(1.0, 0.0, [0.04, 0.1, 0.1, -0.2, 0.0]),
        },
        _EXPECTED["SVI section"],
    )


def test_abcd_curve() -> None:
    check(
        {
            "no tenor": _curve([], 0),
            "one volatility too few": _curve(_years(1, 2), 1),
            "a first tenor of zero": _curve([*_months(0), *_years(2)], 2),
            "a negative first tenor": _curve([*_months(-3), *_years(2)], 2),
            "the second tenor before the first": _curve([*_years(2), *_months(18), *_years(3)], 3),
            "the third tenor before the second": _curve(_years(1, 2, 2), 3),
            "one flag too few": _curve(_years(1, 2, 3), 3, [True, False]),
            "six tenors": _curve(_years(1, 2, 3, 4, 5, 6), 6),
        },
        _EXPECTED["abcd curve"],
    )


def test_sabr_surface() -> None:
    check(
        {
            "one strike": _surface([0.0], [1, 1]),
            "the second spread before the first": _surface([0.01, 0.0, 0.02], [3, 3]),
            "the third spread before the second": _surface([-0.01, 0.0, -0.005], [3, 3]),
            "a short first row": _surface([-0.01, 0.0, 0.01], [2, 3]),
            "a long second row": _surface([-0.01, 0.0, 0.01], [3, 4]),
            "as it should be": _surface([-0.01, 0.0, 0.01], [3, 3]),
        },
        _EXPECTED["SABR surface"],
    )


def test_extended_variance_surface() -> None:
    year, two_years = Date.from_ymd(16, Month.September, 2016), Date.from_ymd(16, Month.September, 2017)
    check(
        {
            "one volatility too few": _variances([year, two_years], 1),
            "too few and an early date": _variances([_TODAY, two_years], 1),
            "an early date": _variances([_TODAY, two_years], 2),
        },
        _EXPECTED["extended variance surface"],
    )


def test_visitors() -> None:
    curves: dict[str, Any] = {
        "curve": _AtmCurve(),
        "abcd": _abcd(_years(1, 2, 3, 4, 5, 6), 6),
        "surface": _Surface(),
        "SABR": _sabr([-0.01, 0.0, 0.01], [3, 3]),
        "equity": _EquitySurface(),
        "payoff": _Payoff(),
    }
    check({name: outcome(lambda c=c: c.accept(object())) for name, c in curves.items()}, _EXPECTED["visitors"])
    visitor = _Visitor()
    for c in curves.values():
        c.accept(visitor)
    assert visitor.seen == list(curves.values())


def test_moments_of_the_non_central_chi_squared_distribution() -> None:
    def recurrence(nu: float, lam: float) -> list[list[float]]:
        p = GaussNonCentralChiSquaredPolynomial(nu, lam)
        return [[p.alpha(i), p.beta(i)] for i in range(4)]

    polynomial = GaussNonCentralChiSquaredPolynomial(4.0, 1.0)
    check(
        {
            "moment 27": polynomial.moment(27),
            "moment 28": outcome(lambda: polynomial.moment(28)),
            "moment 30": outcome(lambda: polynomial.moment(30)),
            "large": GaussNonCentralChiSquaredPolynomial(4.0, 1.0e12).moment(27),
            "recurrence": recurrence(4.0, 1.0),
            "recurrence of a point": recurrence(0.0, 0.0),
        },
        _EXPECTED["moments"],
    )


def test_generalized_hull_white() -> None:
    rates = FlatForward.from_rate(_TODAY, 0.03, _ACT365)

    def model(speeds: list[float], vols: list[float]) -> GeneralizedHullWhite:
        return GeneralizedHullWhite.piecewise(rates, [_TODAY], [_TODAY], speeds, vols)

    cases: dict[str, Callable[[], object]] = {
        "dynamics": lambda: model([0.1], [0.01]).dynamics(),
        "speeds": lambda: model([0.1, 0.2], [0.01]),
        "volatilities": lambda: model([0.1], [0.01, 0.02]),
    }
    check({name: outcome(f) for name, f in cases.items()}, _EXPECTED["generalized Hull-White"])
