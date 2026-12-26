"""A Black volatility surface made of one smile per tenor.

# C++ parity: test-suite/piecewiseblackvariancesurface.cpp (v1.44.1).
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.exercise import EuropeanExercise
from pquantlib.experimental.volatility.sabr_vol_term_structure import SABRVolTermStructure
from pquantlib.experimental.volatility.svi_smile_section import SviSmileSection
from pquantlib.instruments.vanilla_option import VanillaOption
from pquantlib.math.constants import QL_MAX_REAL
from pquantlib.math.interpolations.linear import LinearInterpolation
from pquantlib.methods.finitedifferences.schemes.fdm_scheme_desc import FdmSchemeDesc
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.payoffs import OptionType, PlainVanillaPayoff
from pquantlib.pricingengines.vanilla.analytic_european_engine import AnalyticEuropeanEngine
from pquantlib.pricingengines.vanilla.fd_black_scholes_vanilla_engine import FdBlackScholesVanillaEngine
from pquantlib.processes.black_scholes_merton_process import BlackScholesMertonProcess
from pquantlib.quotes.quote import Quote
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.equity_fx.black_constant_vol import BlackConstantVol
from pquantlib.termstructures.volatility.equity_fx.piecewise_black_variance_surface import (
    PiecewiseBlackVarianceSurface,
)
from pquantlib.termstructures.volatility.flat_smile_section import FlatSmileSection
from pquantlib.termstructures.volatility.interpolated_smile_section import InterpolatedSmileSection
from pquantlib.termstructures.volatility.sabr_smile_section import SabrSmileSection
from pquantlib.termstructures.volatility.smile_section import SmileSection
from pquantlib.time.calendars.null_calendar import NullCalendar
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

from ..utilities import Flag, flat_rate

_DC = Actual365Fixed()
_TODAY = Date.from_ymd(15, Month.January, 2026)


@pytest.fixture(autouse=True)
def _evaluation_date() -> None:  # pyright: ignore[reportUnusedFunction]
    ObservableSettings().evaluation_date = _TODAY


def _months(n: int) -> Date:
    return _TODAY + Period(n, TimeUnit.Months)


def _years(n: int) -> Date:
    return _TODAY + Period(n, TimeUnit.Years)


def _time(d: Date) -> float:
    return _DC.year_fraction(_TODAY, d)


def _flat(d: Date, vol: float) -> FlatSmileSection:
    return FlatSmileSection(exercise_date=d, volatility=vol, day_counter=_DC, reference_date=_TODAY)


def _linear(d: Date, strikes: Sequence[float], vols: Sequence[float]) -> InterpolatedSmileSection:
    sqrt_t = math.sqrt(_time(d))
    return InterpolatedSmileSection(
        exercise_date=d,
        strikes=strikes,
        std_devs=[vol * sqrt_t for vol in vols],
        atm_level=100.0,
        day_counter=_DC,
        interpolator=LinearInterpolation,
        reference_date=_TODAY,
    )


def _surface(dates: Sequence[Date], sections: Sequence[SmileSection | None]) -> PiecewiseBlackVarianceSurface:
    return PiecewiseBlackVarianceSurface(
        reference_date=_TODAY, dates=dates, smile_sections=sections, day_counter=_DC
    )


class _Checks:
    """The checks of one case that failed."""

    def __init__(self) -> None:
        self.failed: list[str] = []

    def close(self, what: str, calculated: float, expected: float, tolerance: float) -> None:
        if not abs(calculated - expected) <= tolerance:
            self.failed.append(f"{what}: calculated {calculated!r}, expected {expected!r}, tolerance {tolerance}")

    def true(self, what: str, condition: bool) -> None:
        if not condition:
            self.failed.append(what)

    def report(self) -> None:
        assert not self.failed, "\n".join(self.failed)


def test_exact_repricing() -> None:
    dates = [_months(3), _months(6), _years(1)]
    sections = [_flat(d, vol) for d, vol in zip(dates, (0.20, 0.25, 0.30), strict=True)]
    surface = _surface(dates, sections)
    checks = _Checks()
    for d, section in zip(dates, sections, strict=True):
        checks.close(f"variance at {d}", surface.black_variance(d, 100.0), section.variance(100.0), 1.0e-12)
    checks.report()


def test_interpolation() -> None:
    d1, d2 = _months(6), _years(1)
    vol1, vol2 = 0.20, 0.30
    surface = _surface([d1, d2], [_flat(d1, vol1), _flat(d2, vol2)])
    surface.enable_extrapolation()

    strike = 100.0
    t1, t2 = _time(d1), _time(d2)
    var1 = vol1 * vol1 * t1
    var2 = vol2 * vol2 * t2
    checks = _Checks()

    # the midpoint between the two tenors
    d_mid = _TODAY + math.floor(0.5 * (t1 + t2) * 365 + 0.5)
    alpha = (_time(d_mid) - t1) / (t2 - t1)
    checks.close("midpoint", surface.black_variance(d_mid, strike), var1 + (var2 - var1) * alpha, 1.0e-12)

    # before the first tenor the variance comes from (0, 0)
    d_early = _months(1)
    checks.close(
        "before the first tenor", surface.black_variance(d_early, strike), var1 * _time(d_early) / t1, 1.0e-12
    )
    checks.report()


def test_black_vol_derivation() -> None:
    d1 = _months(6)
    surface = _surface([d1], [_flat(d1, 0.25)])
    expected = math.sqrt(surface.black_variance(d1, 100.0) / _time(d1))
    assert abs(surface.black_vol(d1, 100.0) - expected) <= 1.0e-12


def test_extrapolation() -> None:
    d1, d2 = _months(6), _years(1)
    vol1, vol2 = 0.20, 0.30
    surface = _surface([d1, d2], [_flat(d1, vol1), _flat(d2, vol2)])
    surface.enable_extrapolation()

    strike = 100.0
    t2 = _time(d2)
    var2 = vol2 * vol2 * t2
    d_beyond = _years(2)
    checks = _Checks()
    checks.close(
        "variance", surface.black_variance(d_beyond, strike, True), var2 * _time(d_beyond) / t2, 1.0e-12
    )
    checks.close("volatility", surface.black_vol(d_beyond, strike, True), vol2, 1.0e-12)
    checks.report()


def test_observer() -> None:
    d1 = _months(6)
    t1 = _time(d1)
    sqrt_t = math.sqrt(t1)
    quotes = [SimpleQuote(0.25 * sqrt_t) for _ in range(3)]
    std_devs: list[float | Quote] = [*quotes]
    section = InterpolatedSmileSection(
        exercise_time=t1,
        strikes=[80.0, 100.0, 120.0],
        std_devs=std_devs,
        atm_level=SimpleQuote(100.0),
        interpolator=LinearInterpolation,
        day_counter=_DC,
    )
    surface = _surface([d1], [section])

    # the section is lazy: it forwards notifications once it has calculated
    surface.black_variance(d1, 100.0)

    flag = Flag()
    surface.register_with(flag)
    quotes[1].set_value(0.30 * sqrt_t)
    assert flag.is_up(), "observer not notified after a quote of the smile section changed"


def test_strike_dependence() -> None:
    d1 = _years(1)
    strikes = [80.0, 100.0, 120.0]
    section = _linear(d1, strikes, [0.30, 0.25, 0.20])
    surface = _surface([d1], [section])
    checks = _Checks()
    for strike in strikes:
        checks.close(f"strike {strike}", surface.black_variance(d1, strike), section.variance(strike), 1.0e-12)
    checks.true(
        "higher variance expected at the lower strike",
        surface.black_variance(d1, 80.0) > surface.black_variance(d1, 120.0),
    )
    checks.report()


def test_multi_tenor_smile_interpolation() -> None:
    d1, d2 = _months(6), _years(1)
    t1, t2 = _time(d1), _time(d2)
    strikes = [80.0, 100.0, 120.0]
    section1 = _linear(d1, strikes, [0.25, 0.20, 0.18])
    section2 = _linear(d2, strikes, [0.35, 0.25, 0.20])
    surface = _surface([d1, d2], [section1, section2])

    d_mid = _months(9)
    alpha = (_time(d_mid) - t1) / (t2 - t1)
    tol = 1.0e-12
    checks = _Checks()
    for strike in strikes:
        var1 = section1.variance(strike)
        var2 = section2.variance(strike)
        checks.close(
            f"strike {strike}", surface.black_variance(d_mid, strike), var1 + (var2 - var1) * alpha, tol
        )

    # the skew is kept between the tenors
    var80, var100, var120 = (surface.black_variance(d_mid, strike) for strike in strikes)
    checks.true(f"skew not preserved: {var80}, {var100}, {var120}", var80 > var100 > var120)

    # no calendar arbitrage: the total variance does not decrease in time
    for strike in strikes:
        var_d1 = surface.black_variance(d1, strike)
        var_mid = surface.black_variance(d_mid, strike)
        var_d2 = surface.black_variance(d2, strike)
        checks.true(f"calendar arbitrage d1 to d_mid at {strike}", var_d1 <= var_mid + tol)
        checks.true(f"calendar arbitrage d_mid to d2 at {strike}", var_mid <= var_d2 + tol)

    # no butterfly arbitrage: d^2w/dK^2 >= 0 between the tenors
    dk = 1.0
    for k in (85.0, 90.0, 95.0, 100.0, 105.0, 110.0, 115.0):
        w = surface.black_variance(d_mid, k)
        w_p = surface.black_variance(d_mid, k + dk)
        w_m = surface.black_variance(d_mid, k - dk)
        d2w_dk2 = (w_p + w_m - 2.0 * w) / (dk * dk)
        checks.true(f"butterfly arbitrage at {k}: {d2w_dk2}", d2w_dk2 >= -1.0e-10)
    checks.report()


def test_make_from_grid() -> None:
    d1, d2 = _months(6), _years(1)
    dates = [d1, d2]
    strikes = [80.0, 100.0, 120.0]
    black_vols = np.array([[0.25, 0.30], [0.20, 0.25], [0.18, 0.20]])
    surface = PiecewiseBlackVarianceSurface.make_from_grid(
        reference_date=_TODAY, dates=dates, strikes=strikes, black_vols=black_vols, day_counter=_DC
    )
    tol = 1.0e-12
    checks = _Checks()
    for j, d in enumerate(dates):
        for i, strike in enumerate(strikes):
            vol = float(black_vols[i, j])
            checks.close(f"{d}, strike {strike}", surface.black_variance(d, strike), vol * vol * _time(d), tol)

    checks.true("skew not preserved", surface.black_variance(d1, 80.0) > surface.black_variance(d1, 120.0))

    # between the strikes
    t1, t2 = _time(d1), _time(d2)
    vol90 = 0.5 * float(black_vols[0, 0] + black_vols[1, 0])
    checks.close("between the strikes", surface.black_variance(d1, 90.0), vol90 * vol90 * t1, tol)

    # between the tenors at a strike of the grid
    d_mid = _months(9)
    alpha = (_time(d_mid) - t1) / (t2 - t1)
    var1 = float(black_vols[1, 0] * black_vols[1, 0]) * t1
    var2 = float(black_vols[1, 1] * black_vols[1, 1]) * t2
    checks.close("between the tenors", surface.black_variance(d_mid, 100.0), var1 + (var2 - var1) * alpha, tol)
    checks.report()


def test_constructor_validation() -> None:
    d1, d2 = _months(6), _years(1)
    section1, section2 = _flat(d1, 0.25), _flat(d2, 0.25)
    with pytest.raises(LibraryException, match="at least one date"):
        _surface([], [])
    with pytest.raises(LibraryException, match="mismatch"):
        _surface([d1, d2], [section1])
    with pytest.raises(LibraryException, match="must be after reference"):
        _surface([_TODAY], [_flat(_TODAY, 0.25)])
    with pytest.raises(LibraryException, match="sorted and unique"):
        _surface([d2, d1], [section2, section1])
    with pytest.raises(LibraryException, match="sorted and unique"):
        _surface([d1, d1], [section1, section1])
    with pytest.raises(LibraryException, match="null smile section"):
        _surface([d1], [None])


def test_make_from_grid_validation() -> None:
    dates = [_months(6)]
    strikes = [80.0, 100.0, 120.0]
    with pytest.raises(LibraryException, match="strikes"):
        PiecewiseBlackVarianceSurface.make_from_grid(
            reference_date=_TODAY,
            dates=dates,
            strikes=strikes,
            black_vols=np.array([[0.20], [0.25]]),
            day_counter=_DC,
        )
    with pytest.raises(LibraryException, match="dates"):
        PiecewiseBlackVarianceSurface.make_from_grid(
            reference_date=_TODAY,
            dates=dates,
            strikes=strikes,
            black_vols=np.full((3, 2), 0.20),
            day_counter=_DC,
        )


def test_accessors() -> None:
    d1, d2 = _months(6), _years(1)
    surface = _surface([d1, d2], [_flat(d1, 0.25), _flat(d2, 0.25)])
    assert surface.day_counter().name() == _DC.name()
    assert surface.max_date() == d2
    assert surface.min_strike() == -QL_MAX_REAL
    assert surface.max_strike() == QL_MAX_REAL


def test_zero_time_variance() -> None:
    d1 = _months(6)
    assert _surface([d1], [_flat(d1, 0.25)]).black_variance(_TODAY, 100.0) == 0.0


def test_single_tenor_surface() -> None:
    d1 = _years(1)
    vol = 0.25
    t1 = _time(d1)
    surface = _surface([d1], [_flat(d1, vol)])
    surface.enable_extrapolation()

    strike = 100.0
    var1 = vol * vol * t1
    d_early, d_late = _months(3), _years(2)
    checks = _Checks()
    checks.close("at the tenor", surface.black_variance(d1, strike), var1, 1.0e-12)
    checks.close("before it", surface.black_variance(d_early, strike), var1 * _time(d_early) / t1, 1.0e-12)
    checks.close("after it", surface.black_variance(d_late, strike, True), var1 * _time(d_late) / t1, 1.0e-12)
    checks.report()


def test_ragged_strike_grids() -> None:
    d1, d2 = _months(6), _years(1)
    t1, t2 = _time(d1), _time(d2)
    strikes1 = [80.0, 100.0, 120.0]
    section1 = _linear(d1, strikes1, [0.30, 0.20, 0.18])
    strikes2 = [70.0, 90.0, 110.0, 130.0]
    section2 = _linear(d2, strikes2, [0.35, 0.25, 0.22, 0.20])
    surface = _surface([d1, d2], [section1, section2])

    tol = 1.0e-12
    checks = _Checks()
    for d, strikes, section in ((d1, strikes1, section1), (d2, strikes2, section2)):
        for k in strikes:
            checks.close(f"{d}, strike {k}", surface.black_variance(d, k), section.variance(k), tol)

    # 75 is inside the strikes of the second section but outside those of the first
    strike = 75.0
    d_mid = _months(9)
    with pytest.raises(LibraryException, match="outside the range"):
        surface.black_variance(d_mid, strike)

    surface.enable_extrapolation()
    alpha = (_time(d_mid) - t1) / (t2 - t1)
    var1 = section1.variance(strike)
    var2 = section2.variance(strike)
    checks.close("off the grid", surface.black_variance(d_mid, strike), var1 + (var2 - var1) * alpha, tol)

    for k in (70.0, 80.0, 90.0, 100.0, 110.0, 120.0, 130.0):
        var_d1 = surface.black_variance(d1, k, True)
        var_mid = surface.black_variance(d_mid, k, True)
        var_d2 = surface.black_variance(d2, k, True)
        checks.true(f"calendar arbitrage d1 to d_mid at {k}", var_d1 <= var_mid + tol)
        checks.true(f"calendar arbitrage d_mid to d2 at {k}", var_mid <= var_d2 + tol)
    checks.report()


def test_single_section_constructor() -> None:
    expiry = _months(6)
    vol = 0.20
    surface = PiecewiseBlackVarianceSurface.single_tenor(
        reference_date=_TODAY, date=expiry, smile_section=_flat(expiry, vol), day_counter=_DC
    )
    surface.enable_extrapolation()
    checks = _Checks()
    for d in (_months(1), _months(3), _months(6), _years(1), _years(2)):
        checks.close(str(d), surface.black_vol(d, 100.0, True), vol, 1.0e-12)
    checks.report()


def test_sabr_equivalence() -> None:
    alpha, beta, nu, rho = 0.2, 0.8, 0.4, -0.3
    s0, r = 100.0, 0.05
    sabr_surface = SABRVolTermStructure(
        alpha=alpha, beta=beta, gamma=nu, rho=rho, s0=s0, r=r, reference_date=_TODAY, day_counter=_DC
    )
    checks = _Checks()
    for expiry in (_months(3), _months(6), _years(1), _years(2)):
        t = _time(expiry)
        smile = SabrSmileSection(
            exercise_time=t, forward=s0 * math.exp(r * t), sabr_params=(alpha, beta, nu, rho)
        )
        surface = PiecewiseBlackVarianceSurface.single_tenor(
            reference_date=_TODAY, date=expiry, smile_section=smile, day_counter=_DC
        )
        for strike in (80.0, 90.0, 100.0, 110.0, 120.0):
            expected = sabr_surface.black_vol(expiry, strike, True)
            checks.close(f"{expiry}, strike {strike}", surface.black_vol(expiry, strike), expected, 1.0e-10)
    checks.report()


def test_svi_smile_section() -> None:
    expiry = _months(6)
    smile = SviSmileSection(
        exercise_time=_time(expiry), forward=100.0, svi_params=[0.04, 0.1, 0.3, -0.4, 0.0]
    )
    surface = PiecewiseBlackVarianceSurface.single_tenor(
        reference_date=_TODAY, date=expiry, smile_section=smile, day_counter=_DC
    )
    checks = _Checks()
    for strike in (80.0, 90.0, 100.0, 110.0, 120.0):
        checks.close(f"strike {strike}", surface.black_vol(expiry, strike), smile.volatility(strike), 1.0e-10)

    vol_low, vol_atm, vol_high = (surface.black_vol(expiry, strike) for strike in (80.0, 100.0, 120.0))
    checks.true(
        f"a smile is expected: {vol_low}, {vol_atm}, {vol_high}",
        abs(vol_low - vol_atm) >= 1.0e-6 or abs(vol_high - vol_atm) >= 1.0e-6,
    )
    checks.report()


def test_local_vol_fd_pricing_from_sabr_smiles() -> None:
    s0, r, q = 100.0, 0.03, 0.01
    sabr_params = (0.3, 0.7, 0.4, -0.4)
    dates = [_months(3), _months(6), _years(1), _years(2)]
    smiles = [
        SabrSmileSection(
            exercise_time=_time(d), forward=s0 * math.exp((r - q) * _time(d)), sabr_params=sabr_params
        )
        for d in dates
    ]
    vol_surface = _surface(dates, smiles)
    vol_surface.enable_extrapolation()
    process = BlackScholesMertonProcess(
        x0=SimpleQuote(s0),
        dividend_ts=flat_rate(q, _DC, _TODAY),
        risk_free_ts=flat_rate(r, _DC, _TODAY),
        black_vol_ts=vol_surface,
    )
    fd_engine = FdBlackScholesVanillaEngine(process, 100, 200, 0, FdmSchemeDesc.douglas(), True)
    analytic_engine = AnalyticEuropeanEngine(process)

    checks = _Checks()
    for expiry in (_months(6), _years(1)):
        for strike in (90.0, 100.0, 110.0):
            option = VanillaOption(PlainVanillaPayoff(OptionType.Call, strike), EuropeanExercise(expiry))
            option.set_pricing_engine(analytic_engine)
            analytic_price = option.npv()
            option.set_pricing_engine(fd_engine)
            checks.close(f"{expiry}, strike {strike}", option.npv(), analytic_price, 0.01)
    checks.report()


def test_smile_section_from_black_vol_surface() -> None:
    tolerance = 1.0e-12
    checks = _Checks()

    # A surface of volatilities: the smile reads them from it.
    flat_vol = 0.20
    constant = BlackConstantVol(
        reference_date=_TODAY, calendar=NullCalendar(), volatility=flat_vol, day_counter=_DC
    )
    smile = constant.smile_section(_years(1))
    for strike in (80.0, 100.0, 120.0):
        checks.close(f"constant volatility, strike {strike}", smile.volatility(strike), flat_vol, tolerance)

    # A surface of smiles: at a tenor its smile is the one that it holds.
    d1, d2 = _months(6), _years(1)
    strikes = [80.0, 90.0, 100.0, 110.0, 120.0]
    section1 = _linear(d1, strikes, [0.30, 0.25, 0.20, 0.22, 0.28])
    section2 = _linear(d2, strikes, [0.28, 0.23, 0.19, 0.21, 0.26])
    surface = _surface([d1, d2], [section1, section2])
    smile1 = surface.smile_section(d1)
    checks.true("smile_section(d1) is not the stored section", smile1 is section1)
    checks.true("smile_section(d2) is not the stored section", surface.smile_section(d2) is section2)
    for strike in strikes:
        checks.close(
            f"at a tenor, strike {strike}", surface.black_vol(d1, strike), smile1.volatility(strike), tolerance
        )

    # Between the tenors the smile reads the volatilities of the surface.
    d_mid = _months(9)
    smile_mid = surface.smile_section(d_mid)
    checks.true("smile_section(d_mid) is a stored section", smile_mid not in (section1, section2))
    for strike in strikes:
        checks.close(
            f"between the tenors, strike {strike}",
            surface.black_vol(d_mid, strike),
            smile_mid.volatility(strike),
            tolerance,
        )
    checks.report()
