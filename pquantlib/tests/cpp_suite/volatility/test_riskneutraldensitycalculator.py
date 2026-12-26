"""Risk-neutral densities: closed forms, Heston, local volatility, square root, CEV and smile sections.

# C++ parity: test-suite/riskneutraldensitycalculator.cpp (v1.44.1).

testSmileSectionRNDQuantileRange, testSmileSectionRNDLowVolFatWings, testSmileSectionRNDMartingale and
testSmileSectionRNDLeftTailCdf are in ``tests/methods/finitedifferences/utilities/test_smile_section_rnd_reference.py``.
"""

from __future__ import annotations

import math
from functools import partial

import pytest

from pquantlib import qassert
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.exercise import EuropeanExercise
from pquantlib.instruments.vanilla_option import VanillaOption
from pquantlib.math import elementwise
from pquantlib.math.array import Array
from pquantlib.math.constants import QL_EPSILON, QL_MAX_REAL
from pquantlib.math.distributions.cumulative_normal_distribution import CumulativeNormalDistribution
from pquantlib.math.distributions.normal_distribution import NormalDistribution
from pquantlib.math.integrals.fourier_integration import FourierIntegration
from pquantlib.math.integrals.lobatto import GaussLobattoIntegral
from pquantlib.methods.finitedifferences.schemes.fdm_scheme_desc import FdmSchemeDesc
from pquantlib.methods.finitedifferences.utilities.bsm_rnd_calculator import BSMRNDCalculator
from pquantlib.methods.finitedifferences.utilities.cev_rnd_calculator import CEVRNDCalculator
from pquantlib.methods.finitedifferences.utilities.gbsm_rnd_calculator import GBSMRNDCalculator
from pquantlib.methods.finitedifferences.utilities.heston_rnd_calculator import HestonRNDCalculator
from pquantlib.methods.finitedifferences.utilities.local_vol_rnd_calculator import LocalVolRNDCalculator
from pquantlib.methods.finitedifferences.utilities.smile_section_rnd_calculator import (
    SmileSectionRNDCalculator,
)
from pquantlib.methods.finitedifferences.utilities.square_root_process_rnd_calculator import (
    SquareRootProcessRNDCalculator,
)
from pquantlib.models.equity.heston_model import HestonModel
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.payoffs import OptionType, PlainVanillaPayoff
from pquantlib.pricingengines.black_calculator import BlackCalculator
from pquantlib.pricingengines.vanilla.analytic_heston_engine import ComplexLogFormula
from pquantlib.pricingengines.vanilla.fd_black_scholes_vanilla_engine import FdBlackScholesVanillaEngine
from pquantlib.processes.black_scholes_merton_process import BlackScholesMertonProcess
from pquantlib.processes.heston_process import HestonProcess
from pquantlib.quotes.quote import Quote
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.atm_smile_section import AtmSmileSection
from pquantlib.termstructures.volatility.equity_fx.black_vol_term_structure import (
    BlackVolatilityTermStructure,
)
from pquantlib.termstructures.volatility.equity_fx.heston_black_vol_surface import HestonBlackVolSurface
from pquantlib.termstructures.volatility.equity_fx.local_constant_vol import LocalConstantVol
from pquantlib.termstructures.volatility.equity_fx.no_except_local_vol_surface import NoExceptLocalVolSurface
from pquantlib.termstructures.volatility.flat_smile_section import FlatSmileSection
from pquantlib.termstructures.yield_term_structure import YieldTermStructure
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.null_calendar import NullCalendar
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_grid import TimeGrid
from pquantlib.time.time_unit import TimeUnit

from ..utilities import flat_rate, flat_vol

_DC = Actual365Fixed()


def test_density_against_option_prices() -> None:
    today = ObservableSettings().evaluation_date_or_today()
    s0, v = 100.0, 0.27
    r_ts = flat_rate(0.075, _DC, today)
    q_ts = flat_rate(0.04, _DC, today)
    process = BlackScholesMertonProcess(
        x0=SimpleQuote(s0), dividend_ts=q_ts, risk_free_ts=r_ts, black_vol_ts=flat_vol(v, _DC)
    )
    bsm = BSMRNDCalculator(process)

    failures: list[str] = []
    tol = 10 * math.sqrt(QL_EPSILON)
    for t in (0.5, 1.0, 2.0):
        std_dev = v * math.sqrt(t)
        df = r_ts.discount(t)
        fwd = s0 * q_ts.discount(t) / df

        def sensitivity(k: float, fwd: float = fwd, std_dev: float = std_dev, df: float = df) -> float:
            return BlackCalculator.from_type_strike(OptionType.Put, k, fwd, std_dev, df).strike_sensitivity()

        for strike in (75.0, 100.0, 150.0):
            xs = math.log(strike)
            calculated, expected = bsm.cdf(xs, t), sensitivity(strike) / df
            if not abs(calculated - expected) <= tol:
                failures.append(f"cdf at {strike}, {t}: {calculated}, expected {expected}")

            delta = strike * math.sqrt(QL_EPSILON)
            calculated = bsm.pdf(xs, t)
            expected = strike / df * (sensitivity(strike + delta) - sensitivity(strike - delta)) / (2 * delta)
            if not abs(calculated - expected) <= tol:
                failures.append(f"pdf at {strike}, {t}: {calculated}, expected {expected}")
    assert not failures, "\n".join(failures)


def test_bsm_against_heston_rnd() -> None:
    today = ObservableSettings().evaluation_date_or_today()
    spot = SimpleQuote(10.0)
    v = 0.27
    r_ts = flat_rate(0.155, _DC, today)
    q_ts = flat_rate(0.0721, _DC, today)
    bsm = BSMRNDCalculator(
        BlackScholesMertonProcess(x0=spot, dividend_ts=q_ts, risk_free_ts=r_ts, black_vol_ts=flat_vol(v, _DC))
    )
    heston = HestonRNDCalculator(
        HestonProcess(
            risk_free_rate=r_ts, dividend_yield=q_ts, s0=spot, v0=v * v, kappa=1.0, theta=v * v, sigma=0.0001, rho=-0.75
        ),
        1e-8,
    )

    failures: list[str] = []
    for t in (0.5, 1.0, 2.0):
        for strike in (7.5, 10.0, 15.0):
            xs = math.log(strike)
            for name, expected, calculated in (
                ("pdf", bsm.pdf(xs, t), heston.pdf(xs, t)),
                ("cdf", bsm.cdf(xs, t), heston.cdf(xs, t)),
            ):
                if not abs(expected - calculated) <= 1e-4:
                    failures.append(f"{name} at {strike}, {t}: {calculated}, expected {expected}")
        for prob in (1e-6, 0.01, 0.5, 0.99, 1.0 - 1e-6):
            expected, calculated = bsm.invcdf(prob, t), heston.invcdf(prob, t)
            if not abs(expected - calculated) <= 1e-3:
                failures.append(f"invcdf at {prob}, {t}: {calculated}, expected {expected}")
    assert not failures, "\n".join(failures)


class _DumasParametricVolSurface(BlackVolatilityTermStructure):
    """See Svetlana Borovkova, Ferry J. Permana: Implied volatility in oil markets."""

    def __init__(
        self,
        b: tuple[float, float, float, float, float],
        spot: Quote,
        r_ts: YieldTermStructure,
        q_ts: YieldTermStructure,
    ) -> None:
        super().__init__(
            settlement_days=0,
            calendar=NullCalendar(),
            business_day_convention=BusinessDayConvention.Following,
            day_counter=r_ts.day_counter(),
        )
        self._b = b
        self._spot = spot
        self._r_ts = r_ts
        self._q_ts = q_ts

    def max_date(self) -> Date:
        return Date.max_date()

    def min_strike(self) -> float:
        return 0.0

    def max_strike(self) -> float:
        return QL_MAX_REAL

    def _black_vol_impl(self, t: float, strike: float) -> float:
        qassert.require(t >= 0.0, "t must be >= 0")
        if t < QL_EPSILON:
            return self._b[0]
        return self._vol(t, math.log(self._forward(t) / strike) / math.sqrt(t))

    def _black_variances_impl(self, t: float, strikes: Array) -> Array:
        """The same for a whole row, because the finite differences ask for eight million of them."""
        if t < QL_EPSILON:
            return super()._black_variances_impl(t, strikes)
        vols = self._vol(t, elementwise.log(self._forward(t) / strikes) / math.sqrt(t))
        return vols * vols * t

    def _forward(self, t: float) -> float:
        return self._spot.value() * self._q_ts.discount(t) / self._r_ts.discount(t)

    def _vol[T: (float, Array)](self, t: float, mn: T) -> T:
        b1, b2, b3, b4, b5 = self._b
        return b1 + b2 * mn + b3 * mn * mn + b4 * t + b5 * mn * t


def _adaptive_time_grid(
    max_steps_per_year: int, min_steps_per_year: int, decay: float, end_time: float
) -> list[float]:
    max_dt = 1.0 / max_steps_per_year
    min_dt = 1.0 / min_steps_per_year
    t = 0.0
    times = [t]
    while t < end_time:
        t += max_dt * math.exp(-decay * t) + min_dt * (1.0 - math.exp(-decay * t))
        times.append(min(end_time, t))
    return times


def _constant_volatility_failures(
    calculator: LocalVolRNDCalculator, s0: float, v: float, r_ts: YieldTermStructure, q_ts: YieldTermStructure
) -> list[str]:
    """The densities of a constant local volatility against those of the normal distribution."""
    failures: list[str] = []
    r_tol, a_tol = 0.01, 0.005
    t = 0.1
    while t < 0.99:
        std_dev = v * math.sqrt(t)
        xm = -0.5 * std_dev * std_dev + math.log(s0 * q_ts.discount(t) / r_ts.discount(t))
        gaussian_pdf = NormalDistribution(xm, std_dev)
        gaussian_cdf = CumulativeNormalDistribution(xm, std_dev)

        x = xm - 3 * std_dev
        while x < xm + 3 * std_dev:
            where = f"at {t}, spot {math.exp(x)}"
            expected, calculated = gaussian_pdf(x), calculator.pdf(x, t)
            difference = abs(expected - calculated)
            if not (difference <= a_tol and difference / expected <= r_tol):
                failures.append(f"pdf {where}: {calculated}, expected {expected}")

            expected_cdf, calculated = gaussian_cdf(x), calculator.cdf(x, t)
            if not abs(expected_cdf - calculated) <= a_tol:
                failures.append(f"cdf {where}: {calculated}, expected {expected_cdf}")

            calculated = calculator.invcdf(expected_cdf, t)
            difference = abs(x - calculated)
            if not (difference <= a_tol and difference / x <= r_tol):
                failures.append(f"invcdf {where}: {calculated}, expected {x}")
            x += 0.05
        t += 0.015
    return failures


def test_local_volatility_rnd() -> None:
    today = Date.from_ymd(28, Month.December, 2012)
    ObservableSettings().evaluation_date = today
    s0, v = 100.0, 0.25
    spot = SimpleQuote(s0)
    r_ts = flat_rate(0.015, _DC, today)
    q_ts = flat_rate(0.025, _DC, today)

    time_grid = TimeGrid.regular(1.0, 101)
    constant = LocalVolRNDCalculator(
        spot,
        r_ts,
        q_ts,
        LocalConstantVol(reference_date=today, volatility=v, day_counter=_DC),
        time_grid=time_grid,
        x_grid=201,
    )
    failures = _constant_volatility_failures(constant, s0, v, r_ts, q_ts)

    tl = time_grid.at(time_grid.size() - 5)
    xl = float(constant.mesher(tl).locations()[0])
    if not (constant.pdf(xl + 0.0001, tl) > 0.0 and constant.pdf(xl - 0.0001, tl) == 0.0):
        failures.append("probability outside interpolation range is not zero")

    b1 = 0.25
    surface = _DumasParametricVolSurface((b1, 0.03, 0.005, -0.02, -0.005), spot, r_ts, q_ts)
    process = BlackScholesMertonProcess(x0=spot, dividend_ts=q_ts, risk_free_ts=r_ts, black_vol_ts=surface)
    local_vol = NoExceptLocalVolSurface(
        black_ts=surface, risk_free_ts=r_ts, dividend_ts=q_ts, underlying=spot, illegal_local_vol_overwrite=b1
    )
    dumas_grid = TimeGrid.with_mandatory(_adaptive_time_grid(400, 50, 5.0, 3.0))
    dumas = LocalVolRNDCalculator(
        spot, r_ts, q_ts, local_vol, time_grid=dumas_grid, x_grid=401, x0_density=0.1, local_vol_prob_eps=1e-8
    )

    a_tol = 0.005
    for period in (
        Period(1, TimeUnit.Weeks),
        Period(1, TimeUnit.Months),
        Period(3, TimeUnit.Months),
        Period(6, TimeUnit.Months),
        Period(12, TimeUnit.Months),
        Period(18, TimeUnit.Months),
        Period(2, TimeUnit.Years),
        Period(3, TimeUnit.Years),
    ):
        maturity = today + period
        expiry = r_ts.day_counter().year_fraction(today, maturity)
        engine = FdBlackScholesVanillaEngine(
            process, max(51, int(expiry * 101)), 201, 0, FdmSchemeDesc.douglas(), True, b1
        )
        x = dumas.mesher(max(dumas_grid.at(1), dumas_grid.closest_time(expiry))).locations()
        for strike in (25.0, 50.0, 95.0, 100.0, 105.0, 150.0, 200.0, 400.0):
            payoff = PlainVanillaPayoff(OptionType.Call if strike > spot.value() else OptionType.Put, strike)
            option = VanillaOption(payoff, EuropeanExercise(maturity))
            option.set_pricing_engine(engine)
            expected = option.npv()

            def weighted(z: float, payoff: PlainVanillaPayoff = payoff, expiry: float = expiry) -> float:
                return dumas.pdf(z, expiry) * payoff(math.exp(z))

            integral = GaussLobattoIntegral(10000, 1e-10)(weighted, float(x[0]), float(x[-1]))
            calculated = integral * r_ts.discount(expiry)
            if not abs(expected - calculated) <= 0.5 * a_tol:
                failures.append(f"price at {strike}, {expiry}: {calculated}, expected {expected}")
    assert not failures, "\n".join(failures)


def _square_root_failures(v0: float, kappa: float, theta: float, sigma: float) -> list[str]:
    failures: list[str] = []
    rnd = SquareRootProcessRNDCalculator(v0, kappa, theta, sigma)
    t = 0.75
    t_infty = 60.0 / kappa
    tol = 1e-10

    def compare(what: str, calculated: float, expected: float) -> None:
        if not abs(calculated - expected) <= tol:
            failures.append(f"{what} for {v0}, {kappa}, {theta}, {sigma}: {calculated}, expected {expected}")

    v = 1e-5
    while v < 1.0:
        cdf = rnd.cdf(v, t)
        expected = GaussLobattoIntegral(10000, 0.01 * tol)(lambda x: rnd.pdf(x, t), 0.0, v)
        compare(f"cdf at {v}", cdf, expected)
        if 1e-6 < expected < 1 - 1e-6:
            compare(f"round trip cdf <-> invcdf at {v}", rnd.invcdf(cdf, t), v)
        compare(f"stationary pdf at {v}", rnd.pdf(v, t_infty), rnd.stationary_pdf(v))
        compare(f"stationary cdf at {v}", rnd.cdf(v, t_infty), rnd.stationary_cdf(v))
        v += 0.005 if v < theta else 0.1

    q = 1e-5
    while q < 1.0:
        compare(f"stationary invcdf at {q}", rnd.invcdf(q, t_infty), rnd.stationary_invcdf(q))
        q += 0.001
    return failures


def test_square_root_process_rnd() -> None:
    failures: list[str] = []
    for v0, kappa, theta, sigma in ((0.17, 1.0, 0.09, 0.5), (1.0, 0.6, 0.1, 0.75), (0.005, 0.6, 0.1, 0.05)):
        failures += _square_root_failures(v0, kappa, theta, sigma)
    assert not failures, "\n".join(failures)


def test_black_scholes_with_skew() -> None:
    today = Date.from_ymd(3, Month.October, 2016)
    ObservableSettings().evaluation_date = today
    maturity = _DC.year_fraction(today, today + Period(3, TimeUnit.Months))

    # use Heston model to create volatility surface with skew
    theta = 0.06
    r_ts = flat_rate(0.08, _DC, today)
    q_ts = flat_rate(0.03, _DC, today)
    spot = SimpleQuote(100.0)
    heston_process = HestonProcess(
        risk_free_rate=r_ts, dividend_yield=q_ts, s0=spot, v0=0.06, kappa=1.0, theta=theta, sigma=0.4, rho=-0.75
    )
    surface = HestonBlackVolSurface(
        HestonModel(heston_process), ComplexLogFormula.AndersenPiterbarg, FourierIntegration.discrete_trapezoid(128)
    )
    local_vol = NoExceptLocalVolSurface(
        black_ts=surface,
        risk_free_ts=r_ts,
        dividend_ts=q_ts,
        underlying=spot,
        illegal_local_vol_overwrite=math.sqrt(theta),
    )
    local = LocalVolRNDCalculator(
        spot, r_ts, q_ts, local_vol, time_grid=TimeGrid.regular(maturity, 51), x_grid=151, x0_density=0.25
    )
    heston = HestonRNDCalculator(heston_process)
    gbsm = GBSMRNDCalculator(
        BlackScholesMertonProcess(x0=spot, dividend_ts=q_ts, risk_free_ts=r_ts, black_vol_ts=surface)
    )

    failures: list[str] = []

    def compare(what: str, calculated: float, expected: float, tol: float) -> None:
        if not abs(expected - calculated) <= tol:
            failures.append(f"{what}: {calculated}, expected {expected}")

    strikes = (85.0, 75.0, 90.0, 110.0, 125.0, 150.0)
    for strike in strikes:
        x = math.log(strike)
        expected = heston.cdf(x, maturity)
        compare(f"GBSM cdf at {strike}", gbsm.cdf(strike, maturity), expected, 1e-5)
        compare(f"local volatility cdf at {strike}", local.cdf(x, maturity), expected, 1e-3)
    for strike in strikes:
        x = math.log(strike)
        expected = heston.pdf(x, maturity) / strike
        compare(f"GBSM pdf at {strike}", gbsm.pdf(strike, maturity), expected, 1e-5)
        compare(f"local volatility pdf at {strike}", local.pdf(x, maturity) / strike, expected, 1e-4)
    for quantile in (0.05, 0.25, 0.5, 0.75, 0.95):
        expected = math.exp(heston.invcdf(quantile, maturity))
        compare(f"GBSM invcdf at {quantile}", gbsm.invcdf(quantile, maturity), expected, 1e-3)
        compare(
            f"local volatility invcdf at {quantile}", math.exp(local.invcdf(quantile, maturity)), expected, 0.2
        )
    assert not failures, "\n".join(failures)


def _density(calculator: CEVRNDCalculator, t: float, x: float) -> float:
    return calculator.pdf(x, t)


def test_mass_at_zero_cev_process_rnd() -> None:
    f0, t = 100.0, 2.75
    failures: list[str] = []
    for alpha, beta in ((0.1, 1.6), (0.01, 2.0), (10.0, 0.35), (50.0, 0.1)):
        calculator = CEVRNDCalculator(f0, alpha, beta)
        ax = 15.0 * math.sqrt(t) * alpha * f0**beta
        integral = GaussLobattoIntegral(1000, 1e-8)
        calculated = integral(partial(_density, calculator, t), max(QL_EPSILON, f0 - ax), f0 + ax)
        calculated += calculator.mass_at_zero(t)
        if not abs(calculated - 1.0) <= 1e-4:
            failures.append(f"probability mass for {alpha}, {beta}: {calculated}")
    assert not failures, "\n".join(failures)


def test_cev_cdf() -> None:
    f0, t, alpha = 2.1, 0.75, 0.1
    betas = (0.45, 1.25)
    failures: list[str] = []
    # C++ too starts at the second one
    for beta in betas[1:]:
        calculator = CEVRNDCalculator(f0, alpha, beta)
        x = 1.3
        while x < 3.1:
            calculated = calculator.invcdf(calculator.cdf(x, t), t)
            if not abs(x - calculated) <= 1e-6:
                failures.append(f"invcdf for {beta} at {x}: {calculated}")
            x += 0.1
    assert not failures, "\n".join(failures)


def test_smile_section_rnd_vs_bsm() -> None:
    today = ObservableSettings().evaluation_date_or_today()
    maturity = today + Period(1, TimeUnit.Years)
    s0, v = 100.0, 0.20
    r_ts = flat_rate(0.05, _DC, today)
    q_ts = flat_rate(0.02, _DC, today)
    bsm = BSMRNDCalculator(
        BlackScholesMertonProcess(
            x0=SimpleQuote(s0), dividend_ts=q_ts, risk_free_ts=r_ts, black_vol_ts=flat_vol(v, _DC, today)
        )
    )
    fwd = s0 * q_ts.discount(maturity) / r_ts.discount(maturity)
    smile = FlatSmileSection(
        exercise_date=maturity, volatility=v, day_counter=_DC, reference_date=today, atm_level=fwd
    )
    rnd = SmileSectionRNDCalculator(smile)
    t = smile.exercise_time()

    failures: list[str] = []
    for offset in (-0.30, -0.15, 0.0, 0.15, 0.30):
        x = math.log(fwd) + offset
        for name, expected, calculated in (
            ("cdf", bsm.cdf(x, t), rnd.cdf(x, t)),
            ("pdf", bsm.pdf(x, t), rnd.pdf(x, t)),
        ):
            if not abs(expected - calculated) <= 1e-3:
                failures.append(f"{name} at {x}: {calculated}, expected {expected}")
    for prob in (0.05, 0.25, 0.5, 0.75, 0.95):
        expected, calculated = bsm.invcdf(prob, t), rnd.invcdf(prob, t)
        if not abs(expected - calculated) <= 1e-3:
            failures.append(f"invcdf at {prob}: {calculated}, expected {expected}")
    assert not failures, "\n".join(failures)


def test_smile_section_rnd_vs_heston() -> None:
    today = ObservableSettings().evaluation_date_or_today()
    maturity = today + Period(1, TimeUnit.Years)
    s0 = 100.0
    r_ts = flat_rate(0.05, _DC, today)
    q_ts = flat_rate(0.02, _DC, today)
    process = HestonProcess(
        risk_free_rate=r_ts,
        dividend_yield=q_ts,
        s0=SimpleQuote(s0),
        v0=0.04,
        kappa=1.0,
        theta=0.04,
        sigma=0.3,
        rho=-0.5,
    )
    heston = HestonRNDCalculator(process)
    surface = HestonBlackVolSurface(HestonModel(process))
    t = surface.time_from_reference(maturity)
    fwd = s0 * q_ts.discount(maturity) / r_ts.discount(maturity)
    rnd = SmileSectionRNDCalculator(AtmSmileSection(base=surface.smile_section_at_time(t), atm=fwd))

    failures: list[str] = []
    for offset in (-0.30, -0.15, 0.0, 0.15, 0.30):
        x = math.log(fwd) + offset
        for name, expected, calculated, tol in (
            ("cdf", heston.cdf(x, t), rnd.cdf(x, t), 5e-3),
            ("pdf", heston.pdf(x, t), rnd.pdf(x, t), 1e-3),
        ):
            if not abs(expected - calculated) <= tol:
                failures.append(f"{name} at {x}: {calculated}, expected {expected}")
    assert not failures, "\n".join(failures)


def test_smile_section_rnd_missing_atm_level() -> None:
    today = ObservableSettings().evaluation_date_or_today()
    smile = FlatSmileSection(
        exercise_date=today + Period(1, TimeUnit.Years), volatility=0.20, day_counter=_DC, reference_date=today
    )
    rnd = SmileSectionRNDCalculator(smile)
    with pytest.raises(LibraryException, match="AtmSmileSection"):
        rnd.invcdf(0.5, smile.exercise_time())
