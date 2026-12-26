"""FittedBondCurve sample: discount curves of several forms fitted to the prices of 15 bonds.

Each fit is a minimization with some hundreds to some thousands of evaluations; the whole sample takes two or three minutes.

# C++ parity: Examples/FittedBondCurve/FittedBondCurve.cpp (v1.44.1).
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import pairwise
from typing import Final

from pquantlib import qassert
from pquantlib.cashflows.duration import Duration
from pquantlib.daycounters.day_counter import DayCounter
from pquantlib.daycounters.simple_day_counter import SimpleDayCounter
from pquantlib.instruments.bond import BondPrice, BondPriceType
from pquantlib.math.interpolations.log_interpolation import LogLinear
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.pricingengines.bond.bond_functions import BondFunctions
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.yield_.bond_helper import BondHelper, FixedRateBondHelper
from pquantlib.termstructures.yield_.fitted_bond_discount_curve import FittedBondDiscountCurve, FittingMethod
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.termstructures.yield_.nonlinear_fitting_methods import (
    CubicBSplinesFitting,
    ExponentialSplinesFitting,
    NaturalCubicFitting,
    NelsonSiegelFitting,
    SimplePolynomialFitting,
    SpreadFittingMethod,
    SvenssonFitting,
)
from pquantlib.termstructures.yield_.piecewise_yield_curve import PiecewiseYieldCurve
from pquantlib.termstructures.yield_.yield_traits import Discount
from pquantlib.termstructures.yield_term_structure import YieldTermStructure
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.compounding import Compounding
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.frequency import Frequency
from pquantlib.time.period import Period
from pquantlib.time.schedule import Schedule
from pquantlib.time.time_unit import TimeUnit

_LENGTHS: Final = (2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30)
_COUPONS: Final = (
    *(0.0200, 0.0225, 0.0250, 0.0275, 0.0300, 0.0325, 0.0350, 0.0375),
    *(0.0400, 0.0425, 0.0450, 0.0475, 0.0500, 0.0525, 0.0550),
)
_CONVENTION: Final = BusinessDayConvention.ModifiedFollowing

# More settlement days for the bonds make the exponential splines take longer.
_SETTLEMENT_DAYS: Final = 0

# Eleven knots give six basis functions of the constrained problem.
_KNOTS: Final = (-30.0, -20.0, 0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 40.0, 50.0)


def _par_rate(curve: YieldTermStructure, dates: Sequence[Date], day_counter: DayCounter) -> float:
    """An approximation of the par rate."""
    qassert.require(len(dates) >= 2, "at least two dates are required")
    total = 0.0
    for start, end in pairwise(dates):
        dt = day_counter.year_fraction(start, end)
        qassert.require(dt >= 0.0, "unsorted dates")
        total += curve.discount(end) * dt
    return (curve.discount(dates[0]) - curve.discount(dates[-1])) / total


def _helpers(settlement_date: Date, quotes: Sequence[SimpleQuote]) -> list[BondHelper]:
    calendar = TARGET()
    return [
        FixedRateBondHelper(
            quote,
            _SETTLEMENT_DAYS,
            100.0,
            Schedule.from_rule(
                settlement_date,
                calendar.advance(settlement_date, length, TimeUnit.Years),
                Period.from_frequency(Frequency.Annual),
                calendar,
                _CONVENTION,
                _CONVENTION,
                DateGeneration.Backward,
                False,
            ),
            [coupon],
            SimpleDayCounter(),
            _CONVENTION,
            100.0,
        )
        for quote, length, coupon in zip(quotes, _LENGTHS, _COUPONS, strict=True)
    ]


def _fitting_methods() -> tuple[FittingMethod, ...]:
    flat_curve = FlatForward(
        None, 0.01, SimpleDayCounter(), settlement_days=_SETTLEMENT_DAYS, calendar=TARGET()
    )
    return (
        ExponentialSplinesFitting(True),
        SimplePolynomialFitting(3, True),
        NelsonSiegelFitting(),
        CubicBSplinesFitting(_KNOTS, True),
        SvenssonFitting(),
        SpreadFittingMethod(NelsonSiegelFitting(), flat_curve),
        ExponentialSplinesFitting(True, num_coeffs=7, fixed_kappa=0.02),
        NaturalCubicFitting((5.0, 10.0, 15.0, 20.0, 25.0)),
    )


class _Curves:
    """The bootstrapped curve and the fitted ones, for the same bonds.

    Each helper belongs to one bootstrapped curve, so that this one has helpers of its own.
    """

    def __init__(
        self,
        methods: Sequence[FittingMethod],
        helpers: Sequence[BondHelper],
        bootstrap_helpers: Sequence[BondHelper],
        coupons: Sequence[float],
    ) -> None:
        self._day_counter = SimpleDayCounter()
        self._helpers = helpers
        self._coupons = coupons
        self._bootstrapped = PiecewiseYieldCurve(
            Discount,
            None,
            bootstrap_helpers,
            self._day_counter,
            TARGET(),
            LogLinear(),
            settlement_days=_SETTLEMENT_DAYS,
        )
        self._fitted = [
            FittedBondDiscountCurve(
                settlement_days=_SETTLEMENT_DAYS,
                calendar=TARGET(),
                bonds=helpers,
                day_counter=self._day_counter,
                fitting_method=method,
                accuracy=1.0e-10,
                max_evaluations=5000,
            )
            for method in methods
        ]

    def print_fits(self, fixed_kappa: str) -> None:
        names = (
            "exponential splines",
            "simple polynomial",
            "Nelson-Siegel",
            "cubic B-splines",
            "Svensson",
            "Nelson-Siegel spread",
            fixed_kappa,
            "natural cubic splines",
        )
        for letter, name, curve in zip("abcdefgh", names, self._fitted, strict=True):
            print(f"({letter}) {name}")
            print(f"reference date : {curve.reference_date()}")
            print(f"number of iterations : {curve.fit_results().number_of_iterations()}")
            print()

    def print_par_rates(self, today: Date) -> None:
        titles = ("tenor", "coupon", "bstrap", *(f"({letter})" for letter in "abcdefgh"))
        print(" | ".join(f"{title:>6}" for title in titles))
        settlement_date = _settlement_date(today)
        for helper, coupon in zip(self._helpers, self._coupons, strict=True):
            cashflows = helper.bond().cashflows()
            dates = [settlement_date]
            dates += [cf.date() for cf in cashflows[:-1] if not cf.has_occurred(settlement_date, False)]
            row = [self._day_counter.year_fraction(today, cashflows[-1].date()), 100.0 * coupon]
            row += [
                100.0 * _par_rate(curve, dates, self._day_counter)
                for curve in (self._bootstrapped, *self._fitted)
            ]
            print(" | ".join(f"{x:6.3f}" for x in row))


def _settlement_date(today: Date) -> Date:
    return TARGET().advance(today, _SETTLEMENT_DAYS, TimeUnit.Days)


def _price_after_a_shift(helper: BondHelper, today: Date, basis_points: float) -> float:
    """The price after the yield has moved by some basis points: ``dP = -duration * P * dY``."""
    price = helper.quote().value()
    bond = helper.bond()
    convention = (SimpleDayCounter(), Compounding.Compounded, Frequency.Annual)
    bond_yield = BondFunctions.bond_yield(bond, BondPrice(price, BondPriceType.Clean), *convention, today)
    duration = BondFunctions.duration(bond, bond_yield, *convention, Duration.Modified, today)
    return price + -duration * price * (basis_points / 10000.0)


def _print_paragraph(*lines: str) -> None:
    print("\n\n")
    for line in lines:
        print(line)
    print()


def run(today: Date | None = None) -> None:
    """The sample for the date of today, or for the given one."""
    calendar = TARGET()
    first_day = calendar.adjust(Date.todays_date() if today is None else today)
    ObservableSettings().evaluation_date = first_day
    settlement_date = _settlement_date(first_day)

    print()
    print(f"Today's date: {first_day}")
    print(f"Bonds' settlement date: {settlement_date}")
    print(f"Calculating fit for {len(_LENGTHS)} bonds.....")
    print()

    quotes = [SimpleQuote(100.0) for _ in _LENGTHS]
    helpers = _helpers(settlement_date, quotes)
    bootstrap_helpers = _helpers(settlement_date, quotes)
    methods = _fitting_methods()
    curves = _Curves(methods, helpers, bootstrap_helpers, _COUPONS)
    curves.print_fits("exponential splines, fixed kappa")
    print("Output par rates for each curve. In this case, ")
    print("par rates should equal coupons for these par bonds.")
    print()
    curves.print_par_rates(first_day)

    _print_paragraph(
        "Now add 23 months to today. Par rates should be ",
        "automatically recalculated because today's date ",
        "changes.  Par rates will NOT equal coupons (YTM ",
        "will, with the correct compounding), but the ",
        "piecewise yield curve par rates can be used as ",
        "a benchmark for correct par rates.",
    )
    new_day = calendar.advance(first_day, 23, TimeUnit.Months, _CONVENTION)
    ObservableSettings().evaluation_date = new_day
    curves.print_fits("exponential spline, fixed kappa")
    print("\n")
    curves.print_par_rates(new_day)

    _print_paragraph(
        "Now add one more month, for a total of two years ",
        "from the original date. The first instrument is ",
        "now expired and par rates should again equal ",
        "coupon values, since clean prices did not change.",
    )
    new_day = calendar.advance(first_day, 24, TimeUnit.Months, _CONVENTION)
    ObservableSettings().evaluation_date = new_day
    curves = _Curves(methods, helpers[1:], bootstrap_helpers[1:], _COUPONS[1:])
    curves.print_fits("exponential, fixed kappa")
    curves.print_par_rates(new_day)

    _print_paragraph(
        "Now decrease prices by a small amount, corresponding",
        "to a theoretical five basis point parallel + shift of",
        "the yield curve. Because bond quotes change, the new ",
        "par rates should be recalculated automatically.",
    )
    for helper, quote in zip(helpers[1:], quotes[1:], strict=True):
        quote.set_value(_price_after_a_shift(helper, new_day, 5.0))
    curves.print_par_rates(new_day)


if __name__ == "__main__":
    run()
