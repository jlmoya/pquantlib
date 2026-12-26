"""BermudanSwaption sample: short-rate models calibrated to swaptions, and the Bermudan swaptions that they price.

The models are G2++, Hull-White (calibrated with a formula and with a tree) and Black-Karasinski. The swaptions are at,
out of and in the money.

# C++ parity: Examples/BermudanSwaption/BermudanSwaption.cpp (v1.44.1).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final

from pquantlib.cashflows.coupon import Coupon
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.thirty_360 import Convention, Thirty360
from pquantlib.exercise import BermudanExercise
from pquantlib.indexes.ibor.euribor import Euribor
from pquantlib.instruments.swap import SwapType
from pquantlib.instruments.swaption import Swaption
from pquantlib.instruments.vanilla_swap import VanillaSwap
from pquantlib.math.optimization.end_criteria import EndCriteria
from pquantlib.math.optimization.levenberg_marquardt import LevenbergMarquardt
from pquantlib.models.shortrate.onefactor.black_karasinski import BlackKarasinski
from pquantlib.models.shortrate.onefactor.hull_white import HullWhite
from pquantlib.models.shortrate.short_rate_model import ShortRateModel
from pquantlib.models.shortrate.twofactor.g2 import G2
from pquantlib.models.swaption_helper import SwaptionHelper
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.pricingengines.swap.discounting_swap_engine import DiscountingSwapEngine
from pquantlib.pricingengines.swaption.fd_g2_swaption_engine import FdG2SwaptionEngine
from pquantlib.pricingengines.swaption.fd_hull_white_swaption_engine import FdHullWhiteSwaptionEngine
from pquantlib.pricingengines.swaption.g2_swaption_engine import G2SwaptionEngine
from pquantlib.pricingengines.swaption.jamshidian_swaption_engine import JamshidianSwaptionEngine
from pquantlib.pricingengines.swaption.tree_swaption_engine import TreeSwaptionEngine
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.frequency import Frequency
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import Schedule
from pquantlib.time.time_grid import TimeGrid
from pquantlib.time.time_unit import TimeUnit

# years to the exercise, years of the swap, and market volatility: the diagonal of the matrix of C++
_SWAPTIONS: Final = ((1, 5, 0.1148), (2, 4, 0.1108), (3, 3, 0.1070), (4, 2, 0.1021), (5, 1, 0.1000))


def _calibrate(model: ShortRateModel, swaptions: Sequence[SwaptionHelper]) -> None:
    model.calibrate(swaptions, LevenbergMarquardt(), EndCriteria(400, 100, 1.0e-8, 1.0e-8, 1.0e-8))
    for (exercise, length, market), swaption in zip(_SWAPTIONS, swaptions, strict=True):
        implied = swaption.implied_volatility(swaption.model_value(), 1e-4, 1000, 0.05, 0.50)
        print(
            f"{exercise}x{length}: model {100.0 * implied:.5f} %, market {100.0 * market:.5f} % "
            f"({100.0 * (implied - market):+.5f} %)"
        )
    print("calibrated to:")


def _calibrated_models(
    curve: FlatForward, index: Euribor
) -> tuple[G2, HullWhite, HullWhite, BlackKarasinski]:
    swaptions = [
        SwaptionHelper(
            Period(exercise, TimeUnit.Years),
            Period(length, TimeUnit.Years),
            SimpleQuote(volatility),
            index,
            index.tenor(),
            index.day_counter(),
            index.day_counter(),
            curve,
        )
        for exercise, length, volatility in _SWAPTIONS
    ]
    times: list[float] = []
    for swaption in swaptions:
        swaption.add_times_to(times)
    grid = TimeGrid.with_mandatory_and_steps(times, 30)

    g2 = G2(curve)
    hull_white = HullWhite(curve)
    numerical_hull_white = HullWhite(curve)
    black_karasinski = BlackKarasinski(curve)

    print("G2 (analytic formulae) calibration")
    for swaption in swaptions:
        swaption.set_pricing_engine(G2SwaptionEngine(g2, 6.0, 16))
    _calibrate(g2, swaptions)
    a, sigma, b, eta, rho = g2.params()
    print(f"a     = {a:.5g}, sigma = {sigma:.5g}")
    print(f"b     = {b:.5g}, eta   = {eta:.5g}")
    print(f"rho   = {rho:.5g}")
    print()

    print("Hull-White (analytic formulae) calibration")
    for swaption in swaptions:
        swaption.set_pricing_engine(JamshidianSwaptionEngine(hull_white))
    _calibrate(hull_white, swaptions)
    a, sigma = hull_white.params()
    print(f"a = {a:.5g}, sigma = {sigma:.5g}")
    print()

    for name, model in (("Hull-White", numerical_hull_white), ("Black-Karasinski", black_karasinski)):
        print(f"{name} (numerical) calibration")
        for swaption in swaptions:
            swaption.set_pricing_engine(TreeSwaptionEngine(model, grid))
        _calibrate(model, swaptions)
        a, sigma = model.params()
        print(f"a = {a:.5g}, sigma = {sigma:.5g}")
        print()
    return g2, hull_white, numerical_hull_white, black_karasinski


def run() -> None:
    print()
    calendar = TARGET()
    settlement_date = Date.from_ymd(19, Month.February, 2002)
    ObservableSettings().evaluation_date = Date.from_ymd(15, Month.February, 2002)

    # with this rate the fair rate of a swap of 5 years that starts in 1 year is 5%
    curve = FlatForward(settlement_date, SimpleQuote(0.04875825), Actual365Fixed())
    index = Euribor.six_months(curve)
    fixed_convention = BusinessDayConvention.Unadjusted
    floating_convention = BusinessDayConvention.ModifiedFollowing
    start_date = calendar.advance(settlement_date, 1, TimeUnit.Years, floating_convention)
    maturity = calendar.advance(start_date, 5, TimeUnit.Years, floating_convention)

    def schedule(frequency: Frequency, convention: BusinessDayConvention) -> Schedule:
        return Schedule.from_rule(
            start_date,
            maturity,
            Period.from_frequency(frequency),
            calendar,
            convention,
            convention,
            DateGeneration.Forward,
            False,
        )

    fixed_schedule = schedule(Frequency.Annual, fixed_convention)
    floating_schedule = schedule(Frequency.Semiannual, floating_convention)

    def payer_swap(fixed_rate: float) -> VanillaSwap:
        return VanillaSwap(
            SwapType.Payer,
            1000.0,
            fixed_schedule,
            fixed_rate,
            Thirty360(Convention.European),
            floating_schedule,
            index,
            0.0,
            index.day_counter(),
        )

    swap = payer_swap(0.03)
    swap.set_pricing_engine(DiscountingSwapEngine(curve))
    atm_rate = swap.fair_rate()

    g2, hull_white, numerical_hull_white, black_karasinski = _calibrated_models(curve, index)

    exercise_dates = [c.accrual_start_date() for c in swap.fixed_leg() if isinstance(c, Coupon)]
    exercise = BermudanExercise(exercise_dates)
    # C++ aligns the values of the three swaptions in two ways, and writes "fdm" with and without a space behind.
    for moneyness, factor, g2_steps, width, last_fdm in (
        ("ATM", 1.0, 50, 16, "HW (num, fdm) :"),
        ("OTM", 1.2, 300, 17, "HW (num, fdm):"),
        ("ITM", 0.8, 50, 17, "HW (num, fdm) :"),
    ):
        fixed_rate = atm_rate * factor
        print(f"Payer bermudan swaption struck at {100.0 * fixed_rate:.5f} % ({moneyness})")
        bermudan = Swaption(payer_swap(fixed_rate), exercise)
        for label, engine in (
            ("G2 (tree):", TreeSwaptionEngine(g2, g2_steps)),
            ("G2 (fdm) :", FdG2SwaptionEngine(g2)),
            ("HW (tree):", TreeSwaptionEngine(hull_white, 50)),
            ("HW (fdm) :", FdHullWhiteSwaptionEngine(hull_white)),
            ("HW (num, tree):", TreeSwaptionEngine(numerical_hull_white, 50)),
            (last_fdm, FdHullWhiteSwaptionEngine(numerical_hull_white)),
            ("BK:", TreeSwaptionEngine(black_karasinski, 50)),
        ):
            bermudan.set_pricing_engine(engine)
            print(f"{label:<{width}}{bermudan.npv():.5g}")


if __name__ == "__main__":
    run()
