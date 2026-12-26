"""Gaussian1dModels sample: Bermudan swaptions in the GSR (Gaussian short rate) and the Markov functional model.

The calibration of the Markov functional model takes some minutes.

# C++ parity: Examples/Gaussian1dModels/Gaussian1dModels.cpp (v1.44.1).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Final

from pquantlib.cashflows.coupon_pricer import BlackIborCouponPricer, set_coupon_pricer
from pquantlib.cashflows.linear_tsr_pricer import LinearTsrPricer
from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.thirty_360 import Convention, Thirty360
from pquantlib.exercise import BermudanExercise
from pquantlib.indexes.ibor.euribor import Euribor
from pquantlib.indexes.swap.euribor_swap_isda_fix_a import EuriborSwapIsdaFixA
from pquantlib.instruments.float_float_swap import FloatFloatSwap
from pquantlib.instruments.float_float_swaption import FloatFloatSwaption
from pquantlib.instruments.nonstandard_swap import NonstandardSwap
from pquantlib.instruments.nonstandard_swaption import NonstandardSwaption
from pquantlib.instruments.swap import SwapType
from pquantlib.instruments.vanilla_swap import VanillaSwap
from pquantlib.math.optimization.end_criteria import EndCriteria
from pquantlib.math.optimization.levenberg_marquardt import LevenbergMarquardt
from pquantlib.models.shortrate.onefactor.gsr import Gsr
from pquantlib.models.shortrate.onefactor.markov_functional import MarkovFunctional, MarkovFunctionalSettings
from pquantlib.models.swaption_helper import SwaptionHelper
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.pricingengines.swap.discounting_swap_engine import DiscountingSwapEngine
from pquantlib.pricingengines.swaption.basket_generating_engine import CalibrationBasketType
from pquantlib.pricingengines.swaption.gaussian1d_floatfloat_swaption_engine import (
    Gaussian1dFloatFloatSwaptionEngine,
)
from pquantlib.pricingengines.swaption.gaussian1d_nonstandard_swaption_engine import (
    Gaussian1dNonstandardSwaptionEngine,
)
from pquantlib.pricingengines.swaption.gaussian1d_swaption_engine import Gaussian1dSwaptionEngine
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.rebated_exercise import RebatedExercise
from pquantlib.termstructures.volatility.swaption.swaption_constant_vol import ConstantSwaptionVolatility
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import Schedule
from pquantlib.time.time_unit import TimeUnit

_TODAY: Final = Date.from_ymd(30, Month.April, 2014)
_FORWARD_6M_LEVEL: Final = 0.025
_OIS_LEVEL: Final = 0.02
_VOL_LEVEL: Final = 0.20
_STRIKE: Final = 0.04
_REVERSION: Final = 0.01


def _paragraph(*lines: str) -> None:
    print()
    for line in lines:
        print(line)


def _print_basket(basket: Sequence[SwaptionHelper]) -> None:
    print()
    print(f"{'Expiry':<20}{'Maturity':<20}{'Nominal':<20}{'Rate':<14}{'Pay/Rec':<12}{'Market ivol':<14}")
    print("=" * 98)
    for helper in basket:
        swap = helper.underlying_swap()
        swaption = helper.swaption()
        expiry = swaption.exercise().date(0)
        side = "Payer" if swaption.type() == SwapType.Payer else "Receiver"
        print(
            f"{expiry!s:<20}{swap.fixed_schedule().dates[-1]!s:<20}{swap.nominal():<20.6f}"
            f"{swap.fixed_rate():<14.6f}{side:<12}{helper.volatility.value():<14.6f}"
        )


def _print_model_calibration(basket: Sequence[SwaptionHelper], volatility: Any) -> None:
    print()
    print(
        f"{'Expiry':<20}{'Model sigma':<14}{'Model price':<20}{'market price':<20}"
        f"{'Model ivol':<14}{'Market ivol':<14}"
    )
    print("=" * 100)
    for helper, sigma in zip(basket, volatility, strict=False):
        model_value = helper.model_value()
        implied_volatility = helper.implied_volatility(model_value, 1e-6, 1000, 0.0, 2.0)
        print(
            f"{helper.swaption().exercise().date(0)!s:<20}{sigma:<14.6f}{model_value:<20.6f}"
            f"{helper.market_value():<20.6f}{implied_volatility:<14.6f}{helper.volatility.value():<14.6f}"
        )
    if len(volatility) > len(basket):  # only for the Markov model
        print(f"{' ':<20}{volatility[-1]:.6f}")


class _Example:
    """The curves, the schedules and the GSR model that the instruments of the example share."""

    def __init__(self) -> None:
        calendar = TARGET()
        self.day_counter = Actual365Fixed()
        self.fixed_day_counter = Thirty360(Convention.BondBasis)
        self.forward_curve = FlatForward(
            None, SimpleQuote(_FORWARD_6M_LEVEL), self.day_counter, settlement_days=0, calendar=calendar
        )
        self.ois_curve = FlatForward(
            None, SimpleQuote(_OIS_LEVEL), self.day_counter, settlement_days=0, calendar=calendar
        )
        self.euribor_6m = Euribor.six_months(self.forward_curve)
        self.swaption_volatility = ConstantSwaptionVolatility(
            settlement_days=0,
            calendar=calendar,
            business_day_convention=BusinessDayConvention.ModifiedFollowing,
            volatility=SimpleQuote(_VOL_LEVEL),
            day_counter=self.day_counter,
        )
        self.swap_base = EuriborSwapIsdaFixA(Period(10, TimeUnit.Years), self.forward_curve, self.ois_curve)

        self.fixed_schedule = self._schedule(Period(1, TimeUnit.Years))
        self.floating_schedule = self._schedule(Period(6, TimeUnit.Months))
        self.exercise_dates = [
            calendar.advance(self.fixed_schedule[i], -2, TimeUnit.Days) for i in range(1, 10)
        ]
        self.exercise = BermudanExercise(self.exercise_dates, False)

        self.gsr = Gsr(self.forward_curve, self.exercise_dates[:-1], [0.01] * len(self.exercise_dates), _REVERSION)
        self.swaption_engine = Gaussian1dSwaptionEngine(self.gsr, 64, 7.0, True, False, self.ois_curve)
        self.method = LevenbergMarquardt()
        # Levenberg-Marquardt uses the number of iterations only.
        self.end_criteria = EndCriteria(1000, 10, 1e-8, 1e-8, 1e-8)

    @staticmethod
    def _schedule(tenor: Period) -> Schedule:
        calendar = TARGET()
        effective_date = calendar.advance(_TODAY, 2, TimeUnit.Days)
        return Schedule.from_rule(
            effective_date,
            calendar.advance(effective_date, 10, TimeUnit.Years),
            tenor,
            calendar,
            BusinessDayConvention.ModifiedFollowing,
            BusinessDayConvention.ModifiedFollowing,
            DateGeneration.Forward,
            False,
        )

    def basket(
        self,
        swaption: NonstandardSwaption | FloatFloatSwaption,
        basket_type: CalibrationBasketType = CalibrationBasketType.MaturityStrikeByDeltaGamma,
    ) -> list[SwaptionHelper]:
        return swaption.calibration_basket(self.swap_base, self.swaption_volatility, basket_type)

    def calibrate_gsr(self, basket: Sequence[SwaptionHelper]) -> None:
        """One volatility after the other, each to its swaption."""
        for helper in basket:
            helper.set_pricing_engine(self.swaption_engine)
        self.gsr.calibrate_volatilities_iterative(basket, self.method, self.end_criteria)


def _standard_swaption(example: _Example) -> None:
    underlying = NonstandardSwap.from_swap(
        VanillaSwap(
            SwapType.Payer,
            1.0,
            example.fixed_schedule,
            _STRIKE,
            example.fixed_day_counter,
            example.floating_schedule,
            example.euribor_6m,
            0.0,
            Actual360(),
        )
    )
    swaption = NonstandardSwaption(underlying, example.exercise)
    swaption.set_pricing_engine(
        Gaussian1dNonstandardSwaptionEngine(example.gsr, 64, 7.0, True, False, None, example.ois_curve)
    )

    _paragraph(
        "The engine can generate a calibration basket in two modes.",
        "The first one is called Naive and generates ATM swaptions adapted to",
        "the exercise dates of the swaption and its maturity date",
    )
    _paragraph("The resulting basket looks as follows:")
    basket = example.basket(swaption, CalibrationBasketType.Naive)
    _print_basket(basket)

    _paragraph(
        "Let's calibrate our model to this basket. We use a specialized",
        "calibration method calibrating the sigma function one by one to",
        "the calibrating vanilla swaptions. The result of this is as follows:",
    )
    example.calibrate_gsr(basket)
    _print_model_calibration(basket, example.gsr.volatility())
    _paragraph("Finally we price our bermudan swaption in the calibrated model:")
    _paragraph(f"Bermudan swaption NPV (ATM calibrated GSR) = {swaption.npv():.6f}")

    _paragraph(
        "There is another mode to generate a calibration basket called",
        "MaturityStrikeByDeltaGamma. This means that the maturity,",
        "the strike and the nominal of the calibrating swaptions are",
        "obtained matching the NPV, first derivative and second derivative",
        "of the swap you will exercise into at at each bermudan call date.",
        "The derivatives are taken with respect to the model's state variable.",
        "Let's try this in our case.",
    )
    basket = example.basket(swaption)
    _print_basket(basket)
    _paragraph(
        "The calibrated nominal is close to the exotics nominal.",
        "The expiries and maturity dates of the vanillas are the same",
        "as in the case above. The difference is the strike which",
        "is now equal to the exotics strike.",
    )

    _paragraph("Let's see how this affects the exotics npv. The ", "recalibrated model is:")
    example.calibrate_gsr(basket)
    _print_model_calibration(basket, example.gsr.volatility())
    _paragraph("And the bermudan's price becomes:")
    _paragraph(f"Bermudan swaption NPV (deal strike calibrated GSR) = {swaption.npv():.6f}")


def _amortizing_swaption(example: _Example) -> None:
    _paragraph(
        "We can do more complicated things, let's e.g. modify the",
        "nominal schedule to be linear amortizing and see what",
        "the effect on the generated calibration basket is:",
    )
    years = len(example.fixed_schedule) - 1
    fixed_nominals = [1.0 - i / years for i in range(years)]
    # The floating leg has two periods for each one of the fixed leg.
    floating_nominals = [nominal for nominal in fixed_nominals for _ in range(2)]
    underlying = NonstandardSwap(
        SwapType.Payer,
        fixed_nominals,
        floating_nominals,
        example.fixed_schedule,
        [_STRIKE] * years,
        example.fixed_day_counter,
        example.floating_schedule,
        example.euribor_6m,
        1.0,
        0.0,
        Actual360(),
    )
    swaption = NonstandardSwaption(underlying, example.exercise)
    swaption.set_pricing_engine(
        Gaussian1dNonstandardSwaptionEngine(example.gsr, 64, 7.0, True, False, None, example.ois_curve)
    )
    _print_basket(example.basket(swaption))
    _paragraph(
        "The notional is weighted over the underlying exercised ",
        "into and the maturity is adjusted downwards. The rate",
        "on the other hand is not affected.",
    )


def _callable_bond(example: _Example) -> None:
    _paragraph(
        "You can also price exotic bond's features. If you have e.g. a",
        "bermudan callable fixed bond you can set up the call right ",
        "as a swaption to enter into a one leg swap with notional",
        "reimbursement at maturity.",
        "The exercise should then be written as a rebated exercise",
        "paying the notional in case of exercise.",
    )
    _paragraph("The calibration basket looks like this:")
    years = len(example.fixed_schedule) - 1
    underlying = NonstandardSwap(
        SwapType.Receiver,
        [1.0] * years,
        [0.0] * (2 * years),  # There is no second leg.
        example.fixed_schedule,
        [_STRIKE] * years,
        example.fixed_day_counter,
        example.floating_schedule,
        example.euribor_6m,
        1.0,
        0.0,
        Actual360(),
        False,
        True,  # the final exchange of the capital
    )
    swaption = NonstandardSwaption(underlying, RebatedExercise(example.exercise, -1.0, 2, TARGET()))
    oas = SimpleQuote(0.0)
    # Without a curve of its own the engine discounts on that of the model, the 6M one.
    swaption.set_pricing_engine(Gaussian1dNonstandardSwaptionEngine(example.gsr, 64, 7.0, True, False, oas))
    basket = example.basket(swaption)
    _print_basket(basket)
    _paragraph(
        "Note that nominals are not exactly 1.0 here. This is",
        "because we do our bond discounting on 6m level while",
        "the swaptions are still discounted on OIS level.",
        "(You can try this by changing the OIS level to the ",
        "6m level, which will produce nominals near 1.0).",
        "The npv of the call right is (after recalibrating the model)",
    )
    example.calibrate_gsr(basket)
    _paragraph(f"Bond's bermudan call right npv = {swaption.npv():.6f}")

    _paragraph(
        "Up to now, no credit spread is included in the pricing.",
        "We can do so by specifying an oas in the pricing engine.",
        "Let's set the spread level to 100bp and regenerate",
        "the calibration basket.",
    )
    oas.set_value(0.01)
    basket = example.basket(swaption)
    _print_basket(basket)
    _paragraph(
        "The adjusted basket takes the credit spread into account.",
        "This is consistent to a hedge where you would have a",
        "margin on the float leg around 100bp,too.",
    )
    _paragraph("The npv becomes:")
    example.calibrate_gsr(basket)
    _paragraph(f"Bond's bermudan call right npv (oas = 100bp) = {swaption.npv():.6f}")


def _cms_swaption(example: _Example) -> tuple[FloatFloatSwaption, list[SwaptionHelper]]:
    """Prices a swaption on a CMS swap in the GSR model; returns it and the basket for the calibration."""
    _paragraph(
        "The next instrument we look at is a CMS 10Y vs Euribor ",
        "6M swaption. The maturity is again 10 years and the option",
        "is exercisable on a yearly basis",
    )
    underlying = FloatFloatSwap(
        SwapType.Payer,
        1.0,
        1.0,
        example.fixed_schedule,
        example.swap_base,
        example.fixed_day_counter,
        example.floating_schedule,
        example.euribor_6m,
        Actual360(),
        gearing2=1.0,
        spread2=0.0010,
    )
    swaption = FloatFloatSwaption(underlying, example.exercise)
    swaption.set_pricing_engine(
        Gaussian1dFloatFloatSwaptionEngine(example.gsr, 64, 7.0, True, False, None, example.ois_curve, True)
    )

    _paragraph(
        "Since the underlying is quite exotic already, we start with",
        "pricing this using the LinearTsrPricer for CMS coupon estimation",
    )
    set_coupon_pricer(underlying.leg(0), LinearTsrPricer(example.swaption_volatility, SimpleQuote(_REVERSION)))
    set_coupon_pricer(underlying.leg(1), BlackIborCouponPricer())
    underlying.set_pricing_engine(DiscountingSwapEngine(example.ois_curve))
    print(f"Underlying CMS Swap NPV = {underlying.npv():.6f}")
    print(f"       CMS     Leg  NPV = {underlying.leg_npv(0):.6f}")
    print(f"       Euribor Leg  NPV = {underlying.leg_npv(1):.6f}")

    _paragraph("We generate a naive calibration basket and calibrate ", "the GSR model to it:")
    basket = example.basket(swaption, CalibrationBasketType.Naive)
    example.calibrate_gsr(basket)
    _print_basket(basket)
    _print_model_calibration(basket, example.gsr.volatility())
    _paragraph("The npv of the bermudan swaption is")
    _paragraph(f"Float swaption NPV (GSR) = {swaption.npv():.6f}")
    _paragraph(
        "In this case it is also interesting to look at the ",
        "underlying swap npv in the GSR model.",
    )
    _paragraph(f"Float swap NPV (GSR) = {swaption.result('underlyingValue'):.6f}")
    _paragraph(
        "Not surprisingly, the underlying is priced differently",
        "compared to the LinearTsrPricer, since a different",
        "smile is implied by the GSR model.",
    )
    return swaption, basket


def _markov_functional_model(
    example: _Example, swaption: FloatFloatSwaption, basket: Sequence[SwaptionHelper]
) -> None:
    _paragraph(
        "This is exactly where the Markov functional model",
        "comes into play, because it can calibrate to any",
        "given underlying smile (as long as it is arbitrage",
        "free). We try this now. Of course the usual use case",
        "is not to calibrate to a flat smile as in our simple",
        "example, still it should be possible, of course...",
    )
    markov = MarkovFunctional(
        example.forward_curve,
        _REVERSION,
        example.exercise_dates,
        [0.01] * (len(example.exercise_dates) + 1),
        example.swaption_volatility,
        example.exercise_dates,
        [Period(10, TimeUnit.Years)] * len(example.exercise_dates),
        example.swap_base,
        MarkovFunctionalSettings(y_grid_points=16),
    )
    swaption.set_pricing_engine(
        Gaussian1dFloatFloatSwaptionEngine(markov, 16, 7.0, True, False, None, example.ois_curve, True)
    )
    npv = swaption.npv()
    _paragraph("The option npv is the markov model is:")
    _paragraph(f"Float swaption NPV (Markov) = {npv:.6f}")
    _paragraph("This is not too far from the GSR price.")
    _paragraph(
        "More interesting is the question how well the Markov",
        "model did its job to match our input smile. For this",
        "we look at the underlying npv under the Markov model",
    )
    _paragraph(f"Float swap NPV (Markov) = {swaption.result('underlyingValue'):.6f}")
    _paragraph(
        "This is closer to our terminal swap rate model price.",
        "A perfect match is not expected anyway, because the",
        "dynamics of the underlying rate in the linear",
        "model is different from the Markov model, of",
        "course.",
    )

    _paragraph(
        "The Markov model can not only calibrate to the",
        "underlying smile, but has at the same time a",
        "sigma function (similar to the GSR model) which",
        "can be used to calibrate to a second instrument",
        "set. We do this here to calibrate to our coterminal",
        "ATM swaptions from above.",
    )
    _paragraph(
        "This is a computationally demanding task, so",
        "depending on your machine, this may take a",
        "while now...",
    )
    engine = Gaussian1dSwaptionEngine(markov, 8, 5.0, True, False, example.ois_curve)
    for helper in basket:
        helper.set_pricing_engine(engine)
    markov.calibrate(basket, example.method, example.end_criteria)
    _print_model_calibration(basket, markov.volatility())
    _paragraph(
        "Now let's have a look again at the underlying pricing.",
        "It shouldn't have changed much, because the underlying",
        "smile is still matched.",
    )
    _paragraph(f"Float swap NPV (Markov) = {swaption.result('underlyingValue'):.6f}")
    _paragraph("This is close to the previous value as expected.")
    _paragraph(
        "As a final remark we note that the calibration to",
        "coterminal swaptions is not particularly reasonable",
        "here, because the european call rights are not",
        "well represented by these swaptions.",
        "Secondly, our CMS swaption is sensitive to the",
        "correlation between the 10y swap rate and the",
        "Euribor 6M rate. Since the Markov model is one factor",
        "it will most probably underestimate the market value",
        "by construction.",
    )


def run() -> None:
    _paragraph("Gaussian1dModel Examples")
    _paragraph(
        "This is some example code showing how to use the GSR ",
        "(Gaussian short rate) and Markov Functional model.",
    )
    ObservableSettings().evaluation_date = _TODAY
    _paragraph(f"The evaluation date for this example is set to {_TODAY}")
    _paragraph(
        "We assume a multicurve setup, for simplicity with flat yield ",
        "term structures. The discounting curve is an Eonia curve at",
        f"a level of {_OIS_LEVEL:g} and the forwarding curve is an Euribor 6m curve",
        f"at a level of {_FORWARD_6M_LEVEL:g}",
    )
    _paragraph(f"For the volatility we assume a flat swaption volatility at {_VOL_LEVEL:g}")
    _paragraph(
        "We consider a standard 10y bermudan payer swaption ",
        f"with yearly exercises at a strike of {_STRIKE:g}",
    )
    _paragraph(
        "The model is a one factor Hull White model with piecewise ",
        "volatility adapted to our exercise dates.",
    )
    _paragraph(f"The reversion is just kept constant at a level of {_REVERSION:g}")
    _paragraph(
        "The model's curve is set to the 6m forward curve. Note that ",
        "the model adapts automatically to other curves where appropriate ",
        "(e.g. if an index requires a different forwarding curve) or ",
        "where explicitly specified (e.g. in a swaption pricing engine).",
    )

    example = _Example()
    _standard_swaption(example)
    _amortizing_swaption(example)
    _callable_bond(example)
    swaption, basket = _cms_swaption(example)
    _markov_functional_model(example, swaption, basket)
    _paragraph("That was it. Thank you for running this demo. Bye.")


if __name__ == "__main__":
    run()
