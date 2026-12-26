"""CMS coupons and swaps with a lognormal volatility: the Hagan pricers against each other, and put-call parity.

# C++ parity: test-suite/cms.cpp (v1.44.1).

The cases of the calibration are in ``tests/termstructures/volatility/swaption/test_cms_cpp.py``.
"""

from __future__ import annotations

from pquantlib.cashflows.linear_tsr_pricer import LinearTsrPricer
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.indexes.ibor.euribor import Euribor6M
from pquantlib.indexes.swap.euribor_swap_isda_fix_a import EuriborSwapIsdaFixA
from pquantlib.indexes.swap_index import SwapIndex
from pquantlib.pricingengines.conundrum_pricer import AnalyticHaganPricer, NumericHaganPricer, YieldCurveModel
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.swaption.interpolated_swaption_volatility_cube import (
    InterpolatedSwaptionVolatilityCube,
)
from pquantlib.termstructures.volatility.swaption.sabr_swaption_volatility_cube import (
    SabrSwaptionVolatilityCube,
)
from pquantlib.termstructures.volatility.swaption.swaption_volatility_matrix import SwaptionVolatilityMatrix
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET

from ..utilities import flat_rate
from ..volatility.swaption_market import AtmVolatility, VolatilityCube
from ._cms import CmsMarket, PricerPair
from ._tools import Checks, days, evaluation_date, set_evaluation_date, years


def _market() -> CmsMarket:
    reference_date = TARGET().adjust(evaluation_date())
    set_evaluation_date(reference_date)
    curve = flat_rate(0.05, Actual365Fixed(), reference_date)
    atm_vol = SwaptionVolatilityMatrix(
        settlement_days=0,
        calendar=TARGET(),
        business_day_convention=BusinessDayConvention.Following,
        option_tenors=AtmVolatility.options,
        swap_tenors=AtmVolatility.swaps,
        volatilities=AtmVolatility.vols,
        day_counter=Actual365Fixed(),
    )
    vol_spreads = VolatilityCube().vol_spreads_handle
    swap_index_base = EuriborSwapIsdaFixA(years(10), curve)
    short_swap_index_base = EuriborSwapIsdaFixA(years(2), curve)
    linear_cube = InterpolatedSwaptionVolatilityCube(
        atm_vol_structure=atm_vol,
        option_tenors=VolatilityCube.options,
        swap_tenors=VolatilityCube.swaps,
        strike_spreads=VolatilityCube.strike_spreads,
        vol_spreads=vol_spreads,
        swap_index_base=swap_index_base,
        short_swap_index_base=short_swap_index_base,
        vega_weighted_smile_fit=False,
    )
    linear_cube.enable_extrapolation()
    sabr_cube = SabrSwaptionVolatilityCube(
        atm_vol_structure=atm_vol,
        option_tenors=VolatilityCube.options,
        swap_tenors=VolatilityCube.swaps,
        strike_spreads=VolatilityCube.strike_spreads,
        vol_spreads=vol_spreads,
        swap_index_base=swap_index_base,
        short_swap_index_base=short_swap_index_base,
        vega_weighted_smile_fit=False,
        sabr_initial_guess=[[[0.2, 0.5, 0.4, 0.0]] * 3] * 3,
        is_parameter_fixed=(False, True, False, False),
        is_atm_calibrated=False,
    )
    sabr_cube.enable_extrapolation()

    zero_reversion = SimpleQuote(0.0)
    models = YieldCurveModel
    pricers = [
        PricerPair(
            model.name,
            NumericHaganPricer(atm_vol, model, zero_reversion),
            AnalyticHaganPricer(atm_vol, model, zero_reversion),
        )
        for model in (models.Standard, models.ExactYield, models.ParallelShifts, models.NonParallelShifts)
    ]
    analytic = AnalyticHaganPricer(atm_vol, models.NonParallelShifts, zero_reversion)
    pricers.append(PricerPair("LinearTsr", LinearTsrPricer(atm_vol, zero_reversion), analytic))
    return CmsMarket(curve, Euribor6M(curve), atm_vol, sabr_cube, linear_cube, pricers)


def _swap_index(market: CmsMarket) -> SwapIndex:
    ibor = market.ibor_index
    return SwapIndex(
        "EuriborSwapIsdaFixA",
        years(10),
        ibor.fixing_days(),
        ibor.currency(),
        ibor.fixing_calendar(),
        years(1),
        BusinessDayConvention.Unadjusted,
        ibor.day_counter(),
        ibor,
    )


def test_fair_rate() -> None:
    market = _market()
    market.check_fair_rate(_swap_index(market), 2.0e-4)


def test_cms_swap() -> None:
    market = _market()
    market.check_cms_swap(_swap_index(market), 2.0e-4, forward_start=days(10))


def test_parity() -> None:
    market = _market()
    checks = Checks()
    swap_index = EuriborSwapIsdaFixA(years(10), market.curve)
    for error, is_numerical, pair, context in market.parity_errors(swap_index, (0.02, 0.07)):
        linear_tsr = is_numerical and pair.model == "LinearTsr"
        checks.error(abs(error), 1.0e-7 if linear_tsr else 2.0e-5, *context)
    checks.done()
