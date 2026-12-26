"""CMS coupons and swaps with a normal volatility: the Hagan pricers against each other, and put-call parity.

# C++ parity: test-suite/cms_normal.cpp (v1.44.1).
"""

from __future__ import annotations

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.thirty_360 import Convention, Thirty360
from pquantlib.indexes.ibor.euribor import Euribor6M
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
from pquantlib.termstructures.volatility.volatility_type import VolatilityType
from pquantlib.termstructures.yield_term_structure import YieldTermStructure
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET

from ..utilities import flat_rate
from ..volatility.swaption_market import AtmVolatility, VolatilityCube, quotes
from ._cms import CmsMarket, PricerPair
from ._tools import Checks, evaluation_date, set_evaluation_date, years

_ATM_VOLS = (
    (0.0085, 0.0120, 0.0102, 0.0095),
    (0.0106, 0.0104, 0.0095, 0.0092),
    (0.0104, 0.0099, 0.0092, 0.0088),
    (0.0091, 0.0086, 0.0080, 0.0070),
    (0.0077, 0.0073, 0.0068, 0.0060),
    (0.0057, 0.0055, 0.0050, 0.0039),
)
_VOL_SPREADS = (
    (-0.0016, -0.0008, 0.0000, 0.0009, 0.0038),
    (0.0009, -0.0003, 0.0000, 0.0007, 0.0035),
    (0.0025, 0.0002, 0.0000, 0.0002, 0.0024),
    (-0.0009, -0.0003, 0.0000, 0.0003, 0.0013),
    (-0.0001, -0.0001, 0.0000, 0.0001, 0.0007),
    (0.0003, 0.0000, 0.0000, 0.0001, 0.0005),
    (-0.0004, -0.0001, 0.0000, 0.0001, 0.0006),
    (-0.0001, 0.0000, 0.0000, 0.0000, 0.0002),
    (-0.0002, -0.0001, 0.0000, 0.0001, 0.0002),
)


def _swap_index(name: str, length: int, ibor: Euribor6M, curve: YieldTermStructure) -> SwapIndex:
    return SwapIndex(
        name,
        years(length),
        ibor.fixing_days(),
        ibor.currency(),
        ibor.fixing_calendar(),
        years(1),
        BusinessDayConvention.ModifiedFollowing,
        Thirty360(Convention.EurobondBasis),
        ibor,
        curve,
    )


def _market() -> CmsMarket:
    reference_date = TARGET().adjust(evaluation_date())
    set_evaluation_date(reference_date)
    curve = flat_rate(0.02, Actual365Fixed(), reference_date)
    atm_vol = SwaptionVolatilityMatrix(
        settlement_days=0,
        calendar=TARGET(),
        business_day_convention=BusinessDayConvention.Following,
        option_tenors=AtmVolatility.options,
        swap_tenors=AtmVolatility.swaps,
        volatilities=_ATM_VOLS,
        day_counter=Actual365Fixed(),
        flat_extrapolation=False,
        volatility_type=VolatilityType.Normal,
    )
    vol_spreads = quotes(_VOL_SPREADS)
    ibor_index = Euribor6M(curve)
    swap_index_base = _swap_index("swapIndexBase", 2, ibor_index, curve)
    short_swap_index_base = _swap_index("shortSwapIndexBase", 1, ibor_index, curve)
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
        sabr_initial_guess=[[[0.01, 0.0, 0.3, 0.5]] * 3] * 3,
        is_parameter_fixed=(False, True, False, False),
        is_atm_calibrated=False,
    )
    sabr_cube.enable_extrapolation()
    zero_reversion = SimpleQuote(0.0)
    pricers = [
        PricerPair(
            model.name,
            NumericHaganPricer(atm_vol, model, zero_reversion),
            AnalyticHaganPricer(atm_vol, model, zero_reversion),
        )
        for model in YieldCurveModel
    ]
    return CmsMarket(curve, ibor_index, atm_vol, sabr_cube, linear_cube, pricers)


def _cms_10y(market: CmsMarket) -> SwapIndex:
    return _swap_index("CMS10Y", 10, market.ibor_index, market.curve)


def test_fair_rate() -> None:
    """C++ rounds the excess over 2e-4 to a tenth before it compares, which lets 5e-2 pass; here the limit is 2e-4."""
    market = _market()
    market.check_fair_rate(_cms_10y(market), 2.0e-4)


def test_cms_swap() -> None:
    """The limit is 2e-4 also here, see ``test_fair_rate``."""
    market = _market()
    market.check_cms_swap(_cms_10y(market), 2.0e-4)


def test_parity() -> None:
    market = _market()
    checks = Checks()
    for error, _is_numerical, _pair, context in market.parity_errors(
        _cms_10y(market), (-0.005, 0.005, 0.015, 0.025, 0.035)
    ):
        checks.error(abs(error), 4.0e-5, *context)
    checks.done()
