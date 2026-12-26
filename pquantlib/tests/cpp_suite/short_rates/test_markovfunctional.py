"""The Markov functional model: its state process, the Kahale smiles, the calibration and the engines.

# C++ parity: test-suite/markovfunctional.cpp (v1.44.1).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.thirty_360 import Convention, Thirty360
from pquantlib.exercise import BermudanExercise, EuropeanExercise
from pquantlib.indexes.ibor.euribor import Euribor
from pquantlib.indexes.swap.euribor_swap_isda_fix_a import EuriborSwapIsdaFixA
from pquantlib.instruments.cap_floor import CapFloor, CapFloorType
from pquantlib.instruments.make_cap_floor import MakeCapFloor
from pquantlib.instruments.make_swaption import MakeSwaption
from pquantlib.instruments.make_vanilla_swap import MakeVanillaSwap
from pquantlib.instruments.swaption import Swaption
from pquantlib.math import ieee
from pquantlib.math.interpolations.linear import LinearInterpolation
from pquantlib.math.interpolations.log_interpolation import LogLinear
from pquantlib.math.optimization.end_criteria import EndCriteria
from pquantlib.math.optimization.levenberg_marquardt import LevenbergMarquardt
from pquantlib.models.shortrate.onefactor.markov_functional import (
    Adjustments,
    MarkovFunctional,
    MarkovFunctionalSettings,
    ModelOutputs,
)
from pquantlib.models.swaption_helper import SwaptionHelper
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.payoffs import OptionType
from pquantlib.pricingengines.black_formula import black_formula, black_formula_implied_std_dev
from pquantlib.pricingengines.capfloor.black_capfloor_engine import BlackCapFloorEngine
from pquantlib.pricingengines.capfloor.gaussian1d_capfloor_engine import Gaussian1dCapFloorEngine
from pquantlib.pricingengines.swaption.black_swaption_engine import BlackSwaptionEngine
from pquantlib.pricingengines.swaption.gaussian1d_swaption_engine import Gaussian1dSwaptionEngine
from pquantlib.processes.mf_state_process import MfStateProcess
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.bootstrap_helper import BootstrapHelper
from pquantlib.termstructures.protocols import YieldTermStructureProtocol
from pquantlib.termstructures.volatility.capfloor.cap_floor_term_vol_surface import CapFloorTermVolSurface
from pquantlib.termstructures.volatility.interpolated_smile_section import InterpolatedSmileSection
from pquantlib.termstructures.volatility.kahale_smile_section import KahaleSmileSection
from pquantlib.termstructures.volatility.optionlet.constant_optionlet_vol import ConstantOptionletVolatility
from pquantlib.termstructures.volatility.optionlet.optionlet_stripper_1 import OptionletStripper1
from pquantlib.termstructures.volatility.optionlet.optionlet_volatility_structure import (
    OptionletVolatilityStructure,
)
from pquantlib.termstructures.volatility.optionlet.stripped_optionlet_adapter import StrippedOptionletAdapter
from pquantlib.termstructures.volatility.smile_section_utils import SmileSectionUtils
from pquantlib.termstructures.volatility.swaption.sabr_swaption_volatility_cube import (
    SabrSwaptionVolatilityCube,
)
from pquantlib.termstructures.volatility.swaption.swaption_constant_vol import ConstantSwaptionVolatility
from pquantlib.termstructures.volatility.swaption.swaption_volatility_matrix import SwaptionVolatilityMatrix
from pquantlib.termstructures.volatility.swaption.swaption_volatility_structure import (
    SwaptionVolatilityStructure,
)
from pquantlib.termstructures.yield_.deposit_rate_helper import DepositRateHelper
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.termstructures.yield_.fra_rate_helper import FraRateHelper
from pquantlib.termstructures.yield_.piecewise_yield_curve import PiecewiseYieldCurve
from pquantlib.termstructures.yield_.swap_rate_helper import SwapRateHelper
from pquantlib.termstructures.yield_.yield_traits import Discount
from pquantlib.termstructures.yield_term_structure import YieldTermStructure
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.frequency import Frequency
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

_REFERENCE_DATE = Date.from_ymd(14, Month.November, 2012)
_MODIFIED_FOLLOWING = BusinessDayConvention.ModifiedFollowing
_CALL = OptionType.Call

# The market of 14 November 2012: deposits, forward rate agreements and swaps against Euribor 6M.
_RATES = [
    0.0001, 0.0001, 0.0001, 0.0003, 0.00055, 0.0009, 0.0014, 0.0019, 0.0025, 0.0031, 0.00325,
    0.00313, 0.0031, 0.00307, 0.00309, 0.00339, 0.00316, 0.00326, 0.00335, 0.00343, 0.00358,
    0.00351, 0.00388, 0.00404, 0.00425, 0.00442, 0.00462, 0.00386, 0.00491, 0.00647, 0.00837,
    0.01033, 0.01218, 0.01382, 0.01527, 0.01654, 0.0177, 0.01872, 0.01959, 0.0203, 0.02088,
    0.02132, 0.02164, 0.02186, 0.02202, 0.02213, 0.02222, 0.02229, 0.02234, 0.02238, 0.02241,
    0.02243, 0.02244, 0.02245, 0.02247, 0.0225, 0.02284, 0.02336, 0.02407, 0.0245,
]
# by option tenor and swap tenor
_ATM_SWAPTION_VOLATILITIES = [
    [1.81, 0.897, 0.819, 0.692, 0.551, 0.47, 0.416, 0.379, 0.357, 0.335, 0.283, 0.279, 0.283, 0.287],
    [1.717, 0.886, 0.79, 0.69, 0.562, 0.481, 0.425, 0.386, 0.359, 0.339, 0.29, 0.287, 0.292, 0.296],
    [1.762, 0.903, 0.804, 0.693, 0.582, 0.5, 0.448, 0.411, 0.387, 0.365, 0.31, 0.307, 0.312, 0.317],
    [1.662, 0.882, 0.764, 0.67, 0.586, 0.513, 0.468, 0.432, 0.408, 0.388, 0.331, 0.325, 0.33, 0.334],
    [1.53, 0.854, 0.728, 0.643, 0.565, 0.503, 0.464, 0.435, 0.415, 0.393, 0.337, 0.33, 0.333, 0.338],
    [1.344, 0.786, 0.683, 0.609, 0.54, 0.488, 0.453, 0.429, 0.411, 0.39, 0.335, 0.329, 0.332, 0.336],
    [1.1, 0.711, 0.617, 0.548, 0.497, 0.456, 0.43, 0.408, 0.392, 0.374, 0.328, 0.323, 0.326, 0.33],
    [0.956, 0.638, 0.553, 0.496, 0.459, 0.427, 0.403, 0.385, 0.371, 0.359, 0.321, 0.318, 0.323, 0.327],
    [0.671, 0.505, 0.45, 0.42, 0.397, 0.375, 0.36, 0.347, 0.337, 0.329, 0.305, 0.303, 0.309, 0.313],
    [0.497, 0.406, 0.378, 0.36, 0.348, 0.334, 0.323, 0.315, 0.309, 0.304, 0.289, 0.289, 0.294, 0.297],
    [0.404, 0.352, 0.334, 0.322, 0.313, 0.304, 0.296, 0.291, 0.288, 0.286, 0.278, 0.277, 0.281, 0.282],
    [0.345, 0.312, 0.302, 0.294, 0.286, 0.28, 0.276, 0.274, 0.273, 0.273, 0.267, 0.265, 0.268, 0.269],
    [0.305, 0.285, 0.277, 0.271, 0.266, 0.262, 0.26, 0.259, 0.26, 0.262, 0.259, 0.256, 0.257, 0.256],
    [0.282, 0.265, 0.259, 0.254, 0.251, 0.25, 0.25, 0.251, 0.253, 0.256, 0.253, 0.25, 0.249, 0.246],
    [0.263, 0.248, 0.244, 0.241, 0.24, 0.24, 0.242, 0.245, 0.249, 0.252, 0.249, 0.245, 0.243, 0.238],
    [0.242, 0.234, 0.232, 0.232, 0.233, 0.235, 0.239, 0.243, 0.247, 0.249, 0.246, 0.242, 0.237, 0.231],
    [0.233, 0.234, 0.241, 0.246, 0.249, 0.253, 0.257, 0.261, 0.263, 0.264, 0.251, 0.236, 0.222, 0.214],
    [0.262, 0.26, 0.262, 0.263, 0.263, 0.266, 0.268, 0.269, 0.269, 0.265, 0.237, 0.214, 0.202, 0.196],
    [0.26, 0.26, 0.261, 0.261, 0.258, 0.255, 0.252, 0.248, 0.245, 0.24, 0.207, 0.187, 0.182, 0.176],
    [0.236, 0.223, 0.221, 0.218, 0.214, 0.21, 0.207, 0.204, 0.202, 0.2, 0.175, 0.167, 0.163, 0.158],
]
# by option tenor, then swap tenor, and strike spread
_SWAPTION_VOLATILITY_SPREADS = [
    [2.2562, 2.2562, 2.2562, 0.1851, 0.0, -0.0389, -0.0507, -0.0571, -0.06],
    [14.9619, 14.9619, 0.1249, 0.0328, 0.0, -0.0075, -0.005, 0.0078, 0.0328],
    [0.2296, 0.2296, 0.0717, 0.0267, 0.0, -0.0115, -0.0126, -0.0002, 0.0345],
    [0.6665, 0.1607, 0.0593, 0.0245, 0.0, -0.0145, -0.0204, -0.0164, 0.0102],
    [0.6509, 0.1649, 0.0632, 0.027, 0.0, -0.018, -0.0278, -0.0303, -0.0105],
    [0.6303, 0.6303, 0.6303, 0.1169, 0.0, -0.0469, -0.0699, -0.091, -0.1065],
    [0.4437, 0.4437, 0.0944, 0.0348, 0.0, -0.0206, -0.0327, -0.0439, -0.0472],
    [2.1557, 0.1501, 0.0531, 0.0225, 0.0, -0.0161, -0.0272, -0.0391, -0.0429],
    [0.4365, 0.1077, 0.0414, 0.0181, 0.0, -0.0137, -0.0237, -0.0354, -0.0401],
    [0.4415, 0.1117, 0.0437, 0.0193, 0.0, -0.015, -0.0264, -0.0407, -0.0491],
    [0.4301, 0.0776, 0.0283, 0.0122, 0.0, -0.0094, -0.0165, -0.0262, -0.035],
    [0.2496, 0.0637, 0.0246, 0.0109, 0.0, -0.0086, -0.0153, -0.0247, -0.0334],
    [0.1912, 0.0569, 0.023, 0.0104, 0.0, -0.0085, -0.0155, -0.0256, -0.0361],
    [0.2095, 0.06, 0.0239, 0.0107, 0.0, -0.0087, -0.0156, -0.0254, -0.0348],
    [0.2357, 0.0669, 0.0267, 0.012, 0.0, -0.0097, -0.0174, -0.0282, -0.0383],
    [0.1291, 0.0397, 0.0158, 0.007, 0.0, -0.0056, -0.01, -0.0158, -0.0203],
    [0.1281, 0.0397, 0.0159, 0.0071, 0.0, -0.0057, -0.0102, -0.0164, -0.0215],
    [0.1547, 0.0468, 0.0189, 0.0085, 0.0, -0.0069, -0.0125, -0.0205, -0.0283],
    [0.1851, 0.0522, 0.0208, 0.0093, 0.0, -0.0075, -0.0135, -0.0221, -0.0304],
    [0.1782, 0.0506, 0.02, 0.0089, 0.0, -0.0071, -0.0128, -0.0206, -0.0276],
    [0.2665, 0.0654, 0.0255, 0.0113, 0.0, -0.0091, -0.0163, -0.0265, -0.0367],
    [0.2873, 0.0686, 0.0269, 0.0121, 0.0, -0.0098, -0.0179, -0.0298, -0.043],
    [0.2993, 0.0688, 0.0273, 0.0123, 0.0, -0.0103, -0.0189, -0.0324, -0.0494],
    [0.1869, 0.0501, 0.0202, 0.0091, 0.0, -0.0076, -0.014, -0.0239, -0.0358],
    [0.1573, 0.0441, 0.0178, 0.008, 0.0, -0.0066, -0.0121, -0.0202, -0.0294],
    [0.196, 0.0525, 0.0204, 0.009, 0.0, -0.0071, -0.0125, -0.0197, -0.0253],
    [0.1795, 0.0497, 0.0197, 0.0088, 0.0, -0.0071, -0.0128, -0.0208, -0.0286],
    [0.1401, 0.0415, 0.0171, 0.0078, 0.0, -0.0066, -0.0122, -0.0209, -0.0318],
    [0.112, 0.0344, 0.0142, 0.0065, 0.0, -0.0055, -0.01, -0.0171, -0.0256],
    [0.1077, 0.0328, 0.0134, 0.0061, 0.0, -0.005, -0.0091, -0.0152, -0.0216],
]
# by strike and option tenor; the strike of 10% is left out since the stripping fails for it
_CAP_VOLATILITIES = [
    [1.3378, 1.3032, 1.2514, 1.081, 1.019, 0.961, 0.907, 0.862, 0.822, 0.788, 0.758, 0.709, 0.66, 0.619, 0.597, 0.579],
    [1.1882, 1.1057, 0.9823, 0.879, 0.828, 0.779, 0.736, 0.7, 0.67, 0.644, 0.621, 0.582, 0.544, 0.513, 0.496, 0.482],
    [1.1646, 1.0356, 0.857, 0.742, 0.682, 0.626, 0.585, 0.553, 0.527, 0.506, 0.488, 0.459, 0.43, 0.408, 0.396, 0.386],
    [1.1932, 1.0364, 0.8291, 0.691, 0.618, 0.553, 0.509, 0.477, 0.452, 0.433, 0.417, 0.391, 0.367, 0.35, 0.342, 0.335],
    [1.2233, 1.0489, 0.8268, 0.666, 0.582, 0.51, 0.463, 0.43, 0.405, 0.387, 0.372, 0.348, 0.326, 0.312, 0.306, 0.301],
    [1.2369, 1.0555, 0.8283, 0.659, 0.57, 0.495, 0.447, 0.414, 0.388, 0.37, 0.355, 0.331, 0.31, 0.298, 0.293, 0.289],
    [1.2498, 1.0622, 0.8307, 0.653, 0.56, 0.483, 0.434, 0.4, 0.374, 0.356, 0.341, 0.318, 0.297, 0.286, 0.282, 0.279],
    [1.2719, 1.0747, 0.8368, 0.646, 0.546, 0.465, 0.415, 0.38, 0.353, 0.335, 0.32, 0.296, 0.277, 0.268, 0.265, 0.263],
    [1.2905, 1.0858, 0.8438, 0.643, 0.536, 0.453, 0.403, 0.367, 0.339, 0.32, 0.305, 0.281, 0.262, 0.255, 0.254, 0.252],
    [1.3063, 1.0953, 0.8508, 0.642, 0.53, 0.445, 0.395, 0.358, 0.329, 0.31, 0.294, 0.271, 0.252, 0.246, 0.246, 0.244],
    [1.332, 1.1108, 0.8631, 0.642, 0.521, 0.436, 0.386, 0.348, 0.319, 0.298, 0.282, 0.258, 0.24, 0.237, 0.237, 0.236],
    [1.3513, 1.1226, 0.8732, 0.645, 0.517, 0.43, 0.381, 0.344, 0.314, 0.293, 0.277, 0.252, 0.235, 0.233, 0.234, 0.233],
    [1.395, 1.1491, 0.9003, 0.661, 0.511, 0.425, 0.38, 0.344, 0.314, 0.292, 0.275, 0.251, 0.236, 0.236, 0.238, 0.235],
]


def _days(n: int) -> Period:
    return Period(n, TimeUnit.Days)


def _months(*lengths: int) -> list[Period]:
    return [Period(n, TimeUnit.Months) for n in lengths]


def _years(*lengths: int) -> list[Period]:
    return [Period(n, TimeUnit.Years) for n in lengths]


def _year(n: int) -> Period:
    return Period(n, TimeUnit.Years)


def _flat_curve() -> YieldTermStructure:
    return FlatForward(
        None, SimpleQuote(0.03), Actual365Fixed(), settlement_days=0, calendar=TARGET()
    )


def _flat_swaption_volatility() -> SwaptionVolatilityStructure:
    return ConstantSwaptionVolatility(
        settlement_days=0,
        calendar=TARGET(),
        business_day_convention=_MODIFIED_FOLLOWING,
        volatility=0.20,
        day_counter=Actual365Fixed(),
    )


def _flat_optionlet_volatility() -> OptionletVolatilityStructure:
    return ConstantOptionletVolatility(
        settlement_days=0,
        calendar=TARGET(),
        business_day_convention=_MODIFIED_FOLLOWING,
        volatility=0.20,
        day_counter=Actual365Fixed(),
    )


def _market_curve() -> YieldTermStructure:
    """The curve of 14 November 2012, discounted on 6M."""
    index = Euribor(Period(6, TimeUnit.Months))
    quotes = [SimpleQuote(rate) for rate in _RATES]
    deposit_tenors = [_days(1), _days(1), _days(1), Period(1, TimeUnit.Weeks), *_months(1, 2, 3, 4, 5, 6)]
    swap_tenors = [
        *_months(7, 8, 9, 10, 11),
        _year(1),
        *_months(*range(13, 24)),
        *_years(*range(2, 31), 35, 40, 50, 60),
    ]
    helpers: list[BootstrapHelper[YieldTermStructureProtocol]] = [
        DepositRateHelper(
            quotes[i], tenor, min(i, 2), TARGET(), _MODIFIED_FOLLOWING, end_of_month=False, day_counter=Actual360()
        )
        for i, tenor in enumerate(deposit_tenors)
    ]
    helpers += [
        FraRateHelper(
            quotes[10 + i],
            i + 1,
            i + 7,
            fixing_days=2,
            calendar=TARGET(),
            convention=_MODIFIED_FOLLOWING,
            end_of_month=False,
            day_counter=Actual360(),
        )
        for i in range(18)
        if i + 1 not in (6, 12, 18)
    ]
    helpers += [
        SwapRateHelper(
            quotes[10 + i], tenor, TARGET(), Frequency.Annual, _MODIFIED_FOLLOWING, Actual360(), index
        )
        for i, tenor in enumerate(swap_tenors)
        if i + 7 in (12, 18) or i + 7 >= 24
    ]
    curve = PiecewiseYieldCurve(
        Discount(),
        None,
        helpers,
        Actual365Fixed(),
        TARGET(),
        LogLinear(),
        settlement_days=0,
    )
    curve.enable_extrapolation()
    return curve


def _market_swaption_volatility() -> SabrSwaptionVolatilityCube:
    """The swaption cube of 14 November 2012. The volatilities for swaps of 1Y are not converted from 3M to 6M."""
    at_the_money = SwaptionVolatilityMatrix(
        settlement_days=0,
        calendar=TARGET(),
        business_day_convention=_MODIFIED_FOLLOWING,
        option_tenors=[
            *_months(1, 2, 3, 6, 9),
            _year(1),
            *_months(18),
            *_years(2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 20, 25, 30),
        ],
        swap_tenors=_years(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 20, 25, 30),
        volatilities=[[SimpleQuote(v) for v in row] for row in _ATM_SWAPTION_VOLATILITIES],
        day_counter=Actual365Fixed(),
    )
    option_tenors = [*_months(3), *_years(1, 5, 10, 20, 30)]
    swap_tenors = _years(2, 5, 10, 20, 30)
    cube = SabrSwaptionVolatilityCube(
        atm_vol_structure=at_the_money,
        option_tenors=option_tenors,
        swap_tenors=swap_tenors,
        strike_spreads=[-0.02, -0.01, -0.0050, -0.0025, 0.0, 0.0025, 0.0050, 0.01, 0.02],
        vol_spreads=[[SimpleQuote(v) for v in row] for row in _SWAPTION_VOLATILITY_SPREADS],
        swap_index_base=EuriborSwapIsdaFixA(_year(30), _market_curve()),
        short_swap_index_base=EuriborSwapIsdaFixA(_year(1), _market_curve()),
        vega_weighted_smile_fit=True,
        sabr_initial_guess=[
            [[SimpleQuote(p) for p in (0.01, 0.2, 0.8, -0.2)] for _ in swap_tenors] for _ in option_tenors
        ],
        is_parameter_fixed=(False, False, False, False),
        is_atm_calibrated=True,
        end_criteria=EndCriteria(50000, 250, 1e-6, 1e-6, 1e-6),
        # a big error is allowed: only a smooth cube is wanted
        max_error_tolerance=0.0050,
    )
    cube.enable_extrapolation()
    return cube


def _market_optionlet_volatility() -> OptionletVolatilityStructure:
    """The caps of 14 November 2012. Par volatilities up to 2Y are converted to 6M."""
    strikes = [0.0025, 0.0050, 0.0100, 0.0150, 0.0200, 0.0225, 0.0250, 0.0300, 0.0350, 0.0400, 0.0500, 0.0600]
    surface = CapFloorTermVolSurface(
        settlement_days=0,
        calendar=TARGET(),
        business_day_convention=_MODIFIED_FOLLOWING,
        option_tenors=[_year(1), *_months(18), *_years(2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 20, 25, 30)],
        strikes=strikes,
        volatilities=[list(row) for row in zip(*_CAP_VOLATILITIES[: len(strikes)], strict=True)],
    )
    index = Euribor(Period(6, TimeUnit.Months), _market_curve())
    return StrippedOptionletAdapter(OptionletStripper1(surface, index))


@dataclass
class _Market:
    curve: YieldTermStructure
    swaption_volatility: SwaptionVolatilityStructure
    optionlet_volatility: OptionletVolatilityStructure


def _flat_market() -> _Market:
    return _Market(_flat_curve(), _flat_swaption_volatility(), _flat_optionlet_volatility())


def _real_market() -> _Market:
    return _Market(_market_curve(), _market_swaption_volatility(), _market_optionlet_volatility())


def _expiries(tenors: Sequence[Period]) -> list[Date]:
    today = ObservableSettings().evaluation_date_or_today()
    return [TARGET().advance_period(today, tenor) for tenor in tenors]


# fewer moneyness points than the model takes by default
_MONEYNESS = [0.1, 0.25, 0.50, 0.75, 1.0, 1.25, 1.50, 2.0, 5.0]


def _settings(
    y_grid_points: int = 64,
    gauss_hermite_points: int = 32,
    adjustments: int = Adjustments.KahaleSmile | Adjustments.SmileExponentialExtrapolation,
    moneyness: Sequence[float] = tuple(_MONEYNESS),
) -> MarkovFunctionalSettings:
    return MarkovFunctionalSettings(
        y_grid_points=y_grid_points,
        y_std_devs=7.0,
        gauss_hermite_points=gauss_hermite_points,
        digital_gap=1e-5,
        market_rate_accuracy=1e-7,
        lower_rate_bound=0.0,
        upper_rate_bound=2.0,
        adjustments=adjustments,
        smile_moneyness_checkpoints=moneyness,
    )


def _on_swaptions(
    market: _Market,
    settings: MarkovFunctionalSettings,
    step_dates: Sequence[Date] = (),
    volatilities: Sequence[float] = (1.0,),
) -> MarkovFunctional:
    """Calibration to swaptions on the 10Y swap rate that expire in 1Y to 5Y."""
    return MarkovFunctional(
        market.curve,
        0.01,
        step_dates,
        volatilities,
        market.swaption_volatility,
        _expiries(_years(1, 2, 3, 4, 5)),
        [_year(10)] * 5,
        EuriborSwapIsdaFixA(_year(1)),
        settings,
    )


def _on_caplets(market: _Market, index: Euribor, settings: MarkovFunctionalSettings) -> MarkovFunctional:
    """Calibration to the caplets on the 6M rate for 5Y."""
    return MarkovFunctional.from_caplets(
        market.curve,
        0.01,
        [],
        [1.0],
        market.optionlet_volatility,
        _expiries(_months(*range(6, 61, 6))),
        index,
        settings,
    )


def _implied_std_devs(atm: float, strikes: Sequence[float], prices: Sequence[float]) -> list[float]:
    return [
        black_formula_implied_std_dev(_CALL, strike, atm, price, 1.0, 0.0, 0.2, 1e-8, 1000)
        for strike, price in zip(strikes, prices, strict=True)
    ]


def test_mf_state_process() -> None:
    tolerance = 1e-10
    failures: list[str] = []

    def check(name: str, value: float, expected: float) -> None:
        if not abs(value - expected) <= tolerance:
            failures.append(f"{name} is {value:.12g} instead of {expected:.12g}")

    process = MfStateProcess(0.00, [], [1.0])
    for dt in (1.0, 2.0):
        check(f"process 1, variance to {dt}", process.variance_1d(0.0, 0.0, dt), dt)

    process = MfStateProcess(0.00, [1.0, 2.0], [1.0, 2.0, 3.0])
    for t, expected in [(0.0, 1.0), (0.99, 1.0), (1.0, 2.0), (1.9, 2.0), (2.0, 3.0), (3.0, 3.0), (5.0, 3.0)]:
        check(f"process 2, diffusion at {t}", process.diffusion_1d(t, 0.0), expected)
    for t, dt, expected in [
        (0.0, 0.0, 0.0),
        (0.0, 0.5, 0.5),
        (0.0, 1.0, 1.0),
        (0.0, 1.5, 3.0),
        (0.0, 3.0, 14.0),
        (0.0, 5.0, 32.0),
        (1.2, 1.0, 5.0),
    ]:
        check(f"process 2, variance from {t} for {dt}", process.variance_1d(t, 0.0, dt), expected)

    process = MfStateProcess(0.01, [1.0, 2.0], [1.0, 2.0, 3.0])
    for t, dt, expected in [
        (0.0, 0.0, 0.0),
        (0.0, 0.5, 0.502508354208),
        (0.0, 1.0, 1.01006700134),
        (0.0, 1.5, 3.06070578669),
        (0.0, 3.0, 14.5935513933),
        (0.0, 5.0, 34.0940185819),
        (1.2, 1.0, 5.18130257358),
    ]:
        check(f"process 3, variance from {t} for {dt}", process.variance_1d(t, 0.0, dt), expected)
    assert not failures, "\n".join(failures)


def test_kahale_smile_section() -> None:  # noqa: PLR0915 (the smiles are built one upon the other)
    tolerance = 1e-8
    failures: list[str] = []

    def check(name: str, value: float, *expected: float) -> None:
        if not any(abs(value - e) <= tolerance for e in expected):
            failures.append(f"{name} is {value} instead of {' or '.join(map(str, expected))}")

    def check_digitals(name: str, section: KahaleSmileSection) -> None:
        strike = 0.0010
        previous = 1.0
        while strike <= 2.0 * strikes[-1] + tolerance:
            digital = section.digital_option_price(strike)
            if not 0.0 <= digital <= previous + tolerance:
                failures.append(f"arbitrage in digitals {name} ({previous}, {digital}) at strike {strike}")
            previous = digital
            strike += 0.0001

    # a smile without arbitrage
    atm = 0.05
    t = 1.0
    strikes = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10]
    money = [strike / atm for strike in strikes]
    calls = [black_formula(_CALL, strike, atm, 0.50 * ieee.sqrt(t), 1.0, 0.0) for strike in strikes]

    def smile(prices: Sequence[float]) -> InterpolatedSmileSection:
        return InterpolatedSmileSection(
            exercise_time=t,
            strikes=strikes,
            std_devs=_implied_std_devs(atm, strikes, prices),
            atm_level=atm,
            interpolator=LinearInterpolation,
        )

    def kahale(
        base: InterpolatedSmileSection, interpolate: bool, exponential: bool, delete_points: bool
    ) -> KahaleSmileSection:
        return KahaleSmileSection(
            base=base,
            atm=atm,
            interpolate=interpolate,
            exponential_extrapolation=exponential,
            delete_arbitrage_points=delete_points,
            moneyness_grid=money,
        )

    section1 = smile(calls)
    kahale11 = kahale(section1, False, False, False)
    check("left core strike 11", kahale11.left_core_strike(), 0.01)
    check("right core strike 11", kahale11.right_core_strike(), 0.10)
    strike = strikes[0]
    while strike <= strikes[-1] + tolerance:
        check(f"call price 11 at {strike}", kahale11.option_price(strike), section1.option_price(strike))
        strike += 0.0001

    # The interpolation: rounding decides whether the first point is good.
    kahale12 = kahale(section1, True, False, False)
    check("left core strike 12", kahale12.left_core_strike(), 0.02, 0.01)
    check("right core strike 12", kahale12.right_core_strike(), 0.10)
    for strike in strikes[1:]:
        check(f"call price 12 at {strike}", kahale12.option_price(strike), section1.option_price(strike))
    check_digitals("11", kahale11)
    check_digitals("12", kahale12)

    # the exponential extrapolation
    kahale13 = kahale(section1, False, True, False)
    strike = strikes[-1]
    first = kahale13.digital_option_price(strike - 0.0010)
    while strike <= 10.0 * strikes[-1] + tolerance:
        digital = kahale13.digital_option_price(strike)
        if not 0.0 <= digital <= first + tolerance:
            failures.append(f"arbitrage in digitals 13 ({first}, {digital}) at strike {strike}")
        strike += 0.0001

    # arbitrage at the first point
    section2 = smile([(atm - strikes[0]) + 0.0010, *calls[1:]])
    for name, section in (("21", kahale(section2, False, False, False)), ("22", kahale(section2, True, False, True))):
        check(f"left core strike {name}", section.left_core_strike(), 0.02)
        check(f"right core strike {name}", section.right_core_strike(), 0.10)
        check_digitals(name, section)

    # arbitrage at the last point but one
    section3 = smile([*calls[:8], 0.9 * calls[9] + 0.1 * calls[8], calls[9]])
    kahale31 = kahale(section3, False, False, False)
    kahale32 = kahale(section3, True, False, True)
    check("left core strike 31", kahale31.left_core_strike(), 0.01)
    check("left core strike 32", kahale32.left_core_strike(), 0.02, 0.01)
    check("right core strike 31", kahale31.right_core_strike(), 0.08)
    check("right core strike 32", kahale32.right_core_strike(), 0.10)
    check_digitals("31", kahale31)
    check_digitals("32", kahale32)
    assert not failures, "\n".join(failures)


def test_smile_section_utils_w_shaped_smile() -> None:
    """Arbitrage around the at-the-money point moves the central index to the end of the grid, but not past it."""
    atm = 0.05
    t = 1.0
    strikes = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10]
    volatilities = [0.35, 0.15, 0.40, 0.15, 0.35, 0.15, 0.40, 0.15, 0.35, 0.20]
    money = [strike / atm for strike in strikes]
    calls = [
        black_formula(_CALL, strike, atm, volatility * ieee.sqrt(t), 1.0, 0.0)
        for strike, volatility in zip(strikes, volatilities, strict=True)
    ]
    section = InterpolatedSmileSection(
        exercise_time=t,
        strikes=strikes,
        std_devs=_implied_std_devs(atm, strikes, calls),
        atm_level=atm,
        interpolator=LinearInterpolation,
    )
    left, right = SmileSectionUtils(section, money, atm).arbitragefree_indices()
    assert right > left


def _compare_with_market(name: str, outputs: ModelOutputs) -> list[str]:
    """The zero rates, which the calibration of the numeraire to the smile implies, and the premia within 1bp."""
    failures: list[str] = []

    def check(what: str, market: float, model: float) -> None:
        if not abs(market - model) <= 0.0001:
            failures.append(f"{name}, {what}: market {market}, model {model}")

    assert outputs.expiries
    for i, expiry in enumerate(outputs.expiries):
        check(f"zero rate {expiry}", outputs.market_zerorate[i], outputs.model_zerorate[i])
        for j, strike in enumerate(outputs.smile_strikes[i]):
            where = f"{expiry} {strike}"
            check(f"call {where}", outputs.market_call_premium[i][j], outputs.model_call_premium[i][j])
            check(f"put {where}", outputs.market_put_premium[i][j], outputs.model_put_premium[i][j])
    return failures


def test_calibration_one_instrument_set() -> None:
    ObservableSettings().evaluation_date = _REFERENCE_DATE
    flat, real = _flat_market(), _real_market()
    index = Euribor(Period(6, TimeUnit.Months))
    failures: list[str] = []

    model = _on_swaptions(flat, _settings())
    failures += _compare_with_market("flat, swaptions", model.model_outputs())
    model = _on_caplets(flat, index, _settings(adjustments=0))
    failures += _compare_with_market("flat, caplets", model.model_outputs())
    model = _on_swaptions(real, _settings(y_grid_points=128, gauss_hermite_points=64))
    failures += _compare_with_market("real, swaptions", model.model_outputs())
    model = _on_caplets(real, index, _settings())
    failures += _compare_with_market("real, caplets", model.model_outputs())
    assert not failures, "\n".join(failures)


def _compare_swaptions(name: str, market: _Market, corrected: bool) -> list[str]:
    """Swaptions of the calibration, with 2 fixing days, against Black's formula.

    Where the smile was adjusted, the model cannot give Black's price; so the adjustment is taken off.
    """
    failures: list[str] = []
    index = Euribor(Period(6, TimeUnit.Months), market.curve)
    model = _on_swaptions(market, _settings())
    outputs = model.model_outputs()
    model_engine = Gaussian1dSwaptionEngine(model, 64, 7.0)
    black_engine = BlackSwaptionEngine(market.curve, market.swaption_volatility)
    assert outputs.expiries
    for i, expiry in enumerate(outputs.expiries):
        for j, strike in enumerate(outputs.smile_strikes[i]):
            for receiver, adjusted, raw in (
                (False, outputs.market_call_premium, outputs.market_raw_call_premium),
                (True, outputs.market_put_premium, outputs.market_raw_put_premium),
            ):
                swap = (
                    MakeVanillaSwap(outputs.tenors[i], index)
                    .with_fixed_rate(strike)
                    .with_effective_date(TARGET().advance(expiry, 2, TimeUnit.Days))
                    .receive_fixed(receiver)
                    .build()
                )
                swaption = Swaption(swap, EuropeanExercise(expiry))
                swaption.set_pricing_engine(black_engine)
                black_price = swaption.npv()
                swaption.set_pricing_engine(model_engine)
                model_price = swaption.npv()
                correction = adjusted[i][j] - raw[i][j] if corrected else 0.0
                if not abs(black_price - model_price + correction) <= 0.0001:
                    failures.append(
                        f"{name}, {expiry}, {strike}, {'put' if receiver else 'call'}: "
                        f"Black {black_price}, model {model_price}, correction {correction}"
                    )
    return failures


def _compare_caps(name: str, market: _Market, gauss_hermite_points: int, strikes: Sequence[float]) -> list[str]:
    failures: list[str] = []
    index = Euribor(Period(6, TimeUnit.Months), market.curve)
    model = _on_caplets(market, index, _settings(gauss_hermite_points=gauss_hermite_points))
    assert model.model_outputs().expiries
    black_engine = BlackCapFloorEngine(market.curve, market.optionlet_volatility)
    model_engine = Gaussian1dCapFloorEngine(model, 64, 7.0)
    caps: list[CapFloor] = [
        MakeCapFloor(kind, _year(5), index).with_strike(strike).build()
        for kind in (CapFloorType.Cap, CapFloorType.Floor)
        for strike in strikes
    ]
    for i, cap in enumerate(caps):
        cap.set_pricing_engine(black_engine)
        black_price = cap.npv()
        cap.set_pricing_engine(model_engine)
        model_price = cap.npv()
        if not abs(black_price - model_price) <= 0.0001:
            failures.append(f"{name}, cap or floor {i}: Black {black_price}, model {model_price}")
    return failures


def test_vanilla_engines() -> None:
    ObservableSettings().evaluation_date = _REFERENCE_DATE
    flat, real = _flat_market(), _real_market()
    failures = _compare_swaptions("flat", flat, corrected=False)
    failures += _compare_caps("flat", flat, 16, [0.01, 0.02, 0.03, 0.04, 0.05, 0.07, 0.10])
    failures += _compare_swaptions("real", real, corrected=True)
    # The caplet stripper fails for a strike of 10%.
    failures += _compare_caps("real", real, 32, [0.01, 0.02, 0.03, 0.04, 0.05, 0.06])
    assert not failures, "\n".join(failures)


def _calibrate_to_coterminal_swaptions(
    name: str, market: _Market, volatilities: Sequence[float]
) -> list[str]:
    """The volatilities of the state are calibrated to swaptions that end after 5Y."""
    curve = market.curve
    index = Euribor(Period(6, TimeUnit.Months), curve)
    helpers = [
        SwaptionHelper(
            _year(i),
            _year(5 - i),
            SimpleQuote(volatility),
            index,
            _year(1),
            Thirty360(Convention.BondBasis),
            Actual360(),
            curve,
        )
        for i, volatility in enumerate(volatilities, start=1)
    ]
    model = _on_swaptions(market, _settings(), _expiries(_years(1, 2, 3, 4)), [1.0] * 5)
    model_engine = Gaussian1dSwaptionEngine(model, 64, 7.0)
    for helper in helpers:
        helper.set_pricing_engine(model_engine)
    model.calibrate(helpers, LevenbergMarquardt(), EndCriteria(1000, 500, 1e-2, 1e-2, 1e-2))

    failures: list[str] = []
    for i, volatility in enumerate(volatilities, start=1):
        swaption = MakeSwaption(EuriborSwapIsdaFixA(_year(5 - i), curve), _year(i)).build()
        swaption.set_pricing_engine(BlackSwaptionEngine(curve, volatility))
        black_price = swaption.npv()
        vega = swaption.result("vega")
        swaption.set_pricing_engine(model_engine)
        model_price = swaption.npv()
        if not abs(black_price - model_price) / vega <= 0.1:
            failures.append(f"{name}, swaption {i}: Black {black_price}, model {model_price}, vega {vega}")
    return failures


def test_calibration_two_instrument_sets() -> None:
    """C++ only prints a message where the error is above its limit of 0.1 times vega."""
    ObservableSettings().evaluation_date = _REFERENCE_DATE
    flat, real = _flat_market(), _real_market()
    failures = _calibrate_to_coterminal_swaptions("flat", flat, [0.20] * 4)
    cube = real.swaption_volatility
    assert isinstance(cube, SabrSwaptionVolatilityCube)
    volatilities = [
        cube.volatility(_year(i), _year(5 - i), cube.atm_strike(_year(i), _year(5 - i))) for i in range(1, 5)
    ]
    failures += _calibrate_to_coterminal_swaptions("real", real, volatilities)
    assert not failures, "\n".join(failures)


def test_bermudan_swaption() -> None:
    tolerance = 0.0001
    ObservableSettings().evaluation_date = _REFERENCE_DATE
    curve = _market_curve()
    index = Euribor(Period(6, TimeUnit.Months), curve)
    expiries = _expiries(_years(1, 2, 3, 4, 5, 6, 7, 8, 9))
    model = MarkovFunctional(
        curve,
        0.01,
        [],
        [1.0],
        _market_swaption_volatility(),
        expiries,
        _years(9, 8, 7, 6, 5, 4, 3, 2, 1),
        EuriborSwapIsdaFixA(_year(1)),
        _settings(y_grid_points=32, gauss_hermite_points=16, moneyness=()),
    )
    engine = Gaussian1dSwaptionEngine(model, 64, 7.0)
    swap = (
        MakeVanillaSwap(_year(10), index)
        .with_fixed_rate(0.03)
        .with_effective_date(TARGET().advance(_REFERENCE_DATE, 2, TimeUnit.Days))
        .receive_fixed(False)
        .build()
    )
    cached = [
        0.0030757, 0.0107344, 0.0179862, 0.0225881, 0.0243215, 0.0229148, 0.0191415, 0.0139035, 0.0076354
    ]  # fmt: skip
    failures: list[str] = []
    for expiry, expected in zip(expiries, cached, strict=True):
        european = Swaption(swap, EuropeanExercise(expiry))
        european.set_pricing_engine(engine)
        if not abs(european.npv() - expected) <= tolerance:
            failures.append(f"European {expiry}: {european.npv()} instead of {expected}")
    bermudan = Swaption(swap, BermudanExercise(expiries))
    bermudan.set_pricing_engine(engine)
    if not abs(bermudan.npv() - 0.0327776) <= tolerance:
        failures.append(f"Bermudan: {bermudan.npv()} instead of 0.0327776")
    assert not failures, "\n".join(failures)
