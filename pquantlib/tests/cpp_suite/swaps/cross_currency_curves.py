"""The discount factors of the C++ tests for cross-currency swaps with constant notionals.

# C++ parity: the functions ``USDDiscountCurve()`` etc., which are the same in
# test-suite/constnotionalcrosscurrencyswap.cpp, constnotionalcrosscurrencybasisswap.cpp and
# constnotionalcrosscurrencyfixedvsfloatingswap.cpp (v1.44.1). The curves for GBP have the numbers of USD.
"""

from __future__ import annotations

from collections.abc import Sequence

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.termstructures.yield_.interpolated_discount_curve import InterpolatedDiscountCurve
from pquantlib.time.date import Date
from pquantlib.time.month import Month

_Rows = Sequence[tuple[int, int, int, float]]

_CHF_DISCOUNTS: _Rows = [
    (2018, 9, 11, 1.0),
    (2018, 9, 14, 0.99998),
    (2018, 9, 20, 0.99975),
    (2018, 9, 27, 0.99945),
    (2018, 10, 4, 0.99910),
    (2018, 10, 15, 0.99855),
    (2018, 11, 13, 0.99700),
    (2018, 12, 13, 0.99540),
    (2019, 1, 14, 0.99360),
    (2019, 2, 13, 0.99190),
    (2019, 3, 13, 0.99030),
    (2019, 6, 13, 0.98430),
    (2019, 9, 13, 0.97800),
    (2020, 3, 13, 0.96500),
    (2020, 9, 14, 0.95200),
    (2021, 9, 13, 0.92700),
    (2022, 9, 13, 0.90300),
    (2023, 9, 13, 0.88000),
    (2025, 9, 15, 0.83600),
    (2028, 9, 13, 0.77300),
    (2030, 9, 13, 0.73400),
    (2033, 9, 13, 0.67800),
    (2038, 9, 13, 0.59600),
    (2043, 9, 14, 0.52800),
    (2048, 9, 14, 0.46800),
    (2058, 9, 13, 0.36700),
    (2068, 9, 13, 0.29700),
]

_USD_DISCOUNTS: _Rows = [
    (2018, 9, 11, 1.0),
    (2018, 9, 14, 0.99994666951096),
    (2018, 9, 20, 0.999627719221066),
    (2018, 9, 27, 0.999254084816959),
    (2018, 10, 4, 0.998837020905631),
    (2018, 10, 15, 0.998176132423265),
    (2018, 11, 13, 0.99644587210048),
    (2018, 12, 13, 0.994644668243218),
    (2019, 1, 14, 0.992596634984033),
    (2019, 2, 13, 0.990636503861861),
    (2019, 3, 13, 0.988809127958345),
    (2019, 6, 13, 0.982417991680868),
    (2019, 9, 13, 0.975723193871552),
    (2020, 3, 13, 0.96219213956104),
    (2020, 9, 14, 0.948588232418325),
    (2021, 9, 13, 0.92279636773464),
    (2022, 9, 13, 0.898345201557914),
    (2023, 9, 13, 0.874715322269088),
    (2025, 9, 15, 0.828658611114833),
    (2028, 9, 13, 0.763030152740947),
    (2030, 9, 13, 0.722238847877756),
    (2033, 9, 13, 0.664460629674362),
    (2038, 9, 13, 0.580288693473926),
    (2043, 9, 14, 0.510857007600479),
    (2048, 9, 14, 0.44941525649436),
    (2058, 9, 13, 0.352389176933952),
    (2068, 9, 13, 0.28183300653329),
]

_USD_PROJECTION: _Rows = [
    (2018, 9, 11, 1.0),
    (2018, 12, 13, 0.994134145990132),
    (2018, 12, 19, 0.993695776146116),
    (2019, 3, 20, 0.987047992958673),
    (2019, 6, 19, 0.980016364694049),
    (2019, 9, 18, 0.972708376777628),
    (2019, 12, 18, 0.965277162951128),
    (2020, 3, 18, 0.957799302363697),
    (2020, 9, 14, 0.943264331984248),
    (2021, 9, 13, 0.914816470778467),
    (2022, 9, 13, 0.88764714641623),
    (2023, 9, 13, 0.861475671008934),
    (2024, 9, 13, 0.835944798717806),
    (2025, 9, 15, 0.810833947617338),
    (2026, 9, 14, 0.78631849267276),
    (2027, 9, 13, 0.762267648509673),
    (2028, 9, 13, 0.738613627359076),
    (2029, 9, 13, 0.715502378943932),
    (2030, 9, 13, 0.693380472578176),
    (2033, 9, 13, 0.631097994110912),
    (2038, 9, 13, 0.540797634630251),
    (2043, 9, 14, 0.465599237331079),
    (2048, 9, 14, 0.402119473746341),
    (2058, 9, 13, 0.303129773289934),
    (2068, 9, 13, 0.23210070222569),
]

_TRY_DISCOUNTS: _Rows = [
    (2018, 9, 11, 1.0),
    (2018, 10, 15, 0.979316826759248),
    (2018, 11, 13, 0.959997676372812),
    (2018, 12, 13, 0.939987819768341),
    (2019, 1, 14, 0.917879348095857),
    (2019, 2, 13, 0.897309447005875),
    (2019, 3, 13, 0.878377243062539),
    (2019, 9, 13, 0.76374502801031),
    (2020, 9, 14, 0.595566112318217),
    (2021, 9, 13, 0.483132147134316),
    (2022, 9, 13, 0.402466076327945),
    (2023, 9, 13, 0.345531820837392),
    (2024, 9, 13, 0.298070398810781),
    (2025, 9, 13, 0.264039803303106),
    (2026, 9, 13, 0.237813130821584),
    (2027, 9, 13, 0.216456097559999),
    (2028, 9, 13, 0.200289181912326),
    (2033, 9, 13, 0.122659501286113),
]


def _curve(rows: _Rows) -> InterpolatedDiscountCurve:
    dates = [Date.from_ymd(day, Month(month), year) for year, month, day, _ in rows]
    return InterpolatedDiscountCurve(dates, [discount for *_, discount in rows], Actual365Fixed())


def chf_discount_curve() -> InterpolatedDiscountCurve:
    return _curve(_CHF_DISCOUNTS)


def usd_discount_curve() -> InterpolatedDiscountCurve:
    return _curve(_USD_DISCOUNTS)


def usd_projection_curve() -> InterpolatedDiscountCurve:
    return _curve(_USD_PROJECTION)


def gbp_discount_curve() -> InterpolatedDiscountCurve:
    return _curve(_USD_DISCOUNTS)


def gbp_projection_curve() -> InterpolatedDiscountCurve:
    return _curve(_USD_PROJECTION)


def try_discount_curve() -> InterpolatedDiscountCurve:
    return _curve(_TRY_DISCOUNTS)
