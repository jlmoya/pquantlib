"""Fair values, cached values, curves, dates and notifications of overnight-indexed swaps.

# C++ parity: test-suite/overnightindexedswap.cpp (v1.44.1).

Its other cases are in ``tests/instruments/test_overnight_indexed_swap_cpp.py``.
"""

from __future__ import annotations

import math

import pytest

from pquantlib.cashflows.coupon_pricer import set_coupon_pricer
from pquantlib.cashflows.overnight_indexed_coupon_pricer import ArithmeticAveragedOvernightIndexedCouponPricer
from pquantlib.cashflows.rate_averaging import RateAveraging
from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.indexes.ibor.aonia import Aonia
from pquantlib.indexes.ibor.estr import Estr
from pquantlib.indexes.ibor.euribor import Euribor3M
from pquantlib.indexes.ibor.fed_funds import FedFunds
from pquantlib.indexes.ibor.sofr import Sofr
from pquantlib.instruments.make_ois import MakeOIS
from pquantlib.instruments.overnight_indexed_swap import OvernightIndexedSwap
from pquantlib.instruments.swap import SwapType
from pquantlib.math.interpolations.backward_flat import BackwardFlat
from pquantlib.math.interpolations.log_interpolation import LogLinear, MonotonicLogCubic
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.pricingengines.swap.discounting_swap_engine import DiscountingSwapEngine
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.bootstrap_helper import PillarChoice
from pquantlib.termstructures.yield_.deposit_rate_helper import DepositRateHelper
from pquantlib.termstructures.yield_.ois_rate_helper import OISRateHelper
from pquantlib.termstructures.yield_.piecewise_yield_curve import PiecewiseYieldCurve
from pquantlib.termstructures.yield_.yield_traits import Discount, ForwardRate
from pquantlib.termstructures.yield_term_structure import YieldTermStructure
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.calendars.united_states import UnitedStates
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.frequency import Frequency
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import MakeSchedule
from pquantlib.time.time_unit import TimeUnit
from tests.cpp_suite.utilities import Flag, flat_rate

_D, _W, _M, _Y = TimeUnit.Days, TimeUnit.Weeks, TimeUnit.Months, TimeUnit.Years

# settlement days, length, unit, rate in percent
_DEPOSITS = [
    (0, 1, _D, 1.10),
    (1, 1, _D, 1.10),
    (2, 1, _W, 1.40),
    (2, 2, _W, 1.50),
    (2, 1, _M, 1.70),
    (2, 2, _M, 1.90),
    (2, 3, _M, 2.05),
    (2, 4, _M, 2.08),
    (2, 5, _M, 2.11),
    (2, 6, _M, 2.13),
]

_ESTR_SWAPS = [
    (2, 1, _W, 1.245),
    (2, 2, _W, 1.269),
    (2, 3, _W, 1.277),
    (2, 1, _M, 1.281),
    (2, 2, _M, 1.18),
    (2, 3, _M, 1.143),
    (2, 4, _M, 1.125),
    (2, 5, _M, 1.116),
    (2, 6, _M, 1.111),
    (2, 7, _M, 1.109),
    (2, 8, _M, 1.111),
    (2, 9, _M, 1.117),
    (2, 10, _M, 1.129),
    (2, 11, _M, 1.141),
    (2, 12, _M, 1.153),
    (2, 15, _M, 1.218),
    (2, 18, _M, 1.308),
    (2, 21, _M, 1.407),
    (2, 2, _Y, 1.510),
    (2, 3, _Y, 1.916),
    (2, 4, _Y, 2.254),
    (2, 5, _Y, 2.523),
    (2, 6, _Y, 2.746),
    (2, 7, _Y, 2.934),
    (2, 8, _Y, 3.092),
    (2, 9, _Y, 3.231),
    (2, 10, _Y, 3.380),
    (2, 11, _Y, 3.457),
    (2, 12, _Y, 3.544),
    (2, 15, _Y, 3.702),
    (2, 20, _Y, 3.703),
    (2, 25, _Y, 3.541),
    (2, 30, _Y, 3.369),
]

_LENGTHS = [Period(n, _Y) for n in (1, 2, 5, 10, 20)]
_SPREADS = [-0.001, -0.01, 0.0, 0.01, 0.001]


class _CommonVars:
    """# C++ parity: ``CommonVars``. The port has no relinkable handle: ``link_to`` makes the index on the new curve."""

    def __init__(self) -> None:
        self.nominal = 100.0
        self.settlement_days = 2
        self.today = Date.from_ymd(5, Month.February, 2009)
        ObservableSettings().evaluation_date = self.today
        self.link_to(flat_rate(0.05, Actual365Fixed(), self.today))
        self.calendar = self.estr_index.fixing_calendar()
        self.settlement = self.calendar.advance(
            self.today, self.settlement_days, _D, BusinessDayConvention.Following
        )

    def link_to(self, curve: YieldTermStructure) -> None:
        self.estr_term_structure = curve
        self.estr_index = Estr(curve)

    def make_swap(
        self,
        length: Period,
        fixed_rate: float,
        spread: float,
        telescopic_value_dates: bool,
        effective_date: Date | None = None,
        payment_lag: int = 0,
        averaging_method: RateAveraging = RateAveraging.Compound,
    ) -> OvernightIndexedSwap:
        return (
            MakeOIS(length, self.estr_index)
            .with_fixed_rate(fixed_rate)
            .with_effective_date(self.settlement if effective_date is None else effective_date)
            .with_overnight_leg_spread(spread)
            .with_nominal(self.nominal)
            .with_payment_lag(payment_lag)
            .with_discounting_term_structure(self.estr_term_structure)
            .with_telescopic_value_dates(telescopic_value_dates)
            .with_averaging_method(averaging_method)
            .build()
        )

    def make_swap_with_lookback(
        self,
        length: Period,
        fixed_rate: float,
        payment_lag: int,
        lookback_days: int,
        lockout_days: int,
        apply_observation_shift: bool,
        telescopic_value_dates: bool,
    ) -> OvernightIndexedSwap:
        return (
            MakeOIS(length, self.estr_index)
            .with_fixed_rate(fixed_rate)
            .with_effective_date(self.settlement)
            .with_nominal(self.nominal)
            .with_payment_lag(payment_lag)
            .with_discounting_term_structure(self.estr_term_structure)
            .with_lookback_days(lookback_days)
            .with_lockout_days(lockout_days)
            .with_observation_shift(apply_observation_shift)
            .with_telescopic_value_dates(telescopic_value_dates)
            .build()
        )


def _check_bootstrap(
    telescopic_value_dates: bool, averaging_method: RateAveraging, tolerance: float = 1.0e-8
) -> None:
    """# C++ parity: ``testBootstrap``."""
    v = _CommonVars()
    payment_lag = 2
    euribor3m = Euribor3M()
    estr = Estr()

    helpers: list[DepositRateHelper | OISRateHelper] = []
    for settlement_days, n, unit, rate in _DEPOSITS:
        term = Period(n, unit)
        helper = DepositRateHelper(
            SimpleQuote(0.01 * rate),
            term,
            settlement_days,
            euribor3m.fixing_calendar(),
            euribor3m.business_day_convention(),
            euribor3m.end_of_month(),
            euribor3m.day_counter(),
        )
        if term <= Period(2, _D):
            helpers.append(helper)
    helpers += [
        OISRateHelper(
            settlement_days,
            Period(n, unit),
            SimpleQuote(0.01 * rate),
            estr,
            None,
            telescopic_value_dates,
            payment_lag,
            BusinessDayConvention.Following,
            Frequency.Annual,
            None,
            Period(0, _D),
            SimpleQuote(0.0),
            PillarChoice.LastRelevantDate,
            None,
            averaging_method,
        )
        for settlement_days, n, unit, rate in _ESTR_SWAPS
    ]

    v.link_to(PiecewiseYieldCurve(Discount, v.today, helpers, Actual365Fixed(), interpolator=LogLinear()))

    errors: list[str] = []
    for _, n, unit, rate in _ESTR_SWAPS:
        term = Period(n, unit)
        # telescopic value dates (in bootstrap) against non telescopic value dates (swap here)
        swap = v.make_swap(term, 0.0, 0.0, False, None, payment_lag, averaging_method)
        calculated = swap.fair_rate()
        if abs(rate / 100 - calculated) > tolerance:
            errors.append(f"{term}: quoted {rate / 100}, calculated {calculated}")
    assert not errors, "\n".join(errors)


def test_fair_rate() -> None:
    v = _CommonVars()
    errors: list[str] = []
    for length in _LENGTHS:
        for spread in _SPREADS:
            swap = v.make_swap(length, 0.0, spread, False)
            swap2 = v.make_swap(length, 0.0, spread, True)
            if abs(swap.fair_rate() - swap2.fair_rate()) > 1.0e-10:
                errors.append(f"{length}, {spread}: fair rates {swap.fair_rate()} and {swap2.fair_rate()}")
            for telescopic in (False, True):
                swap = v.make_swap(length, swap.fair_rate(), spread, telescopic)
                if abs(swap.npv()) > 1.0e-10:
                    errors.append(f"{length}, {spread}, {telescopic}: value {swap.npv()} with the fair rate")
    assert not errors, "\n".join(errors)


def test_fair_spread() -> None:
    v = _CommonVars()
    errors: list[str] = []
    for length in _LENGTHS:
        for rate in (0.04, 0.05, 0.06, 0.07):
            fair_spread = v.make_swap(length, rate, 0.0, False).fair_spread()
            fair_spread2 = v.make_swap(length, rate, 0.0, True).fair_spread()
            if abs(fair_spread - fair_spread2) > 1.0e-10:
                errors.append(f"{length}, {rate}: fair spreads {fair_spread} and {fair_spread2}")
            for telescopic in (False, True):
                swap = v.make_swap(length, rate, fair_spread, telescopic)
                if abs(swap.npv()) > 1.0e-10:
                    errors.append(f"{length}, {rate}, {telescopic}: value {swap.npv()} with the fair spread")
    assert not errors, "\n".join(errors)


def test_cached_value() -> None:
    v = _CommonVars()
    v.settlement = v.calendar.advance(v.today, v.settlement_days, _D)
    flat = 0.05
    v.link_to(flat_rate(flat, Actual360(), v.settlement))
    fixed_rate = math.exp(flat) - 1
    length = Period(1, _Y)
    cached_npv = 0.001730450147
    for telescopic in (False, True):
        npv = v.make_swap(length, fixed_rate, 0.0, telescopic).npv()
        assert abs(npv - cached_npv) <= 1.0e-11, f"telescopic value dates: {telescopic}"


def test_base_bootstrap() -> None:
    _check_bootstrap(False, RateAveraging.Compound)


def test_bootstrap_with_arithmetic_average() -> None:
    _check_bootstrap(False, RateAveraging.Simple)


def test_bootstrap_with_telescopic_dates() -> None:
    _check_bootstrap(True, RateAveraging.Compound)


def test_bootstrap_with_telescopic_dates_and_arithmetic_average() -> None:
    # Given that we are using an approximation that omits the required convexity correction,
    # a lower tolerance is needed.
    _check_bootstrap(True, RateAveraging.Simple, 1.0e-5)


def test_bootstrap_with_custom_pricer() -> None:
    v = _CommonVars()
    payment_lag = 2
    averaging_method = RateAveraging.Simple
    pricer = ArithmeticAveragedOvernightIndexedCouponPricer(0.02, 0.15, True)
    estr = Estr()
    helpers = [
        OISRateHelper(
            settlement_days,
            Period(n, unit),
            SimpleQuote(0.01 * rate),
            estr,
            None,
            False,
            payment_lag,
            BusinessDayConvention.Following,
            Frequency.Annual,
            None,
            Period(0, _D),
            SimpleQuote(0.0),
            PillarChoice.LastRelevantDate,
            None,
            averaging_method,
            None,
            None,
            None,
            None,
            0,
            False,
            pricer,
        )
        for settlement_days, n, unit, rate in _ESTR_SWAPS
    ]
    v.link_to(PiecewiseYieldCurve(Discount, v.today, helpers, Actual365Fixed(), interpolator=LogLinear()))

    errors: list[str] = []
    for _, n, unit, rate in _ESTR_SWAPS:
        term = Period(n, unit)
        swap = v.make_swap(term, 0.0, 0.0, False, None, payment_lag, averaging_method)
        set_coupon_pricer(swap.overnight_leg(), pricer)
        calculated = swap.fair_rate()
        if abs(rate / 100 - calculated) > 1.0e-8:
            errors.append(f"{term}: quoted {rate / 100}, calculated {calculated}")
    assert not errors, "\n".join(errors)


def _check_bootstrap_with_lookback(
    lookback_days: int,
    lockout_days: int,
    apply_observation_shift: bool,
    telescopic_value_dates: bool,
    payment_lag: int,
) -> None:
    """# C++ parity: ``testBootstrapWithLookback``."""
    v = _CommonVars()
    estr = Estr()
    helpers = [
        OISRateHelper(
            settlement_days,
            Period(n, unit),
            SimpleQuote(0.01 * rate),
            estr,
            None,
            telescopic_value_dates,
            payment_lag,
            BusinessDayConvention.Following,
            Frequency.Annual,
            None,
            Period(0, _D),
            SimpleQuote(0.0),
            PillarChoice.LastRelevantDate,
            None,
            RateAveraging.Compound,
            None,
            None,
            None,
            lookback_days,
            lockout_days,
            apply_observation_shift,
        )
        for settlement_days, n, unit, rate in _ESTR_SWAPS
    ]
    v.link_to(
        PiecewiseYieldCurve(ForwardRate, v.today, helpers, Actual365Fixed(), interpolator=BackwardFlat())
    )

    errors: list[str] = []
    for _, n, unit, rate in _ESTR_SWAPS:
        term = Period(n, unit)
        swap = v.make_swap_with_lookback(
            term, 0.0, payment_lag, lookback_days, lockout_days, apply_observation_shift, telescopic_value_dates
        )
        calculated = swap.fair_rate()
        if abs(rate / 100 - calculated) > 1.0e-8:
            errors.append(f"{term}: quoted {rate / 100}, calculated {calculated}")
    assert not errors, "\n".join(errors)


def test_bootstrap_with_lookback_days() -> None:
    _check_bootstrap_with_lookback(2, 0, False, False, 2)
    with pytest.raises(LibraryException, match="Telescopic formula cannot be applied"):
        _check_bootstrap_with_lookback(2, 0, False, True, 2)


def test_bootstrap_with_lookback_days_and_shift() -> None:
    _check_bootstrap_with_lookback(2, 0, True, False, 2)
    _check_bootstrap_with_lookback(2, 0, True, True, 2)


def test_bootstrap_with_lockout_days() -> None:
    _check_bootstrap_with_lookback(2, 2, False, False, 0)
    with pytest.raises(LibraryException, match="Telescopic formula cannot be applied"):
        _check_bootstrap_with_lookback(2, 2, False, True, 0)


def test_bootstrap_with_lockout_days_and_shift() -> None:
    _check_bootstrap_with_lookback(2, 2, True, False, 0)
    _check_bootstrap_with_lookback(2, 2, True, True, 0)


def test_seasoned_swaps() -> None:
    v = _CommonVars()
    for day, fixing in ((2, 0.0010), (3, 0.0011), (4, 0.0012), (5, 0.0013)):
        v.estr_index.add_fixing(Date.from_ymd(day, Month.February, 2009), fixing)
    effective_date = Date.from_ymd(2, Month.February, 2009)
    errors: list[str] = []
    for length in _LENGTHS:
        for spread in _SPREADS:
            npv = v.make_swap(length, 0.0, spread, False, effective_date).npv()
            npv2 = v.make_swap(length, 0.0, spread, True, effective_date).npv()
            if abs(npv - npv2) > 1.0e-10:
                errors.append(f"{length}, {spread}: {npv} without telescopic value dates, {npv2} with them")
    assert not errors, "\n".join(errors)


def test_bootstrap_regression() -> None:
    """The regression of 1.16."""
    data = [
        (0, 1, _D, 0.0066),
        (2, 1, _W, 0.006445),
        (2, 2, _W, 0.006455),
        (2, 3, _W, 0.00645),
        (2, 1, _M, 0.00675),
        (2, 2, _M, 0.007),
        (2, 3, _M, 0.00724),
        (2, 4, _M, 0.007533),
        (2, 5, _M, 0.00785),
        (2, 6, _M, 0.00814),
        (2, 9, _M, 0.00889),
        (2, 1, _Y, 0.00967),
        (2, 2, _Y, 0.01221),
        (2, 3, _Y, 0.01413),
        (2, 4, _Y, 0.01555),
        (2, 5, _Y, 0.01672),
        (2, 10, _Y, 0.02005),
        (2, 12, _Y, 0.0208),
        (2, 15, _Y, 0.02152),
        (2, 20, _Y, 0.02215),
        (2, 25, _Y, 0.02233),
        (2, 30, _Y, 0.02234),
        (2, 40, _Y, 0.02233),
    ]
    ObservableSettings().evaluation_date = Date.from_ymd(21, Month.February, 2017)
    index = FedFunds()
    _, n, unit, rate = data[0]
    helpers: list[DepositRateHelper | OISRateHelper] = [
        DepositRateHelper(
            rate,
            Period(n, unit),
            index.fixing_days(),
            index.fixing_calendar(),
            index.business_day_convention(),
            index.end_of_month(),
            index.day_counter(),
        )
    ]
    helpers += [
        OISRateHelper(
            settlement_days,
            Period(n, unit),
            SimpleQuote(rate),
            index,
            None,
            False,
            2,
            BusinessDayConvention.Following,
            Frequency.Annual,
            None,
            Period(0, _D),
            0.0,
            # this bootstrap fails with the default LastRelevantDate choice
            PillarChoice.MaturityDate,
        )
        for settlement_days, n, unit, rate in data[1:]
    ]
    curve = PiecewiseYieldCurve(
        Discount,
        None,
        helpers,
        Actual365Fixed(),
        UnitedStates(UnitedStates.Market.GovernmentBond),
        MonotonicLogCubic(),
        settlement_days=0,
    )
    curve.discount(1.0)


def test_131_bootstrap_regression() -> None:
    """The regression of 1.31."""
    ObservableSettings().evaluation_date = Date.from_ymd(11, Month.December, 2012)
    estr = Estr()
    helpers = [
        OISRateHelper(2, Period(1, _W), SimpleQuote(0.070 / 100), estr),
        OISRateHelper.from_dates(
            Date.from_ymd(16, Month.January, 2013),
            Date.from_ymd(13, Month.February, 2013),
            SimpleQuote(0.046 / 100),
            estr,
        ),
    ]
    curve = PiecewiseYieldCurve(
        ForwardRate, None, helpers, Actual365Fixed(), TARGET(), BackwardFlat(), settlement_days=0
    )
    curve.nodes()


def test_bootstrap_with_different_calendars() -> None:
    """The maturity of the swap is not a fixing day of the index."""
    today = Date.from_ymd(10, Month.April, 2025)
    ObservableSettings().evaluation_date = today
    index = Sofr()
    calendar = UnitedStates(UnitedStates.Market.FederalReserve)
    helpers = [
        OISRateHelper(
            2,
            Period(n, _Y),
            SimpleQuote(rate),
            index,
            None,
            False,
            0,
            BusinessDayConvention.Following,
            Frequency.Annual,
            calendar,
            Period(0, _D),
            0.0,
            PillarChoice.LastRelevantDate,
            None,
            RateAveraging.Compound,
            None,
            None,
            calendar,
            None,
            0,
            False,
            None,
            DateGeneration.Backward,
            calendar,
        )
        for n, rate in ((1, 0.037755), (2, 0.034115), (3, 0.033417))
    ]
    # Good Friday; holiday for SOFR but not for Federal Reserve
    assert helpers[-1].maturity_date() == Date.from_ymd(14, Month.April, 2028)
    # end of last fixing
    assert helpers[-1].latest_relevant_date() == Date.from_ymd(17, Month.April, 2028)

    PiecewiseYieldCurve(ForwardRate, today, helpers, Actual365Fixed(), interpolator=BackwardFlat()).nodes()


def test_constructors_and_nominals() -> None:
    v = _CommonVars()
    spot = v.calendar.advance(v.today, 2, _D)
    nominal = 100000.0

    make_schedule = (
        MakeSchedule().from_date(spot).to(v.calendar.advance(spot, 2, _Y)).with_calendar(v.calendar)
    )
    schedule = make_schedule.with_frequency(Frequency.Annual).build()
    overnight_schedule = make_schedule.with_frequency(Frequency.Semiannual).build()

    # constant notional, same schedule
    ois_1 = OvernightIndexedSwap(SwapType.Payer, nominal, schedule, 0.03, Actual360(), v.estr_index)
    assert ois_1.fixed_schedule().tenor == Period(1, _Y)
    assert ois_1.overnight_schedule().tenor == Period(1, _Y)
    assert ois_1.payment_frequency() == Frequency.Annual
    assert ois_1.nominal() == nominal
    assert ois_1.nominals() == [nominal]
    assert ois_1.fixed_nominals() == [nominal]
    assert ois_1.overnight_nominals() == [nominal]

    # amortizing notionals, same schedule
    ois_2 = OvernightIndexedSwap(
        SwapType.Payer, [nominal, nominal / 2], schedule, 0.03, Actual360(), v.estr_index
    )
    assert ois_2.fixed_schedule().tenor == Period(1, _Y)
    assert ois_2.overnight_schedule().tenor == Period(1, _Y)
    assert ois_2.payment_frequency() == Frequency.Annual
    with pytest.raises(LibraryException, match="nominal is not constant"):
        ois_2.nominal()
    assert ois_2.nominals() == [nominal, nominal / 2]
    assert ois_2.fixed_nominals() == [nominal, nominal / 2]
    assert ois_2.overnight_nominals() == [nominal, nominal / 2]

    # constant notional, different schedules
    ois_3 = OvernightIndexedSwap(
        SwapType.Payer,
        nominal,
        schedule,
        0.03,
        Actual360(),
        v.estr_index,
        overnight_schedule=overnight_schedule,
    )
    assert ois_3.fixed_schedule().tenor == Period(1, _Y)
    assert ois_3.overnight_schedule().tenor == Period(6, _M)
    assert ois_3.payment_frequency() == Frequency.Semiannual
    assert ois_3.nominal() == nominal
    assert ois_3.nominals() == [nominal]
    assert ois_3.fixed_nominals() == [nominal]
    assert ois_3.overnight_nominals() == [nominal]

    # amortizing notionals, different schedules
    ois_4 = OvernightIndexedSwap(
        SwapType.Payer,
        [nominal, nominal / 2],
        schedule,
        0.03,
        Actual360(),
        v.estr_index,
        overnight_nominals=[nominal, nominal, nominal / 2, nominal / 2],
        overnight_schedule=overnight_schedule,
    )
    assert ois_4.fixed_schedule().tenor == Period(1, _Y)
    assert ois_4.overnight_schedule().tenor == Period(6, _M)
    assert ois_4.payment_frequency() == Frequency.Semiannual
    with pytest.raises(LibraryException, match="nominal is not constant"):
        ois_4.nominal()
    with pytest.raises(LibraryException, match="different nominals"):
        ois_4.nominals()
    assert ois_4.fixed_nominals() == [nominal, nominal / 2]
    assert ois_4.overnight_nominals() == [nominal, nominal, nominal / 2, nominal / 2]


def test_notifications() -> None:
    v = _CommonVars()
    spot = v.calendar.advance(v.today, 2, _D)
    schedule = (
        MakeSchedule()
        .from_date(spot)
        .to(v.calendar.advance(spot, 2, _Y))
        .with_calendar(v.calendar)
        .with_frequency(Frequency.Annual)
        .build()
    )
    # C++ links the forecast handle to another curve; here the curve itself moves.
    forecast_rate = SimpleQuote(0.02)
    index = Estr(flat_rate(forecast_rate, Actual360()))
    ois = OvernightIndexedSwap(SwapType.Payer, 100000.0, schedule, 0.03, Actual360(), index)
    ois.set_pricing_engine(DiscountingSwapEngine(flat_rate(0.02, Actual360())))
    ois.npv()

    flag = Flag()
    ois.register_with(flag)
    flag.lower()

    forecast_rate.set_value(0.03)
    assert flag.is_up(), "OIS was not notified of curve change"


def test_make_ois_end_of_month_regression_2453() -> None:
    """https://github.com/lballabio/QuantLib/issues/2453

    Before the fix, the swap rolled backwards from 18 December 2028 instead of 17 December 2028 and had a front stub.
    """
    ObservableSettings().evaluation_date = Date.from_ymd(16, Month.December, 2025)
    aonia = Aonia(flat_rate(0.03, Actual365Fixed()))
    swap = MakeOIS(Period(3, _Y), aonia).with_settlement_days(1).with_end_of_month(True).build()
    assert swap.overnight_schedule()[0] == Date.from_ymd(17, Month.December, 2025)
    assert swap.overnight_schedule()[1] == Date.from_ymd(17, Month.December, 2026)
