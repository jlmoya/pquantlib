"""What the rate helpers listen to, against C++.

The curve under construction must not notify them, because the curve would then start again. It does not notify their
swaps, futures and bonds either, which keep their value until the helper is asked for its quote. Reference:
``migration-harness/cpp/probes/java/termstructures/yield/rate_helper_notifications_probe.cpp``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, cast

import pytest

from pquantlib.cashflows.stub_ibor_coupon import StubIndexSelection
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.thirty_360 import Convention, Thirty360
from pquantlib.experimental.termstructures.basis_swap_rate_helpers import (
    IborIborBasisSwapRateHelper,
    OvernightIborBasisSwapRateHelper,
    OvernightOvernightBasisSwapRateHelper,
)
from pquantlib.experimental.termstructures.cross_currency_rate_helpers import (
    ConstNotionalCrossCurrencyBasisSwapRateHelper,
    ConstNotionalCrossCurrencySwapRateHelper,
    MtMCrossCurrencyBasisSwapRateHelper,
)
from pquantlib.experimental.termstructures.overnight_indexed_funding_rate_helper import (
    OvernightIndexedFundingRateHelper,
)
from pquantlib.indexes.bma_index import BMAIndex
from pquantlib.indexes.ibor.eonia import Eonia
from pquantlib.indexes.ibor.estr import Estr
from pquantlib.indexes.ibor.euribor import Euribor
from pquantlib.indexes.ibor.usd_libor import USDLibor
from pquantlib.indexes.index import Index
from pquantlib.indexes.swap.euribor_swap_isda_fix_a import EuriborSwapIsdaFixA
from pquantlib.instruments.instrument import Instrument
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.bootstrap_helper import BootstrapHelper, PillarChoice
from pquantlib.termstructures.relinkable_yield_term_structure import RelinkableYieldTermStructure
from pquantlib.termstructures.yield_.bma_swap_rate_helper import BMASwapRateHelper
from pquantlib.termstructures.yield_.bond_helper import BondHelper, FixedRateBondHelper
from pquantlib.termstructures.yield_.deposit_rate_helper import DepositRateHelper
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.termstructures.yield_.fra_rate_helper import FraRateHelper
from pquantlib.termstructures.yield_.futures_rate_helper import FuturesRateHelper
from pquantlib.termstructures.yield_.fx_swap_rate_helper import FxSwapRateHelper
from pquantlib.termstructures.yield_.multiple_resets_swap_rate_helper import MultipleResetsSwapRateHelper
from pquantlib.termstructures.yield_.ois_rate_helper import OISRateHelper
from pquantlib.termstructures.yield_.overnight_index_future_rate_helper import OvernightIndexFutureRateHelper
from pquantlib.termstructures.yield_.swap_rate_helper import SwapRateHelper
from pquantlib.testing.reference_reader import load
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
from tests.outcomes import check

_REFERENCE: dict[str, dict[str, Any]] = {
    c["name"]: c["expected"] for c in load("java/termstructures/yield/rate/helper/notifications")["cases"]
}
_INSTRUMENT = "instrument of "
_RELINK = "relink "
_RELINKS = {k.removeprefix(_RELINK): v for k, v in _REFERENCE.items() if k.startswith(_RELINK)}
_CASES: dict[str, dict[str, bool]] = {
    k: v for k, v in _REFERENCE.items() if not k.startswith((_INSTRUMENT, _RELINK))
}
_INSTRUMENTS = {k.removeprefix(_INSTRUMENT): v for k, v in _REFERENCE.items() if k.startswith(_INSTRUMENT)}
_TODAY = Date.from_ymd(16, Month.September, 2015)
_FIXING_DATE = Date.from_ymd(9, Month.September, 2015)
_START, _END = Date.from_ymd(18, Month.September, 2015), Date.from_ymd(18, Month.September, 2020)
_DECEMBER, _MARCH = Date.from_ymd(16, Month.December, 2015), Date.from_ymd(16, Month.March, 2016)
_FIVE_YEARS, _THREE_MONTHS, _NOW = Period(5, TimeUnit.Years), Period(3, TimeUnit.Months), Period(0, TimeUnit.Days)
_SIX_MONTHS = Period(6, TimeUnit.Months)
_ONE_MONTH = Period(1, TimeUnit.Months)
_FOLLOWING, _UNADJUSTED = BusinessDayConvention.Following, BusinessDayConvention.Unadjusted


class _Curve:
    def __init__(self) -> None:
        self.rate = SimpleQuote(0.02)
        self.curve = FlatForward(_TODAY, self.rate, Actual365Fixed())


class _Market:
    def __init__(self) -> None:
        self.first, self.second = SimpleQuote(0.02), SimpleQuote(0.001)
        self.forwarding, self.other_forwarding, self.discount = _Curve(), _Curve(), _Curve()

    def helper(self, name: str, handle: RelinkableYieldTermStructure | None = None) -> BootstrapHelper[Any]:
        quote, other, discount = self.first, self.second, handle if handle is not None else self.discount.curve
        target, thirty360 = TARGET(), Thirty360(Convention.BondBasis)
        euribor6 = Euribor(_SIX_MONTHS, self.forwarding.curve)
        euribor3 = Euribor(_THREE_MONTHS, self.other_forwarding.curve)
        libor = USDLibor(_THREE_MONTHS, self.other_forwarding.curve)
        estr = Estr(self.forwarding.curve)
        helpers: dict[str, Callable[[], BootstrapHelper[Any]]] = {
            "deposit": lambda: DepositRateHelper(quote, ibor_index=euribor6),
            "fra": lambda: FraRateHelper(quote, period_to_start=_THREE_MONTHS, ibor_index=euribor6),
            "futures": lambda: FuturesRateHelper(quote, _DECEMBER, ibor_index=euribor3, convexity_adjustment=other),
            "swap": lambda: SwapRateHelper(
                quote, _FIVE_YEARS, target, Frequency.Annual, _UNADJUSTED, thirty360, euribor6, spread=other,
                discount_curve=discount,
            ),
            "swap_without_discount": lambda: SwapRateHelper(
                quote, _FIVE_YEARS, target, Frequency.Annual, _UNADJUSTED, thirty360, euribor6
            ),
            "swap_dates": lambda: SwapRateHelper(
                quote, None, target, Frequency.Annual, _UNADJUSTED, thirty360, euribor6, spread=other,
                discount_curve=discount, start_date=_START, end_date=_END,
            ),
            "swap_index": lambda: SwapRateHelper(
                quote, swap_index=EuriborSwapIsdaFixA(_FIVE_YEARS, self.forwarding.curve), spread=other,
                discount_curve=discount,
            ),
            "ois": lambda: OISRateHelper(2, _FIVE_YEARS, quote, estr, discount, overnight_spread=other),
            "ois_dates": lambda: OISRateHelper.from_dates(
                _START, _END, quote, estr, discount, overnight_spread=other, pillar=PillarChoice.LastRelevantDate
            ),
            "multiple_resets": lambda: MultipleResetsSwapRateHelper(2, _FIVE_YEARS, quote, euribor3, 2, discount),
            "overnight_future": lambda: OvernightIndexFutureRateHelper(quote, _DECEMBER, _MARCH, estr, other),
            "bma_swap": lambda: BMASwapRateHelper(
                quote, _FIVE_YEARS, 1, UnitedStates(UnitedStates.Market.Settlement), _THREE_MONTHS, _FOLLOWING,
                Actual365Fixed(), BMAIndex(self.forwarding.curve), libor,
            ),
            "fx_swap": lambda: FxSwapRateHelper(
                quote, other, Period(1, TimeUnit.Years), 2, target, _FOLLOWING, False, True, discount
            ),
            "ibor_ibor_base": lambda: IborIborBasisSwapRateHelper(
                quote, _FIVE_YEARS, 2, target, _FOLLOWING, False, euribor3, euribor6, discount, True
            ),
            "ibor_ibor_other": lambda: IborIborBasisSwapRateHelper(
                quote, _FIVE_YEARS, 2, target, _FOLLOWING, False, euribor3, euribor6, discount, False
            ),
            "overnight_ibor": lambda: OvernightIborBasisSwapRateHelper(
                quote, _FIVE_YEARS, 2, target, _FOLLOWING, False, estr, euribor3, discount
            ),
            "overnight_overnight": lambda: OvernightOvernightBasisSwapRateHelper(
                quote, _FIVE_YEARS, 2, target, _FOLLOWING, False, Eonia(self.other_forwarding.curve), estr, discount
            ),
            "overnight_ibor_base": lambda: OvernightIborBasisSwapRateHelper(
                quote, _FIVE_YEARS, 2, target, _FOLLOWING, False, estr, euribor3, None, True
            ),
            "overnight_overnight_base": lambda: OvernightOvernightBasisSwapRateHelper(
                quote, _FIVE_YEARS, 2, target, _FOLLOWING, False, Eonia(self.other_forwarding.curve), estr, None, True
            ),
            "bond": self._bond,
            "ibor_ibor_stub": lambda: self._ibor_ibor_stub(discount),
            "funding": lambda: OvernightIndexedFundingRateHelper(
                quote, _FIVE_YEARS, 2, target, _FOLLOWING, False, estr, _THREE_MONTHS, Actual365Fixed()
            ),
            "funding_dates": lambda: OvernightIndexedFundingRateHelper.from_dates(
                quote, _START, _END, target, _FOLLOWING, False, estr, _THREE_MONTHS, Actual365Fixed()
            ),
            "xccy_basis": lambda: ConstNotionalCrossCurrencyBasisSwapRateHelper(
                quote, _FIVE_YEARS, 2, target, _FOLLOWING, False, euribor3, libor, discount, True, True
            ),
            "xccy_mtm_basis": lambda: MtMCrossCurrencyBasisSwapRateHelper(
                quote, _FIVE_YEARS, 2, target, _FOLLOWING, False, euribor3, libor, discount, True, True, True
            ),
            "xccy_swap": lambda: ConstNotionalCrossCurrencySwapRateHelper(
                quote, _FIVE_YEARS, 2, target, _FOLLOWING, False, Frequency.Annual, thirty360, libor, discount, True
            ),
        }
        return helpers[name]()

    def _bond(self) -> BootstrapHelper[Any]:
        schedule = (
            MakeSchedule().from_date(_START).to(_END).with_frequency(Frequency.Annual).with_calendar(TARGET()).build()
        )
        return FixedRateBondHelper(self.first, 2, 100.0, schedule, [0.03], Thirty360(Convention.BondBasis))

    def _ibor_ibor_stub(self, discount: FlatForward | RelinkableYieldTermStructure) -> BootstrapHelper[Any]:
        """Only a candidate for the stubs has the forwarding curve and the new fixing."""
        euribor6 = Euribor(_SIX_MONTHS, self.other_forwarding.curve)
        stubs = StubIndexSelection(
            StubIndexSelection.Convention.ClosestIndex, [Euribor(_ONE_MONTH, self.forwarding.curve), euribor6]
        )
        return IborIborBasisSwapRateHelper(
            self.first, _FIVE_YEARS, 2, TARGET(), _FOLLOWING, False, Euribor(_THREE_MONTHS), euribor6,
            discount, True, True, DateGeneration.Backward, 0, None, stubs,
        )  # fmt: skip


def _index(name: str) -> Index:
    """The index that gets a new fixing."""
    if name in ("futures", "multiple_resets", "overnight_ibor", "xccy_basis", "xccy_mtm_basis"):
        return Euribor(_THREE_MONTHS)
    if name in ("ois", "ois_dates", "overnight_future", "overnight_overnight", "funding", "funding_dates"):
        return Estr()
    if name == "ibor_ibor_stub":
        return Euribor(_ONE_MONTH)
    if name == "bma_swap":
        return BMAIndex()
    return USDLibor(_THREE_MONTHS) if name == "xccy_swap" else Euribor(_SIX_MONTHS)


class _Flag:
    up = False

    def update(self) -> None:
        self.up = True


def _move(quote: SimpleQuote) -> Callable[[], object]:
    return lambda: quote.set_value(quote.value() * 1.01)


def _next_day() -> None:
    ObservableSettings().evaluation_date = _TODAY + 1


def _changes(name: str, market: _Market) -> dict[str, Callable[[], object]]:
    """What can happen besides a move of the curve under construction."""
    return {
        "quote": _move(market.first),
        "second_quote": _move(market.second),
        "forwarding": _move(market.forwarding.rate),
        "other_forwarding": _move(market.other_forwarding.rate),
        "discount": _move(market.discount.rate),
        "fixing": lambda: _index(name).add_fixing(_FIXING_DATE, 0.02),
        "evaluation_date": _next_day,
    }


@pytest.mark.parametrize("name", list(_CASES))
def test_notifications(name: str) -> None:
    settings = ObservableSettings()
    settings.evaluation_date = _TODAY
    market = _Market()
    helper = market.helper(name)
    flag = _Flag()
    helper.register_with(flag)
    curve, another = _Curve(), _Curve()

    events: dict[str, Callable[[], object]] = {
        "curve": lambda: helper.set_term_structure(curve.curve),
        "another_curve": lambda: helper.set_term_structure(another.curve),
        "curve_moves": _move(another.rate),
        **_changes(name, market),
    }
    notified: dict[str, bool] = {}
    for event, happens in events.items():
        if event in _CASES[name]:
            flag.up = False
            happens()
            notified[event] = flag.up
    assert notified == _CASES[name]


def _instrument_of(helper: BootstrapHelper[Any]) -> Instrument:
    if isinstance(helper, OvernightIndexFutureRateHelper):
        return helper.future()
    if isinstance(helper, BondHelper):
        return helper.bond()
    return cast("Instrument", cast("Any", helper).swap())


@pytest.mark.parametrize("name", list(_INSTRUMENTS))
def test_notifications_of_the_instrument(name: str) -> None:
    expected = _INSTRUMENTS[name]
    ObservableSettings().evaluation_date = _TODAY
    USDLibor(_THREE_MONTHS).add_fixing(_TODAY - 1, 0.02)  # for the swap that starts tomorrow
    market = _Market()
    helper = market.helper(name)
    curve = _Curve()
    helper.set_term_structure(curve.curve)
    instrument = _instrument_of(helper)
    flag = _Flag()
    instrument.register_with(flag)
    values: dict[str, float] = {}

    def the_curve_moves() -> None:
        values["npv"] = instrument.npv()
        _move(curve.rate)()
        values["npv_when_the_curve_has_moved"] = instrument.npv()

    def notified(change: Callable[[], object]) -> bool:
        """An instrument passes on what it hears only after it was calculated."""
        helper.implied_quote()
        instrument.npv()
        flag.up = False
        change()
        return flag.up

    events = {"curve_moves": notified(the_curve_moves)}
    helper.implied_quote()
    values["npv_after_implied_quote"] = instrument.npv()
    events |= {
        event: notified(change) for event, change in _changes(name, market).items() if event in expected["notified"]
    }
    assert events == expected["notified"]
    check(values, expected["values"], name)


class _Counter:
    count = 0

    def update(self) -> None:
        self.count += 1


@pytest.mark.parametrize("name", _RELINKS)
def test_relink_retained_instrument(name: str) -> None:
    settings = ObservableSettings()
    settings.evaluation_date = _TODAY
    libor = USDLibor(_THREE_MONTHS)
    libor.add_fixing(_TODAY - 1, 0.02)
    libor.add_fixing(_TODAY, 0.02)
    BMAIndex().add_fixing(_TODAY, 0.015)
    Euribor(_THREE_MONTHS).add_fixing(_TODAY, 0.02)
    Euribor(_SIX_MONTHS).add_fixing(_TODAY, 0.02)
    market = _Market()
    first, second = _Curve(), _Curve()
    second.rate.set_value(0.035)
    discount = RelinkableYieldTermStructure(market.discount.curve)
    helper = market.helper(name, discount)
    original = _instrument_of(helper)
    of_helper, of_original = _Counter(), _Counter()
    helper.register_with(of_helper)
    original.register_with(of_original)

    def step(event: str, change: Callable[[], object]) -> None:
        expected = _RELINKS[name][event]
        previous = _instrument_of(helper)
        before = settings.observers()
        of_helper.count = of_original.count = 0
        change()
        current = _instrument_of(helper)
        assert (current is previous) == expected["same"], event
        assert (current is original) == expected["original"], event
        assert of_helper.count == expected["helper_updates"], event
        assert of_original.count == expected["original_updates"], event
        if current is previous:
            assert len(settings.observers()) - len(before) == expected["date_observers_added"], event
        assert first.curve.observers() == []
        assert second.curve.observers() == ([discount] if discount.current_link() is second.curve else [])
        # The index can be detached from the link. In that case the cached
        # price survives the relink until the helper forces a recalculation.
        check(current.npv(), expected["before_quote"], event)
        check(helper.implied_quote(), expected["implied_quote"], event)
        check(current.npv(), expected["after_quote"], event)
        original.deep_update()
        check(original.npv(), expected["original_npv"], event)

    def link_first() -> None:
        helper.set_term_structure(first.curve)

    step("first", link_first)
    step("again", link_first)
    step("second", lambda: helper.set_term_structure(second.curve))
    step("rate", lambda: second.rate.set_value(0.04))
    step("date", _next_day)
    step("back", link_first)
    step("repeat", link_first)
    step("discount", lambda: discount.link_to(second.curve))
    step("refresh", link_first)
