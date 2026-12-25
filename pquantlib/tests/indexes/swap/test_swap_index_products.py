"""The underlying swap of a swap index, its swaptions and its CMS coupons, for vanilla and overnight indexes.

C++ probe: migration-harness/cpp/probes/v143_inst_swapindexproducts/probe.cpp.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, cast

import pytest

from pquantlib.cashflows.cms_coupon import CmsCoupon
from pquantlib.cashflows.linear_tsr_pricer import LinearTsrPricer
from pquantlib.cashflows.rate_averaging import RateAveraging
from pquantlib.currencies.europe import EURCurrency
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.thirty_360 import Convention, Thirty360
from pquantlib.exceptions import LibraryException
from pquantlib.indexes.ibor.estr import Estr
from pquantlib.indexes.ibor.euribor import Euribor
from pquantlib.indexes.ibor.sofr import Sofr
from pquantlib.indexes.overnight_index import OvernightIndex
from pquantlib.indexes.overnight_indexed_swap_index import OvernightIndexedSwapIndex
from pquantlib.indexes.swap.euribor_swap_isda_fix_a import EuriborSwapIsdaFixA
from pquantlib.indexes.swap.usd_libor_swap_isda_fix_am import UsdLiborSwapIsdaFixAm
from pquantlib.indexes.swap_index import SwapIndex
from pquantlib.instruments.fixed_vs_floating_swap import FixedVsFloatingSwap
from pquantlib.instruments.make_swaption import MakeSwaption
from pquantlib.instruments.overnight_indexed_swap import OvernightIndexedSwap
from pquantlib.instruments.swap import SwapType
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.pricingengines.swaption.black_swaption_engine import BlackSwaptionEngine
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.swaption.swaption_constant_vol import ConstantSwaptionVolatility
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing import tolerance
from pquantlib.testing.cpp_text import with_iso_dates
from pquantlib.testing.reference_reader import load
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.calendars.united_states import UnitedStates
from pquantlib.time.date import Date
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

_CASES: list[dict[str, Any]] = load("v143/inst/swapindexproducts")["cases"]
_PARAMS = [pytest.param(c, id=c["name"]) for c in _CASES]
_6M = Period(6, TimeUnit.Months)


def _years(n: int) -> Period:
    return Period(n, TimeUnit.Years)


def _curves(case: dict[str, Any]) -> tuple[FlatForward, FlatForward]:
    today = Date(case["today"])
    ObservableSettings().evaluation_date = today
    return (
        FlatForward.from_rate(today, 0.03, Actual365Fixed()),
        FlatForward.from_rate(today, 0.025, Actual365Fixed()),
    )


def _index(name: str, f: FlatForward, d: FlatForward) -> SwapIndex:
    def ois(
        tenor: Period,
        on: OvernightIndex,
        telescopic: bool = False,
        averaging: RateAveraging = RateAveraging.Compound,
    ) -> SwapIndex:
        return OvernightIndexedSwapIndex("OIS", tenor, 2, on.currency(), on, telescopic, averaging)

    makers: dict[str, Callable[[], SwapIndex]] = {
        "euribor_a/2Y": lambda: EuriborSwapIsdaFixA(_years(2), f),
        "euribor_a/5Y/discount": lambda: EuriborSwapIsdaFixA(_years(5), f, d),
        "usd_libor_am/5Y/discount": lambda: UsdLiborSwapIsdaFixAm(_years(5), f, d),
        "other_calendar/2Y": lambda: SwapIndex(
            "Other",
            _years(2),
            2,
            EURCurrency(),
            UnitedStates(UnitedStates.Market.GovernmentBond),
            _6M,
            BusinessDayConvention.Unadjusted,
            Thirty360(Convention.BondBasis),
            Euribor(_6M, f),
        ),
        "estr/2Y": lambda: ois(_years(2), Estr(f)),
        "estr/2Y/simple": lambda: ois(_years(2), Estr(f), averaging=RateAveraging.Simple),
        "estr/5Y/telescopic": lambda: ois(_years(5), Estr(f), telescopic=True),
        "sofr/18M": lambda: ois(Period(18, TimeUnit.Months), Sofr(f)),
    }
    return makers[name]()


def _check_leg(leg: list[Any], expected: list[list[float]], what: str) -> None:
    assert [cf.date().serial_number() for cf in leg] == [d for d, _ in expected], what
    for cf, (_, amount) in zip(leg, expected, strict=True):
        tolerance.tight(cf.amount(), amount, reason=what)


def _check_swap(swap: FixedVsFloatingSwap, expected: dict[str, Any]) -> None:
    assert isinstance(swap, OvernightIndexedSwap) is expected["overnight"]
    assert (swap.swap_type() == SwapType.Payer) is expected["payer"]
    assert swap.nominal() == expected["nominal"]
    assert swap.maturity_date().serial_number() == expected["maturity"]
    _check_leg(swap.fixed_leg(), expected["fixed_leg"], "fixed leg")
    _check_leg(swap.floating_leg(), expected["floating_leg"], "floating leg")
    tolerance.tight(swap.fixed_rate(), expected["fixed_rate"], reason="fixed rate")
    tolerance.tight(swap.fair_rate(), expected["fair_rate"], reason="fair rate")
    tolerance.tight(swap.npv(), expected["npv"], reason="NPV")


@pytest.mark.parametrize("case", _PARAMS)
def test_index(case: dict[str, Any]) -> None:
    index = _index(case["index"], *_curves(case))
    fixing_date = Date(case["fixing_date"])
    assert index.fixing_calendar().advance_period(Date(case["today"]), _6M) == fixing_date
    _check_swap(index.underlying_swap(fixing_date), case["underlying"])
    tolerance.tight(index.fixing(fixing_date), case["fixing"])
    for value_date, maturity in case["maturity_dates"]:
        assert index.maturity_date(Date(value_date)).serial_number() == maturity, value_date


@pytest.mark.parametrize("case", _PARAMS)
def test_swaptions(case: dict[str, Any]) -> None:
    forecast, discount = _curves(case)
    index = _index(case["index"], forecast, discount)
    engine = BlackSwaptionEngine(discount, 0.2)
    fixing_date = Date(case["fixing_date"])
    for choice in case["swaptions"]:
        if choice["by_date"]:
            builder = MakeSwaption.from_fixing_date(index, fixing_date, choice["strike"])
        else:
            builder = MakeSwaption(index, _6M, choice["strike"])
        builder.with_nominal(choice["nominal"]).with_pricing_engine(engine)
        builder.with_underlying_type(SwapType.Payer if choice["payer"] else SwapType.Receiver)
        if choice["exercise"] != 0:
            builder.with_exercise_date(fixing_date - choice["exercise"])
        if choice["indexed"] is not None:
            builder.with_indexed_coupons(choice["indexed"])
        expected = choice["expected"]
        if "error" in expected:
            with pytest.raises(LibraryException) as e:
                builder.build()
            assert str(e.value) == with_iso_dates(expected["error"])
            continue
        swaption = builder.build()
        tolerance.tight(swaption.npv(), expected["npv"], reason="swaption")
        assert swaption.exercise().last_date().serial_number() == expected["exercise_date"]
        _check_swap(swaption.underlying_swap(), expected["swap"])


@pytest.mark.parametrize("case", _PARAMS)
def test_cms_coupon(case: dict[str, Any]) -> None:
    forecast, discount = _curves(case)
    index = _index(case["index"], forecast, discount)
    vol = ConstantSwaptionVolatility(
        reference_date=Date(case["today"]),
        calendar=TARGET(),
        business_day_convention=BusinessDayConvention.ModifiedFollowing,
        volatility=0.2,
        day_counter=Actual365Fixed(),
    )
    start = index.value_date(Date(case["fixing_date"]))
    end = start + _years(1)
    coupon = CmsCoupon(end + 2, 100.0, start, end, 2, index, 1.5, 0.001)
    pricer = LinearTsrPricer(cast(Any, vol), SimpleQuote(0.01), discount)
    coupon.set_pricer(pricer)
    actual = {
        "rate": coupon.rate(),
        "amount": coupon.amount(),
        "swaplet": pricer.swaplet_price(),
        "caplet": pricer.caplet_price(0.04),
        "floorlet": pricer.floorlet_price(0.02),
    }
    assert actual.keys() == case["cms"].keys()
    for key, value in case["cms"].items():
        tolerance.tight(actual[key], value, reason=key)
