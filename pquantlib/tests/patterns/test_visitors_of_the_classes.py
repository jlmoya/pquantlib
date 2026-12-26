"""Which visitors a payoff, an event, a cash flow, a bootstrap helper or a volatility surface accepts."""

from __future__ import annotations

import importlib
from typing import Any, Final

import pytest

from pquantlib.cashflows.capped_floored_coupon import CappedFlooredCoupon, CappedFlooredIborCoupon
from pquantlib.cashflows.stripped_capped_floored_coupon import StrippedCappedFlooredCoupon
from pquantlib.event import SimpleEvent
from pquantlib.exceptions import LibraryException
from pquantlib.patterns.visitor import Visitor
from pquantlib.payoffs import Payoff
from pquantlib.testing.reference_reader import load

_CASES: Final[dict[str, Any]] = {c["name"]: c["expected"] for c in load("java/patterns/visitors")["cases"]}
_MODULES: Final = {
    "payoffs": """Payoff TypePayoff StrikedTypePayoff FloatingTypePayoff NullPayoff PlainVanillaPayoff
        PercentageStrikePayoff AssetOrNothingPayoff CashOrNothingPayoff GapPayoff SuperFundPayoff SuperSharePayoff""",
    "experimental.finitedifferences.vanilla_swing_option": "VanillaForwardPayoff",
    "instruments.forward": "ForwardTypePayoff",
    "instruments.sticky_ratchet": """DoubleStickyRatchetPayoff RatchetPayoff StickyPayoff RatchetMaxPayoff
        RatchetMinPayoff StickyMaxPayoff StickyMinPayoff""",
    "instruments.basket_option": """BasketPayoff MinBasketPayoff MaxBasketPayoff AverageBasketPayoff
        SpreadBasketPayoff""",
    "event": "Event",
    "instruments.callability": "Callability",
    "instruments.soft_callability": "SoftCallability",
    "cashflows.cash_flow": "CashFlow",
    "cashflows.simple_cash_flow": "SimpleCashFlow Redemption AmortizingPayment",
    "cashflows.dividend": "Dividend FixedDividend FractionalDividend",
    "cashflows.indexed_cashflow": "IndexedCashFlow",
    "cashflows.equity_cashflow": "EquityCashFlow",
    "cashflows.zero_inflation_cashflow": "ZeroInflationCashFlow",
    "cashflows.cpi_coupon": "CPICashFlow CPICoupon",
    "cashflows.coupon": "Coupon",
    "cashflows.fixed_rate_coupon": "FixedRateCoupon",
    "cashflows.floating_rate_coupon": "FloatingRateCoupon",
    "cashflows.ibor_coupon": "IborCoupon",
    "cashflows.cms_coupon": "CmsCoupon",
    "cashflows.cms_spread_coupon": "CmsSpreadCoupon",
    "cashflows.overnight_indexed_coupon": "OvernightIndexedCoupon",
    "cashflows.average_bma_coupon": "AverageBMACoupon",
    "cashflows.multiple_resets_coupon": "MultipleResetsCoupon",
    "cashflows.range_accrual": "RangeAccrualFloatersCoupon",
    "cashflows.capped_floored_coupon": """CappedFlooredCoupon CappedFlooredIborCoupon CappedFlooredCmsCoupon
        CappedFlooredOvernightIndexedCoupon""",
    "experimental.coupons.cms_spread_coupon": "CappedFlooredCmsSpreadCoupon",
    "cashflows.stripped_capped_floored_coupon": "StrippedCappedFlooredCoupon",
    "cashflows.digital_coupon": "DigitalCoupon",
    "cashflows.digital_ibor_coupon": "DigitalIborCoupon",
    "cashflows.digital_cms_coupon": "DigitalCmsCoupon",
    "experimental.coupons.digital_cms_spread_coupon": "DigitalCmsSpreadCoupon",
    "cashflows.inflation_coupon": "InflationCoupon",
    "cashflows.yoy_inflation_coupon": "YoYInflationCoupon",
    "cashflows.capflored_inflation_coupon": "CappedFlooredYoYInflationCoupon",
    "cashflows.stub_ibor_coupon": "StubIborCoupon",
    "experimental.credit.default_event": "DefaultEvent FailureToPayEvent BankruptcyEvent DefaultSettlement",
    "experimental.commodities.commodity_cash_flow": "CommodityCashFlow",
    "experimental.fx.fx_reset_cash_flows": "FxResetCoupon FxResetNotionalExchange",
    "termstructures.bootstrap_helper": "BootstrapHelper RelativeDateBootstrapHelper",
    "termstructures.yield_.futures_rate_helper": "FuturesRateHelper",
    "termstructures.yield_.deposit_rate_helper": "DepositRateHelper",
    "termstructures.yield_.fra_rate_helper": "FraRateHelper",
    "termstructures.yield_.swap_rate_helper": "SwapRateHelper",
    "termstructures.yield_.bma_swap_rate_helper": "BMASwapRateHelper",
    "termstructures.yield_.fx_swap_rate_helper": "FxSwapRateHelper",
    "termstructures.yield_.ois_rate_helper": "OISRateHelper",
    "termstructures.yield_.overnight_index_future_rate_helper": "OvernightIndexFutureRateHelper SofrFutureRateHelper",
    "termstructures.yield_.multiple_resets_swap_rate_helper": "MultipleResetsSwapRateHelper",
    "termstructures.yield_.bond_helper": "BondHelper FixedRateBondHelper",
    "termstructures.yield_.cpi_bond_helper": "CPIBondHelper",
    "experimental.termstructures.basis_swap_rate_helpers": """IborIborBasisSwapRateHelper
        OvernightIborBasisSwapRateHelper OvernightOvernightBasisSwapRateHelper""",
    "experimental.termstructures.cross_currency_rate_helpers": """ConstNotionalCrossCurrencyBasisSwapRateHelper
        MtMCrossCurrencyBasisSwapRateHelper ConstNotionalCrossCurrencySwapRateHelper""",
    "experimental.termstructures.overnight_indexed_funding_rate_helper": "OvernightIndexedFundingRateHelper",
    "experimental.volatility.black_atm_vol_curve": "BlackAtmVolCurve",
    "experimental.volatility.abcd_atm_vol_curve": "AbcdAtmVolCurve",
    "experimental.volatility.black_vol_surface": "BlackVolSurface",
    "experimental.volatility.equity_fx_vol_surface": "EquityFXVolSurface",
    "experimental.volatility.interest_rate_vol_surface": "InterestRateVolSurface",
    "experimental.volatility.sabr_vol_surface": "SabrVolSurface",
    "termstructures.volatility.equity_fx.black_vol_term_structure": """BlackVolTermStructure
        BlackVolatilityTermStructure BlackVarianceTermStructure""",
    "termstructures.volatility.equity_fx.black_constant_vol": "BlackConstantVol",
    "termstructures.volatility.equity_fx.black_variance_curve": "BlackVarianceCurve",
    "termstructures.volatility.equity_fx.black_variance_surface": "BlackVarianceSurface",
    "termstructures.volatility.equity_fx.black_vol_surface_delta": "BlackVolatilitySurfaceDelta",
    "termstructures.volatility.equity_fx.implied_vol_term_structure": "ImpliedVolTermStructure",
    "termstructures.volatility.equity_fx.piecewise_black_variance_surface": "PiecewiseBlackVarianceSurface",
    "experimental.volatility.extended_black_variance_curve": "ExtendedBlackVarianceCurve",
    "experimental.volatility.extended_black_variance_surface": "ExtendedBlackVarianceSurface",
    "termstructures.volatility.equity_fx.local_vol_term_structure": "LocalVolTermStructure",
    "termstructures.volatility.equity_fx.local_constant_vol": "LocalConstantVol",
    "termstructures.volatility.equity_fx.local_vol_curve": "LocalVolCurve",
    "termstructures.volatility.equity_fx.local_vol_surface": "LocalVolSurface",
    "experimental.mcbasket.path_payoff": "PathPayoff",
}
_WITHOUT_A_VISITOR: Final = {
    "termstructures.volatility.equity_fx.heston_black_vol_surface": "HestonBlackVolSurface",
    "termstructures.volatility.equity_fx.andreasen_huge_volatility_adapter": "AndreasenHugeVolatilityAdapter",
    "experimental.volatility.sabr_vol_term_structure": "SABRVolTermStructure",
    "termstructures.volatility.equity_fx.no_except_local_vol_surface": "NoExceptLocalVolSurface",
    "termstructures.volatility.equity_fx.fixed_local_vol_surface": "FixedLocalVolSurface",
    "termstructures.volatility.equity_fx.grid_model_local_vol_surface": "GridModelLocalVolSurface",
    "termstructures.volatility.equity_fx.andreasen_huge_local_vol_adapter": "AndreasenHugeLocalVolAdapter",
}
"""Classes that no visitor is written for: they are visited as what they inherit from."""


def _classes(modules: dict[str, str]) -> dict[str, type]:
    return {
        name: getattr(importlib.import_module(f"pquantlib.{module}"), name)
        for module, names in modules.items()
        for name in names.split()
    }


_CLASSES: Final = _classes(_MODULES)
_VISITED: Final = _CLASSES | _classes(_WITHOUT_A_VISITOR)


class _Visitor:
    """Visits the classes it was given and writes down as what it was called."""

    def __init__(self, *classes: type) -> None:
        self.visited: list[str] = []
        self._classes = classes

    def visitor_of(self, visited: type) -> Visitor[Any] | None:
        def visit(_target: object) -> None:
            self.visited.append(visited.__name__)

        return visit if visited in self._classes else None


def _new(cls: type) -> Any:
    """An object without contents: what it accepts depends on its class alone."""
    concrete: Any = type(cls.__name__, (cls,), {})
    concrete.__abstractmethods__ = frozenset()
    return object.__new__(concrete)


def _object(name: str) -> Any:
    if name == "SimpleEvent":
        return _new(SimpleEvent)
    if name.startswith("StrippedCappedFlooredCoupon"):
        stripped = _new(StrippedCappedFlooredCoupon)
        underlying = _new(CappedFlooredIborCoupon if name.endswith("on Ibor") else CappedFlooredCoupon)
        stripped.underlying = lambda: underlying
        return stripped
    return _new(_VISITED[name])


@pytest.mark.parametrize("name", _CASES)
def test_accepted_visitors(name: str) -> None:
    expected = _CASES[name]
    visited = _object(name)
    accepted: list[str] = []
    for cls in _CLASSES.values():
        visitor = _Visitor(cls)
        try:
            visited.accept(visitor)
        except LibraryException as e:
            assert str(e).endswith(expected["none"])  # noqa: PT017
        accepted += visitor.visited
    assert sorted(accepted) == sorted(expected["accepted"])

    everyone = _Visitor(*_CLASSES.values())
    visited.accept(everyone)
    assert everyone.visited == expected["chosen"]
    for nobody in (_Visitor(), object()):
        with pytest.raises(LibraryException, match=expected["none"]):
            visited.accept(nobody)


def test_visitor_of_payoffs_is_given_the_payoff() -> None:
    seen: list[Payoff] = []

    class Seen:
        def visitor_of(self, visited: type) -> Visitor[Any] | None:
            return seen.append if visited is Payoff else None

    payoff = _new(_CLASSES["PlainVanillaPayoff"])
    payoff.accept(Seen())
    assert seen == [payoff]
