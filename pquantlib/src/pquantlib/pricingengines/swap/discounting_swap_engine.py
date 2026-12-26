"""DiscountingSwapEngine — NPV-per-leg pricing engine for Swap instruments.

# C++ parity: ql/pricingengines/swap/discountingswapengine.{hpp,cpp} (v1.42.1).

The engine discounts every cashflow on every leg of a Swap against a
single yield curve (``discount_curve``), computes per-leg NPV/BPS,
applies the payer-sign multiplier, sums to the swap NPV, and emits the
start/end discount factors per leg.

Without ``include_settlement_date_flows`` the settings decide
(``include_reference_date_events``).
``settlement_date`` and ``npv_date`` default to ``curve.reference_date()``.
"""

from __future__ import annotations

from pquantlib import qassert
from pquantlib.cashflows.cash_flows import CashFlows
from pquantlib.exceptions import LibraryException
from pquantlib.instruments.swap import (
    SwapEngine,
    leg_maturity_date,
    leg_start_date,
)
from pquantlib.patterns.observer import observe
from pquantlib.termstructures.protocols import YieldTermStructureProtocol
from pquantlib.termstructures.relinkable_yield_term_structure import linked
from pquantlib.time.date import Date
from pquantlib.utilities.data_formatters import ordinal


class DiscountingSwapEngine(SwapEngine):
    """Discount-curve-based swap pricing engine.

    Discounts each leg's cashflows to the curve's reference date,
    applies the payer-sign multiplier, sums into the swap NPV, and
    emits per-leg NPV / BPS / start-discount / end-discount.

    # C++ parity: ``DiscountingSwapEngine::calculate`` (discountingswapengine.cpp:40-112).
    """

    def __init__(
        self,
        discount_curve: YieldTermStructureProtocol | None = None,
        include_settlement_date_flows: bool | None = None,
        settlement_date: Date | None = None,
        npv_date: Date | None = None,
    ) -> None:
        super().__init__()
        self._discount_curve: YieldTermStructureProtocol | None = discount_curve
        self._include_settlement_date_flows: bool | None = include_settlement_date_flows
        # Use None to mean "fall back to curve reference date" (C++ uses
        # ``Date()`` sentinel — the Date() null-date interface in PQuantLib
        # is also valid but Optional is clearer at the engine API level).
        self._settlement_date: Date | None = settlement_date
        self._npv_date: Date | None = npv_date
        observe(self, discount_curve)

    def discount_curve(self) -> YieldTermStructureProtocol | None:
        return self._discount_curve

    def calculate(self) -> None:
        """Compute results from arguments + discount curve.

        # C++ parity: ``DiscountingSwapEngine::calculate``
        # (discountingswapengine.cpp:40-112).
        """
        args = self._arguments
        results = self._results
        curve = linked(self._discount_curve)
        qassert.require(curve is not None, "discounting term structure handle is empty")
        assert curve is not None

        ref_date = curve.reference_date()
        settle = self._settlement_date if self._settlement_date is not None else ref_date
        if settle < ref_date:
            qassert.fail(f"settlement date ({settle}) before discount curve reference date ({ref_date})")
        npv_d = self._npv_date if self._npv_date is not None else ref_date
        if npv_d < ref_date:
            qassert.fail(f"npv date ({npv_d}) before discount curve reference date ({ref_date})")

        results.value = 0.0
        results.error_estimate = None
        results.valuation_date = npv_d
        results.npv_date_discount = curve.discount(npv_d)

        n = len(args.legs)
        results.leg_npv = [0.0] * n
        results.leg_bps = [0.0] * n
        # ``None``, C++'s ``Null<DiscountFactor>()``, stays for an empty leg and for dates
        # before the reference date of the curve.
        start_discounts: list[float | None] = [None] * n
        end_discounts: list[float | None] = [None] * n
        results.start_discounts = start_discounts
        results.end_discounts = end_discounts

        total_npv = 0.0
        for i, (leg, payer) in enumerate(zip(args.legs, args.payer, strict=True)):
            try:
                npv, bps = CashFlows.npvbps(
                    leg, curve, self._include_settlement_date_flows, settle, npv_d
                )
                results.leg_npv[i] = npv * payer
                results.leg_bps[i] = bps * payer
                if leg:
                    start, end = leg_start_date(leg), leg_maturity_date(leg)
                    if start >= ref_date:
                        start_discounts[i] = curve.discount(start)
                    if end >= ref_date:
                        end_discounts[i] = curve.discount(end)
            except Exception as e:
                raise LibraryException(f"{ordinal(i + 1)} leg: {e}") from e
            total_npv += results.leg_npv[i]

        results.value = total_npv


__all__ = ["DiscountingSwapEngine"]
