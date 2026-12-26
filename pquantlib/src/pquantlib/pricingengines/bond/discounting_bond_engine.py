"""DiscountingBondEngine — discounts bond cashflows to the settlement date.

# C++ parity: ql/pricingengines/bond/discountingbondengine.{hpp,cpp} (v1.44.1).

The engine discounts every cashflow back to the valuation date via the
supplied yield curve, then computes a second NPV at the settlement date
(to handle the case where the bond's cashflow on settlement is excluded
by the default ``include_settlement_date_flows=False``).
"""

from __future__ import annotations

from typing import cast

from pquantlib import qassert
from pquantlib.cashflows.cash_flows import CashFlows
from pquantlib.instruments.bond import BondArguments, BondResults
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.patterns.observer import observe, stop_observing
from pquantlib.pricingengines.generic_engine import GenericEngine
from pquantlib.termstructures.protocols import YieldTermStructureProtocol
from pquantlib.termstructures.relinkable_yield_term_structure import linked
from pquantlib.termstructures.yield_term_structure import YieldTermStructure


class DiscountingBondEngine(GenericEngine[BondArguments, BondResults]):
    """Discounting engine for Bond.

    # C++ parity: ``class DiscountingBondEngine : public Bond::engine``.

    Construct with a ``YieldTermStructure`` discount curve and an
    optional ``include_settlement_date_flows`` override (defaults to
    ``ObservableSettings().include_reference_date_events`` — same C++
    Settings semantic).

    # C++ parity divergence — type widening:
    # the C++ engine takes ``Handle<YieldTermStructure>``. The Python
    # port takes the abstract base ``YieldTermStructure`` directly
    # (Python has no ``Handle`` wrapper). The earlier draft used
    # ``YieldTermStructureProtocol`` but that Protocol's narrower
    # ``zero_rate`` return type (float) breaks structural typing of
    # FlatForward (whose ``zero_rate`` returns ``InterestRate``). The
    # engine only ever calls ``discount`` and ``reference_date``, so
    # widening to the abstract base is the smallest fix.
    """

    def __init__(
        self,
        discount_curve: YieldTermStructure | None = None,
        include_settlement_date_flows: bool | None = None,
    ) -> None:
        super().__init__(BondArguments(), BondResults())
        self._discount_curve: YieldTermStructure | None = discount_curve
        self._include_settlement_date_flows: bool | None = include_settlement_date_flows
        observe(self, discount_curve)

    def discount_curve(self) -> YieldTermStructure | None:
        return self._discount_curve

    def set_discount_curve(self, discount_curve: YieldTermStructure | None, follow: bool = True) -> None:
        """Discount on another curve: what relinking the ``Handle`` of the engine does in C++.

        ``follow=False`` is for a curve under construction, whose changes the engine does not hear.

        # C++ parity: ``RelinkableHandle::linkTo`` (ql/handle.hpp), which does nothing when it is linked to that curve.
        """
        if discount_curve is self._discount_curve:
            return
        stop_observing(self, self._discount_curve)
        self._discount_curve = discount_curve
        if follow:
            observe(self, discount_curve)
        self.update()

    def calculate(self) -> None:
        """Compute NPV + settlement value via discounted cashflows.

        # C++ parity: discountingbondengine.cpp:36-67.
        """
        discount_curve = linked(self._discount_curve)
        qassert.require(
            discount_curve is not None, "discounting term structure handle is empty"
        )
        assert discount_curve is not None
        results = self._results
        args = self._arguments

        results.valuation_date = discount_curve.reference_date()

        if self._include_settlement_date_flows is not None:
            include_ref_date_flows = self._include_settlement_date_flows
        else:
            include_ref_date_flows = ObservableSettings().include_reference_date_events

        # YieldTermStructure → YieldTermStructureProtocol cast is safe
        # at runtime (the abstract class has reference_date / discount).
        # See class docstring: pyright's structural check fails on the
        # return-type difference of ``zero_rate`` (InterestRate vs the
        # Protocol's float), which we don't call here.
        curve = cast("YieldTermStructureProtocol", discount_curve)

        results.value = CashFlows.npv_curve(
            args.cashflows,
            curve,
            include_ref_date_flows,
            results.valuation_date,
            results.valuation_date,
        )

        # The bond's settlement-date cashflow is never taken into account;
        # recompute if the settlement date differs from the valuation date.
        if not include_ref_date_flows and results.valuation_date == args.settlement_date:
            results.settlement_value = results.value
        else:
            results.settlement_value = CashFlows.npv_curve(
                args.cashflows,
                curve,
                False,
                args.settlement_date,
                args.settlement_date,
            )


__all__ = ["DiscountingBondEngine"]
