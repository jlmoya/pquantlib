"""BondForward — forward contract on a Bond.

# C++ parity: ql/instruments/bondforward.{hpp,cpp} (v1.43).

The forward value is ``(spot value - spot income) / discount(delivery)``: the spot value is the
dirty price of the bond, the spot income are the coupons between settlement and delivery,
discounted on a curve of their own.
"""

from __future__ import annotations

from pquantlib import qassert
from pquantlib.daycounters.day_counter import DayCounter
from pquantlib.instruments.bond import Bond
from pquantlib.instruments.forward import Forward, ForwardTypePayoff
from pquantlib.patterns.observer import observe
from pquantlib.position import PositionType
from pquantlib.termstructures.protocols import YieldTermStructureProtocol
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendar import Calendar
from pquantlib.time.date import Date

# C++ parity: ``Position::Type``.
BondForwardPosition = PositionType


class BondForward(Forward):
    """Forward contract on a bond.

    # C++ parity: ``class BondForward : public Forward``.
    """

    def __init__(
        self,
        value_date: Date,
        maturity_date: Date,
        position_type: PositionType,
        strike: float,
        settlement_days: int,
        day_counter: DayCounter,
        calendar: Calendar,
        business_day_convention: BusinessDayConvention,
        bond: Bond,
        discount_curve: YieldTermStructureProtocol | None = None,
        income_discount_curve: YieldTermStructureProtocol | None = None,
    ) -> None:
        super().__init__(
            day_counter,
            calendar,
            business_day_convention,
            settlement_days,
            ForwardTypePayoff(position_type, strike),
            value_date,
            maturity_date,
            discount_curve,
        )
        self._position_type: PositionType = position_type
        self._strike: float = strike
        self._bond: Bond = bond
        self._income_discount_curve = income_discount_curve
        observe(self, income_discount_curve)
        observe(self, bond)

    def position_type(self) -> PositionType:
        return self._position_type

    def strike(self) -> float:
        return self._strike

    def bond(self) -> Bond:
        return self._bond

    def forward_price(self) -> float:
        """The (dirty) forward price of the bond.

        # C++ parity: ``BondForward::forwardPrice``.
        """
        return self.forward_value()

    def clean_forward_price(self) -> float:
        """The (dirty) forward price less what the bond has accrued at delivery.

        # C++ parity: ``BondForward::cleanForwardPrice``.
        """
        return self.forward_value() - self._bond.accrued_amount(self._maturity_date)

    def spot_value(self) -> float:
        """The dirty price of the bond.

        # C++ parity: ``BondForward::spotValue``.
        """
        return self._bond.dirty_price()

    def spot_income(self, income_discount_curve: YieldTermStructureProtocol | None) -> float:
        """The coupons from settlement to delivery, discounted on the given curve.

        # C++ parity: ``BondForward::spotIncome``; the flows are taken to be in order of date.
        """
        income = 0.0
        settlement = self.settlement_date()
        for cf in self._bond.cashflows():
            if cf.has_occurred(settlement, False):
                continue
            if not cf.has_occurred(self._maturity_date, False):
                break
            qassert.require(income_discount_curve is not None, "empty Handle cannot be dereferenced")
            assert income_discount_curve is not None
            income += cf.amount() * income_discount_curve.discount(cf.date())
        return income

    def _perform_calculations(self) -> None:
        """# C++ parity: ``BondForward::performCalculations``."""
        self._underlying_spot_value = self.spot_value()
        self._underlying_income = self.spot_income(self._income_discount_curve)
        super()._perform_calculations()


__all__ = ["BondForward", "BondForwardPosition"]
