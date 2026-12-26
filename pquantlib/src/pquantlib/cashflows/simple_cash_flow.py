"""SimpleCashFlow — fixed amount on a known date.

# C++ parity: ql/cashflows/simplecashflow.hpp (v1.42.1).
"""

from __future__ import annotations

from pquantlib import qassert
from pquantlib.cashflows.cash_flow import CashFlow
from pquantlib.patterns.visitor import AcyclicVisitor, visit_as
from pquantlib.time.date import Date


class SimpleCashFlow(CashFlow):
    """A predetermined cash flow paying ``amount`` on ``date``."""

    def __init__(self, amount: float, date: Date) -> None:
        super().__init__()
        qassert.require(date != Date(), "null date SimpleCashFlow")
        self._amount: float = amount
        self._date: Date = date

    def amount(self) -> float:
        return self._amount

    def date(self) -> Date:
        return self._date

    def accept(self, visitor: AcyclicVisitor) -> None:
        if not visit_as(SimpleCashFlow, self, visitor):
            super().accept(visitor)


class Redemption(SimpleCashFlow):
    """Bond redemption — specializes SimpleCashFlow for visitor dispatch.

    C++ parity: ql/cashflows/simplecashflow.hpp:61-70.
    """

    def accept(self, visitor: AcyclicVisitor) -> None:
        if not visit_as(Redemption, self, visitor):
            super().accept(visitor)


class AmortizingPayment(SimpleCashFlow):
    """Amortizing payment — specializes SimpleCashFlow.

    C++ parity: ql/cashflows/simplecashflow.hpp:76-85.
    """

    def accept(self, visitor: AcyclicVisitor) -> None:
        if not visit_as(AmortizingPayment, self, visitor):
            super().accept(visitor)
