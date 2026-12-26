"""Flows of principal between the coupons of a leg.

# C++ parity: ``FloatFloatSwap::init`` and ``NonstandardSwap::init`` have these statements once for each
# leg (ql/instruments/floatfloatswap.cpp:331-370, ql/instruments/nonstandardswap.cpp:212-254), and the
# ``setupArguments`` of both look for the coupon of a redemption (floatfloatswap.cpp:458-466,
# nonstandardswap.cpp:303-311).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from pquantlib import qassert
from pquantlib.cashflows.simple_cash_flow import Redemption
from pquantlib.math.closeness import close

if TYPE_CHECKING:
    from pquantlib.cashflows.cash_flow import CashFlow
    from pquantlib.time.date import Date


def add_capital_exchanges(
    leg: list[CashFlow],
    nominals: list[float],
    intermediate: bool,
    final: bool,
    rates: list[float] | None = None,
) -> None:
    """Put a redemption into ``leg`` where the nominal changes, and one at its end.

    ``nominals`` gets an entry for each redemption, equal to the one before, so that it goes on having one
    entry for each flow; ``rates``, if given, gets a zero.
    """
    if intermediate:
        i = 0
        while i < len(leg) - 1:
            step = nominals[i] - nominals[i + 1]
            if not close(step, 0.0):
                leg.insert(i + 1, Redemption(step, leg[i].date()))
                nominals.insert(i + 1, nominals[i])
                if rates is not None:
                    rates.insert(i + 1, 0.0)
                i += 1
            i += 1
    if final:
        leg.append(Redemption(nominals[-1], leg[-1].date()))
        nominals.append(nominals[-1])
        if rates is not None:
            rates.append(0.0)


def coupon_of_redemption(pay_dates: list[Date], date: Date) -> int:
    """The index of the first coupon that is paid on the day of a redemption."""
    qassert.require(date in pay_dates, f"nominal redemption on {date}has no corresponding coupon")
    return pay_dates.index(date)
