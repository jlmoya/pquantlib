"""Fewer notifications for an instrument with many cash flows.

# C++ parity: ql/instruments/simplifynotificationgraph.{hpp,cpp} (v1.44.1).
"""

from __future__ import annotations

from collections.abc import Iterable

from pquantlib.cashflows.cash_flow import CashFlow
from pquantlib.instruments.bond import Bond
from pquantlib.instruments.instrument import Instrument
from pquantlib.instruments.swap import Swap
from pquantlib.patterns.observer import register_with_observables


def simplify_leg_notifications(
    instrument: Instrument, leg: Iterable[CashFlow], unregister_coupons: bool = False
) -> None:
    """Let the instrument observe what the cash flows observe, and no longer the cash flows themselves.

    This is safe if the pricers of the coupons were set before and are not changed afterwards, if the cash flows only pass
    on what they observe, and if the instrument keeps its cash flows.

    With ``unregister_coupons`` the cash flows also observe nothing any more. This can be done if they are not asked for
    results themselves, and if ``deep_update`` is called on the instrument before it is asked for one.

    # C++ parity: ``simplifyNotificationGraph(Instrument&, const Leg&, bool)`` (simplifynotificationgraph.cpp:25-33).
    """
    for flow in leg:
        flow.unregister_with(instrument)
        register_with_observables(instrument, flow)
        if unregister_coupons:
            flow.unregister_with_all()


def simplify_notification_graph(instrument: Swap | Bond, unregister_coupons: bool = False) -> None:
    """:func:`simplify_leg_notifications` for all cash flows of a swap or a bond.

    # C++ parity: ``simplifyNotificationGraph(Swap&, bool)`` and ``(Bond&, bool)`` (simplifynotificationgraph.cpp:35-42).
    """
    legs = instrument.legs() if isinstance(instrument, Swap) else [instrument.cashflows()]
    for leg in legs:
        simplify_leg_notifications(instrument, leg, unregister_coupons)


__all__ = ["simplify_leg_notifications", "simplify_notification_graph"]
