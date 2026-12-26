"""Cash flows of a leg whose notional is reset at the prevailing FX rate, and what gives them that rate.

# C++ parity: ql/experimental/fx/fxresetcashflows.{hpp,cpp} (v1.44.1).

The FX rate is in units of the currency of the resettable leg per unit of the currency of the constant leg. The curves
and the FX quote are given directly; ``None`` is an empty handle.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable
from dataclasses import dataclass

from pquantlib import qassert
from pquantlib.cashflows.cash_flow import CashFlow
from pquantlib.cashflows.coupon_pricer import FloatingRateCouponPricer
from pquantlib.cashflows.floating_rate_coupon import FloatingRateCoupon
from pquantlib.currencies.currency import Currency
from pquantlib.currencies.exchange_rate_manager import ExchangeRateManager
from pquantlib.currencies.money import Money
from pquantlib.exceptions import LibraryException
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.patterns.observer import Observable, observe, stop_observing
from pquantlib.patterns.visitor import AcyclicVisitor, visit_as
from pquantlib.quotes.quote import Quote
from pquantlib.termstructures.protocols import YieldTermStructureProtocol
from pquantlib.termstructures.relinkable_yield_term_structure import linked
from pquantlib.time.calendar import Calendar, EmptyCalendar
from pquantlib.time.date import Date
from pquantlib.time.time_unit import TimeUnit


@dataclass(frozen=True, slots=True)
class FxReset:
    """The observation that resets a notional.

    The rate is observed on ``fixing_date``. ``value_date`` is the settlement date of that observation, normally the
    start of the accrual period.
    """

    fixing_date: Date
    value_date: Date

    def __post_init__(self) -> None:
        qassert.require(self.fixing_date != Date(), "null FX reset fixing date")
        qassert.require(self.value_date != Date(), "null FX reset value date")
        qassert.require(
            self.fixing_date <= self.value_date,
            f"FX reset fixing date ({self.fixing_date}) cannot be after its value date ({self.value_date})",
        )


class FxResetConvention:
    """How the fixing date follows from the value date, and the other way round.

    Fixing days other than zero need a calendar. An instrument can take that of its schedule if none was given.
    """

    def __init__(self, fixing_days: int = 0, fixing_calendar: Calendar | None = None) -> None:
        self._fixing_days: int = fixing_days
        self._fixing_calendar: Calendar = EmptyCalendar() if fixing_calendar is None else fixing_calendar

    def reset(self, value_date: Date) -> FxReset:
        """The observation for an FX value date."""
        qassert.require(value_date != Date(), "null FX reset value date")
        return FxReset(self._moved(value_date, -self._fixing_days), value_date)

    def value_date(self, fixing_date: Date) -> Date:
        """The spot value date of a rate that is fixed on ``fixing_date``."""
        qassert.require(fixing_date != Date(), "null FX fixing date")
        return self._moved(fixing_date, self._fixing_days)

    def _moved(self, date: Date, days: int) -> Date:
        qassert.require(
            days == 0 or not self._fixing_calendar.empty(),
            "an FX reset fixing calendar is required when fixing days are non-zero",
        )
        return date if days == 0 else self._fixing_calendar.advance(date, days, TimeUnit.Days)

    def fixing_days(self) -> int:
        return self._fixing_days

    def fixing_calendar(self) -> Calendar:
        return self._fixing_calendar


class FxResetPricer(Observable, ABC):
    """Gives the rate of an :class:`FxReset`."""

    @abstractmethod
    def fx_rate(self, reset: FxReset) -> float: ...

    def update(self) -> None:
        self.notify_observers()


class DiscountingFxResetPricer(FxResetPricer):
    """The rate from the FX spot and two discount curves, or from the past.

    A rate that has been fixed comes from the :class:`~pquantlib.currencies.exchange_rate_manager.ExchangeRateManager`
    for the fixing date. A later one is projected to the value date. The one of today is projected if none is stored,
    unless the settings insist on today's fixings.
    """

    def __init__(
        self,
        constant_leg_currency: Currency,
        resettable_leg_currency: Currency,
        constant_leg_curve: YieldTermStructureProtocol | None,
        resettable_leg_curve: YieldTermStructureProtocol | None,
        spot_fx: Quote | None,
        spot_is_resettable_per_constant: bool,
        spot_fx_settle_date: Date | None = None,
    ) -> None:
        super().__init__()
        constant_leg_curve, resettable_leg_curve = linked(constant_leg_curve), linked(resettable_leg_curve)
        if constant_leg_curve is None or resettable_leg_curve is None:
            qassert.fail("Discounting term structure handle is empty.")
        if spot_fx is None:
            qassert.fail("FX spot quote handle is empty.")
        self._constant_leg_currency: Currency = constant_leg_currency
        self._resettable_leg_currency: Currency = resettable_leg_currency
        self._constant_leg_curve: YieldTermStructureProtocol = constant_leg_curve
        self._resettable_leg_curve: YieldTermStructureProtocol = resettable_leg_curve
        self._spot_fx: Quote = spot_fx
        self._spot_is_resettable_per_constant: bool = spot_is_resettable_per_constant
        self._spot_fx_settle_date: Date | None = spot_fx_settle_date
        for subject in (constant_leg_curve, resettable_leg_curve, spot_fx):
            observe(self, subject)

    def constant_leg_currency(self) -> Currency:
        return self._constant_leg_currency

    def resettable_leg_currency(self) -> Currency:
        return self._resettable_leg_currency

    def fx_rate(self, reset: FxReset) -> float:
        """# C++ parity: ``DiscountingFxResetPricer::fxRate`` (fxresetcashflows.cpp:82-120)."""
        settings = ObservableSettings()
        today = settings.evaluation_date_or_today()
        if reset.fixing_date < today or (reset.fixing_date == today and settings.enforces_todays_historic_fixings):
            return self._historical_rate(reset.fixing_date)
        if reset.fixing_date == today:
            try:
                return self._historical_rate(reset.fixing_date)
            except LibraryException:
                pass  # not published yet

        spot = self._spot_fx.value()
        if not self._spot_is_resettable_per_constant:
            qassert.require(spot != 0.0, "FX spot quote cannot be zero")
            spot = 1.0 / spot

        settle_date = self._spot_fx_settle_date
        if settle_date is None or settle_date == Date():
            settle_date = self._resettable_leg_curve.reference_date()
        constant_settle_discount = self._constant_leg_curve.discount(settle_date)
        qassert.require(
            constant_settle_discount != 0.0,
            f"Discount factor for currency {self._constant_leg_currency} at {settle_date} cannot be zero",
        )
        reference_date_fx = spot * self._resettable_leg_curve.discount(settle_date) / constant_settle_discount

        resettable_reset_discount = self._resettable_leg_curve.discount(reset.value_date)
        qassert.require(
            resettable_reset_discount != 0.0,
            f"Discount factor for currency {self._resettable_leg_currency} at {reset.value_date} cannot be zero",
        )
        return reference_date_fx * self._constant_leg_curve.discount(reset.value_date) / resettable_reset_discount

    def _historical_rate(self, fixing_date: Date) -> float:
        constant, resettable = self._constant_leg_currency, self._resettable_leg_currency
        exchange_rate = ExchangeRateManager().lookup(constant, resettable, fixing_date)
        fx = exchange_rate.exchange(Money(1.0, constant)).value
        qassert.require(fx > 0.0, f"FX fixing from {constant} to {resettable} on {fixing_date} must be positive")
        return fx


class FxResetCoupon(FloatingRateCoupon):
    """A floating-rate coupon on the notional of the constant leg, converted at the rate of an :class:`FxReset`.

    The rate and the accrual are those of the underlying coupon; its amounts are rescaled. The notional is known only
    after :meth:`set_fx_reset_pricer`.

    # C++ parity: ``FxResetCoupon`` (fxresetcashflows.hpp:124-162, .cpp:133-199).
    """

    def __init__(self, underlying: FloatingRateCoupon, constant_leg_notional: float, fx_reset: FxReset) -> None:
        super().__init__(
            underlying.date(),
            underlying.nominal(),
            underlying.accrual_start_date(),
            underlying.accrual_end_date(),
            underlying.fixing_days(),
            underlying.index(),
            underlying.gearing(),
            underlying.spread(),
            underlying.reference_period_start(),
            underlying.reference_period_end(),
            underlying.day_counter(),
            underlying.is_in_arrears(),
            underlying.ex_coupon_date(),
            underlying.fixing_convention(),
        )
        self._underlying: FloatingRateCoupon = underlying
        self._constant_leg_notional: float = constant_leg_notional
        self._fx_reset: FxReset = fx_reset
        self._fx_reset_pricer: FxResetPricer | None = None
        qassert.require(underlying.nominal() != 0.0, "underlying coupon nominal cannot be zero")
        underlying.register_with(self)

    def nominal(self) -> float:
        if self._fx_reset_pricer is None:
            qassert.fail(
                "no FX reset pricer set; the coupon nominal is available only after assigning an FX reset pricer"
            )
        return self._constant_leg_notional * self._fx_reset_pricer.fx_rate(self._fx_reset)

    def amount(self) -> float:
        self.calculate()
        return self._underlying.amount() * self._nominal_scale()

    def accrued_amount(self, d: Date) -> float:
        self.calculate()
        return self._underlying.accrued_amount(d) * self._nominal_scale()

    def _nominal_scale(self) -> float:
        return self.nominal() / self._underlying.nominal()

    def _perform_calculations(self) -> None:
        self._rate = self._underlying.rate()

    def deep_update(self) -> None:
        self.update()
        self._underlying.deep_update()

    def fixing_date(self) -> Date:
        return self._underlying.fixing_date()

    def index_fixing(self) -> float:
        return self._underlying.index_fixing()

    def set_pricer(self, pricer: FloatingRateCouponPricer | None) -> None:
        """The pricer goes to the underlying coupon, which has the rate that is paid."""
        self._underlying.set_pricer(pricer)
        super().set_pricer(pricer)

    def set_fx_reset_pricer(self, pricer: FxResetPricer | None) -> None:
        stop_observing(self, self._fx_reset_pricer)
        self._fx_reset_pricer = pricer
        observe(self, pricer)
        self.update()

    def underlying(self) -> FloatingRateCoupon:
        return self._underlying

    def constant_leg_notional(self) -> float:
        return self._constant_leg_notional

    def fx_reset(self) -> FxReset:
        return self._fx_reset

    def fx_reset_date(self) -> Date:
        return self._fx_reset.fixing_date

    def fx_reset_value_date(self) -> Date:
        return self._fx_reset.value_date

    def fx_reset_pricer(self) -> FxResetPricer | None:
        return self._fx_reset_pricer

    def accept(self, visitor: AcyclicVisitor) -> None:
        if not visit_as(FxResetCoupon, self, visitor):
            super().accept(visitor)


class FxResetNotionalExchange(CashFlow):
    """The notional of the previous reset less that of the current one.

    Without a previous reset it is the exchange at inception, without a current one that at maturity.

    # C++ parity: ``FxResetNotionalExchange`` (fxresetcashflows.hpp:166-187, .cpp:202-241).
    """

    def __init__(
        self,
        payment_date: Date,
        constant_leg_notional: float,
        previous_reset: FxReset | None,
        current_reset: FxReset | None,
    ) -> None:
        super().__init__()
        qassert.require(payment_date != Date(), "null payment date")
        qassert.require(
            previous_reset is not None or current_reset is not None, "at least one of the reset dates must be given"
        )
        self._payment_date: Date = payment_date
        self._constant_leg_notional: float = constant_leg_notional
        self._previous_reset: FxReset | None = previous_reset
        self._current_reset: FxReset | None = current_reset
        self._fx_reset_pricer: FxResetPricer | None = None

    def date(self) -> Date:
        return self._payment_date

    def amount(self) -> float:
        if self._fx_reset_pricer is None:
            qassert.fail(
                "no FX reset pricer set; the exchange amount is available only after assigning an FX reset pricer"
            )
        amount = 0.0
        if self._previous_reset is not None:
            amount += self._constant_leg_notional * self._fx_reset_pricer.fx_rate(self._previous_reset)
        if self._current_reset is not None:
            amount -= self._constant_leg_notional * self._fx_reset_pricer.fx_rate(self._current_reset)
        return amount

    def set_fx_reset_pricer(self, pricer: FxResetPricer | None) -> None:
        stop_observing(self, self._fx_reset_pricer)
        self._fx_reset_pricer = pricer
        observe(self, pricer)
        self.update()

    def constant_leg_notional(self) -> float:
        return self._constant_leg_notional

    def previous_reset(self) -> FxReset | None:
        return self._previous_reset

    def current_reset(self) -> FxReset | None:
        return self._current_reset

    def fx_reset_pricer(self) -> FxResetPricer | None:
        return self._fx_reset_pricer

    def accept(self, visitor: AcyclicVisitor) -> None:
        if not visit_as(FxResetNotionalExchange, self, visitor):
            super().accept(visitor)


def set_fx_reset_pricer(leg: Iterable[CashFlow], pricer: FxResetPricer | None) -> None:
    """Give the pricer to all FX-reset cash flows of the leg; the others are left alone."""
    for cf in leg:
        if isinstance(cf, (FxResetCoupon, FxResetNotionalExchange)):
            cf.set_fx_reset_pricer(pricer)


__all__ = [
    "DiscountingFxResetPricer",
    "FxReset",
    "FxResetConvention",
    "FxResetCoupon",
    "FxResetNotionalExchange",
    "FxResetPricer",
    "set_fx_reset_pricer",
]
