"""CouponPricer hierarchy — pricers for floating-rate coupons.

# C++ parity: ql/cashflows/couponpricer.hpp + .cpp (v1.42.1).

The C++ hierarchy:

    FloatingRateCouponPricer (abstract, Observer+Observable)
      -> IborCouponPricer (abstract — capletVol, useIndexedCoupon)
            -> BlackIborCouponPricer (concrete — Black-vol with cap/floor)
      -> CmsCouponPricer (abstract)
            -> ...

``CmsCouponPricer`` and ``MeanRevertingPricer`` live in
:mod:`pquantlib.cashflows.cms_coupon_pricer`. The free functions
``setCouponPricer`` and ``setCouponPricers`` are at the end of this module.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from enum import Enum
from typing import TYPE_CHECKING, overload

from pquantlib import qassert
from pquantlib.exceptions import LibraryException
from pquantlib.indexes.ibor_index import IborIndex
from pquantlib.math import ieee
from pquantlib.math.ieee import divide
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.patterns.observer import Observable, observe, stop_observing
from pquantlib.payoffs import OptionType
from pquantlib.pricingengines.black_formula import (
    bachelier_black_formula,
    black_formula,
)
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.relinkable_yield_term_structure import linked
from pquantlib.termstructures.volatility.volatility_type import VolatilityType

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

    from pquantlib.cashflows.capped_floored_coupon import CappedFlooredOvernightIndexedCoupon
    from pquantlib.cashflows.cash_flow import CashFlow
    from pquantlib.cashflows.floating_rate_coupon import FloatingRateCoupon
    from pquantlib.cashflows.ibor_coupon import IborCoupon
    from pquantlib.cashflows.overnight_indexed_coupon import OvernightIndexedCoupon
    from pquantlib.quotes.quote import Quote
    from pquantlib.termstructures.volatility.optionlet.optionlet_volatility_structure import (
        OptionletVolatilityStructure,
    )


# -----------------------------------------------------------------------
# Abstract bases
# -----------------------------------------------------------------------


class FloatingRateCouponPricer(ABC, Observable):
    """Top-level pricer abstract base.

    C++ parity: ``FloatingRateCouponPricer``
    (ql/cashflows/couponpricer.hpp:47-70) — that is the name C++ uses at the
    top of the hierarchy, and it is the name this class carries. ``CouponPricer``
    is kept as an alias below because the L2-D-era code in this port was
    written against it.
    """

    @abstractmethod
    def swaplet_price(self) -> float: ...

    @abstractmethod
    def swaplet_rate(self) -> float: ...

    @abstractmethod
    def caplet_price(self, effective_cap: float) -> float: ...

    @abstractmethod
    def caplet_rate(self, effective_cap: float) -> float: ...

    @abstractmethod
    def floorlet_price(self, effective_floor: float) -> float: ...

    @abstractmethod
    def floorlet_rate(self, effective_floor: float) -> float: ...

    @abstractmethod
    def initialize(self, coupon: FloatingRateCoupon) -> None: ...

    # Observer.update() — propagate to observers.
    def update(self) -> None:
        self.notify_observers()


# Backwards-compatible alias: this port originally named the base
# ``CouponPricer`` (a name C++ does not have) and aliased the C++ name onto
# it. The real class now carries the C++ name and the alias points the other
# way, so existing imports keep working.
CouponPricer = FloatingRateCouponPricer


# -----------------------------------------------------------------------
# Pricers of Ibor coupons
# -----------------------------------------------------------------------


class IborCouponPricer(FloatingRateCouponPricer):
    """Base of the pricers of Ibor coupons, capped or floored ones included.

    # C++ parity: ``IborCouponPricer`` (couponpricer.hpp:86-109, couponpricer.cpp:36-115).
    """

    def __init__(
        self,
        caplet_vol: OptionletVolatilityStructure | None = None,
        use_indexed_coupons: bool | None = None,
    ) -> None:
        """``use_indexed_coupons`` selects the natural period of the index for the forecast of the fixing instead of
        the period of the coupon; without it ``IborCoupon.Settings`` decides.
        """
        super().__init__()
        if use_indexed_coupons is None:
            # Local import: the coupon module imports this one.
            from pquantlib.cashflows.ibor_coupon import IborCoupon  # noqa: PLC0415

            use_indexed_coupons = not IborCoupon.Settings().using_at_par_coupons()
        self._use_indexed_coupons: bool = use_indexed_coupons
        self._caplet_vol: OptionletVolatilityStructure | None = caplet_vol
        self._coupon: IborCoupon | None = None
        self._gearing: float = 1.0
        self._spread: float = 0.0
        self._accrual_period: float = 0.0
        observe(self, caplet_vol)

    def uses_indexed_coupons(self) -> bool:
        return self._use_indexed_coupons

    def caplet_volatility(self) -> OptionletVolatilityStructure | None:
        return self._caplet_vol

    def set_caplet_volatility(self, caplet_vol: OptionletVolatilityStructure | None = None) -> None:
        stop_observing(self, self._caplet_vol)
        self._caplet_vol = caplet_vol
        observe(self, caplet_vol)
        self.update()

    def initialize(self, coupon: FloatingRateCoupon) -> None:
        from pquantlib.cashflows.ibor_coupon import IborCoupon  # noqa: PLC0415

        if not isinstance(coupon, IborCoupon):
            raise LibraryException("IborCouponPricer: expected IborCoupon")
        coupon.fixing_period_with(self._use_indexed_coupons)
        self._coupon = coupon
        self._gearing = coupon.gearing()
        self._spread = coupon.spread()
        self._accrual_period = coupon.accrual_period()
        qassert.require(self._accrual_period != 0.0, "null accrual period")


class TimingAdjustment(Enum):
    """What ``BlackIborCouponPricer`` corrects when a coupon is not paid at the end of the index period.

    ``Black76`` corrects only coupons in arrears. ``BivariateLognormal`` corrects every time of payment.
    """

    Black76 = 0
    BivariateLognormal = 1


class BlackIborCouponPricer(IborCouponPricer):
    """Caplets and floorlets by the Black formula, or Bachelier's for normal volatilities, with a timing adjustment.

    # C++ parity: ``BlackIborCouponPricer`` (couponpricer.hpp:111-160, couponpricer.cpp:117-256).
    """

    def __init__(
        self,
        caplet_vol: OptionletVolatilityStructure | None = None,
        timing_adjustment: TimingAdjustment = TimingAdjustment.Black76,
        correlation: Quote | float | None = 1.0,
        use_indexed_coupons: bool | None = None,
    ) -> None:
        """``correlation`` is the one between the index and the forward rate from its period to the payment."""
        super().__init__(caplet_vol, use_indexed_coupons)
        self._timing_adjustment: TimingAdjustment = timing_adjustment
        self._correlation: Quote | None = (
            SimpleQuote(correlation) if isinstance(correlation, (int, float)) else correlation
        )
        # None: the index has no curve
        self._discount: float | None = None
        observe(self, self._correlation)

    def initialize(self, coupon: FloatingRateCoupon) -> None:
        super().initialize(coupon)
        assert self._coupon is not None
        index = self._coupon.ibor_index()
        curve = linked(index.forecast_term_structure()) if isinstance(index, IborIndex) else None
        if curve is None:
            self._discount = None
        else:
            payment_date = coupon.date()
            self._discount = curve.discount(payment_date) if payment_date > curve.reference_date() else 1.0

    def _adjusted_fixing(self, fixing: float | None = None) -> float:
        """The fixing, corrected for a payment at another time than the end of the index period.

        # C++ parity: ``BlackIborCouponPricer::adjustedFixing`` (couponpricer.cpp:190-256).
        """
        coupon = self._coupon
        assert coupon is not None
        if fixing is None:
            fixing = coupon.index_fixing()

        # Black's method has only the standard adjustment for coupons in arrears
        if not coupon.is_in_arrears() and self._timing_adjustment is TimingAdjustment.Black76:
            return fixing
        payment, index_end = coupon.date(), coupon.fixing_maturity_date()
        if payment == index_end:
            return fixing

        volatility = self._caplet_vol
        if volatility is None:
            raise LibraryException("missing optionlet volatility")
        fixing_date = coupon.fixing_date()
        if fixing_date <= volatility.reference_date():
            return fixing  # no variance has accumulated
        tau = coupon.spanning_time_index_maturity()
        variance = volatility.black_variance(fixing_date, fixing)
        shift = volatility.displacement()
        shifted_lognormal = volatility.volatility_type() == VolatilityType.ShiftedLognormal

        if shifted_lognormal:
            adjustment = divide((fixing + shift) * (fixing + shift) * variance * tau, 1.0 + fixing * tau)
        else:
            adjustment = divide(variance * tau, 1.0 + fixing * tau)

        if self._timing_adjustment is TimingAdjustment.BivariateLognormal:
            if self._correlation is None:
                raise LibraryException("no correlation given")
            index = coupon.ibor_index()
            start = index_end if payment >= index_end else coupon.fixing_value_date()
            tau2 = index.day_counter().year_fraction(start, payment)
            if payment >= index_end:
                adjustment = 0.0
            # a payment before the index period gets only the adjustment for coupons in arrears
            if tau2 > 0.0:
                assert isinstance(index, IborIndex)
                curve = index.forecast_term_structure()
                assert curve is not None
                fixing2 = (curve.discount(start) / curve.discount(payment) - 1.0) / tau2
                correlation = self._correlation.value()
                if shifted_lognormal:
                    adjustment -= divide(
                        correlation * tau2 * variance * (fixing + shift) * (fixing2 + shift), 1.0 + fixing2 * tau2
                    )
                else:
                    adjustment -= divide(correlation * tau2 * variance, 1.0 + fixing2 * tau2)
        return fixing + adjustment

    def _optionlet_rate(self, option_type: OptionType, eff_strike: float) -> float:
        coupon = self._coupon
        assert coupon is not None
        fixing_date = coupon.fixing_date()
        if fixing_date <= ObservableSettings().evaluation_date_or_today():
            # the amount is determined
            if option_type == OptionType.Call:
                a, b = coupon.index_fixing(), eff_strike
            else:
                a, b = eff_strike, coupon.index_fixing()
            return max(a - b, 0.0)
        volatility = self._caplet_vol
        if volatility is None:
            raise LibraryException("missing optionlet volatility")
        std_dev = ieee.sqrt(volatility.black_variance(fixing_date, eff_strike))
        if volatility.volatility_type() == VolatilityType.ShiftedLognormal:
            shift = volatility.displacement()
            return black_formula(option_type, eff_strike, self._adjusted_fixing(), std_dev, 1.0, shift)
        return bachelier_black_formula(option_type, eff_strike, self._adjusted_fixing(), std_dev, 1.0)

    def _price(self, rate: Callable[[], float]) -> float:
        if self._discount is None:
            raise LibraryException("no forecast curve provided")
        return rate() * self._accrual_period * self._discount

    def swaplet_rate(self) -> float:
        return self._gearing * self._adjusted_fixing() + self._spread

    def swaplet_price(self) -> float:
        return self._price(self.swaplet_rate)

    def caplet_rate(self, effective_cap: float) -> float:
        return self._gearing * self._optionlet_rate(OptionType.Call, effective_cap)

    def caplet_price(self, effective_cap: float) -> float:
        return self._price(lambda: self.caplet_rate(effective_cap))

    def floorlet_rate(self, effective_floor: float) -> float:
        return self._gearing * self._optionlet_rate(OptionType.Put, effective_floor)

    def floorlet_price(self, effective_floor: float) -> float:
        return self._price(lambda: self.floorlet_rate(effective_floor))


# -----------------------------------------------------------------------
# Leg-wide pricer attach helper
# -----------------------------------------------------------------------


def set_coupon_pricer(leg: Iterable[CashFlow], pricer: FloatingRateCouponPricer) -> None:
    """Attach a single pricer to every floating coupon in ``leg``.

    A coupon refuses a pricer that is not meant for its kind. Cash flows
    without a pricer are left alone.

    C++ parity: ql/cashflows/couponpricer.cpp ``setCouponPricer(leg, pricer)``.
    """
    for cf in leg:
        _set_pricer(cf, pricer)


@overload
def set_coupon_pricers(leg: Sequence[CashFlow], pricers: Sequence[FloatingRateCouponPricer], /) -> None: ...


@overload
def set_coupon_pricers(
    leg: Sequence[CashFlow],
    p1: FloatingRateCouponPricer,
    p2: FloatingRateCouponPricer,
    /,
    *others: FloatingRateCouponPricer,
) -> None: ...


def set_coupon_pricers(
    leg: Sequence[CashFlow],
    pricers: Sequence[FloatingRateCouponPricer] | FloatingRateCouponPricer,
    /,
    *others: FloatingRateCouponPricer,
) -> None:
    """Attach several pricers to the coupons of ``leg``.

    Given a sequence, each cash flow takes the pricer at its own position, and
    those after the end of the sequence take the last one. Given two or more
    pricers, each coupon takes the first that it accepts; one that accepts none
    of them keeps what it has.

    C++ parity: the overloads of ``setCouponPricers`` (couponpricer.cpp).
    """
    if isinstance(pricers, FloatingRateCouponPricer):
        for cf in leg:
            for pricer in (pricers, *others):
                try:
                    _set_pricer(cf, pricer)
                except LibraryException:
                    continue
                break
        return
    qassert.require(len(leg) > 0, "no cashflows")
    qassert.require(
        len(leg) >= len(pricers),
        f"mismatch between leg size ({len(leg)}) and number of pricers ({len(pricers)})",
    )
    for i, cf in enumerate(leg):
        _set_pricer(cf, pricers[min(i, len(pricers) - 1)])


def _set_pricer(cf: CashFlow, pricer: FloatingRateCouponPricer) -> None:
    """# C++ parity: ``PricerSetter`` (couponpricer.cpp:245-441)."""
    # Local imports to avoid a cycle with the coupon modules.
    from pquantlib.cashflows.capped_floored_coupon import (  # noqa: PLC0415
        CappedFlooredCmsCoupon,
        CappedFlooredCoupon,
        CappedFlooredIborCoupon,
        CappedFlooredOvernightIndexedCoupon,
    )
    from pquantlib.cashflows.cms_coupon import CmsCoupon  # noqa: PLC0415
    from pquantlib.cashflows.cms_coupon_pricer import CmsCouponPricer  # noqa: PLC0415
    from pquantlib.cashflows.cms_spread_coupon import CmsSpreadCoupon  # noqa: PLC0415
    from pquantlib.cashflows.cms_spread_coupon_pricer import CmsSpreadCouponPricer  # noqa: PLC0415
    from pquantlib.cashflows.digital_cms_coupon import DigitalCmsCoupon  # noqa: PLC0415
    from pquantlib.cashflows.digital_ibor_coupon import DigitalIborCoupon  # noqa: PLC0415
    from pquantlib.cashflows.floating_rate_coupon import FloatingRateCoupon  # noqa: PLC0415
    from pquantlib.cashflows.ibor_coupon import IborCoupon  # noqa: PLC0415
    from pquantlib.cashflows.multiple_resets_coupon import (  # noqa: PLC0415
        MultipleResetsCoupon,
        MultipleResetsPricer,
    )
    from pquantlib.cashflows.overnight_indexed_coupon import OvernightIndexedCoupon  # noqa: PLC0415
    from pquantlib.cashflows.range_accrual import (  # noqa: PLC0415
        RangeAccrualFloatersCoupon,
        RangeAccrualPricer,
    )
    from pquantlib.cashflows.stripped_capped_floored_coupon import (  # noqa: PLC0415
        StrippedCappedFlooredCoupon,
    )
    from pquantlib.experimental.coupons.cms_spread_coupon import (  # noqa: PLC0415
        CappedFlooredCmsSpreadCoupon,
    )
    from pquantlib.experimental.coupons.digital_cms_spread_coupon import (  # noqa: PLC0415
        DigitalCmsSpreadCoupon,
    )

    if not isinstance(cf, FloatingRateCoupon):
        return
    if isinstance(cf, OvernightIndexedCoupon | CappedFlooredOvernightIndexedCoupon):
        _set_overnight_pricer(cf, pricer)
        return
    if isinstance(cf, StrippedCappedFlooredCoupon):
        # its underlying coupon has to accept the pricer first
        _set_pricer(cf.underlying(), pricer)

    by_underlying: tuple[tuple[type, type, str], ...] = (
        (IborCoupon, IborCouponPricer, "Ibor"),
        (CmsCoupon, CmsCouponPricer, "CMS"),
        (CmsSpreadCoupon, CmsSpreadCouponPricer, "CMS spread"),
    )
    by_coupon: tuple[tuple[tuple[type, ...], type, str], ...] = (
        ((IborCoupon, CappedFlooredIborCoupon, DigitalIborCoupon), IborCouponPricer, "Ibor"),
        ((CmsCoupon, CappedFlooredCmsCoupon, DigitalCmsCoupon), CmsCouponPricer, "CMS"),
        (
            (CmsSpreadCoupon, CappedFlooredCmsSpreadCoupon, DigitalCmsSpreadCoupon),
            CmsSpreadCouponPricer,
            "CMS spread",
        ),
        ((RangeAccrualFloatersCoupon,), RangeAccrualPricer, "range-accrual"),
        ((MultipleResetsCoupon,), MultipleResetsPricer, "multiple-resets"),
    )
    for coupon_types, pricer_type, kind in by_coupon:
        if isinstance(cf, coupon_types):
            qassert.require(isinstance(pricer, pricer_type), f"pricer not compatible with {kind} coupon")
            break
    else:
        if isinstance(cf, CappedFlooredCoupon):
            # built directly from its underlying coupon
            for coupon_type, pricer_type, kind in by_underlying:
                if isinstance(cf.underlying(), coupon_type):
                    qassert.require(
                        isinstance(pricer, pricer_type), f"pricer not compatible with {kind} Coupon"
                    )
    cf.set_pricer(pricer)


def _set_overnight_pricer(
    coupon: OvernightIndexedCoupon | CappedFlooredOvernightIndexedCoupon,
    pricer: FloatingRateCouponPricer,
) -> None:
    """# C++ parity: ``PricerSetter::visit`` for the overnight coupons (couponpricer.cpp:340-374)."""
    from pquantlib.cashflows.capped_floored_coupon import (  # noqa: PLC0415
        CappedFlooredOvernightIndexedCoupon,
    )
    from pquantlib.cashflows.overnight_indexed_coupon_pricer import (  # noqa: PLC0415
        ArithmeticAveragedOvernightIndexedCouponPricer,
        CompoundingOvernightIndexedCouponPricer,
        OvernightIndexedCouponPricer,
    )
    from pquantlib.cashflows.rate_averaging import RateAveraging  # noqa: PLC0415

    capped = isinstance(coupon, CappedFlooredOvernightIndexedCoupon)
    kind = "capped-floored overnight indexed coupon" if capped else "overnight indexed coupon"
    if capped:
        qassert.require(
            isinstance(pricer, OvernightIndexedCouponPricer), f"pricer not compatible with {kind}"
        )
    if coupon.averaging_method() == RateAveraging.Compound:
        compatible = isinstance(pricer, CompoundingOvernightIndexedCouponPricer)
    else:
        kind = f"arithmetic averaged {kind}"
        compatible = isinstance(pricer, ArithmeticAveragedOvernightIndexedCouponPricer)
    qassert.require(compatible, f"pricer not compatible with {kind}")
    coupon.set_pricer(pricer)
    if capped:
        _set_overnight_pricer(coupon.underlying(), pricer)
