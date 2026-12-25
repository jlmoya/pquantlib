"""CouponPricer hierarchy — pricers for floating-rate coupons.

# C++ parity: ql/cashflows/couponpricer.hpp + .cpp (v1.42.1).

The C++ hierarchy:

    FloatingRateCouponPricer (abstract, Observer+Observable)
      -> IborCouponPricer (abstract — capletVol, useIndexedCoupon)
            -> BlackIborCouponPricer (concrete — Black-vol with cap/floor)
      -> CmsCouponPricer (abstract)
            -> ...

Python port carve-outs:
- The MeanRevertingPricer mix-in is NOT ported. ``CmsCouponPricer`` lives
  in :mod:`pquantlib.cashflows.cms_coupon_pricer`.
- ``setCouponPricer`` / ``setCouponPricers`` free functions: simple
  variant ``set_coupon_pricer`` is provided for the most common case
  (one pricer applied to every floating coupon in the leg).

.. note:: This docstring used to say that ``OptionletVolatilityStructure``
   was not ported and that the cap / floor machinery in
   ``BlackIborCouponPricer`` was therefore "stubbed out". Both halves of
   that claim are stale. The optionlet vol structures were ported in
   Phase 8 (:mod:`pquantlib.termstructures.volatility.optionlet`), and
   ``BlackIborCouponPricer.caplet_rate`` / ``floorlet_rate`` /
   ``caplet_price`` / ``floorlet_price`` below are full Black / Bachelier
   implementations, not stubs. Only the abstract ``IborCouponPricer`` base
   still raises from those four methods, which is correct — the C++ base
   declares them pure virtual.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from pquantlib import qassert
from pquantlib.exceptions import LibraryException
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.patterns.observer import Observable
from pquantlib.payoffs import OptionType
from pquantlib.pricingengines.black_formula import (
    bachelier_black_formula,
    black_formula,
)
from pquantlib.termstructures.volatility.volatility_type import VolatilityType

if TYPE_CHECKING:
    from collections.abc import Iterable

    from pquantlib.cashflows.capped_floored_coupon import CappedFlooredOvernightIndexedCoupon
    from pquantlib.cashflows.cash_flow import CashFlow
    from pquantlib.cashflows.floating_rate_coupon import FloatingRateCoupon
    from pquantlib.cashflows.overnight_indexed_coupon import OvernightIndexedCoupon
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
# IborCouponPricer — base for IBOR-style coupons
# -----------------------------------------------------------------------


class IborCouponPricer(FloatingRateCouponPricer):
    """Base pricer for plain (non-capped / non-floored) IBOR coupons.

    The C++ class is abstract (capletPrice / capletRate / ... are pure
    virtual). Here, we make it instantiable and provide a trivial
    implementation: swaplet_rate = gearing * indexFixing + spread (no
    convexity adjustment, no cap/floor handling).

    Cap / floor methods raise LibraryException — they require an
    OptionletVolatilityStructure (deferred carve-out for L2-D).
    """

    def __init__(self, use_indexed_coupons: bool | None = None) -> None:
        """Construct an IborCouponPricer.

        ``use_indexed_coupons`` selects the index's natural fixing period
        instead of the par-coupon one; without it ``IborCoupon.Settings`` decides.
        """
        super().__init__()
        if use_indexed_coupons is None:
            # Local import: the coupon module imports this one.
            from pquantlib.cashflows.ibor_coupon import IborCoupon  # noqa: PLC0415

            use_indexed_coupons = not IborCoupon.Settings().using_at_par_coupons()
        self._coupon: FloatingRateCoupon | None = None
        self._gearing: float = 1.0
        self._spread: float = 0.0
        self._accrual_period: float = 0.0
        # ``None`` marks "no forecast curve" — set by BlackIborCouponPricer when
        # the index has no forwarding term structure (C++ Null<Real> discount_).
        self._discount: float | None = 1.0
        self._use_indexed_coupons: bool = use_indexed_coupons

    # --- pricer wiring -------------------------------------------------

    def initialize(self, coupon: FloatingRateCoupon) -> None:
        """Capture per-coupon state needed by the rate / price methods.

        C++ parity: ql/cashflows/couponpricer.cpp ``IborCouponPricer::initialize``.
        """
        self._coupon = coupon
        self._gearing = coupon.gearing()
        self._spread = coupon.spread()
        self._accrual_period = coupon.accrual_period()

    def uses_indexed_coupons(self) -> bool:
        """Whether this pricer forecasts over the index's natural period.

        C++ parity: ``IborCouponPricer::useIndexedCoupon()``
        (couponpricer.hpp). ``IborCoupon``'s cached-data accessors read the
        flag from here, exactly as C++ does.
        """
        return self._use_indexed_coupons

    def _adjusted_fixing(self, fixing: float | None = None) -> float:
        """Par-coupon-aware fixing (no convexity adjustment in the plain pricer).

        C++ parity: ``BlackIborCouponPricer::adjustedFixing``
        (couponpricer.cpp) — when no fixing is supplied it asks the coupon,
        and ``IborCoupon::indexFixing`` is where the recorded-fixing /
        par-span-forecast split lives. Here simplified: no Black-vol
        adjustment.

        C++ gates that split on ``IborCoupon::hasFixed()``
        (iborcoupon.cpp:93-108, declared public at iborcoupon.hpp:60). This
        pricer used to inline the par-coupon forecast and therefore had to ask
        the question itself; the forecast now lives on the coupon, so
        ``has_fixed`` lives there too, next to ``index_fixing`` which consults
        it. Nothing is decided here any more.
        """
        if fixing is None:
            qassert.require(self._coupon is not None, "coupon not set")
            assert self._coupon is not None
            fixing = self._coupon.index_fixing()
        return fixing

    # --- CouponPricer interface ----------------------------------------

    def swaplet_rate(self) -> float:
        """gearing * (adjusted) fixing + spread.

        C++ parity: ql/cashflows/couponpricer.hpp:215-217 (BlackIborCouponPricer
        inline; simplified — no Black-vol adjustment).
        """
        return self._gearing * self._adjusted_fixing() + self._spread

    def swaplet_price(self) -> float:
        qassert.require(self._discount is not None, "no forecast curve provided")
        assert self._discount is not None
        return self.swaplet_rate() * self._accrual_period * self._discount

    def caplet_price(self, effective_cap: float) -> float:
        del effective_cap
        msg = "caplet pricing requires OptionletVolatilityStructure (deferred carve-out)"
        raise LibraryException(msg)

    def caplet_rate(self, effective_cap: float) -> float:
        del effective_cap
        msg = "caplet pricing requires OptionletVolatilityStructure (deferred carve-out)"
        raise LibraryException(msg)

    def floorlet_price(self, effective_floor: float) -> float:
        del effective_floor
        msg = "floorlet pricing requires OptionletVolatilityStructure (deferred carve-out)"
        raise LibraryException(msg)

    def floorlet_rate(self, effective_floor: float) -> float:
        del effective_floor
        msg = "floorlet pricing requires OptionletVolatilityStructure (deferred carve-out)"
        raise LibraryException(msg)


# -----------------------------------------------------------------------
# BlackIborCouponPricer — Black-vol pricer (without cap/floor handling)
# -----------------------------------------------------------------------


class BlackIborCouponPricer(IborCouponPricer):
    """Black-formula IBOR coupon pricer with cap/floor (optionlet) support.

    C++ parity: ql/cashflows/couponpricer.hpp:111-146 + couponpricer.cpp:120-236.

    For plain swaplets the behaviour matches ``IborCouponPricer`` (par-coupon
    adjusted forecast). When an :class:`OptionletVolatilityStructure
    <pquantlib.termstructures.volatility.optionlet.optionlet_volatility_structure.OptionletVolatilityStructure>`
    is supplied, ``caplet_rate`` / ``floorlet_rate`` price the embedded
    optionlet via the Black (ShiftedLognormal) or Bachelier (Normal) formula —
    this is what drives ``CappedFlooredIborCoupon`` and the ``DigitalCoupon``
    call/put-spread replication (W12-B).

    # C++ parity divergences:
    # - The C++ ``timingAdjustment_`` (Black76 / BivariateLognormal) +
    #   ``adjustedFixing`` convexity correction is NOT ported. The base
    #   ``IborCouponPricer._adjusted_fixing`` (par-coupon span) is used as the
    #   Black forward, matching the C++ Black76 default for non-in-arrears
    #   coupons whose pay date differs from the index maturity (the common
    #   capped/floored case). In-arrears convexity is a deferred carve-out.
    # - C++ stores ``Handle<OptionletVolatilityStructure>``; we thread the
    #   structure directly (no relinkable-Handle indirection).
    """

    def __init__(
        self,
        caplet_vol: OptionletVolatilityStructure | None = None,
        use_indexed_coupons: bool | None = None,
    ) -> None:
        super().__init__(use_indexed_coupons)
        self._caplet_vol: OptionletVolatilityStructure | None = caplet_vol

    # --- vol wiring ----------------------------------------------------

    def caplet_volatility(self) -> OptionletVolatilityStructure | None:
        """C++ parity: ql/cashflows/couponpricer.hpp ``capletVolatility()``."""
        return self._caplet_vol

    def set_caplet_volatility(
        self, caplet_vol: OptionletVolatilityStructure | None = None
    ) -> None:
        """Re-link the optionlet vol surface and notify observers.

        C++ parity: ``IborCouponPricer::setCapletVolatility``.
        """
        self._caplet_vol = caplet_vol
        self.update()

    def initialize(self, coupon: FloatingRateCoupon) -> None:
        """Capture per-coupon state + the payment-date discount.

        C++ parity: ql/cashflows/couponpricer.cpp:120-136 — beyond the base
        ``IborCouponPricer::initialize`` this additionally caches the discount
        to the coupon's payment date (needed by ``caplet_price`` /
        ``floorlet_price``).
        """
        super().initialize(coupon)
        # Local import — see ``_par_coupon_fixing`` for the cycle note.
        from pquantlib.cashflows.ibor_coupon import IborCoupon  # noqa: PLC0415

        self._discount = 1.0
        if isinstance(coupon, IborCoupon):
            idx = coupon.ibor_index()
            get_ts = getattr(idx, "forecast_term_structure", None)
            ts = get_ts() if get_ts is not None else None
            if ts is None:
                # Discount unknown — flagged; checked lazily in *_price.
                self._discount = None
            else:
                payment_date = coupon.date()
                if payment_date > ts.reference_date():
                    self._discount = ts.discount(payment_date)

    # --- optionlet pricing ---------------------------------------------

    def _optionlet_rate(self, option_type: OptionType, eff_strike: float) -> float:
        """Optionlet (caplet/floorlet) rate via Black / Bachelier.

        C++ parity: ql/cashflows/couponpricer.cpp:138-168
        ``BlackIborCouponPricer::optionletRate``.
        """
        qassert.require(self._coupon is not None, "coupon not set")
        assert self._coupon is not None
        fixing_date = self._coupon.fixing_date()
        today = ObservableSettings().evaluation_date_or_today()
        if fixing_date <= today:
            # the amount is determined — intrinsic value
            if option_type == OptionType.Call:
                a = self._coupon.index_fixing()
                b = eff_strike
            else:
                a = eff_strike
                b = self._coupon.index_fixing()
            return max(a - b, 0.0)
        # not yet determined — use the Black/Bachelier model
        qassert.require(self._caplet_vol is not None, "missing optionlet volatility")
        assert self._caplet_vol is not None
        std_dev = math.sqrt(self._caplet_vol.black_variance(fixing_date, eff_strike))
        shift = self._caplet_vol.displacement()
        shifted_ln = self._caplet_vol.volatility_type() == VolatilityType.ShiftedLognormal
        forward = self._adjusted_fixing()
        if shifted_ln:
            return black_formula(option_type, eff_strike, forward, std_dev, 1.0, shift)
        return bachelier_black_formula(option_type, eff_strike, forward, std_dev, 1.0)

    def caplet_rate(self, effective_cap: float) -> float:
        """``gearing * optionletRate(Call, effCap)``.

        C++ parity: ql/cashflows/couponpricer.hpp:224-226 — the gearing scales
        the (raw-fixing) optionlet rate up to the geared-coupon convention.
        """
        return self._gearing * self._optionlet_rate(OptionType.Call, effective_cap)

    def floorlet_rate(self, effective_floor: float) -> float:
        """``gearing * optionletRate(Put, effFloor)``.

        C++ parity: ql/cashflows/couponpricer.hpp:235-237.
        """
        return self._gearing * self._optionlet_rate(OptionType.Put, effective_floor)

    def caplet_price(self, effective_cap: float) -> float:
        """``capletRate * accrualPeriod * discount``.

        C++ parity: ql/cashflows/couponpricer.hpp:219-222.
        """
        qassert.require(self._discount is not None, "no forecast curve provided")
        assert self._discount is not None
        return self.caplet_rate(effective_cap) * self._accrual_period * self._discount

    def floorlet_price(self, effective_floor: float) -> float:
        """``floorletRate * accrualPeriod * discount``.

        C++ parity: ql/cashflows/couponpricer.hpp:229-232.
        """
        qassert.require(self._discount is not None, "no forecast curve provided")
        assert self._discount is not None
        return self.floorlet_rate(effective_floor) * self._accrual_period * self._discount


# -----------------------------------------------------------------------
# Leg-wide pricer attach helper
# -----------------------------------------------------------------------


def set_coupon_pricer(leg: Iterable[CashFlow], pricer: FloatingRateCouponPricer) -> None:
    """Attach a single pricer to every floating coupon in ``leg``.

    C++ parity: ql/cashflows/couponpricer.cpp ``setCouponPricer(leg, pricer)``.
    Non-FloatingRateCoupon entries are skipped silently. An overnight coupon
    takes only a pricer for its averaging method.
    """
    # Local imports to avoid a cycle with the coupon modules.
    from pquantlib.cashflows.capped_floored_coupon import (  # noqa: PLC0415
        CappedFlooredOvernightIndexedCoupon,
    )
    from pquantlib.cashflows.floating_rate_coupon import FloatingRateCoupon  # noqa: PLC0415
    from pquantlib.cashflows.overnight_indexed_coupon import OvernightIndexedCoupon  # noqa: PLC0415

    for cf in leg:
        if isinstance(cf, OvernightIndexedCoupon | CappedFlooredOvernightIndexedCoupon):
            _set_overnight_pricer(cf, pricer)
        elif isinstance(cf, FloatingRateCoupon):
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
    )
    from pquantlib.cashflows.rate_averaging import RateAveraging  # noqa: PLC0415

    capped = isinstance(coupon, CappedFlooredOvernightIndexedCoupon)
    kind = "capped-floored overnight indexed coupon" if capped else "overnight indexed coupon"
    if coupon.averaging_method() == RateAveraging.Compound:
        compatible = isinstance(pricer, CompoundingOvernightIndexedCouponPricer)
    else:
        kind = f"arithmetic averaged {kind}"
        compatible = isinstance(pricer, ArithmeticAveragedOvernightIndexedCouponPricer)
    qassert.require(compatible, f"pricer not compatible with {kind}")
    coupon.set_pricer(pricer)
    if capped:
        _set_overnight_pricer(coupon.underlying(), pricer)
