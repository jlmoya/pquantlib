"""CPICouponPricer — analytic / Black pricer for CPI coupons.

# C++ parity: ql/cashflows/cpicouponpricer.{hpp,cpp} (v1.42.1).

C++ class hierarchy:

    InflationCouponPricer (abstract)
      -> CPICouponPricer    (concrete swaplet; cap/floor needs vol surface)

C++ has models for the caplets and floorlets of YoY coupons only. ``BlackCPICouponPricer``
is an addition of this port.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from pquantlib import qassert
from pquantlib.cashflows.inflation_coupon_pricer import InflationCouponPricer
from pquantlib.exceptions import LibraryException
from pquantlib.math.ieee import sqrt
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.patterns.observer import observe
from pquantlib.payoffs import OptionType
from pquantlib.pricingengines.black_formula import black_formula
from pquantlib.termstructures.relinkable_yield_term_structure import linked
from pquantlib.time.date import Date

if TYPE_CHECKING:
    from pquantlib.cashflows.cpi_coupon import CPICoupon
    from pquantlib.cashflows.inflation_coupon import InflationCoupon
    from pquantlib.termstructures.protocols import YieldTermStructureProtocol
    from pquantlib.termstructures.volatility.inflation.cpi_volatility_surface import CPIVolatilitySurface


class CPICouponPricer(InflationCouponPricer):
    """Analytic CPI-coupon pricer.

    # C++ parity: ``CPICouponPricer`` in cpicouponpricer.hpp.

    Swaplet rate is the simple ``gearing * indexRatio(end)`` product —
    i.e. ``fixedRate * (CPI(end) / CPI(base))``. Cap/floor rates require
    a ``CPIVolatilitySurface`` and a model, see ``_optionlet_price_imp``.
    """

    def __init__(
        self,
        nominal_term_structure: YieldTermStructureProtocol | None = None,
        caplet_vol: CPIVolatilitySurface | None = None,
    ) -> None:
        super().__init__()
        self._nominal_term_structure: YieldTermStructureProtocol | None = nominal_term_structure
        self._caplet_vol: CPIVolatilitySurface | None = caplet_vol
        observe(self, caplet_vol)
        observe(self, nominal_term_structure)
        # Per-coupon state populated by ``initialize``:
        self._coupon: CPICoupon | None = None
        self._gearing: float = 0.0
        self._discount: float | None = 1.0

    # ---- inspectors --------------------------------------------------

    def caplet_volatility(self) -> CPIVolatilitySurface | None:
        """C++ parity: ql/cashflows/cpicouponpricer.hpp:46-48 (inline)."""
        return self._caplet_vol

    def nominal_term_structure(self) -> YieldTermStructureProtocol | None:
        """C++ parity: ql/cashflows/cpicouponpricer.hpp:50-52 (inline)."""
        return self._nominal_term_structure

    def set_caplet_volatility(self, caplet_vol: CPIVolatilitySurface | None) -> None:
        """C++ parity: ql/cashflows/cpicouponpricer.cpp:38-43.

        As in C++, the pricer stays registered with the surface that it had, and does not notify.
        """
        qassert.require(caplet_vol is not None, "empty capletVol handle")
        self._caplet_vol = caplet_vol
        observe(self, caplet_vol)

    # ---- pricer wiring -----------------------------------------------

    def initialize(self, coupon: InflationCoupon) -> None:
        """Capture per-coupon state.

        # C++ parity: ql/cashflows/cpicouponpricer.cpp:110-126.
        # The C++ code casts to ``CPICoupon*``; we use Python isinstance.
        """
        # Local import for the coupon ↔ pricer cycle.
        from pquantlib.cashflows.cpi_coupon import CPICoupon  # noqa: PLC0415

        qassert.require(
            isinstance(coupon, CPICoupon),
            "CPICouponPricer requires a CPICoupon",
        )
        assert isinstance(coupon, CPICoupon)
        self._coupon = coupon
        self._gearing = coupon.fixed_rate()
        self._payment_date = coupon.date()

        # Discount = nominal_TS.discount(payment_date), if a curve is set
        # and the payment is after its reference date. Mark None == invalid
        # for prices (allows rate methods to work without a curve).
        self._discount = 1.0
        curve = linked(self._nominal_term_structure)
        if curve is None:
            self._discount = None
        elif self._payment_date > curve.reference_date():
            self._discount = curve.discount(self._payment_date)

    # ---- InflationCouponPricer interface -----------------------------

    def swaplet_rate(self) -> float:
        """``gearing * indexRatio(end)`` == ``fixedRate * CPI(end)/CPI(base)``.

        # C++ parity: ql/cashflows/cpicouponpricer.cpp:135-137 — delegates
        # to ``accrued_rate(accrualEndDate)``.
        """
        return self.accrued_rate(self._coupon_required().accrual_end_date())

    def swaplet_price(self) -> float:
        """``swaplet_rate * accrual_period * discount``.

        # C++ parity: ql/cashflows/cpicouponpricer.cpp:129-132.
        """
        qassert.require(
            self._discount is not None,
            "no nominal term structure provided",
        )
        assert self._discount is not None
        return self.swaplet_rate() * self._coupon_required().accrual_period() * self._discount

    def caplet_price(self, effective_cap: float) -> float:
        """C++ parity: ql/cashflows/cpicouponpricer.cpp:51-54."""
        return self._gearing * self._optionlet_price(OptionType.Call, effective_cap)

    def caplet_rate(self, effective_cap: float) -> float:
        """C++ parity: ql/cashflows/cpicouponpricer.cpp:61-63."""
        return self._gearing * self._optionlet_rate(OptionType.Call, effective_cap)

    def floorlet_price(self, effective_floor: float) -> float:
        """C++ parity: ql/cashflows/cpicouponpricer.cpp:46-49."""
        return self._gearing * self._optionlet_price(OptionType.Put, effective_floor)

    def floorlet_rate(self, effective_floor: float) -> float:
        """C++ parity: ql/cashflows/cpicouponpricer.cpp:57-59."""
        return self._gearing * self._optionlet_rate(OptionType.Put, effective_floor)

    # ---- CPI-specific accessors --------------------------------------

    def accrued_rate(self, settlement_date: Date) -> float:
        """``gearing * indexRatio(d)`` — rate at an arbitrary settlement date.

        # C++ parity: ql/cashflows/cpicouponpricer.cpp:140-142.
        """
        return self._gearing * self._coupon_required().index_ratio(settlement_date)

    # ---- helpers / internal ------------------------------------------

    def _coupon_required(self) -> CPICoupon:
        qassert.require(self._coupon is not None, "coupon not initialized")
        assert self._coupon is not None
        return self._coupon

    def _optionlet_price(self, option_type: OptionType, eff_strike: float) -> float:
        """C++ parity: ql/cashflows/cpicouponpricer.cpp:74-78."""
        qassert.require(
            self._discount is not None,
            "no nominal term structure provided",
        )
        assert self._discount is not None
        cpn = self._coupon_required()
        return self._optionlet_rate(option_type, eff_strike) * cpn.accrual_period() * self._discount

    def _optionlet_rate(self, option_type: OptionType, eff_strike: float) -> float:
        """The intrinsic value once the coupon has fixed, before that what the model of a subclass gives.

        # C++ parity: ``CPICouponPricer::optionletRate`` (cpicouponpricer.cpp:81-107).
        """
        coupon = self._coupon_required()
        fixing_date = coupon.fixing_date()
        if fixing_date <= ObservableSettings().evaluation_date_or_today():
            fixing = coupon.index_fixing()
            return max(fixing - eff_strike if option_type == OptionType.Call else eff_strike - fixing, 0.0)
        qassert.require(self._caplet_vol is not None, "missing optionlet volatility")
        assert self._caplet_vol is not None
        std_dev = sqrt(self._caplet_vol.total_variance(fixing_date, eff_strike))
        return self._optionlet_price_imp(
            option_type, eff_strike, coupon.index_ratio(coupon.accrual_end_date()), std_dev
        )

    def _optionlet_price_imp(
        self, option_type: OptionType, strike: float, forward: float, std_dev: float
    ) -> float:
        """The undiscounted price of the optionlet, for subclasses.

        # C++ parity: ``CPICouponPricer::optionletPriceImp`` (cpicouponpricer.cpp:66-71).
        """
        del option_type, strike, forward, std_dev
        raise LibraryException("you must implement this to get a vol-dependent price")


class BlackCPICouponPricer(CPICouponPricer):
    """CPI caplets and floorlets by the Black formula on the index ratio.

    C++ has no CPI pricer with a model. This one is what its base class asks a user to write.
    """

    def _optionlet_price_imp(
        self, option_type: OptionType, strike: float, forward: float, std_dev: float
    ) -> float:
        return black_formula(option_type, strike, forward, std_dev)
