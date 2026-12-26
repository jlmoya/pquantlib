"""YoYInflationCouponPricer — analytic + Black/Bachelier YoY pricers.

# C++ parity: ql/cashflows/inflationcouponpricer.{hpp,cpp} (v1.42.1) —
# YoYInflationCouponPricer + BlackYoYInflationCouponPricer +
# UnitDisplacedBlackYoYInflationCouponPricer + BachelierYoYInflationCouponPricer.

The base ``YoYInflationCouponPricer`` already handles swaplet rate /
price (no vol surface needed). The three subclasses differ only in
``optionletPriceImp``:

* ``BlackYoYInflationCouponPricer`` — ``blackFormula(opt, K, F, stdDev)``.
* ``UnitDisplacedBlackYoYInflationCouponPricer`` — Black with
  ``K' = K + 1, F' = F + 1`` (handles negative-rate cap/floor).
* ``BachelierYoYInflationCouponPricer`` — Bachelier (normal-model) formula.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from pquantlib import qassert
from pquantlib.cashflows.inflation_coupon_pricer import InflationCouponPricer
from pquantlib.exceptions import LibraryException
from pquantlib.math.ieee import sqrt
from pquantlib.patterns.observer import observe
from pquantlib.payoffs import OptionType
from pquantlib.pricingengines.black_formula import (
    bachelier_black_formula,
    black_formula,
)
from pquantlib.termstructures.relinkable_yield_term_structure import linked
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

if TYPE_CHECKING:
    from pquantlib.cashflows.inflation_coupon import InflationCoupon
    from pquantlib.cashflows.yoy_inflation_coupon import YoYInflationCoupon
    from pquantlib.termstructures.protocols import YieldTermStructureProtocol
    from pquantlib.termstructures.volatility.inflation.yoy_optionlet_volatility_surface import (
        YoYOptionletVolatilitySurface,
    )


class YoYInflationCouponPricer(InflationCouponPricer):
    """Analytic swaplet pricer for ``YoYInflationCoupon``.

    # C++ parity: ``YoYInflationCouponPricer`` in inflationcouponpricer.hpp:88-142.

    The base class can already price swaplets (no vol needed). Cap/floor
    methods require an optionlet-volatility surface — they raise here
    unless overridden by Black/Bachelier/UnitDisplaced subclasses with a
    surface wired in.
    """

    def __init__(
        self,
        nominal_term_structure: YieldTermStructureProtocol | None = None,
        caplet_vol: YoYOptionletVolatilitySurface | None = None,
    ) -> None:
        super().__init__()
        self._nominal_term_structure: YieldTermStructureProtocol | None = nominal_term_structure
        self._caplet_vol: YoYOptionletVolatilitySurface | None = caplet_vol
        observe(self, caplet_vol)
        observe(self, nominal_term_structure)
        # Per-coupon state populated by ``initialize``:
        self._coupon: YoYInflationCoupon | None = None
        self._gearing: float = 1.0
        self._spread: float = 0.0
        self._discount: float | None = 1.0

    # ---- inspectors --------------------------------------------------

    def caplet_volatility(self) -> YoYOptionletVolatilitySurface | None:
        """C++ parity: ql/cashflows/inflationcouponpricer.hpp:97-99 (inline)."""
        return self._caplet_vol

    def nominal_term_structure(self) -> YieldTermStructureProtocol | None:
        """C++ parity: ql/cashflows/inflationcouponpricer.hpp:101-103 (inline)."""
        return self._nominal_term_structure

    def set_caplet_volatility(self, caplet_vol: YoYOptionletVolatilitySurface | None) -> None:
        """C++ parity: ql/cashflows/inflationcouponpricer.cpp:52-57.

        As in C++, the pricer stays registered with the surface that it had, and does not notify.
        """
        qassert.require(caplet_vol is not None, "empty capletVol handle")
        self._caplet_vol = caplet_vol
        observe(self, caplet_vol)

    # ---- pricer wiring -----------------------------------------------

    def initialize(self, coupon: InflationCoupon) -> None:
        """C++ parity: ql/cashflows/inflationcouponpricer.cpp:136-154."""
        # Local import for the coupon ↔ pricer cycle.
        from pquantlib.cashflows.yoy_inflation_coupon import YoYInflationCoupon  # noqa: PLC0415

        qassert.require(
            isinstance(coupon, YoYInflationCoupon),
            "year-on-year inflation coupon needed",
        )
        assert isinstance(coupon, YoYInflationCoupon)
        self._coupon = coupon
        self._gearing = coupon.gearing()
        self._spread = coupon.spread()
        self._payment_date = coupon.date()

        self._discount = 1.0
        curve = linked(self._nominal_term_structure)
        if curve is None:
            self._discount = None
        elif self._payment_date > curve.reference_date():
            self._discount = curve.discount(self._payment_date)

    # ---- InflationCouponPricer interface -----------------------------

    def swaplet_rate(self) -> float:
        """``gearing * adjustedFixing + spread``.

        # C++ parity: ql/cashflows/inflationcouponpricer.cpp:163-169.
        """
        return self._gearing * self.adjusted_fixing() + self._spread

    def swaplet_price(self) -> float:
        """``swaplet_rate * accrual_period * discount``.

        # C++ parity: ql/cashflows/inflationcouponpricer.cpp:157-160.
        """
        qassert.require(
            self._discount is not None,
            "no nominal term structure provided",
        )
        assert self._discount is not None
        return self.swaplet_rate() * self._coupon_required().accrual_period() * self._discount

    def caplet_price(self, effective_cap: float) -> float:
        """C++ parity: ql/cashflows/inflationcouponpricer.cpp:65-68."""
        return self._gearing * self._optionlet_price(OptionType.Call, effective_cap)

    def caplet_rate(self, effective_cap: float) -> float:
        """C++ parity: ql/cashflows/inflationcouponpricer.cpp:75-77."""
        return self._gearing * self._optionlet_rate(OptionType.Call, effective_cap)

    def floorlet_price(self, effective_floor: float) -> float:
        """C++ parity: ql/cashflows/inflationcouponpricer.cpp:60-63."""
        return self._gearing * self._optionlet_price(OptionType.Put, effective_floor)

    def floorlet_rate(self, effective_floor: float) -> float:
        """C++ parity: ql/cashflows/inflationcouponpricer.cpp:71-73."""
        return self._gearing * self._optionlet_rate(OptionType.Put, effective_floor)

    # ---- adjusted-fixing hook ----------------------------------------

    def adjusted_fixing(self, fixing: float | None = None) -> float:
        """No convexity adjustment in the base class.

        # C++ parity: ql/cashflows/inflationcouponpricer.cpp:126-133.
        """
        if fixing is None:
            fixing = self._coupon_required().index_fixing()
        return fixing

    # ---- helpers / internal ------------------------------------------

    def _coupon_required(self) -> YoYInflationCoupon:
        qassert.require(self._coupon is not None, "coupon not initialized")
        assert self._coupon is not None
        return self._coupon

    def _optionlet_price(self, option_type: OptionType, eff_strike: float) -> float:
        """C++ parity: ql/cashflows/inflationcouponpricer.cpp:89-93."""
        qassert.require(
            self._discount is not None,
            "no nominal term structure provided",
        )
        assert self._discount is not None
        cpn = self._coupon_required()
        return self._optionlet_rate(option_type, eff_strike) * cpn.accrual_period() * self._discount

    def _optionlet_rate(self, option_type: OptionType, eff_strike: float) -> float:
        """The intrinsic value of what the surface knows the fixing of, else what the model of a subclass gives.

        # C++ parity: ``YoYInflationCouponPricer::optionletRate`` (inflationcouponpricer.cpp:96-123). It asks an
        # empty handle for its base date before it checks for one.
        """
        coupon = self._coupon_required()
        fixing_date = coupon.fixing_date()
        volatility = self._caplet_vol
        qassert.require(volatility is not None, "empty Handle cannot be dereferenced")
        assert volatility is not None
        if fixing_date <= volatility.base_date():
            fixing = coupon.index_fixing()
            return max(fixing - eff_strike if option_type == OptionType.Call else eff_strike - fixing, 0.0)
        std_dev = sqrt(volatility.total_variance(fixing_date, eff_strike, Period(0, TimeUnit.Days)))
        return self._optionlet_price_imp(option_type, eff_strike, self.adjusted_fixing(), std_dev)

    def _optionlet_price_imp(
        self,
        option_type: OptionType,
        strike: float,
        forward: float,
        std_dev: float,
    ) -> float:
        """Subclass hook — raise in the base class.

        # C++ parity: ql/cashflows/inflationcouponpricer.cpp:80-86 —
        # ``QL_FAIL("you must implement this to get a vol-dependent price")``.
        """
        del option_type, strike, forward, std_dev
        raise LibraryException("you must implement this to get a vol-dependent price")


# -----------------------------------------------------------------------
# Black / UnitDisplaced-Black / Bachelier specialisations
# -----------------------------------------------------------------------


class BlackYoYInflationCouponPricer(YoYInflationCouponPricer):
    """Lognormal-Black YoY optionlet pricer.

    # C++ parity: ``BlackYoYInflationCouponPricer`` in
    # inflationcouponpricer.hpp:146-162.
    """

    def _optionlet_price_imp(
        self,
        option_type: OptionType,
        strike: float,
        forward: float,
        std_dev: float,
    ) -> float:
        """C++ parity: ql/cashflows/inflationcouponpricer.cpp:178-188."""
        return black_formula(option_type, strike, forward, std_dev)


class UnitDisplacedBlackYoYInflationCouponPricer(YoYInflationCouponPricer):
    """Unit-displaced Black YoY pricer (handles negative rates).

    # C++ parity: ``UnitDisplacedBlackYoYInflationCouponPricer`` in
    # inflationcouponpricer.hpp:166-182.
    """

    def _optionlet_price_imp(
        self,
        option_type: OptionType,
        strike: float,
        forward: float,
        std_dev: float,
    ) -> float:
        """C++ parity: ql/cashflows/inflationcouponpricer.cpp:190-200."""
        return black_formula(option_type, strike + 1.0, forward + 1.0, std_dev)


class BachelierYoYInflationCouponPricer(YoYInflationCouponPricer):
    """Bachelier-formula (normal model) YoY pricer.

    # C++ parity: ``BachelierYoYInflationCouponPricer`` in
    # inflationcouponpricer.hpp:186-202.
    """

    def _optionlet_price_imp(
        self,
        option_type: OptionType,
        strike: float,
        forward: float,
        std_dev: float,
    ) -> float:
        """C++ parity: ql/cashflows/inflationcouponpricer.cpp:202-211."""
        return bachelier_black_formula(option_type, strike, forward, std_dev)
