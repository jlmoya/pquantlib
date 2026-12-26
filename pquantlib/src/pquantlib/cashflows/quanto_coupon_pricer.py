"""BlackIborQuantoCouponPricer — quanto-adjusted IBOR coupon pricer.

# C++ parity: ql/experimental/coupons/quantocouponpricer.hpp + .cpp (v1.44.1).

The quanto adjustment of Hull (6th ed., p. 642, generalised to shifted-lognormal
and normal caplet volatilities) is applied to the fixing before the adjustments
of the base pricer. Coupons, caplets and floorlets all use the adjusted fixing.
"""

from __future__ import annotations

from pquantlib import qassert
from pquantlib.cashflows.coupon_pricer import BlackIborCouponPricer
from pquantlib.math import ieee
from pquantlib.patterns.observer import observe
from pquantlib.quotes.quote import Quote
from pquantlib.termstructures.volatility.equity_fx.black_vol_term_structure import (
    BlackVolTermStructure,
)
from pquantlib.termstructures.volatility.optionlet.optionlet_volatility_structure import (
    OptionletVolatilityStructure,
)
from pquantlib.termstructures.volatility.volatility_type import VolatilityType


class BlackIborQuantoCouponPricer(BlackIborCouponPricer):
    """Quanto-adjusted Black IBOR coupon pricer."""

    def __init__(
        self,
        fx_rate_black_volatility: BlackVolTermStructure,
        underlying_fx_correlation: Quote,
        caplet_volatility: OptionletVolatilityStructure,
    ) -> None:
        super().__init__(caplet_volatility)
        self._fx_rate_black_volatility: BlackVolTermStructure = fx_rate_black_volatility
        self._underlying_fx_correlation: Quote = underlying_fx_correlation
        observe(self, fx_rate_black_volatility)
        observe(self, underlying_fx_correlation)

    def _adjusted_fixing(self, fixing: float | None = None) -> float:
        """The quanto adjustment first, then those of the base pricer.

        # C++ parity: BlackIborQuantoCouponPricer::adjustedFixing (quantocouponpricer.cpp:31-66).
        """
        assert self._coupon is not None
        if fixing is None:
            fixing = self._coupon.index_fixing()

        d1 = self._coupon.fixing_date()
        qassert.require(self._caplet_vol is not None, "missing optionlet volatility")
        assert self._caplet_vol is not None

        if d1 > self._caplet_vol.reference_date():
            t1 = self._caplet_vol.time_from_reference(d1)
            fxsigma = self._fx_rate_black_volatility.black_vol(d1, fixing, True)
            sigma = self._caplet_vol.volatility(d1, fixing)
            rho = self._underlying_fx_correlation.value()

            # Hull, 6th edition, page 642, generalised to shifted lognormal and normal volatilities
            if self._caplet_vol.volatility_type() == VolatilityType.ShiftedLognormal:
                d_quanto_adj = ieee.exp(sigma * fxsigma * rho * t1)
                shift = self._caplet_vol.displacement()
                fixing = (fixing + shift) * d_quanto_adj - shift
            else:
                fixing += sigma * fxsigma * rho * t1

        return super()._adjusted_fixing(fixing)
