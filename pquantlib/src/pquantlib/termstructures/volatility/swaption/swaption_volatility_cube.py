"""SwaptionVolatilityCube — abstract Xabr-style swaption vol cube.

# C++ parity: ql/termstructures/volatility/swaption/swaptionvolcube.{hpp,cpp}
# (v1.43).

Extends :class:`SwaptionVolatilityDiscrete` with a strike-spread
dimension. The cube is the standard Xabr scaffolding: an ATM vol
surface (handle to a ``SwaptionVolatilityStructure``) plus a
``(option_tenor, swap_tenor, strike_spread)`` grid of vol-spread Quotes.

Subclasses (``SabrSwaptionVolatilityCube``,
``InterpolatedSwaptionVolatilityCube``) implement
:meth:`smile_section_impl` to return a :class:`SmileSection` at any
``(option_time, swap_length)``.

The cube routes ``_volatility_impl(t, s, K)`` through the smile section
via ``smile_section_impl(t, s).volatility(K)`` — matching the C++
behaviour in ``swaptionvolcube.hpp:118-130``.

The cube takes its reference date from the ATM structure and moves with it.
"""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from pquantlib import qassert
from pquantlib.indexes.swap_index import SwapIndex
from pquantlib.patterns.observer import Observable
from pquantlib.quotes.quote import Quote
from pquantlib.termstructures.volatility.smile_section import SmileSection
from pquantlib.termstructures.volatility.swaption.swaption_volatility_discrete import (
    SwaptionVolatilityDiscrete,
)
from pquantlib.termstructures.volatility.swaption.swaption_volatility_structure import (
    SwaptionVolatilityStructure,
)
from pquantlib.termstructures.volatility.volatility_type import VolatilityType
from pquantlib.time.date import Date
from pquantlib.time.period import Period
from pquantlib.utilities.data_formatters import ordinal


@runtime_checkable
class AtmSwapIndexProtocol(Protocol):
    """Anything that exposes ``tenor()`` and ``fixing(date) -> float``.

    C++ takes a ``SwapIndex`` only, and asks it for the rate of each swap tenor.
    Another object that satisfies this protocol answers for all tenors alike.
    """

    def tenor(self) -> Period: ...

    def fixing(self, fixing_date: Date, forecast_todays_fixing: bool = False) -> float: ...


class SwaptionVolatilityCube(SwaptionVolatilityDiscrete):
    """Abstract Xabr-style swaption volatility cube.

    Args:
        atm_vol_structure: ATM-vol-only surface (a
            :class:`SwaptionVolatilityStructure`). The cube layers
            strike-spread vols on top of it.
        option_tenors: vector of option expiries (ascending Periods).
        swap_tenors: vector of swap tenors (ascending Periods).
        strike_spreads: vector of strike-spread offsets relative to the
            ATM forward at each grid point (must be strictly ascending).
        vol_spreads: row-major ``(option_tenors x swap_tenors) x
            strike_spreads`` matrix of vol-spread :class:`Quote` objects.
            Each row contains the strike-spread vols for one
            ``(option_tenor, swap_tenor)`` pair.
        swap_index_base: long-tenor :class:`SwapIndex` for ATM-strike
            queries when ``swap_tenor > short_swap_index_base.tenor()``.
        short_swap_index_base: short-tenor :class:`SwapIndex` for the
            opposite case.
        vega_weighted_smile_fit: passed to subclass fitters (Sabr cube).
    """

    def __init__(
        self,
        *,
        atm_vol_structure: SwaptionVolatilityStructure,
        option_tenors: Sequence[Period],
        swap_tenors: Sequence[Period],
        strike_spreads: Sequence[float],
        vol_spreads: Sequence[Sequence[Quote]],
        swap_index_base: SwapIndex | AtmSwapIndexProtocol,
        short_swap_index_base: SwapIndex | AtmSwapIndexProtocol,
        vega_weighted_smile_fit: bool = False,
    ) -> None:
        super().__init__(
            business_day_convention=atm_vol_structure.business_day_convention(),
            option_tenors=option_tenors,
            swap_tenors=swap_tenors,
            calendar=atm_vol_structure.calendar(),
            day_counter=atm_vol_structure.day_counter(),
            settlement_days=0,
        )
        self._atm_vol: SwaptionVolatilityStructure = atm_vol_structure
        for i in range(1, len(strike_spreads)):
            qassert.require(
                strike_spreads[i - 1] < strike_spreads[i],
                f"non increasing strike spreads: {ordinal(i)} is {strike_spreads[i - 1]:g}, "
                f"{ordinal(i + 1)} is {strike_spreads[i]:g}",
            )
        n_cells = len(option_tenors) * len(swap_tenors)
        n_strikes = len(strike_spreads)
        qassert.require(len(vol_spreads) > 0, "empty vol spreads matrix")
        qassert.require(
            len(vol_spreads) == n_cells,
            "mismatch between number of option tenors * swap tenors "
            f"({n_cells}) and number of rows ({len(vol_spreads)})",
        )
        for i, row in enumerate(vol_spreads):
            qassert.require(
                len(row) == n_strikes,
                f"mismatch between number of strikes ({n_strikes}) and number of columns "
                f"({len(row)}) in the {ordinal(i + 1)} row",
            )
        atm_vol_structure.register_with(self)
        atm_vol_structure.enable_extrapolation()
        for index in (swap_index_base, short_swap_index_base):
            if isinstance(index, Observable):
                index.register_with(self)
        qassert.require(
            short_swap_index_base.tenor() <= swap_index_base.tenor(),
            f"short index tenor ({short_swap_index_base.tenor()}) is not less or equal than "
            f"index tenor ({swap_index_base.tenor()})",
        )

        self._strike_spreads: list[float] = list(strike_spreads)
        # Flatten vol-spreads matrix into row-major list-of-lists for
        # quick ``(j*n_swap + k)`` indexing (mirrors C++).
        self._vol_spreads: list[list[Quote]] = [list(r) for r in vol_spreads]
        self._swap_index_base: SwapIndex | AtmSwapIndexProtocol = swap_index_base
        self._short_swap_index_base: SwapIndex | AtmSwapIndexProtocol = short_swap_index_base
        self._vega_weighted_smile_fit: bool = vega_weighted_smile_fit
        # Register as observer of each spread Quote so any update fires
        # this cube's notify chain.
        for row in self._vol_spreads:
            for q in row:
                q.register_with(self)

    # --- inspectors --------------------------------------------------------

    def strike_spreads(self) -> list[float]:
        return list(self._strike_spreads)

    def vol_spreads(self) -> list[list[Quote]]:
        return [list(r) for r in self._vol_spreads]

    def swap_index_base(self) -> SwapIndex | AtmSwapIndexProtocol:
        return self._swap_index_base

    def short_swap_index_base(self) -> SwapIndex | AtmSwapIndexProtocol:
        return self._short_swap_index_base

    def vega_weighted_smile_fit(self) -> bool:
        return self._vega_weighted_smile_fit

    def atm_vol(self) -> SwaptionVolatilityStructure:
        return self._atm_vol

    # --- ATM strike --------------------------------------------------------

    def atm_strike(self, option: Date | Period, swap_tenor: Period) -> float:
        """The swap rate at the option date (or tenor) for a swap of ``swap_tenor``.

        # C++ parity: SwaptionVolatilityCube::atmStrike (swaptionvolcube.cpp:89-144).
        """
        option_date = self.option_date_from_tenor(option) if isinstance(option, Period) else option
        index = (
            self._swap_index_base
            if swap_tenor > self._short_swap_index_base.tenor()
            else self._short_swap_index_base
        )
        if isinstance(index, SwapIndex):
            # A plain SwapIndex, as in C++, also when the base is one of its subclasses.
            index = SwapIndex.clone_with_tenor(index, swap_tenor)
        return index.fixing(option_date)

    # --- LazyObject interface ----------------------------------------------

    def _required_number_of_strikes(self) -> int:
        return 2

    def _perform_calculations(self) -> None:
        required = self._required_number_of_strikes()
        qassert.require(
            len(self._strike_spreads) >= required,
            f"too few strikes ({len(self._strike_spreads)}) required are at least {required}",
        )
        super()._perform_calculations()

    # --- subclass hooks ----------------------------------------------------

    @abstractmethod
    def smile_section_impl(
        self,
        option_time: float,
        swap_length: float,
    ) -> SmileSection:
        """Subclass: return the SmileSection at ``(option_time, swap_length)``."""

    def smile_section(  # pyright: ignore[reportIncompatibleMethodOverride]
        self,
        option_expiry: Period | Date | float,
        swap_tenor: Period | float,
        extrapolate: bool = False,
    ) -> SmileSection:
        """Return the smile section at ``(option_expiry, swap_tenor)``.

        # C++ parity: SwaptionVolatilityStructure::smileSection (lifted
        # via the ``using ::smileSection;`` declaration in the cube
        # header).
        """
        self.check_swap_tenor(swap_tenor, extrapolate)
        if isinstance(option_expiry, Period):
            option_expiry = self.option_date_from_tenor(option_expiry)
        if isinstance(option_expiry, Date):
            self.check_range(option_expiry, extrapolate)
            t = self.time_from_reference(option_expiry)
        else:
            self.check_time_range(option_expiry, extrapolate)
            t = float(option_expiry)
        length = (
            self.swap_length(swap_tenor) if isinstance(swap_tenor, Period) else swap_tenor
        )
        return self.smile_section_impl(t, length)

    # --- volatility dispatch -----------------------------------------------

    def _volatility_impl(
        self, option_time: float, swap_length: float, strike: float
    ) -> float:
        # C++ parity: SwaptionVolatilityCube::volatilityImpl
        return self.smile_section_impl(option_time, swap_length).volatility(strike)

    def _shift_impl(self, option_time: float, swap_length: float) -> float:
        # C++ parity: SwaptionVolatilityCube::shiftImpl
        # Cube shifts come from the ATM structure.
        return self._atm_vol.shift(option_time, swap_length)

    # --- TermStructure interface (delegate to ATM surface) ----------------

    def reference_date(self) -> Date:
        # C++ sets up the pillars before this override is in place, so from the evaluation date.
        if not hasattr(self, "_atm_vol"):
            return super().reference_date()
        return self._atm_vol.reference_date()

    def settlement_days(self) -> int:
        return self._atm_vol.settlement_days()

    def max_date(self) -> Date:
        return self._atm_vol.max_date()

    def max_time(self) -> float:
        return self._atm_vol.max_time()

    def min_strike(self) -> float:
        return -float("inf")

    def max_strike(self) -> float:
        return float("inf")

    def max_swap_tenor(self) -> Period:
        return self._atm_vol.max_swap_tenor()

    def volatility_type(self) -> VolatilityType:
        return self._atm_vol.volatility_type()
