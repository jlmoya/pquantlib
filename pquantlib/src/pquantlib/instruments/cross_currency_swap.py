"""CrossCurrencySwap — a swap whose legs have their own currencies.

# C++ parity: ql/instruments/crosscurrencyswap.{hpp,cpp} (v1.44.1).

On top of ``Swap`` the class has the currency of every leg and three results per leg:

* ``in_ccy_leg_npv`` / ``in_ccy_leg_bps`` — the NPV / BPS of the leg *before* the conversion into the NPV currency
  (``leg_npv`` / ``leg_bps`` are the converted figures),
* ``npv_date_discounts`` — the discount factor that the curve of the leg gives to the NPV date. ``Swap`` has a single
  ``npv_date_discount``; here every leg has its own curve.

Python port notes:

- The C++ constructors with two legs and with many are the classmethods ``from_legs_and_currencies`` and
  ``from_multi_and_currencies``. ``Swap.from_legs`` and ``Swap.from_multi`` have other signatures.
- The C++ protected ``explicit CrossCurrencySwap(Size legs)`` is ``__init__(n_legs)``, as in ``Swap``; derived classes
  call it and then assign ``self._legs[j]``, ``self._payer[j]`` and ``self._currencies[j]``.
- ``Null<Real>()`` is ``None``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Self

from pquantlib import qassert
from pquantlib.cashflows.simple_cash_flow import SimpleCashFlow
from pquantlib.currencies.currency import Currency
from pquantlib.instruments.swap import (
    Leg,
    LegInput,
    Swap,
    SwapArguments,
    SwapResults,
)
from pquantlib.pricingengines.generic_engine import GenericEngine
from pquantlib.pricingengines.pricing_engine import (
    PricingEngineArguments,
    PricingEngineResults,
)
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendar import Calendar
from pquantlib.time.date import Date
from pquantlib.time.time_unit import TimeUnit


class CrossCurrencySwapArguments(SwapArguments):
    """Arguments carrier — ``Swap::arguments`` plus the per-leg currencies.

    # C++ parity: ``CrossCurrencySwap::arguments``.
    """

    def __init__(self) -> None:
        super().__init__()
        self.currencies: list[Currency] = []

    def validate(self) -> None:
        super().validate()
        qassert.require(
            len(self.legs) == len(self.currencies),
            "Number of legs is not equal to number of currencies",
        )


class CrossCurrencySwapResults(SwapResults):
    """Results carrier — ``Swap::results`` plus the in-currency figures.

    # C++ parity: ``CrossCurrencySwap::results``.
    """

    def __init__(self) -> None:
        super().__init__()
        self.in_ccy_leg_npv: list[float] = []
        self.in_ccy_leg_bps: list[float] = []
        self.npv_date_discounts: list[float] = []

    def reset(self) -> None:
        super().reset()
        self.in_ccy_leg_npv = []
        self.in_ccy_leg_bps = []
        self.npv_date_discounts = []


class CrossCurrencySwapEngine(GenericEngine[CrossCurrencySwapArguments, CrossCurrencySwapResults]):
    """Base engine for cross-currency swaps.

    # C++ parity: ``CrossCurrencySwap::engine``.
    """

    def __init__(self) -> None:
        super().__init__(CrossCurrencySwapArguments(), CrossCurrencySwapResults())


class CrossCurrencySwap(Swap):
    """Generic cross-currency swap."""

    def __init__(self, n_legs: int = 0) -> None:
        """Leg-count constructor, for derived classes that build their own legs.

        # C++ parity: ``explicit CrossCurrencySwap(Size legs)``.
        """
        super().__init__(n_legs)
        self._currencies: list[Currency] = [Currency() for _ in range(n_legs)]
        self._in_ccy_leg_npv: list[float | None] = [0.0] * n_legs
        self._in_ccy_leg_bps: list[float | None] = [0.0] * n_legs
        self._npv_date_discounts: list[float | None] = [0.0] * n_legs

    @classmethod
    def from_legs_and_currencies(
        cls,
        first_leg: LegInput,
        first_leg_currency: Currency,
        second_leg: LegInput,
        second_leg_currency: Currency,
    ) -> Self:
        """Two-leg shorthand: the first leg is paid, the second received.

        # C++ parity: ``CrossCurrencySwap(const Leg&, const Currency&,
        # const Leg&, const Currency&)``.
        """
        s = cls(2)
        s._legs = [list(first_leg), list(second_leg)]
        s._payer = [-1.0, 1.0]
        s._currencies = [first_leg_currency, second_leg_currency]
        for leg in s._legs:
            for cf in leg:
                cf.register_with(s)
        return s

    @classmethod
    def from_multi_and_currencies(
        cls,
        legs: Sequence[LegInput],
        payer: Sequence[bool],
        currencies: Sequence[Currency],
    ) -> Self:
        """Multi-leg constructor; ``payer[i]=True`` means leg ``i`` is paid.

        # C++ parity: ``CrossCurrencySwap(const std::vector<Leg>&,
        # const std::vector<bool>&, const std::vector<Currency>&)``.
        """
        qassert.require(
            len(legs) == len(payer),
            f"size mismatch between payer ({len(payer)}) and legs ({len(legs)})",
        )
        qassert.require(
            len(payer) == len(currencies),
            f"Size mismatch between payer ({len(payer)}) "
            f"and currencies ({len(currencies)})",
        )
        s = cls(len(legs))
        s._legs = [list(leg) for leg in legs]
        s._payer = [-1.0 if p else 1.0 for p in payer]
        s._currencies = list(currencies)
        for leg in s._legs:
            for cf in leg:
                cf.register_with(s)
        return s

    # --- Instrument / Swap interface ---------------------------------------

    def setup_arguments(self, args: PricingEngineArguments) -> None:
        """Copy legs + payer (from ``Swap``) plus the per-leg currencies.

        # C++ parity: ``CrossCurrencySwap::setupArguments``.
        """
        super().setup_arguments(args)
        qassert.require(
            isinstance(args, CrossCurrencySwapArguments),
            "The arguments are not of type cross currency swap",
        )
        assert isinstance(args, CrossCurrencySwapArguments)
        args.currencies = list(self._currencies)

    def fetch_results(self, results: PricingEngineResults) -> None:
        """Pull the in-currency NPV / BPS and the NPV-date discounts.

        # C++ parity: ``CrossCurrencySwap::fetchResults``.
        """
        super().fetch_results(results)
        qassert.require(
            isinstance(results, CrossCurrencySwapResults),
            "The results are not of type cross currency swap",
        )
        assert isinstance(results, CrossCurrencySwapResults)
        n = len(self._legs)

        if results.in_ccy_leg_npv:
            qassert.require(
                len(results.in_ccy_leg_npv) == n,
                "Wrong number of in currency leg NPVs returned by engine",
            )
            self._in_ccy_leg_npv = list(results.in_ccy_leg_npv)
        else:
            self._in_ccy_leg_npv = [None] * n

        if results.in_ccy_leg_bps:
            qassert.require(
                len(results.in_ccy_leg_bps) == n,
                "Wrong number of in currency leg BPSs returned by engine",
            )
            self._in_ccy_leg_bps = list(results.in_ccy_leg_bps)
        else:
            self._in_ccy_leg_bps = [None] * n

        if results.npv_date_discounts:
            qassert.require(
                len(results.npv_date_discounts) == n,
                "Wrong number of npv date discounts returned by engine",
            )
            self._npv_date_discounts = list(results.npv_date_discounts)
        else:
            self._npv_date_discounts = [None] * n

    def setup_expired(self) -> None:
        """Zero the in-currency caches on top of ``Swap``'s expired setup.

        # C++ parity: ``CrossCurrencySwap::setupExpired``.
        """
        super().setup_expired()
        n = len(self._legs)
        self._in_ccy_leg_bps = [0.0] * n
        self._in_ccy_leg_npv = [0.0] * n
        self._npv_date_discounts = [0.0] * n

    # --- inspectors --------------------------------------------------------
    # None is what the engine did not give; the getters of Swap refuse it, these do not.

    def leg_currency(self, j: int) -> Currency:
        """Currency leg ``j``'s cashflows are denominated in."""
        qassert.require(j < len(self._legs), f"leg# {j} doesn't exist!")
        return self._currencies[j]

    def in_ccy_leg_bps(self, j: int) -> float | None:
        """BPS of leg ``j`` in that leg's own currency (before FX conversion)."""
        qassert.require(j < len(self._legs), f"leg# {j} doesn't exist!")
        self.calculate()
        return self._in_ccy_leg_bps[j]

    def in_ccy_leg_npv(self, j: int) -> float | None:
        """NPV of leg ``j`` in that leg's own currency (before FX conversion)."""
        qassert.require(j < len(self._legs), f"leg #{j} doesn't exist!")
        self.calculate()
        return self._in_ccy_leg_npv[j]

    def npv_date_discounts(self, j: int) -> float | None:
        """Discount factor leg ``j``'s own curve assigns to the NPV date."""
        qassert.require(j < len(self._legs), f"leg #{j} doesn't exist!")
        self.calculate()
        return self._npv_date_discounts[j]

    # --- leg construction helper -------------------------------------------

    @staticmethod
    def add_notional_exchanges_to_leg(
        leg: Leg,
        calendar: Calendar,
        earliest_date: Date,
        maturity_date: Date,
        leg_bdc: BusinessDayConvention,
        nominal: float,
        payment_lag: int = 0,
    ) -> None:
        """Add ``-nominal`` at the start and ``+nominal`` at maturity to ``leg``, in place, and sort it by date.

        The payment lag of the coupons does not move the exchanges unless it is given here too. A lagged last coupon can
        be paid after the final exchange, hence the sorting.

        # C++ parity: ``CrossCurrencySwap::addNotionalExchangesToLeg`` (crosscurrencyswap.cpp:116-145).
        """
        initial_date = calendar.advance(earliest_date, payment_lag, TimeUnit.Days, leg_bdc)
        leg.insert(0, SimpleCashFlow(-nominal, initial_date))
        final_date = calendar.advance(maturity_date, payment_lag, TimeUnit.Days, leg_bdc)
        leg.append(SimpleCashFlow(nominal, final_date))
        CrossCurrencySwap.sort_leg_by_date(leg)

    @staticmethod
    def sort_leg_by_date(leg: Leg) -> None:
        """Sort by date, in place; flows of the same date keep their order.

        # C++ parity: ``CrossCurrencySwap::sortLegByDate`` (crosscurrencyswap.cpp:147-150).
        """
        leg.sort(key=lambda cf: cf.date())


__all__ = [
    "CrossCurrencySwap",
    "CrossCurrencySwapArguments",
    "CrossCurrencySwapEngine",
    "CrossCurrencySwapResults",
]
