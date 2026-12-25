"""Gaussian1dSmileSection — the smile of the swaptions of a Gaussian1d model.

# C++ parity: ql/termstructures/volatility/gaussian1dsmilesection.{hpp,cpp} (v1.43).

The constructor of C++ for an Ibor index is not here: it asks ``MakeCapFloor`` for a cap at the money without an
engine, and that is always refused.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from pquantlib.exceptions import LibraryException
from pquantlib.math.constants import QL_MAX_REAL
from pquantlib.math.ieee import divide, sqrt
from pquantlib.payoffs import OptionType
from pquantlib.pricingengines.black_formula import black_formula_implied_std_dev
from pquantlib.termstructures.volatility.smile_section import SmileSection

if TYPE_CHECKING:
    from pquantlib.daycounters.day_counter import DayCounter
    from pquantlib.indexes.swap_index import SwapIndex
    from pquantlib.models.shortrate.gaussian1d_model import Gaussian1dModel
    from pquantlib.pricingengines.pricing_engine import PricingEngine
    from pquantlib.time.date import Date


class Gaussian1dSmileSection(SmileSection):
    """The Black volatilities behind the prices of swaptions with one fixing date and one swap index.

    Without an ``engine`` the prices are those of the model.
    """

    def __init__(
        self,
        fixing_date: Date,
        swap_index: SwapIndex,
        model: Gaussian1dModel,
        day_counter: DayCounter,
        engine: PricingEngine | None = None,
    ) -> None:
        super().__init__(
            exercise_date=fixing_date,
            day_counter=day_counter,
            reference_date=model.term_structure.reference_date(),
        )
        self._fixing_date: Date = fixing_date
        self._swap_index: SwapIndex = swap_index
        self._atm: float = model.swap_rate(fixing_date, swap_index.tenor(), None, 0.0, swap_index)
        self._annuity: float = model.swap_annuity(fixing_date, swap_index.tenor(), None, 0.0, swap_index)
        if engine is None:
            from pquantlib.pricingengines.swaption.gaussian1d_swaption_engine import (  # noqa: PLC0415
                Gaussian1dSwaptionEngine,
            )

            engine = Gaussian1dSwaptionEngine(
                model, 64, 7.0, True, False, swap_index.discounting_term_structure()
            )
        self._engine: PricingEngine = engine

    def min_strike(self) -> float:
        return 0.0

    def max_strike(self) -> float:
        return QL_MAX_REAL

    def atm_level(self) -> float:
        return self._atm

    def option_price(self, strike: float, option_type: int = 1, discount: float = 1.0) -> float:
        """The price of the swaption over the annuity.

        # C++ parity: gaussian1dsmilesection.cpp:75-95.
        """
        from pquantlib.instruments.make_swaption import MakeSwaption  # noqa: PLC0415
        from pquantlib.instruments.swap import SwapType  # noqa: PLC0415

        swaption = (
            MakeSwaption.from_fixing_date(self._swap_index, self._fixing_date, strike)
            .with_underlying_type(SwapType.Payer if option_type == OptionType.Call else SwapType.Receiver)
            .with_pricing_engine(self._engine)
            .build()
        )
        return divide(swaption.npv(), self._annuity) * discount

    def _volatility_impl(self, strike: float) -> float:
        """0 if there is none, as in C++ (gaussian1dsmilesection.cpp:97-107)."""
        option_type = OptionType.Call if strike >= self._atm else OptionType.Put
        try:
            price = self.option_price(strike, option_type)
            return divide(
                black_formula_implied_std_dev(option_type, strike, self._atm, price), sqrt(self.exercise_time())
            )
        except LibraryException:
            return 0.0


__all__ = ["Gaussian1dSmileSection"]
