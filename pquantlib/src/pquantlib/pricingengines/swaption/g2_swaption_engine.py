"""G2++ two-factor swaption engine.

# C++ parity: ql/pricingengines/swaption/g2swaptionengine.hpp (v1.43).

A thin engine: the numerical integration is a method of the model. Only
physically settled swaptions are priced, and the exercise date is taken
to be the start date of the swap.
"""

from __future__ import annotations

from pquantlib import qassert
from pquantlib.instruments.swaption import (
    SettlementType,
    SwaptionArguments,
    SwaptionResults,
)
from pquantlib.models.shortrate.twofactor.g2 import G2
from pquantlib.pricingengines.generic_model_engine import GenericModelEngine
from pquantlib.pricingengines.swap.discounting_swap_engine import DiscountingSwapEngine


class G2SwaptionEngine(GenericModelEngine[G2, SwaptionArguments, SwaptionResults]):
    """Analytic-via-quadrature G2++ swaption engine.

    # C++ parity: ``class G2SwaptionEngine`` in g2swaptionengine.hpp:39-73.

    ``range_`` is the number of standard deviations of the integral,
    ``intervals`` the number of its intervals.
    """

    def __init__(self, model: G2 | None, range_: float, intervals: int) -> None:
        super().__init__(SwaptionArguments(), SwaptionResults(), model)
        self._range: float = range_
        self._intervals: int = intervals

    def calculate(self) -> None:
        args = self._arguments
        qassert.require(
            args.settlement_type == SettlementType.Physical,
            "cash-settled swaptions not priced with G2 engine",
        )
        model = self._model
        qassert.require(model is not None, "no model specified")
        assert model is not None
        swap = args.swap
        assert swap is not None

        # The model knows nothing of a spread on the floating leg: it moves to the fixed rate.
        curve = model.term_structure
        swap.set_pricing_engine(DiscountingSwapEngine(curve, include_settlement_date_flows=False))
        correction = swap.spread() * abs(swap.floating_leg_bps() / swap.fixed_leg_bps())
        fixed_rate = swap.fixed_rate() - correction

        self._results.value = model.swaption(args, fixed_rate, self._range, self._intervals)


__all__ = ["G2SwaptionEngine"]
