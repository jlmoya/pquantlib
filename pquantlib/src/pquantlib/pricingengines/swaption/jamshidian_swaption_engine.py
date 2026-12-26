"""Jamshidian decomposition swaption engine.

# C++ parity: ql/pricingengines/swaption/jamshidianswaptionengine.{hpp,cpp}
# (v1.44.1).

Jamshidian's decomposition prices a European swaption analytically
under any one-factor affine short-rate model whose ``discount_bond``
function is monotonic in the state variable (Vasicek, HullWhite,
ExtendedCIR). The technique reduces the swaption price to a portfolio
of zero-coupon bond options.

Algorithm (matches C++ jamshidianswaptionengine.cpp:93-162):

1. Solve for the critical short-rate ``r*`` such that the swap value
   at expiry equals zero (Brent solver over ratios of discount bonds, see
   :class:`_RStarFinder`).
2. For each fixed coupon, compute its strike = ``discountBond(maturity,
   payTime, r*) / discountBond(maturity, valueTime, r*)``.
3. Sum the discount-bond option values across coupons, weighted by
   the coupon amounts (with the nominal added to the last coupon).
4. The option type is ``Put`` for a Payer swaption, ``Call`` for a
   Receiver.

"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, runtime_checkable

from pquantlib import qassert
from pquantlib.instruments.swap import SwapType
from pquantlib.instruments.swaption import (
    SettlementMethod,
    SwaptionArguments,
    SwaptionResults,
)
from pquantlib.math import ieee
from pquantlib.math.solvers1d.brent import Brent
from pquantlib.payoffs import OptionType
from pquantlib.pricingengines.generic_model_engine import GenericModelEngine
from pquantlib.time.date import Date

if TYPE_CHECKING:
    from pquantlib.models.shortrate.onefactor.one_factor_affine_model import OneFactorAffineModel
    from pquantlib.termstructures.protocols import YieldTermStructureProtocol


@runtime_checkable
class TermStructureConsistentModelLike(Protocol):
    """Models that hold their own yield term structure handle.

    # C++ parity: ``TermStructureConsistentModel`` in model.hpp.
    """

    @property
    def term_structure(self) -> YieldTermStructureProtocol: ...


class _RStarFinder:
    """The value of the swap at exercise as a function of the short rate.

    # C++ parity: ``rStarFinder`` (jamshidianswaptionengine.cpp:26-91). The
    # discount bonds of an affine model are ``A(T) exp(-B(T) r)``, so that the
    # ratio of two of them is ``c exp(d r)``. The bonds at the rates 0 and 1
    # give ``c`` and ``d`` of each payment once and for all.
    """

    def __init__(
        self,
        model: OneFactorAffineModel,
        nominal: float,
        maturity: float,
        value_time: float,
        fixed_pay_times: list[float],
        amounts: list[float],
    ) -> None:
        self._strike = nominal
        self._amounts = amounts
        self._discount_ratios: list[float] = []
        self._rate_coefficients: list[float] = []
        value_discount0 = model.discount_bond(maturity, value_time, 0.0)
        value_discount1 = model.discount_bond(maturity, value_time, 1.0)
        for t in fixed_pay_times:
            discount0 = model.discount_bond(maturity, t, 0.0)
            discount1 = model.discount_bond(maturity, t, 1.0)
            ratio = ieee.divide(discount0, value_discount0)
            self._discount_ratios.append(ratio)
            self._rate_coefficients.append(
                ieee.log(ieee.divide(ieee.divide(discount1, value_discount1), ratio))
            )

    def discount_bond_ratio(self, i: int, x: float) -> float:
        return self._discount_ratios[i] * ieee.exp(self._rate_coefficients[i] * x)

    def __call__(self, x: float) -> float:
        value = self._strike
        for i, amount in enumerate(self._amounts):
            value -= amount * self.discount_bond_ratio(i, x)
        return value


class JamshidianSwaptionEngine(
    GenericModelEngine["OneFactorAffineModel", SwaptionArguments, SwaptionResults]
):
    """Analytic European swaption via Jamshidian's decomposition.

    # C++ parity: ``class JamshidianSwaptionEngine`` in
    # jamshidianswaptionengine.hpp:44-65 (v1.44.1).
    """

    def __init__(
        self,
        model: OneFactorAffineModel | None,
        term_structure: YieldTermStructureProtocol | None = None,
    ) -> None:
        super().__init__(SwaptionArguments(), SwaptionResults(), model)
        self._term_structure: YieldTermStructureProtocol | None = term_structure
        # The protocol does not declare ``register_with``.
        register = getattr(term_structure, "register_with", None)
        if register is not None:
            register(self)

    def calculate(self) -> None:
        # # C++ parity: jamshidianswaptionengine.cpp:93-162 (v1.44.1).
        args = self._arguments
        results = self._results
        results.reset()

        qassert.require(
            args.settlement_method != SettlementMethod.ParYieldCurve,
            "cash settled (ParYieldCurve) swaptions not priced with JamshidianSwaptionEngine",
        )
        qassert.require(args.exercise is not None, "no exercise given")
        assert args.exercise is not None
        qassert.require(
            args.exercise.type().name == "European",
            "cannot use the Jamshidian decomposition on exotic swaptions",
        )
        qassert.require(args.swap is not None, "swap not set")
        swap = args.swap
        assert swap is not None
        qassert.require(
            swap.spread() == 0.0,
            f"non zero spread ({swap.spread():g}) not allowed",
        )
        qassert.require(
            args.nominal is not None,
            "non-constant nominals are not supported yet",
        )
        assert args.nominal is not None

        model = self._model
        qassert.require(model is not None, "no model specified")
        assert model is not None

        # A term-structure consistent model brings its own curve.
        ts = (
            model.term_structure
            if isinstance(model, TermStructureConsistentModelLike)
            else self._term_structure
        )
        qassert.require(ts is not None, "empty Handle cannot be dereferenced")
        assert ts is not None
        ref_date = ts.reference_date()
        dc = ts.day_counter()

        # Build the amounts vector (last entry gets +nominal — bond-repayment).
        amounts: list[float] = list(args.fixed_coupons)
        amounts[-1] += args.nominal

        # Year-fractions. Fixed swap dates are typed as ``list[object]``
        # in SwapArguments (carrier polymorphism); narrow back to Date.
        first_reset = args.fixed_reset_dates[0]
        assert isinstance(first_reset, Date)
        maturity = dc.year_fraction(ref_date, args.exercise.date(0))
        value_time = dc.year_fraction(ref_date, first_reset)
        fixed_pay_times: list[float] = []
        for d in args.fixed_pay_dates:
            assert isinstance(d, Date)
            fixed_pay_times.append(dc.year_fraction(ref_date, d))

        finder = _RStarFinder(
            model, args.nominal, maturity, value_time, fixed_pay_times, amounts
        )
        solver = Brent()
        min_strike = -10.0
        max_strike = 10.0
        solver.set_max_evaluations(10000)
        solver.set_lower_bound(min_strike)
        solver.set_upper_bound(max_strike)
        r_star_value = solver.solve(finder, 1e-8, 0.05, min_strike, max_strike)

        # Sign for the discount-bond option: Put for Payer, Call for Receiver.
        w = OptionType.Put if args.swap_type == SwapType.Payer else OptionType.Call

        value = 0.0
        for i, t in enumerate(fixed_pay_times):
            strike = finder.discount_bond_ratio(i, r_star_value)
            dbo_value = model.discount_bond_option_3args(w, strike, maturity, value_time, t)
            value += amounts[i] * dbo_value

        results.value = value


__all__ = [
    "JamshidianSwaptionEngine",
    "TermStructureConsistentModelLike",
]
