"""MCAmericanBasketEngine — Longstaff-Schwartz MC for American baskets.

# C++ parity:
# ql/pricingengines/basket/mcamericanbasketengine.{hpp,cpp},
# ``QuantLib::MCAmericanBasketEngine``, ``QuantLib::AmericanBasketPathPricer``
# and ``QuantLib::MakeMCAmericanBasketEngine``.

Least-squares Monte Carlo. A calibration pass records paths and regresses the
continuation value on a polynomial basis; a pricing pass then applies the
learned exercise rule.

``AmericanBasketPathPricer`` is where a port most easily goes wrong:

* the regression **state** is the whole scaled asset vector
  ``[path[0][t] * scaling, ..., path[n-1][t] * scaling]``, and the basis is
  ``LsmBasisSystem.multi_path_basis_system(n_assets, order, type)`` — a
  multivariate polynomial basis over that vector. It is *not* a univariate
  basis over the max (or the average) of the basket;
* ``scaling = 1 / strike`` whenever the basket payoff wraps a
  ``StrikedTypePayoff``, and the exercise value re-divides by it:
  ``payoff(basketPayoff.accumulate(state) / scaling)``;
* the payoff itself is appended as one extra basis function, so the basis size
  is ``multi_path_basis_system(...).size() + 1``. The probe pins that size and
  the basis values at a fixed state for orders 1, 2 and 3;
* only ``Monomial / Laguerre / Hermite / Hyperbolic / Chebyshev2nd`` are
  accepted.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Self

import numpy as np

from pquantlib import qassert
from pquantlib.exercise import EarlyExercise
from pquantlib.instruments.basket_option import BasketOptionResults, BasketPayoff, MaxBasketPayoff
from pquantlib.math import ieee
from pquantlib.math.array import Array
from pquantlib.math.general_linear_least_squares import GeneralLinearLeastSquares
from pquantlib.math.matrix import matrix_product
from pquantlib.math.randomnumbers.rng_traits import PseudoRandom
from pquantlib.methods.montecarlo.early_exercise_path_pricer import (
    EarlyExercisePathPricer,
)
from pquantlib.methods.montecarlo.longstaff_schwartz_path_pricer import (
    LongstaffSchwartzPathPricer,
)
from pquantlib.methods.montecarlo.lsm_basis_system import LsmBasisSystem, PolynomialType
from pquantlib.methods.montecarlo.multi_path import MultiPath
from pquantlib.payoffs import OptionType, Payoff, PlainVanillaPayoff, StrikedTypePayoff
from pquantlib.pricingengines.mc_longstaff_schwartz_engine import MCLongstaffSchwartzEngine
from pquantlib.pricingengines.mc_rng_traits import RngTraits
from pquantlib.pricingengines.pricing_engine import PricingEngine
from pquantlib.processes.generalized_black_scholes_process import (
    GeneralizedBlackScholesProcess,
)
from pquantlib.processes.stochastic_process_array import StochasticProcessArray
from pquantlib.termstructures.yield_term_structure import YieldTermStructure
from pquantlib.time.time_grid import TimeGrid


class AmericanBasketPathPricer(EarlyExercisePathPricer[MultiPath, Array]):
    """Early-exercise pricer over the scaled basket state vector.

    # C++ parity: ``AmericanBasketPathPricer``
    # (mcamericanbasketengine.hpp:103-125, mcamericanbasketengine.cpp:27-84).

    Args:
        asset_number: number of assets in the basket.
        payoff: the basket payoff. Must be a ``BasketPayoff``.
        polynomial_order: order of the multivariate polynomial basis.
        polynomial_type: polynomial family.
    """

    __slots__ = ("_asset_number", "_basis", "_payoff", "_scaling_value")

    _ALLOWED_TYPES: frozenset[PolynomialType] = frozenset(
        {
            PolynomialType.Monomial,
            PolynomialType.Laguerre,
            PolynomialType.Hermite,
            PolynomialType.Hyperbolic,
            PolynomialType.Chebyshev2nd,
        }
    )

    def __init__(
        self,
        asset_number: int,
        payoff: Payoff,
        polynomial_order: int = 2,
        polynomial_type: PolynomialType = PolynomialType.Monomial,
    ) -> None:
        # C++ parity: mcamericanbasketengine.cpp:27-53.
        qassert.require(
            polynomial_type in AmericanBasketPathPricer._ALLOWED_TYPES,
            "insufficient polynomial type",
        )
        self._asset_number: int = asset_number
        self._payoff: Payoff = payoff

        qassert.require(isinstance(payoff, BasketPayoff), "payoff not a basket payoff")
        assert isinstance(payoff, BasketPayoff)

        self._scaling_value: float = 1.0
        strike_payoff = payoff.base_payoff()
        if isinstance(strike_payoff, StrikedTypePayoff):
            self._scaling_value = ieee.divide(1.0, strike_payoff.strike())

        basis: list[Callable[[Array], float]] = list(
            LsmBasisSystem.multi_path_basis_system(
                asset_number, polynomial_order, polynomial_type
            )
        )
        basis.append(self._payoff_at_state)
        self._basis: list[Callable[[Array], float]] = basis

    # --- EarlyExercisePathPricer contract ------------------------------------

    def asset_number(self) -> int:
        return self._asset_number

    def state(self, path: MultiPath, t: int) -> Array:
        """``[path[i][t] * scaling for i]``.

        # C++ parity: ``state`` (mcamericanbasketengine.cpp:55-65).
        """
        qassert.require(path.asset_number() == self._asset_number, "invalid multipath")
        return np.array(
            [float(path[i].values[t]) * self._scaling_value
             for i in range(self._asset_number)],
            dtype=np.float64,
        )

    def __call__(self, path: MultiPath, t: int) -> float:
        """# C++ parity: ``operator()`` (mcamericanbasketengine.cpp:76-79)."""
        return self._payoff_at_state(self.state(path, t))

    def basis_system(self) -> list[Callable[[Array], float]]:
        """# C++ parity: ``basisSystem`` (mcamericanbasketengine.cpp:81-84)."""
        return self._basis

    # --- helpers -------------------------------------------------------------

    def _payoff_at_state(self, state: Array) -> float:
        """``payoff(basketPayoff.accumulate(state) / scaling)``.

        # C++ parity: ``payoff(const Array&)`` (mcamericanbasketengine.cpp:67-74).
        """
        basket_payoff = self._payoff
        assert isinstance(basket_payoff, BasketPayoff)
        value = basket_payoff.accumulate([float(x) for x in state])
        return self._payoff(value / self._scaling_value)


class _MaxBasketPathPricer(LongstaffSchwartzPathPricer[MultiPath, Array]):
    """Evaluate the quadratic monomials and a vanilla maximum payoff on arrays.

    Calibration works across paths at a given date. After calibration the
    continuation estimates are independent across dates on each new path.
    """

    def __init__(
        self,
        grid: TimeGrid,
        pricer: AmericanBasketPathPricer,
        rate: YieldTermStructure,
        payoff: PlainVanillaPayoff,
    ) -> None:
        super().__init__(grid, pricer, rate)
        self._assets = pricer.asset_number()
        self._strike = payoff.strike()
        self._scale = 1.0 / self._strike
        self._sign = float(payoff.option_type())
        self._by_term: Array = np.empty((0, 0))

    def _exercise(self, state: Array) -> Array:
        price = np.max(state, axis=0) / self._scale
        return np.maximum(self._sign * (price - self._strike), 0.0)

    @staticmethod
    def _terms(state: Array, exercise: Array) -> Array:
        # LsmBasisSystem sorts exponent tuples lexicographically within each degree.
        n = len(state)
        terms = [np.ones_like(exercise), *state[::-1]]
        for i in reversed(range(n)):
            for j in reversed(range(i, n)):
                terms.append(state[i] * state[j])
        terms.append(exercise)
        return np.array(terms)

    def calibrate(self) -> None:
        if not self._paths:
            super().calibrate()
        else:
            # Transpose from path, asset, date to date, asset, path.
            states = np.array([[asset.values[: self._len] for asset in path] for path in self._paths]).T
            states *= self._scale
            self._paths.clear()
            prices = self._exercise(states[-1])
            for i in range(self._len - 2, 0, -1):
                prices *= self._df[i]
                exercise = self._exercise(states[i])
                itm = np.flatnonzero(exercise > 0.0)
                if len(itm) < len(self._basis):
                    self._coeff[i - 1] = np.zeros(len(self._basis))
                    prices[itm] = exercise[itm]
                    continue

                terms = self._terms(states[i][:, itm], exercise[itm])
                # Index the precomputed basis by path, preserving the scalar SVD and cutoff.
                columns: list[list[float]] = terms.tolist()
                coeff = GeneralLinearLeastSquares(
                    range(len(itm)), prices[itm].tolist(), [col.__getitem__ for col in columns]
                ).coefficients()
                self._coeff[i - 1] = coeff
                continuation = matrix_product(terms.T, coeff)
                take = itm[continuation < exercise[itm]]
                prices[take] = exercise[take]
            self._calibration_phase = False
        self._by_term = np.array(self._coeff).T

    def __call__(self, path: MultiPath) -> float:
        qassert.require(path.asset_number() == self._assets, "invalid multipath")
        if self._calibration_phase or self._len <= 2:
            return super().__call__(path)

        state = np.array([asset.values[1 : self._len] for asset in path]) * self._scale
        exercise = self._exercise(state)
        terms = self._terms(state[:, :-1], exercise[:-1])
        continuation = np.add.accumulate(self._by_term * terms, axis=0)[-1]
        take = np.flatnonzero((exercise[:-1] > 0.0) & (continuation < exercise[:-1]))
        # Backward induction leaves the first exercise, or the terminal payoff.
        last = int(take[0]) if len(take) else len(exercise) - 1
        price = float(exercise[last])
        self._exercise_probability.add(float(price > 0.0))
        for i in range(last, -1, -1):
            price *= float(self._df[i])
        return price


class MCAmericanBasketEngine(MCLongstaffSchwartzEngine[MultiPath, Array, BasketOptionResults]):
    """Longstaff-Schwartz Monte Carlo engine for American basket options.

    # C++ parity: ``MCAmericanBasketEngine<RNG>``
    # (mcamericanbasketengine.hpp:46-69, 127-188).

    .. warning:: The method is intrinsically weak for out-of-the-money options
       (C++ carries the same warning).
    """

    def __init__(
        self,
        processes: StochasticProcessArray,
        *,
        time_steps: int | None = None,
        time_steps_per_year: int | None = None,
        brownian_bridge: bool = False,
        antithetic_variate: bool = False,
        required_samples: int | None = None,
        required_tolerance: float | None = None,
        max_samples: int | None = None,
        seed: int = 0,
        calibration_samples: int | None = None,
        polynomial_order: int = 2,
        polynomial_type: PolynomialType = PolynomialType.Monomial,
        rng_traits: RngTraits = PseudoRandom,
    ) -> None:
        super().__init__(
            processes,
            BasketOptionResults(),
            time_steps=time_steps,
            time_steps_per_year=time_steps_per_year,
            brownian_bridge=brownian_bridge,
            antithetic_variate=antithetic_variate,
            control_variate=False,
            required_samples=required_samples,
            required_tolerance=required_tolerance,
            max_samples=max_samples,
            seed=seed,
            calibration_samples=calibration_samples,
            rng_traits=rng_traits,
            multi_variate=True,
        )
        self._processes: StochasticProcessArray = processes
        self._polynomial_order: int = polynomial_order
        self._polynomial_type: PolynomialType = polynomial_type

    # --- LSM contract -------------------------------------------------------

    def lsm_path_pricer(self) -> LongstaffSchwartzPathPricer[MultiPath, Array]:
        """# C++ parity: ``lsmPathPricer`` (mcamericanbasketengine.hpp:155-187)."""
        qassert.require(
            self._processes.size() > 0, "Stochastic process array required"
        )
        process = self._processes.process(0)
        qassert.require(
            isinstance(process, GeneralizedBlackScholesProcess),
            "generalized Black-Scholes process required",
        )
        assert isinstance(process, GeneralizedBlackScholesProcess)

        exercise = self._arguments.exercise
        qassert.require(exercise is not None, "wrong exercise given")
        assert exercise is not None
        qassert.require(isinstance(exercise, EarlyExercise), "wrong exercise given")
        assert isinstance(exercise, EarlyExercise)
        qassert.require(
            not exercise.payoff_at_expiry(), "payoff at expiry not handled"
        )

        payoff = self._arguments.payoff
        qassert.require(payoff is not None, "no payoff given")
        assert payoff is not None

        early_pricer = AmericanBasketPathPricer(
            self._processes.size(),
            payoff,
            self._polynomial_order,
            self._polynomial_type,
        )
        grid = self.time_grid()
        # Array construction costs more than the scalar loop on short grids.
        if (
            len(grid) - 1 >= 8
            and type(payoff) is MaxBasketPayoff
            and type(base := payoff.base_payoff()) is PlainVanillaPayoff
            # Keep infinite scaling on the scalar path (QuantLib v1.44.1, mcamericanbasketengine.cpp:47-74).
            and base.strike() != 0.0
            and base.option_type() in (OptionType.Call, OptionType.Put)
            and self._polynomial_order == 2
            and self._polynomial_type == PolynomialType.Monomial
        ):
            return _MaxBasketPathPricer(grid, early_pricer, process.risk_free_rate(), base)
        return LongstaffSchwartzPathPricer[MultiPath, Array](
            grid, early_pricer, process.risk_free_rate()
        )


class MakeMCAmericanBasketEngine:
    """Named-parameter factory for :class:`MCAmericanBasketEngine`.

    # C++ parity: ``MakeMCAmericanBasketEngine<RNG>``
    # (mcamericanbasketengine.hpp:73-100, 190-301).
    """

    __slots__ = (
        "_antithetic",
        "_brownian_bridge",
        "_calibration_samples",
        "_max_samples",
        "_polynomial_order",
        "_polynomial_type",
        "_process",
        "_rng_traits",
        "_samples",
        "_seed",
        "_steps",
        "_steps_per_year",
        "_tolerance",
    )

    def __init__(
        self, process: StochasticProcessArray, rng_traits: RngTraits = PseudoRandom
    ) -> None:
        self._process: StochasticProcessArray = process
        self._rng_traits: RngTraits = rng_traits
        self._brownian_bridge: bool = False
        self._antithetic: bool = False
        self._steps: int | None = None
        self._steps_per_year: int | None = None
        self._samples: int | None = None
        self._max_samples: int | None = None
        self._calibration_samples: int | None = None
        self._polynomial_order: int = 2
        self._polynomial_type: PolynomialType = PolynomialType.Monomial
        self._tolerance: float | None = None
        self._seed: int = 0

    def with_steps(self, steps: int) -> Self:
        self._steps = steps
        return self

    def with_steps_per_year(self, steps: int) -> Self:
        self._steps_per_year = steps
        return self

    def with_brownian_bridge(self, b: bool = True) -> Self:
        self._brownian_bridge = b
        return self

    def with_antithetic_variate(self, b: bool = True) -> Self:
        self._antithetic = b
        return self

    def with_samples(self, samples: int) -> Self:
        qassert.require(self._tolerance is None, "tolerance already set")
        self._samples = samples
        return self

    def with_absolute_tolerance(self, tolerance: float) -> Self:
        qassert.require(self._samples is None, "number of samples already set")
        qassert.require(
            self._rng_traits.allows_error_estimate,
            "chosen random generator policy does not allow an error estimate",
        )
        self._tolerance = tolerance
        return self

    def with_max_samples(self, samples: int) -> Self:
        self._max_samples = samples
        return self

    def with_seed(self, seed: int) -> Self:
        self._seed = seed
        return self

    def with_calibration_samples(self, samples: int) -> Self:
        self._calibration_samples = samples
        return self

    def with_polynomial_order(self, polynomial_order: int) -> Self:
        self._polynomial_order = polynomial_order
        return self

    def with_basis_system(self, polynomial_type: PolynomialType) -> Self:
        self._polynomial_type = polynomial_type
        return self

    def engine(self) -> PricingEngine:
        """# C++ parity: ``operator ext::shared_ptr<PricingEngine>()`` (…hpp:282-303)."""
        qassert.require(
            self._steps is not None or self._steps_per_year is not None,
            "number of steps not given",
        )
        qassert.require(
            self._steps is None or self._steps_per_year is None,
            "number of steps overspecified",
        )
        return MCAmericanBasketEngine(
            self._process,
            time_steps=self._steps,
            time_steps_per_year=self._steps_per_year,
            brownian_bridge=self._brownian_bridge,
            antithetic_variate=self._antithetic,
            required_samples=self._samples,
            required_tolerance=self._tolerance,
            max_samples=self._max_samples,
            seed=self._seed,
            rng_traits=self._rng_traits,
            calibration_samples=self._calibration_samples,
            polynomial_order=self._polynomial_order,
            polynomial_type=self._polynomial_type,
        )


__all__ = [
    "AmericanBasketPathPricer",
    "MCAmericanBasketEngine",
    "MakeMCAmericanBasketEngine",
]
