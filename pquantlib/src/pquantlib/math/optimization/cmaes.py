"""CMA-ES, a global optimizer without derivatives.

# C++ parity: ql/math/optimization/cmaes.{hpp,cpp} (v1.44.1).

The (mu/mu_w, lambda) evolution strategy with adaptation of the covariance matrix and positive weights. See N. Hansen, The
CMA Evolution Strategy: A Tutorial (2016), arXiv:1604.00772.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from pquantlib import qassert
from pquantlib.math import ieee
from pquantlib.math.array import Array, dot_product, norm2, total
from pquantlib.math.constants import QL_EPSILON, QL_MAX_REAL
from pquantlib.math.distributions.inverse_cumulative_normal import InverseCumulativeNormal
from pquantlib.math.matrix import Matrix, matrix_product
from pquantlib.math.matrixutilities.cholesky import cholesky_decomposition
from pquantlib.math.optimization.end_criteria import Type
from pquantlib.math.optimization.optimization_method import OptimizationMethod
from pquantlib.math.randomnumbers.mersenne_twister import MersenneTwisterUniformRng

if TYPE_CHECKING:
    from pquantlib.math.optimization.end_criteria import EndCriteria
    from pquantlib.math.optimization.problem import Problem

#: How often a point that the constraint refuses is drawn again before it is moved to the bounds
_MAX_RESAMPLE = 10
#: The search ends when all its standard deviations are smaller
_DEGENERATE_SCALE = 1e-12


def _no_values() -> Array:
    return np.zeros(0)


@dataclass(slots=True)
class Configuration:
    """The settings of :class:`Cmaes`.

    # C++ parity: ``Cmaes::Configuration`` (cmaes.hpp:48-80).

    The setters change the object and return it, as in C++.
    """

    #: lambda; 0 is for ``4 + floor(3 ln n)``
    population_size: int = 0
    #: the first step size, in units of x
    sigma: float = 0.3
    #: 0 takes a seed from the clock
    seed: int = 0
    #: if empty, those of the constraint
    lower_bound: Array = field(default_factory=_no_values)
    upper_bound: Array = field(default_factory=_no_values)
    #: if empty, the current value of the problem
    initial_mean: Array = field(default_factory=_no_values)

    def with_population_size(self, n: int) -> Configuration:
        self.population_size = n
        return self

    def with_sigma(self, s: float) -> Configuration:
        qassert.require(s > 0.0, "sigma must be positive")
        self.sigma = s
        return self

    def with_seed(self, s: int) -> Configuration:
        self.seed = s
        return self

    def with_bounds(self, lo: Array, up: Array) -> Configuration:
        self.lower_bound = np.array(lo, dtype=np.float64)
        self.upper_bound = np.array(up, dtype=np.float64)
        return self

    def with_initial_mean(self, m: Array) -> Configuration:
        self.initial_mean = np.array(m, dtype=np.float64)
        return self


@dataclass(frozen=True, slots=True)
class _Parameters:
    """What depends on the dimension and on the size of the population only.

    # C++ parity: cmaes.cpp:64-82.
    """

    weights: Array
    c_sigma: float
    d_sigma: float
    cc: float
    c1: float
    c_mu: float
    chi_n: float
    p_sigma_gain: float
    p_cov_gain: float

    @staticmethod
    def of(n: int, population: int) -> _Parameters:
        mu = population // 2
        weights = np.array([ieee.log((population + 1.0) / 2.0) - ieee.log(i + 1.0) for i in range(mu)])
        weights /= total(weights.tolist())
        mu_eff = 1.0 / dot_product(weights, weights)
        c_sigma = (mu_eff + 2.0) / (n + mu_eff + 5.0)
        cc = (4.0 + mu_eff / n) / (n + 4.0 + 2.0 * mu_eff / n)
        c1 = 2.0 / (ieee.power(n + 1.3, 2.0) + mu_eff)
        return _Parameters(
            weights=weights,
            c_sigma=c_sigma,
            d_sigma=1.0 + 2.0 * max(0.0, ieee.sqrt((mu_eff - 1.0) / (n + 1.0)) - 1.0) + c_sigma,
            cc=cc,
            c1=c1,
            c_mu=min(1.0 - c1, 2.0 * (mu_eff - 2.0 + 1.0 / mu_eff) / (ieee.power(n + 2.0, 2.0) + mu_eff)),
            chi_n=ieee.sqrt(n) * (1.0 - 1.0 / (4.0 * n) + 1.0 / (21.0 * n * n)),
            p_sigma_gain=ieee.sqrt(c_sigma * (2.0 - c_sigma) * mu_eff),
            p_cov_gain=ieee.sqrt(cc * (2.0 - cc) * mu_eff),
        )


def _forward_substitution(lower: Matrix, b: Array) -> Array:
    """The solution ``t`` of ``L t = b``.

    # C++ parity: ``forwardSubstitution`` (cmaes.cpp:34-46).
    """
    t: list[float] = []
    for row, value in zip(lower.tolist(), b.tolist(), strict=True):
        dot = total(factor * known for factor, known in zip(row, t, strict=False))
        t.append((value - dot) / row[len(t)])
    return np.array(t)


class Cmaes(OptimizationMethod):
    """Covariance Matrix Adaptation Evolution Strategy.

    # C++ parity: ``class Cmaes`` (cmaes.hpp:46-91, cmaes.cpp).

    A point that the constraint or the bounds refuse is drawn again up to nine times. Then the function is evaluated at the
    nearest point within the bounds, and the squared distance to it is added. As in C++, a constraint without bounds of its
    own does not hold such a point back, so the result can be outside of it.

    The random numbers go on from one call of :meth:`minimize` to the next.
    """

    Configuration = Configuration

    __slots__ = ("_configuration", "_rng")

    def __init__(self, configuration: Configuration | None = None) -> None:
        self._configuration: Configuration = copy.deepcopy(configuration) if configuration else Configuration()
        self._rng: MersenneTwisterUniformRng = MersenneTwisterUniformRng(self._configuration.seed)

    @property
    def configuration(self) -> Configuration:
        return self._configuration

    def minimize(self, problem: Problem, end_criteria: EndCriteria) -> Type:
        with np.errstate(all="ignore"):
            return self._minimize(problem, end_criteria)

    def _minimize(  # noqa: PLR0915 — one loop, one-to-one with the C++ body
        self, problem: Problem, end_criteria: EndCriteria
    ) -> Type:
        """# C++ parity: ``Cmaes::minimize`` (cmaes.cpp:52-251)."""
        configuration = self._configuration
        problem.reset()

        start = problem.current_value
        n = start.size
        qassert.require(n >= 1, "CMA-ES needs at least one dimension")
        population = configuration.population_size or int(4 + math.floor(3.0 * ieee.log(n)))
        qassert.require(population >= 2, "CMA-ES population size must be at least 2")

        p = _Parameters.of(n, population)
        weights = p.weights.tolist()

        mean = (configuration.initial_mean if configuration.initial_mean.size else start).copy()
        qassert.require(mean.size == n, "initial mean size does not match problem dimension")
        sigma = configuration.sigma

        covariance: Matrix = np.eye(n)
        p_sigma = np.zeros(n)
        p_cov = np.zeros(n)

        constraint = problem.constraint
        lo = configuration.lower_bound if configuration.lower_bound.size else constraint.lower_bound(start)
        up = configuration.upper_bound if configuration.upper_bound.size else constraint.upper_bound(start)
        qassert.require(lo.size == n and up.size == n, "bound size does not match problem dimension")

        best_x = mean
        best_f = QL_MAX_REAL
        generation = 0
        stat_state = 0
        f_old = QL_MAX_REAL
        end: Type = Type.None_

        while True:
            reached = end_criteria.check_max_iterations(generation)
            if reached is not None:
                end = reached
                break

            lower = self._factor(covariance)
            samples = [self._sample(problem, mean, sigma, lower, lo, up) for _ in range(population)]
            # The order of equal values is that of the draws. C++ leaves it to std::sort.
            samples.sort(key=lambda sample: sample[0])
            selected = [y for _, _, y in samples[: len(weights)]]

            step = np.zeros(n)
            for weight, y in zip(weights, selected, strict=True):
                step += weight * y
            mean = mean + sigma * step

            if samples[0][0] < best_f:
                best_f, best_x, _ = samples[0]

            p_sigma = (1.0 - p.c_sigma) * p_sigma + p.p_sigma_gain * _forward_substitution(lower, step)
            p_sigma_norm = norm2(p_sigma)
            length = p_sigma_norm / ieee.sqrt(1.0 - ieee.power(1.0 - p.c_sigma, 2.0 * (generation + 1)))
            h_sigma = 1.0 if length < (1.4 + 2.0 / (n + 1.0)) * p.chi_n else 0.0
            p_cov = (1.0 - p.cc) * p_cov + h_sigma * p.p_cov_gain * step
            delta_h = (1.0 - h_sigma) * p.cc * (2.0 - p.cc)

            rank_mu: Matrix = np.zeros((n, n))
            for weight, y in zip(weights, selected, strict=True):
                rank_mu += weight * np.multiply.outer(y, y)
            covariance = (
                (1.0 - p.c1 - p.c_mu) * covariance
                + p.c1 * (np.multiply.outer(p_cov, p_cov) + delta_h * covariance)
                + p.c_mu * rank_mu
            )
            sigma = sigma * ieee.exp((p.c_sigma / p.d_sigma) * (p_sigma_norm / p.chi_n - 1.0))

            if sigma * ieee.sqrt(max(0.0, *covariance.diagonal().tolist())) < _DEGENERATE_SCALE:
                end = Type.StationaryFunctionValue
                break

            stat_state, reached = end_criteria.check_stationary_function_value(f_old, best_f, stat_state)
            if reached is not None:
                end = reached
                break
            f_old = best_f
            generation += 1

        problem.set_current_value(best_x)
        problem.set_function_value(best_f)
        return end

    @staticmethod
    def _factor(covariance: Matrix) -> Matrix:
        """The Cholesky factor, without the directions in which the distribution has collapsed.

        # C++ parity: cmaes.cpp:132-149.

        The rest of such a column has been divided by the pivot. With the floor alone the factor would not fit the matrix.
        """
        lower = cholesky_decomposition(covariance, True)
        pivot_floor = ieee.sqrt(QL_EPSILON)
        for i in range(lower.shape[0]):
            if not lower[i, i] > pivot_floor:
                lower[i, i] = pivot_floor
                lower[i + 1 :, i] = 0.0
        return lower

    def _sample(
        self, problem: Problem, mean: Array, sigma: float, lower: Matrix, lo: Array, up: Array
    ) -> tuple[float, Array, Array]:
        """A value of the function, its point and the step to the point before it was moved to the bounds.

        # C++ parity: cmaes.cpp:157-187.
        """
        icn = InverseCumulativeNormal.standard_value
        next_real = self._rng.next_real
        x = y = mean
        for _ in range(_MAX_RESAMPLE):
            z = np.array([icn(next_real()) for _ in range(mean.size)])
            y = matrix_product(lower, z)
            x = mean + sigma * y
            if problem.constraint.test(x) and bool(np.all((x >= lo) & (x <= up))):
                return problem.value(x), x, y
        clamped = np.where(x < lo, lo, np.where(up < x, up, x))
        excess = x - clamped
        penalty = dot_product(excess, excess)
        return problem.value(clamped) + penalty, clamped, y


__all__ = ["Cmaes", "Configuration"]
