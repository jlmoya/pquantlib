"""MTBrownianGenerator — Mersenne-Twister Brownian generator + factory.

# C++ parity: ql/models/marketmodels/browniangenerators/
# mtbrowniangenerator.{hpp,cpp} (v1.42.1).

Incremental Brownian generator using a Mersenne-twister uniform generator
and the inverse-cumulative Gaussian method. The underlying uniform sequence
is generated in ``next_path``. C++ transforms it into Gaussian variates step
by step; here many paths are drawn and transformed at once, which gives the
same numbers.
"""

from __future__ import annotations

from typing import Final

from pquantlib import qassert
from pquantlib.math.distributions.inverse_cumulative_normal import (
    InverseCumulativeNormal,
)
from pquantlib.math.randomnumbers.mersenne_twister import MersenneTwisterUniformRng
from pquantlib.models.marketmodels.brownian_generator import (
    BrownianGenerator,
    BrownianGeneratorFactory,
)

_PATHS_AT_ONCE: Final[int] = 128


class MTBrownianGenerator(BrownianGenerator):
    """Mersenne-twister Brownian generator for market-model simulations.

    # C++ parity: mtbrowniangenerator.hpp MTBrownianGenerator.
    """

    def __init__(self, factors: int, steps: int, seed: int = 0) -> None:
        self._factors = factors
        self._steps = steps
        self._last_step = 0
        qassert.require(factors * steps > 0, "dimensionality must be greater than 0")
        # Seed 0 takes one from the clock.
        self._generator = MersenneTwisterUniformRng(seed)
        # The variates of the current path, first by step and then by factor, and the paths to come.
        # Before the first path C++ has uniform numbers of zero.
        self._path: list[list[float]] = [
            [InverseCumulativeNormal.standard_value(0.0)] * factors for _ in range(steps)
        ]
        self._paths: list[list[list[float]]] = []

    def next_step(self, output: list[float]) -> float:
        """Fill ``output`` with this step's Gaussian variates; return weight 1.0.

        # C++ parity: mtbrowniangenerator.cpp MTBrownianGenerator::nextStep.
        """
        output[: self._factors] = self._path[self._last_step]
        self._last_step += 1
        return 1.0

    def next_path(self) -> float:
        """Draw a new uniform sequence; return its weight.

        # C++ parity: mtbrowniangenerator.cpp MTBrownianGenerator::nextPath.

        The paths are made ``_PATHS_AT_ONCE`` at a time.
        """
        if not self._paths:
            uniforms = self._generator.next_reals(_PATHS_AT_ONCE * self._steps * self._factors)
            variates = InverseCumulativeNormal.standard_values(uniforms)
            self._paths = variates.reshape(_PATHS_AT_ONCE, self._steps, self._factors).tolist()
            self._paths.reverse()
        self._path = self._paths.pop()
        self._last_step = 0
        return 1.0

    def number_of_factors(self) -> int:
        return self._factors

    def number_of_steps(self) -> int:
        return self._steps

    def paths_in_advance(self) -> int:
        return _PATHS_AT_ONCE


class MTBrownianGeneratorFactory(BrownianGeneratorFactory):
    """Factory building ``MTBrownianGenerator`` instances with a fixed seed.

    # C++ parity: mtbrowniangenerator.hpp MTBrownianGeneratorFactory.
    """

    def __init__(self, seed: int = 0) -> None:
        self._seed = seed

    def create(self, factors: int, steps: int) -> BrownianGenerator:
        return MTBrownianGenerator(factors, steps, self._seed)
