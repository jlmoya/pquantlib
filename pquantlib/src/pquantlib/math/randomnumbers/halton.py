"""Halton low-discrepancy sequence generator.

# C++ parity: ql/math/randomnumbers/haltonrsg.{hpp,cpp} (v1.43).

Halton sequences extend van der Corput sequences across multiple
dimensions: the i-th coordinate uses the i-th prime as its base. The smile
fits (SABR, ZABR, SVI, no-arbitrage SABR) take their restart points from it.
"""

from __future__ import annotations

from dataclasses import dataclass

from pquantlib import qassert
from pquantlib.math.prime_numbers import PrimeNumbers
from pquantlib.math.randomnumbers.random_sequence_generator import RandomSequenceGenerator


@dataclass(frozen=True, slots=True)
class HaltonSample:
    """A Halton sample: ``value`` vector + uniform-weight 1.0.

    # C++ parity: ``HaltonRsg::sample_type``, which is
    # ``Sample<std::vector<Real>>``.
    """

    value: tuple[float, ...]
    weight: float = 1.0


class HaltonRsg:
    """Halton low-discrepancy sequence generator.

    Args:
        dimensionality: number of dimensions in each sample (>= 1).
        seed: Mersenne Twister seed of the random start and shift. The
            default 0 takes a seed from the clock, as in C++, so the
            sequence then differs from run to run.
        random_start: if True, draw a random per-dimension integer
            offset added to the Halton counter. Default True.
        random_shift: if True, draw a random per-dimension uniform
            offset added (mod 1) to each sample value. Default False.

    Use:

        rsg = HaltonRsg(dimensionality=4, seed=42)
        sample = rsg.next_sequence()
        # sample.value is a 4-tuple of floats in [0, 1).

    # C++ parity: ql/math/randomnumbers/haltonrsg.hpp ``class HaltonRsg``.
    """

    def __init__(
        self,
        dimensionality: int,
        seed: int = 0,
        random_start: bool = True,
        random_shift: bool = False,
    ) -> None:
        qassert.require(dimensionality > 0, "dimensionality must be greater than 0")
        self._dim: int = dimensionality
        self._counter: int = 0
        self._random_start: list[int] = [0] * dimensionality
        self._random_shift: list[float] = [0.0] * dimensionality
        if random_start or random_shift:
            uniform_rsg = RandomSequenceGenerator.from_seed(dimensionality, seed)
            if random_start:
                self._random_start = uniform_rsg.next_int32_sequence()
            if random_shift:
                self._random_shift = [float(u) for u in uniform_rsg.next_sequence().value]
        # Cache the last-emitted vector for ``last_sequence``.
        self._last: tuple[float, ...] = tuple(0.0 for _ in range(dimensionality))

    # --- public API ----------------------------------------------------

    def dimension(self) -> int:
        return self._dim

    def next_sequence(self) -> HaltonSample:
        """Return the next Halton sample.

        # C++ parity: ``HaltonRsg::nextSequence`` (haltonrsg.cpp:56-72).
        """
        self._counter += 1
        result = [0.0] * self._dim
        for i in range(self._dim):
            b = PrimeNumbers.get(i)
            k = self._counter + self._random_start[i]
            h = 0.0
            f = 1.0
            while k != 0:
                f /= b
                h += (k % b) * f
                k //= b
            v = h + self._random_shift[i]
            # Wrap to [0, 1).
            v -= int(v)
            result[i] = v
        self._last = tuple(result)
        return HaltonSample(value=self._last)

    def last_sequence(self) -> HaltonSample:
        """Return the most recently emitted sample.

        # C++ parity: ``HaltonRsg::lastSequence``.
        """
        return HaltonSample(value=self._last)


__all__ = ["HaltonRsg", "HaltonSample"]
