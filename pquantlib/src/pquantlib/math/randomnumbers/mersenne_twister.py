"""Mersenne Twister MT19937 uniform random number generator.

# C++ parity: ql/math/randomnumbers/mt19937uniformrng.hpp +
# mt19937uniformrng.cpp — the QuantLib wrapper around the
# canonical 1997-2002 Matsumoto/Nishimura implementation.

Period 2^19937 - 1, 32-bit output via Tempering, 624-word state.
Bit-identical sequence to the C++ reference for any nonzero seed.

The state is an array of unsigned 32-bit integers. C++ makes a new state in
one go too, but tempers a number when it is asked for; here all 624 numbers
of a state are tempered at once, which gives the same sequence.

Both C++ constructors are here: the single-seed one and the
``std::vector<unsigned long>`` one (Matsumoto's ``init_by_array``), exposed
as :meth:`MersenneTwisterUniformRng.from_seeds`. The latter is what
``SeedGenerator`` builds its generator from, so it is not optional.
"""

from __future__ import annotations

from collections.abc import Sequence
from copy import deepcopy
from typing import Final, cast

import numpy as np

from pquantlib.math.array import Array
from pquantlib.math.randomnumbers.random_number_generator import Sample

_N: Final[int] = 624  # state size
_M: Final[int] = 397  # shift size
_MATRIX_A: Final = np.uint32(0x9908B0DF)
_UPPER_MASK: Final[int] = 0x80000000  # most significant w-r bits
_LOWER_MASK: Final[int] = 0x7FFFFFFF  # least significant r bits
_MASK32: Final[int] = 0xFFFFFFFF
_INV_2_POW_32: Final[float] = 1.0 / 4294967296.0


class MersenneTwisterUniformRng:
    """MT19937 uniform RNG over (0.0, 1.0).

    # C++ parity: ``MersenneTwisterUniformRng`` in
    # ql/math/randomnumbers/mt19937uniformrng.{hpp,cpp}.

    Construct with a nonzero seed for deterministic sequences. Seed 0 means
    "pick a seed from ``SeedGenerator``", which is clock-derived and therefore
    not reproducible — exactly as documented in C++ ("if the given seed is 0,
    a random seed will be chosen based on clock()").
    """

    __slots__ = ("_mt", "_mti", "_numbers", "_tempered")

    def __init__(self, seed: int = 0) -> None:
        self._set_state(self._seeded_state(seed))

    @classmethod
    def from_seeds(cls, seeds: Sequence[int]) -> MersenneTwisterUniformRng:
        """Seed from a key array (Matsumoto's ``init_by_array``).

        # C++ parity: ``MersenneTwisterUniformRng(const std::vector<unsigned
        # long>&)`` (mt19937uniformrng.cpp:104-123).
        """
        rng = cls.__new__(cls)
        mt = cls._seeded_state(19650218)
        n_seeds = len(seeds)
        i = 1
        j = 0
        k = _N if n_seeds < _N else n_seeds
        while k:
            mt[i] = (
                (mt[i] ^ ((mt[i - 1] ^ (mt[i - 1] >> 30)) * 1664525)) + seeds[j] + j
            ) & _MASK32
            i += 1
            j += 1
            if i >= _N:
                mt[0] = mt[_N - 1]
                i = 1
            if j >= n_seeds:
                j = 0
            k -= 1
        for _ in range(_N - 1, 0, -1):
            mt[i] = ((mt[i] ^ ((mt[i - 1] ^ (mt[i - 1] >> 30)) * 1566083941)) - i) & _MASK32
            i += 1
            if i >= _N:
                mt[0] = mt[_N - 1]
                i = 1
        # MSB is 1, assuring a non-zero initial array.
        mt[0] = _UPPER_MASK
        rng._set_state(mt)
        return rng

    def _set_state(self, state: list[int]) -> None:
        self._mt = np.array(state, dtype=np.uint32)
        self._mti: int = _N
        # The tempered numbers of the state, as an array and as Python integers.
        self._tempered = np.zeros(_N, dtype=np.uint32)
        self._numbers: list[int] = [0] * _N

    def __deepcopy__(self, memo: dict[int, object]) -> MersenneTwisterUniformRng:
        """Copy the complete RNG as in QuantLib v1.44.1 randomsequencegenerator.hpp:53-57."""
        other = object.__new__(type(self))
        if type(self) is not MersenneTwisterUniformRng:
            # Subclasses can have both ordinary attributes and inherited slots.
            memo[id(self)] = other
            state = cast("tuple[dict[str, object] | None, dict[str, object]]", object.__getstate__(self))
            attributes, slots = deepcopy(state, memo)
            if attributes is not None:
                other.__dict__.update(attributes)
            for name, value in slots.items():
                object.__setattr__(other, name, value)
            return other

        # The base generator replaces its tempered buffers on each twist.
        other._mt = self._mt.copy()
        other._mti = self._mti
        other._tempered = self._tempered
        other._numbers = self._numbers
        return other

    @staticmethod
    def _seeded_state(seed: int) -> list[int]:
        # C++ parity: mt19937uniformrng.cpp:86-100.
        if seed == 0:
            # C++ parity: mt19937uniformrng.cpp:88 — seed 0 defers to the
            # clock-seeded SeedGenerator singleton. Imported here rather than
            # at module scope because SeedGenerator is built out of this very
            # class (C++ has the same cycle via the .cpp include).
            from pquantlib.math.randomnumbers.seed_generator import (  # noqa: PLC0415
                SeedGenerator,
            )

            seed = SeedGenerator.instance().get()
        prev = seed & _MASK32
        state = [prev]
        for mti in range(1, _N):
            prev = (1812433253 * (prev ^ (prev >> 30)) + mti) & _MASK32
            state.append(prev)
        return state

    def _twist(self) -> None:
        # C++ parity: mt19937uniformrng.cpp:125-143.
        mt = self._mt
        # A new word needs the one 397 places on, which from place 227 is itself new.
        for first, last, shift in (
            (0, _N - _M, _M),
            (_N - _M, 2 * (_N - _M), _M - _N),
            (2 * (_N - _M), _N - 1, _M - _N),
        ):
            y = (mt[first:last] & _UPPER_MASK) | (mt[first + 1 : last + 1] & _LOWER_MASK)
            mt[first:last] = mt[first + shift : last + shift] ^ (y >> 1) ^ ((y & 1) * _MATRIX_A)
        z = (mt[_N - 1 :] & _UPPER_MASK) | (mt[:1] & _LOWER_MASK)
        mt[_N - 1 :] = mt[_M - 1 : _M] ^ (z >> 1) ^ ((z & 1) * _MATRIX_A)
        self._mti = 0

        # Tempering, mt19937uniformrng.hpp:62-76.
        y = mt ^ (mt >> 11)
        y ^= (y << 7) & 0x9D2C5680
        y ^= (y << 15) & 0xEFC60000
        y ^= y >> 18
        self._tempered = y
        self._numbers = y.tolist()

    def next_int32(self) -> int:
        """Return a random integer in ``[0, 0xFFFFFFFF]`` (C++ ``nextInt32``)."""
        if self._mti == _N:
            self._twist()
        number = self._numbers[self._mti]
        self._mti += 1
        return number

    def next_real(self) -> float:
        """Return a random uniform in (0.0, 1.0) — C++ ``nextReal``."""
        # C++ parity: mt19937uniformrng.hpp:57.
        return (float(self.next_int32()) + 0.5) * _INV_2_POW_32

    def next_reals(self, count: int) -> Array:
        """What ``count`` calls of ``next_real`` return."""
        parts: list[Array] = []
        while count > 0:
            if self._mti == _N:
                self._twist()
            part = self._tempered[self._mti : self._mti + count]
            parts.append((part.astype(np.float64) + 0.5) * _INV_2_POW_32)
            self._mti += len(part)
            count -= len(part)
        return np.concatenate(parts) if parts else np.empty(0, dtype=np.float64)

    def next(self) -> Sample:
        """One sample with weight 1.0."""
        return Sample(value=self.next_real(), weight=1.0)

    def dimension(self) -> int:
        """Scalar RNG — dimension is always 1."""
        return 1
