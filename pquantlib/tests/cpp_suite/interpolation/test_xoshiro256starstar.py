"""The generator xoshiro256**.

# C++ parity: test-suite/xoshiro256starstar.cpp (v1.44.1).
"""

from __future__ import annotations

from collections.abc import Iterator

from pquantlib.math.array import total
from pquantlib.math.randomnumbers.xoshiro256_starstar import Xoshiro256StarStarUniformRng

_MASK64 = (1 << 64) - 1


def test_mean_and_std_dev_of_next_real() -> None:
    rng = Xoshiro256StarStarUniformRng(1)
    iterations = 10_000_000
    randoms = [rng.next_real() for _ in range(iterations)]
    assert min(randoms) > 0.0
    assert max(randoms) < 1.0
    mean = total(randoms) / iterations
    assert abs(0.5 - mean) <= 0.005
    # the variance, which C++ calls the standard deviation
    variance = total((x - mean) * (x - mean) for x in randoms) / iterations
    assert abs(1.0 / 12.0 - variance) <= 0.00005


def _reference(*state: int) -> Iterator[int]:
    """The implementation of D. Blackman and S. Vigna, https://prng.di.unimi.it/xoshiro256starstar.c."""

    def rotl(x: int, k: int) -> int:
        return (x << k | x >> (64 - k)) & _MASK64

    s = list(state)
    while True:
        yield rotl(s[1] * 5 & _MASK64, 7) * 9 & _MASK64
        t = s[1] << 17 & _MASK64
        s[2] ^= s[0]
        s[3] ^= s[1]
        s[1] ^= s[2]
        s[0] ^= s[3]
        s[2] ^= t
        s[3] = rotl(s[3], 45)


def test_against_reference_implementation_in_c() -> None:
    state = (18274946675476036270, 6043068446171522962, 96311065249897859, 16504445955133574805)
    reference = _reference(*state)
    from_seed = Xoshiro256StarStarUniformRng(10108360646465513120)
    from_state = Xoshiro256StarStarUniformRng.from_state(*state)
    expected = [next(reference) for _ in range(1000)]
    assert [from_seed.next_int64() for _ in range(1000)] == expected
    assert [from_state.next_int64() for _ in range(1000)] == expected


def test_absence_of_interaction_between_instances() -> None:
    def make(draws: int) -> Xoshiro256StarStarUniformRng:
        rng = Xoshiro256StarStarUniformRng(16880566536755896171)
        for _ in range(draws):
            rng.next_int64()
        return rng

    reference_value = make(999).next_int64()

    # one after the other
    rng1, rng2 = make(0), make(0)
    for _ in range(1000):
        rng1.next_int64()
    for _ in range(999):
        rng2.next_int64()
    assert rng2.next_int64() == reference_value

    # in turn
    rng3, rng4 = make(0), make(0)
    for _ in range(999):
        rng3.next_int64()
        rng4.next_int64()
    assert (rng3.next_int64(), rng4.next_int64()) == (reference_value, reference_value)
