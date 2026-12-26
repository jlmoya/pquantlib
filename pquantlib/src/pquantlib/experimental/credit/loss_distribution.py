"""LossDist — probability formulas + bucketed convolution algorithms.

# C++ parity: ql/experimental/credit/lossdistribution.{hpp,cpp} (v1.43).

Top-level abstractions:

  - ``LossDist`` — abstract base; subclasses build a
    ``Distribution`` from per-name (notional, probability) arrays.
  - ``LossDistBinomial`` — binomial loss distribution with constant
    per-name notional + probability (uses p[0]/n).
  - ``LossDistHomogeneous`` — exact loss distribution for equal-volume,
    varying-probability names via Ma 2007 / Hull-White 2004 recursion.
  - ``LossDistBucketing`` — Hull-White bucketing for arbitrary
    notionals + probabilities (no copula).
  - ``LossDistMonteCarlo`` — Monte-Carlo sampling for arbitrary
    notionals + probabilities, independent default events.

Plus the static helpers exposed at module scope (mirrors C++
``LossDist::probabilityOfNEvents`` etc.):

  - ``probability_of_n_events_vec(p)`` — full P(N=k) array.
  - ``probability_of_n_events(n, p)`` — single P(N=n).
  - ``probability_of_at_least_n_events(n, p)`` — P(N>=n).
  - ``binomial_probability_of_n_events(n, p)`` — Binomial(p[0], len(p)).
  - ``binomial_probability_of_at_least_n_events(n, p)`` — Binomial>=.

# C++ parity divergence: the C++ MersenneTwisterUniformRng is replaced by
# pquantlib.math.randomnumbers.mt19937_uniform_rng to match the EXACT-tier
# RNG porting policy in MEMORY.md.

Two C++ defects are reproduced verbatim; see
``binomial_probability_of_at_least_n_events`` and ``LossDistBinomial.__call__``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Final

import numpy as np
import numpy.typing as npt

from pquantlib import qassert
from pquantlib.experimental.credit.distribution import Distribution
from pquantlib.math.distributions.binomial_distribution import (
    BinomialDistribution,
    CumulativeBinomialDistribution,
)
from pquantlib.math.randomnumbers.mersenne_twister import MersenneTwisterUniformRng

# ``BigNatural`` is ``unsigned QL_BIG_INTEGER`` (ql/types.hpp), 64-bit on every
# platform this port targets. Only the *sign* of the wrap matters below: any
# negative int becomes a value far above any realistic pool size.
_BIG_NATURAL_MASK: Final[int] = (1 << 64) - 1


def _to_big_natural(k: int) -> int:
    """Reproduce C++'s implicit ``int`` -> ``BigNatural`` conversion."""
    return k & _BIG_NATURAL_MASK


# ----- module-level static helpers --------------------------------------------


def binomial_probability_of_n_events(n: int, p: list[float]) -> float:
    """P(N=n) under Binomial(p[0], len(p)).

    # C++ parity: LossDist::binomialProbabilityOfNEvents at
    # lossdistribution.cpp:27-32.
    """
    return BinomialDistribution(p[0], len(p))(n)


def binomial_probability_of_at_least_n_events(n: int, p: list[float]) -> float:
    """P(N>=n) under Binomial(p[0], len(p)).

    # C++ parity: LossDist::binomialProbabilityOfAtLeastNEvents at
    # lossdistribution.cpp:34-46::

        CumulativeBinomialDistribution binomial(p[0], p.size());
        return 1.0 - binomial(n-1);

    # C++ parity note (DEFECT, reproduced verbatim): ``operator()`` takes a
    # ``BigNatural`` (binomialdistribution.hpp:71), so at ``n == 0`` the
    # argument ``n-1 == -1`` converts to the largest unsigned value, the guard
    # ``if (k >= n_) return 1.0;`` (hpp:72-73) fires, and the function returns
    # ``1.0 - 1.0 == 0.0`` — i.e. **P(N >= 0) comes out 0 instead of 1**.
    # Pinned by ``lossdist_binom_prob_at_least_n_events[0] == 0``. The wrap is
    # made explicit here because Python ints do not overflow.
    """
    binomial = CumulativeBinomialDistribution(p[0], len(p))
    return 1.0 - binomial(_to_big_natural(n - 1))


def probability_of_n_events_vec(p: list[float]) -> list[float]:
    """Full P(N=k) array using the Ma 2007 / Hull-White recursion.

    # C++ parity: LossDist::probabilityOfNEvents(vector<Real>&) at
    # lossdistribution.cpp:49-64.
    """
    n = len(p)
    probability = [0.0] * (n + 1)
    probability[0] = 1.0
    for j in range(n):
        prev = list(probability)
        probability[0] = prev[0] * (1.0 - p[j])
        for i in range(1, j + 1):
            probability[i] = prev[i - 1] * p[j] + prev[i] * (1.0 - p[j])
        probability[j + 1] = prev[j] * p[j]
    return probability


def probability_of_n_events(k: int, p: list[float]) -> float:
    """P(N=k) for a heterogeneous probability vector.

    # C++ parity: LossDist::probabilityOfNEvents(int, vector<Real>&) at
    # lossdistribution.cpp:67-69 — delegates to the vector overload.
    """
    return probability_of_n_events_vec(p)[k]


def probability_of_at_least_n_events(k: int, p: list[float]) -> float:
    """P(N>=k) for a heterogeneous probability vector.

    # C++ parity: LossDist::probabilityOfAtLeastNEvents at
    # lossdistribution.cpp:112-118.
    """
    probability = probability_of_n_events_vec(p)
    sum_below = 1.0
    for j in range(k):
        sum_below -= probability[j]
    return sum_below


# ----- functor-style wrappers (mirror C++ class wrappers) ---------------------


class ProbabilityOfNEvents:
    """Functor wrapping P(N=n).

    # C++ parity: lossdistribution.hpp:67.
    """

    __slots__ = ("_n",)

    def __init__(self, n: int) -> None:
        self._n = n

    def __call__(self, p: list[float]) -> float:
        return probability_of_n_events(self._n, p)


class ProbabilityOfAtLeastNEvents:
    """Functor wrapping P(N>=n).

    # C++ parity: lossdistribution.hpp:76.
    """

    __slots__ = ("_n",)

    def __init__(self, n: int) -> None:
        self._n = n

    def __call__(self, p: list[float]) -> float:
        return probability_of_at_least_n_events(self._n, p)


class BinomialProbabilityOfAtLeastNEvents:
    """Functor wrapping Binomial-P(N>=n).

    # C++ parity: lossdistribution.hpp:85.
    """

    __slots__ = ("_n",)

    def __init__(self, n: int) -> None:
        self._n = n

    def __call__(self, p: list[float]) -> float:
        return binomial_probability_of_at_least_n_events(self._n, p)


# ----- abstract base + concretes ----------------------------------------------


class LossDist(ABC):
    """Abstract base for bucketed loss-distribution algorithms.

    Each subclass produces a ``Distribution`` from per-name volume +
    probability arrays. The ``n_buckets`` + ``maximum`` parameters fix
    the loss grid the result is discretised onto.
    """

    @abstractmethod
    def __call__(
        self, volumes: list[float], probabilities: list[float]
    ) -> Distribution:
        """Produce a bucketed loss distribution."""

    @abstractmethod
    def buckets(self) -> int: ...

    @abstractmethod
    def maximum(self) -> float: ...


class LossDistBinomial(LossDist):
    """Binomial loss distribution with constant volume + probability.

    Treats the input as a Binomial(probabilities[0], len(volumes)) with
    a uniform per-name volume.

    # C++ parity: lossdistribution.hpp:95 + cpp:146-179.
    """

    __slots__ = (
        "_excess_probability",
        "_maximum",
        "_n",
        "_n_buckets",
        "_probability",
        "_volume",
    )

    def __init__(self, n_buckets: int, maximum: float) -> None:
        self._n_buckets = n_buckets
        self._maximum = maximum
        self._volume: float = 0.0
        self._n: int = 0
        self._probability: list[float] = []
        self._excess_probability: list[float] = []

    def buckets(self) -> int:
        return self._n_buckets

    def maximum(self) -> float:
        return self._maximum

    def volume(self) -> float:
        return self._volume

    def size(self) -> int:
        return self._n

    def probability(self) -> list[float]:
        return list(self._probability)

    def excess_probability(self) -> list[float]:
        return list(self._excess_probability)

    def for_uniform(
        self, n: int, volume: float, probability: float
    ) -> Distribution:
        """3-arg overload — Binomial(probability, n) with uniform ``volume`` per name.

        # C++ parity: lossdistribution.cpp:146-172.
        """
        self._n = n
        self._probability = [0.0] * (n + 1)
        dist = Distribution(self._n_buckets, 0.0, self._maximum)
        binomial = BinomialDistribution(probability, n)
        for i in range(n + 1):
            # # C++ parity note (DEFECT, reproduced verbatim): the guard reads
            # the MEMBER ``volume_``, not the ``volume`` parameter
            # (lossdistribution.cpp:155). ``volume_`` is declared without an
            # initialiser (lossdistribution.hpp:111) and neither operator()
            # ever assigns it, so C++ tests an indeterminate value. See the
            # note on :meth:`__call__`.
            if self._volume * i <= self._maximum:
                self._probability[i] = binomial(i)
                bucket = dist.locate(volume * i)
                dist.add_density(bucket, self._probability[i] / dist.dx(bucket))
                dist.add_average(bucket, volume * i)

        self._excess_probability = [0.0] * (n + 1)
        self._excess_probability[self._n] = self._probability[self._n]
        for k in range(self._n - 1, -1, -1):
            self._excess_probability[k] = (
                self._excess_probability[k + 1] + self._probability[k]
            )

        dist.normalize()
        return dist

    def __call__(
        self, volumes: list[float], probabilities: list[float]
    ) -> Distribution:
        """Variant overload using parallel arrays — picks the head as the binomial pair.

        # C++ parity: lossdistribution.cpp:174-179 — delegates to the 3-arg
        # overload ``(nominals.size(), nominals[0], probabilities[0])``.

        # C++ parity note (DEFECT, reproduced verbatim): neither this overload
        # nor the 3-arg one ever assigns ``volume_``, which
        # lossdistribution.hpp:111 declares as a bare ``mutable Real volume_;``
        # with no initialiser — yet lossdistribution.cpp:155 reads it as the
        # loop guard ``if (volume_ * i <= maximum_)``. C++ therefore branches on
        # an indeterminate value and ``volume()`` returns garbage. Measured over
        # 25 runs of the v1.43 probe on arm64/libc++ the value is a different
        # denormal near 2.14e-314 every time, so the guard never binds; the
        # probe pins that outcome as ``lossdist_binomial_defect_guard_binds ==
        # false`` rather than pinning the unpinnable float. Leaving
        # ``self._volume`` at its 0.0 default puts this port in exactly that
        # regime. An earlier revision of this file assigned
        # ``self._volume = volumes[0]`` to "plug the hole"; that silently
        # changed the guard (it can then bind) and is NOT what C++ does.
        """
        return self.for_uniform(len(volumes), volumes[0], probabilities[0])


class LossDistHomogeneous(LossDist):
    """Exact loss distribution for equal-volume names with varying probabilities.

    # C++ parity: lossdistribution.hpp:138 + cpp:182-224. Implementation
    # follows Xiaofong Ma's PhD thesis recursion (formula 2.1).
    """

    __slots__ = (
        "_excess_probability",
        "_maximum",
        "_n",
        "_n_buckets",
        "_probability",
        "_volume",
    )

    def __init__(self, n_buckets: int, maximum: float) -> None:
        self._n_buckets = n_buckets
        self._maximum = maximum
        self._n: int = 0
        self._volume: float = 0.0
        self._probability: list[float] = []
        self._excess_probability: list[float] = []

    def buckets(self) -> int:
        return self._n_buckets

    def maximum(self) -> float:
        return self._maximum

    def size(self) -> int:
        return self._n

    def volume(self) -> float:
        return self._volume

    def probability(self) -> list[float]:
        return list(self._probability)

    def excess_probability(self) -> list[float]:
        return list(self._excess_probability)

    def for_volume(self, volume: float, p: list[float]) -> Distribution:
        """Build the loss distribution given a single ``volume`` + probability vector.

        # C++ parity: lossdistribution.cpp:182-217.
        """
        self._volume = volume
        self._n = len(p)
        self._probability = [0.0] * (self._n + 1)
        self._probability[0] = 1.0
        for k in range(self._n):
            prev = list(self._probability)
            self._probability[0] = prev[0] * (1.0 - p[k])
            for i in range(1, k + 1):
                self._probability[i] = prev[i - 1] * p[k] + prev[i] * (1.0 - p[k])
            self._probability[k + 1] = prev[k] * p[k]

        self._excess_probability = [0.0] * (self._n + 1)
        self._excess_probability[self._n] = self._probability[self._n]
        for k in range(self._n - 1, -1, -1):
            self._excess_probability[k] = (
                self._excess_probability[k + 1] + self._probability[k]
            )

        dist = Distribution(self._n_buckets, 0.0, self._maximum)
        for i in range(self._n + 1):
            if volume * i <= self._maximum:
                bucket = dist.locate(volume * i)
                dist.add_density(bucket, self._probability[i] / dist.dx(bucket))
                dist.add_average(bucket, volume * i)

        dist.normalize()
        return dist

    def __call__(
        self, volumes: list[float], probabilities: list[float]
    ) -> Distribution:
        """Treat ``volumes[0]`` as the shared notional + delegate.

        # C++ parity: lossdistribution.cpp:220-224.
        """
        return self.for_volume(volumes[0], probabilities)


class LossDistBucketing(LossDist):
    """Hull-White bucketing for arbitrary notionals + independent probabilities.

    # C++ parity: lossdistribution.hpp:170 + cpp:227-298.

    Independence is assumed (no copula). For correlated names use the
    latent-model loss models from the downstream W3 clusters.
    """

    __slots__ = ("_epsilon", "_maximum", "_n_buckets")

    def __init__(
        self, n_buckets: int, maximum: float, epsilon: float = 1e-6
    ) -> None:
        self._n_buckets = n_buckets
        self._maximum = maximum
        self._epsilon = epsilon

    def buckets(self) -> int:
        return self._n_buckets

    def maximum(self) -> float:
        return self._maximum

    def _target_buckets(self, losses: npt.NDArray[np.floating]) -> npt.NDArray[np.intp]:
        """The bucket of each loss, from the one of its column on; ``buckets()`` is beyond the last.

        # C++ parity: lossdistribution.cpp:292-298.
        """
        edges = self._maximum / self._n_buckets * np.arange(self._n_buckets)
        first_above = np.searchsorted(edges, losses + self._epsilon, side="right")
        first_above = np.maximum(first_above, np.arange(self._n_buckets))
        return np.where(first_above == self._n_buckets, self._n_buckets, first_above - 1)

    def __call__(
        self, volumes: list[float], probabilities: list[float]
    ) -> Distribution:
        return self.distributions(volumes, [probabilities])[0]

    def distributions(
        self, volumes: Sequence[float], probabilities: Sequence[Sequence[float]]
    ) -> list[Distribution]:
        """The distribution for each of several vectors of probabilities of the same names.

        # C++ parity: lossdistribution.cpp:230-290. C++ goes through the buckets from the last to
        the first and moves a part of the probability ``p`` of each to a bucket further up. So the
        source still has the values of the name before, and the target has already given its own
        part away. If several buckets have the same target, the last of them comes first: its
        target is the closest.
        """
        n = self._n_buckets
        dx = self._maximum / n
        columns = np.arange(n)
        lower = dx * columns
        upper = dx * (columns + 1)
        by_name = np.asarray(probabilities, dtype=np.float64)
        qassert.require(
            len(volumes) == by_name.shape[1],
            f"sizes differ: {len(volumes)} vs {by_name.shape[1]}",
        )

        p = np.zeros((len(probabilities), n))
        p[:, 0] = 1.0
        a = np.tile(lower + dx / 2.0, (len(probabilities), 1))
        a[:, 0] = 0.0
        for i, volume in enumerate(volumes):
            probability = by_name[:, i : i + 1]
            live = p > 0.0
            moved = a + volume
            if volume < 0.0:
                lowest = float(moved[live].min())
                qassert.require(lowest >= 0.0, f"loss {lowest:g} must be >= 0")
            target = self._target_buckets(moved)
            wrong = live & (target < columns)
            if wrong.any():
                k = int(np.nonzero(wrong)[1].max())
                qassert.fail(f"u={k - 1}<k={k} at i={i}")
            offset = np.where(live, target - columns, 0)
            old_p, dp = p, p * probability
            a = np.where(live & (offset == 0), a + probability * volume, a)
            wrong = ~((a + self._epsilon >= lower) & (a < upper))
            if wrong.any():
                qassert.fail(f"a out of range at k={int(np.nonzero(wrong)[1].max())}, contract {i}")
            p = np.where(offset > 0, p - dp, p)

            inside = np.where(target < n, offset, 0)
            for s in range(1, int(inside.max()) + 1):
                chosen = inside[:, : n - s] == s
                if not chosen.any():
                    continue
                share = np.where(chosen, dp[:, : n - s], 0.0)
                moves = share > 0.0
                ratio = np.zeros_like(share)
                with np.errstate(over="ignore"):
                    np.divide(p[:, s:], old_p[:, : n - s], out=ratio, where=moves)
                    np.divide(ratio, probability, out=ratio, where=moves)
                f = 1.0 / (1.0 + ratio)
                a[:, s:] = np.where(moves, (1.0 - f) * a[:, s:] + f * moved[:, : n - s], a[:, s:])
                p[:, s:] += share

        result: list[Distribution] = []
        for densities, averages in zip((p / dx).tolist(), a.tolist(), strict=True):
            dist = Distribution(n, 0.0, self._maximum)
            for k in range(n):
                dist.add_density(k, densities[k])
                dist.add_average(k, averages[k])
            result.append(dist)
        return result


class LossDistMonteCarlo(LossDist):
    """Monte-Carlo sampling for independent default events.

    # C++ parity: lossdistribution.hpp:193 + cpp:302-322.
    """

    __slots__ = ("_epsilon", "_maximum", "_n_buckets", "_seed", "_simulations")

    def __init__(
        self,
        n_buckets: int,
        maximum: float,
        simulations: int,
        seed: int = 42,
        epsilon: float = 1e-6,
    ) -> None:
        self._n_buckets = n_buckets
        self._maximum = maximum
        self._simulations = simulations
        self._seed = seed
        self._epsilon = epsilon

    def buckets(self) -> int:
        return self._n_buckets

    def maximum(self) -> float:
        return self._maximum

    def __call__(
        self, volumes: list[float], probabilities: list[float]
    ) -> Distribution:
        # # C++ parity: lossdistribution.cpp:302-322. Uses
        # MersenneTwisterUniformRng — Python port uses pquantlib's
        # mersenne_twister implementation.
        dist = Distribution(self._n_buckets, 0.0, self._maximum)
        rng = MersenneTwisterUniformRng(self._seed)
        for _ in range(self._simulations):
            e = 0.0
            for j in range(len(volumes)):
                r = rng.next().value
                if r <= probabilities[j]:
                    e += volumes[j]
            dist.add(e + self._epsilon)
        dist.normalize()
        return dist
