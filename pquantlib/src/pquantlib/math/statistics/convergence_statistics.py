"""Convergence-table decorator for a statistics class.

# C++ parity: ql/math/statistics/convergencestatistics.hpp (v1.44.1).

C++::

    template <class T, class U = DoublingConvergenceSteps>
    class ConvergenceStatistics : public T;

so, as with the other "inherit from the template parameter" classes in this
package, :class:`ConvergenceStatistics` is a **mixin** and the underlying
statistics class is supplied by multiple inheritance, mixin first::

    class ConvergingStatistics(ConvergenceStatistics, Statistics): ...

The sampling policy ``U`` *is* expressible directly, as a constructor
argument: pass ``sampling_rule=`` any object with ``initial_samples()`` and
``next_samples(current)``. It defaults to
:class:`DoublingConvergenceSteps`, exactly as in C++.

Passing an accumulator and an optional rule copies both. As in
``convergencestatistics.hpp:90-99``, the copy is reset before use, so
the table starts empty and the caller retains all previous samples.
"""

from __future__ import annotations

from collections.abc import Iterable
from copy import deepcopy
from typing import TYPE_CHECKING, Any, Protocol, cast, runtime_checkable

type _Fields = dict[str, object]


@runtime_checkable
class ConvergenceSteps(Protocol):
    """Sampling policy: at which sample counts the mean is recorded.

    # C++ parity: the informal ``U`` concept documented at
    # convergencestatistics.hpp:44-53.
    """

    def initial_samples(self) -> int: ...
    def next_samples(self, current: int) -> int: ...


class DoublingConvergenceSteps:
    """Record the mean at 1, 3, 7, 15, … samples.

    # C++ parity: ``class DoublingConvergenceSteps``
    # (convergencestatistics.hpp:33-37).
    """

    __slots__ = ()

    def initial_samples(self) -> int:
        """First sample count at which the mean is recorded."""
        return 1

    def next_samples(self, current: int) -> int:
        """Next sample count after ``current``."""
        return 2 * current + 1


class ConvergenceStatistics:
    """Adds a convergence table tracking the mean to a statistics class.

    # C++ parity: ``template <class T, class U> class ConvergenceStatistics``
    # (convergencestatistics.hpp:57-84).
    """

    # Deliberately *not* slotted: a mixin with a non-empty ``__slots__``
    # cannot be combined with a slotted statistics class ("multiple bases
    # have instance lay-out conflict"), and every underlying statistics
    # class in this package is slotted.
    _sampling_rule: ConvergenceSteps
    _table: list[tuple[int, float]]
    _next_sample_size: int

    if TYPE_CHECKING:
        # Supplied by the class this mixin is combined with — the C++ ``T``
        # template parameter.
        def samples(self) -> int: ...
        def mean(self) -> float: ...

    def __init__(
        self, *args: Any, stats: object | None = None, sampling_rule: ConvergenceSteps | None = None, **kwargs: Any
    ) -> None:
        """Copy a supplied accumulator or forward construction to the mixed-in class."""
        bases = type(self).__mro__
        underlying = bases[bases.index(ConvergenceStatistics) + 1]
        if args and isinstance(args[0], underlying):
            if stats is not None:
                raise TypeError("multiple values for stats")
            stats, args = args[0], args[1:]
        if args and isinstance(args[0], ConvergenceSteps):
            if sampling_rule is not None:
                raise TypeError("multiple values for sampling_rule")
            sampling_rule, args = args[0], args[1:]

        if stats is not None:
            if not isinstance(stats, underlying) or args or kwargs:
                raise TypeError(f"expected a {underlying.__name__} and an optional sampling rule")
            # object.__getstate__ separates ordinary attributes from inherited
            # slots. Copy both so reset() can retain the accumulator's configuration.
            state = cast("_Fields | tuple[_Fields | None, _Fields] | None", deepcopy(object.__getstate__(stats)))
            attributes, slots = state if isinstance(state, tuple) else (state, {})
            for name, value in {**(attributes or {}), **slots}.items():
                setattr(self, name, value)
        else:
            super().__init__(*args, **kwargs)

        self._sampling_rule = DoublingConvergenceSteps() if sampling_rule is None else deepcopy(sampling_rule)
        self._table = []
        self.reset()

    def add(self, value: float, weight: float = 1.0) -> None:
        """Add a datum and, at a sampling step, record the running mean.

        # C++ parity: convergencestatistics.hpp:103-112.
        """
        super().add(value, weight)  # type: ignore[misc]  # supplied by the mixed-in class
        if self.samples() == self._next_sample_size:
            self._table.append((self.samples(), self.mean()))
            self._next_sample_size = self._sampling_rule.next_samples(self._next_sample_size)

    def add_sequence(
        self, values: Iterable[float], weights: Iterable[float] | None = None
    ) -> None:
        """Add a sequence of data through :meth:`add`, so steps are recorded.

        # C++ parity: convergencestatistics.hpp:66-76 — redeclared on the
        # decorator precisely so it routes through the overriding ``add``.
        """
        if weights is None:
            for v in values:
                self.add(v)
        else:
            for v, w in zip(values, weights, strict=False):
                self.add(v, w)

    def reset(self) -> None:
        """Drop every sample and clear the convergence table.

        # C++ parity: convergencestatistics.hpp:115-120.
        """
        super().reset()  # type: ignore[misc]  # supplied by the mixed-in class
        # IncrementalStatistics calls self.reset() before the sampling rule is constructed.
        if not hasattr(self, "_sampling_rule"):
            return
        self._next_sample_size = self._sampling_rule.initial_samples()
        self._table.clear()

    def convergence_table(self) -> list[tuple[int, float]]:
        """The recorded ``(sample count, mean)`` pairs.

        # C++ parity: convergencestatistics.hpp:122-126.
        """
        return self._table
