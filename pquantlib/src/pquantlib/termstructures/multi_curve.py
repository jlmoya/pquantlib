"""Utility class to manage a cycle of mutually dependent curves.

# C++ parity: ql/termstructures/multicurve.{hpp,cpp} (v1.43)

A "multi curve" is a set of yield curves that cannot be built one after
another because each needs the others: a 3M forwarding curve whose swap
helpers discount off an OIS curve that is itself a spread over the 3M
curve; a 3M/6M pair joined by basis swaps. :class:`MultiCurve` builds
such a cycle by handing every member's residuals to ONE optimizer, via
:class:`~pquantlib.termstructures.global_bootstrap.MultiCurveBootstrap`.

The recipe (C++ multicurve.hpp:41-78, restated for this port):

1. Create a :class:`RelinkableYieldTermStructure` for every member that something
   else has to reference BEFORE it exists.
2. Build each member, pointing at those links.
3. Build the :class:`MultiCurve`.
4. Register each member: :meth:`MultiCurve.add_bootstrapped_curve` for
   curves driven by a
   :class:`~pquantlib.termstructures.global_bootstrap.GlobalBootstrap`,
   :meth:`MultiCurve.add_non_bootstrapped_curve` for everything else
   (spreaded curves, say). Both take the member's link and the member.

Divergence from C++: no ``Handle``
----------------------------------

The C++ class is, mechanically, about handle relinking and about breaking
``shared_ptr`` ownership cycles. pquantlib has NEITHER ``Handle`` nor
``RelinkableHandle`` — they are allowlisted in
``migration-harness/check_coverage.py`` with the documented approach
"thread the pointed-to object directly and re-register observers
explicitly". So this class is re-derived rather than transliterated:

- **``RelinkableHandle<YieldTermStructure>`` →**
  :class:`~pquantlib.termstructures.relinkable_yield_term_structure.RelinkableYieldTermStructure`,
  a forwarding ``YieldTermStructure``. As in
  ``linkTo(..., registerAsObserver=false)`` (multicurve.cpp:58), the link
  does NOT observe its target — that is what keeps notifications from
  going round the cycle forever.
- **``null_deleter``** (multicurve.cpp:58) exists so the internal handle
  can point at a curve it does not own. Python reference semantics make
  ownership a non-question; there is nothing to port and nothing faked.
- **``ext::enable_shared_from_this``** (multicurve.hpp:82) exists so
  ``addCurve`` can build an aliasing ``shared_ptr`` that co-owns the
  MultiCurve. See :meth:`MultiCurve.add_bootstrapped_curve` for how the
  "every cycle member stays alive as long as any one of them is" property
  is preserved without it.
- **The external handle** the C++ methods return is, in this port, the
  curve itself.

What is genuinely portable — and what the cross-validation tests pin — is
the RESULT: a cycle of curves that reprices every member's helpers, with
the spread relation between members holding exactly.
"""

from __future__ import annotations

import contextlib
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

from pquantlib import qassert
from pquantlib.termstructures.global_bootstrap import (
    MultiCurveBootstrap,
    MultiCurveBootstrapContributor,
)
from pquantlib.termstructures.relinkable_yield_term_structure import RelinkableYieldTermStructure

if TYPE_CHECKING:
    from pquantlib.math.optimization.end_criteria import EndCriteria
    from pquantlib.math.optimization.optimization_method import OptimizationMethod


class MultiCurveBootstrapProvider(ABC):
    """A curve that can contribute to a joint multi-curve solve.

    # C++ parity: ``struct MultiCurveBootstrapProvider`` at
    # multicurve.hpp:36-39. ``PiecewiseYieldCurve`` implements it by
    # returning the address of its own bootstrap when that bootstrap is a
    # ``MultiCurveBootstrapContributor``, and ``nullptr`` otherwise
    # (piecewiseyieldcurve.hpp:148-154).
    """

    @abstractmethod
    def multi_curve_bootstrap_contributor(
        self,
    ) -> MultiCurveBootstrapContributor | None:
        """C++ multicurve.hpp:38 — ``None`` when the curve is not globally
        bootstrapped."""


class MultiCurve:
    """Builds a set of curves that form a dependency cycle.

    # C++ parity: ``class MultiCurve`` at multicurve.hpp:79-104 and
    # multicurve.cpp:25-77.

    C++ derives from ``Observer`` (and from ``enable_shared_from_this``);
    this port keeps the observer role — :meth:`update` is the notification
    fan-out that keeps every member in step — and drops the second base,
    which has no Python meaning.
    """

    def __init__(
        self,
        accuracy: float | None = None,
        optimizer: OptimizationMethod | None = None,
        end_criteria: EndCriteria | None = None,
    ) -> None:
        """Merge of the two C++ constructors (multicurve.cpp:25-30).

        Both simply forward to the matching ``MultiCurveBootstrap``
        constructor, so the merged signature is the merged signature of
        those two.
        """
        self._multi_curve_bootstrap: MultiCurveBootstrap = MultiCurveBootstrap(
            accuracy, optimizer, end_criteria
        )
        # C++ ``curves_`` (multicurve.hpp:103) — strong references to every
        # member, which is what keeps the cycle alive.
        self._curves: list[Any] = []
        # Re-entrancy latch, see ``update``.
        self._updating: bool = False

    # -- registration ------------------------------------------------------

    def add_bootstrapped_curve(
        self,
        internal_link: RelinkableYieldTermStructure | None,
        curve: Any,
    ) -> Any:
        """Register a globally bootstrapped member of the cycle.

        # C++ parity: ``MultiCurve::addBootstrappedCurve``, multicurve.cpp:32-43.

        ``internal_link`` may be ``None`` when nothing in the cycle had to
        reference this curve before it existed — a case C++ cannot have,
        since there the handle is how the curve is referenced at all.
        """
        self._require_empty(internal_link)
        qassert.require(
            isinstance(curve, MultiCurveBootstrapProvider),
            "curve must be a MultiCurveBootstrapProvider",
        )
        provider: MultiCurveBootstrapProvider = curve
        contributor = provider.multi_curve_bootstrap_contributor()
        qassert.require(
            contributor is not None,
            "curve does not provide a valid multi curve bootstrap contributor",
        )
        assert contributor is not None
        # C++ parity: multicurve.cpp:41.
        self._multi_curve_bootstrap.add(contributor)
        return self._add_curve(internal_link, curve)

    def add_non_bootstrapped_curve(
        self, internal_link: RelinkableYieldTermStructure | None, curve: Any
    ) -> Any:
        """Register a member that is not bootstrapped (e.g. a spreaded curve).

        # C++ parity: ``MultiCurve::addNonBootstrappedCurve``,
        # multicurve.cpp:45-53. Such a curve takes part in the solve only as
        # an OBSERVER: it is refreshed after every cost-function argument
        # update so that the bootstrapped members see it up to date
        # (globalbootstrap.cpp:74-75).
        """
        self._require_empty(internal_link)
        qassert.require(curve is not None, "curve must not be null")
        # C++ parity: multicurve.cpp:51.
        self._multi_curve_bootstrap.add_observer(curve)
        return self._add_curve(internal_link, curve)

    @staticmethod
    def _require_empty(internal_link: RelinkableYieldTermStructure | None) -> None:
        """C++ parity: multicurve.cpp:35 / :48."""
        qassert.require(
            internal_link is None or internal_link.empty(),
            "internal handle must be empty; was the curve added already?",
        )

    def _add_curve(self, internal_link: RelinkableYieldTermStructure | None, curve: Any) -> Any:
        """C++ parity: ``MultiCurve::addCurve``, multicurve.cpp:55-71."""
        if internal_link is not None:
            # Unobserved: the notifications would go round the cycle.
            internal_link.link_to(curve, register_as_observer=False)

        # C++ parity: multicurve.cpp:68 — ``registerWithObservables(curve)``,
        # i.e. the MultiCurve observes the member so that a quote change on
        # any member is fanned out to all of them by ``update``.
        register_with = getattr(curve, "register_with", None)
        if callable(register_with):
            register_with(self)

        # C++ parity: multicurve.cpp:69 — ``curves_.push_back(curve)``.
        self._curves.append(curve)

        # C++ builds an aliasing shared_ptr so the returned external handle
        # CO-OWNS the MultiCurve (multicurve.cpp:60-67); that is what
        # guarantees "all member curves are kept alive until none of the
        # curves and the MultiCurve itself is referenced" (multicurve.hpp:74).
        # pquantlib's Observable holds its observers weakly
        # (patterns/observer.py:27), so registration alone would NOT keep the
        # MultiCurve alive. A back-reference on the curve reproduces the C++
        # co-ownership: holding any member keeps the MultiCurve alive, which
        # keeps every other member alive. Python's cycle collector reclaims
        # the whole group once nothing outside it refers to any member.
        # A slotted curve cannot carry the back-reference; the caller then has
        # to keep the MultiCurve alive itself.
        with contextlib.suppress(AttributeError):
            curve._multi_curve_owner = self

        return curve

    # -- Observer ----------------------------------------------------------

    def update(self) -> None:
        """Fan a notification out to every member of the cycle.

        # C++ parity: ``MultiCurve::update``, multicurve.cpp:73-76.

        C++ observes what the members observe and not the members, so it does
        not hear from them: neither here nor when the solve refreshes one that
        is not bootstrapped. Here it does, and has to ignore them.
        """
        if self._updating or self._multi_curve_bootstrap.is_running():
            return
        self._updating = True
        try:
            for c in self._curves:
                c.update()
        finally:
            self._updating = False

    # -- inspectors --------------------------------------------------------

    def curves(self) -> list[Any]:
        """C++ ``curves_`` (multicurve.hpp:103)."""
        return list(self._curves)

    def bootstrap(self) -> MultiCurveBootstrap:
        """C++ ``multiCurveBootstrap_`` (multicurve.hpp:102)."""
        return self._multi_curve_bootstrap


__all__ = ["MultiCurve", "MultiCurveBootstrapProvider"]
