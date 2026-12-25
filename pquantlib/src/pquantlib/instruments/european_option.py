"""EuropeanOption — vanilla option that *requires* European exercise.

# C++ parity: ql/instruments/europeanoption.{hpp,cpp} (v1.42.1) —
# ``class EuropeanOption : public VanillaOption``.

Trivial subclass that exists to discriminate at the type level
(engines that only handle European exercise can accept this type).
The C++ constructor takes a generic ``Exercise`` but the engine
contract requires it to be European; the Python port enforces this
at construction.
"""

from __future__ import annotations

from pquantlib.exercise import Exercise
from pquantlib.instruments.vanilla_option import VanillaOption
from pquantlib.payoffs import StrikedTypePayoff


class EuropeanOption(VanillaOption):
    """Vanilla option that is meant for a European exercise.

    # C++ parity: ``EuropeanOption(payoff, exercise)``. The exercise is not
    # looked at here: an engine refuses the one that it cannot price.
    """

    def __init__(self, payoff: StrikedTypePayoff, exercise: Exercise) -> None:
        super().__init__(payoff, exercise)


__all__ = ["EuropeanOption"]
