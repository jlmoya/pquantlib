"""MarketModelParametricExercise — abstract parametric early-exercise rule.

# C++ parity:
# ql/models/marketmodels/callability/marketmodelparametricexercise.hpp +
# ql/methods/montecarlo/parametricexercise.hpp (v1.42.1).

A ``MarketModelNodeDataProvider`` (supplying the exercise *variables* per node)
that also exposes the ``ParametricExercise`` contract: the exercise decision is
a parametric function ``exercise(exerciseNumber, parameters, variables)`` of the
free parameters and the node variables. ``number_of_data() ==
number_of_variables()``.
"""

from __future__ import annotations

from abc import abstractmethod

from pquantlib.methods.montecarlo.parametric_exercise import ParametricExercise
from pquantlib.models.marketmodels.callability.node_data_provider import (
    MarketModelNodeDataProvider,
)


class MarketModelParametricExercise(MarketModelNodeDataProvider, ParametricExercise):
    """Abstract parametric exercise for the market model.

    # C++ parity: marketmodelparametricexercise.hpp + parametricexercise.hpp.
    """

    def number_of_data(self) -> list[int]:
        return self.number_of_variables()

    @abstractmethod
    def clone(self) -> MarketModelParametricExercise:
        """A newly-allocated copy of this parametric exercise."""
