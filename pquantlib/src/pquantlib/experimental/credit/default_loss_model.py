"""DefaultLossModel — what a basket asks its loss model.

# C++ parity: ql/experimental/credit/defaultlossmodel.hpp:50-172 (v1.43).
"""

from __future__ import annotations

import weakref
from abc import ABC, abstractmethod

from pquantlib import qassert
from pquantlib.experimental.credit.basket import Basket
from pquantlib.experimental.credit.default_probability_key import DefaultProbKey
from pquantlib.patterns.observer import Observable
from pquantlib.time.date import Date


class DefaultLossModel(Observable, ABC):
    """Joint default and loss model of a basket.

    A model reads its arguments from the basket that uses it. The statistics
    are optional: what a model does not override fails when it is asked for.
    """

    # A class attribute: models that are latent models too do not share one __init__.
    # The basket owns the model and not the other way round, as in C++.
    _basket_ref: weakref.ref[Basket] | None = None

    def set_basket(self, basket: object) -> None:
        """Take the basket to work on. Only ``Basket`` calls this, when it calculates.

        # C++ parity: defaultlossmodel.hpp:141-161. A model that has the basket
        # already does not read it again, even if names have defaulted since.
        """
        if basket is self._linked_basket():
            return
        qassert.require(isinstance(basket, Basket), "not a Basket")
        assert isinstance(basket, Basket)
        self._basket_ref = weakref.ref(basket)
        self.reset_model()

    def _linked_basket(self) -> Basket | None:
        return None if self._basket_ref is None else self._basket_ref()

    def basket(self) -> Basket:
        """The attached basket, or raise if none was set."""
        basket = self._linked_basket()
        qassert.require(basket is not None, "No portfolio basket set.")
        assert basket is not None
        return basket

    def _notify_basket(self) -> None:
        """Tell the instruments on the basket that the model has changed."""
        basket = self._linked_basket()
        if basket is not None:
            basket.notify_observers()

    @abstractmethod
    def reset_model(self) -> None:
        """Read what the model needs from a new basket."""

    def _remaining_probabilities(self, d: Date, n_names: int) -> list[float]:
        """Of a model that read ``n_names`` names from the basket.

        # C++ parity divergence: C++ keeps the old number of names after another
        # default and reads beyond these probabilities.
        """
        probs = self.basket().remaining_probabilities(d)
        qassert.require(
            len(probs) == n_names,
            "names of the basket have defaulted since the model was given to it",
        )
        return probs

    # ---- statistics ------------------------------------------------------

    def expected_tranche_loss(self, d: Date, /) -> float:
        qassert.fail("expectedTrancheLoss Not implemented for this model.")

    def prob_over_loss(self, d: Date, loss_fraction: float, /) -> float:
        """Probability of the tranche losing the given fraction or more."""
        qassert.fail("probOverLoss Not implemented for this model.")

    def percentile(self, d: Date, percentile: float, /) -> float:
        """Value at risk."""
        qassert.fail("percentile Not implemented for this model.")

    def expected_shortfall(self, d: Date, percentile: float, /) -> float:
        qassert.fail("eSF Not implemented for this model.")

    def split_var_level(self, d: Date, loss: float, /) -> list[float]:
        """Part of each counterparty in the value at risk."""
        qassert.fail("splitVaRLevel Not implemented for this model.")

    def split_esf_level(self, d: Date, loss: float, /) -> list[float]:
        """Part of each counterparty in the expected shortfall."""
        qassert.fail("splitESFLevel Not implemented for this model.")

    def loss_distribution(self, d: Date, /) -> dict[float, float]:
        qassert.fail("lossDistribution Not implemented for this model.")

    def density_tranche_loss(self, d: Date, loss_fraction: float, /) -> float:
        qassert.fail("densityTrancheLoss Not implemented for this model.")

    def probs_being_nth_event(self, n: int, d: Date, /) -> list[float]:
        """Probability of each name to have defaulted by ``d`` as the ``n``-th one."""
        qassert.fail("probsBeingNthEvent Not implemented for this model.")

    def default_correlation(self, d: Date, i_name: int, j_name: int, /) -> float:
        qassert.fail("defaultCorrelation Not implemented for this model.")

    def prob_at_least_n_events(self, n: int, d: Date, /) -> float:
        qassert.fail("probAtLeastNEvents Not implemented for this model.")

    def expected_recovery(self, d: Date, i_name: int, key: DefaultProbKey, /) -> float:
        qassert.fail("expected recovery Not implemented for this model.")


__all__ = ["DefaultLossModel"]
