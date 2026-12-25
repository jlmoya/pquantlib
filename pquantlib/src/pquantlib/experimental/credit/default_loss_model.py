"""Tranche-loss-model interfaces.

# C++ parity: ql/experimental/credit/defaultlossmodel.hpp @ v1.42.1.

:class:`DefaultLossModel` is the C++ interface: a model that is given a basket
and answers for a date. ``Basket`` and the CDO engines use it.
:class:`DefaultLossModelBase` is an explicit-argument interface without a C++
counterpart; only ``GaussianLHPLossModel`` still implements it.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from pquantlib.patterns.observer import Observable

if TYPE_CHECKING:
    from pquantlib.time.date import Date


@runtime_checkable
class DefaultLossModel(Protocol):
    """Structural Protocol for basket-coupled loss models.

    Implementers expose ``set_basket(basket)`` + ``expected_tranche_loss(d)``.
    Used by ``Basket.set_loss_model`` and the CDO engines. The other statistics
    are optional; ``Basket`` fails like C++ when its model lacks one.
    """

    def set_basket(self, basket: object) -> None:
        """Receive a back-reference to the owning ``Basket``.

        # C++ parity: ``DefaultLossModel::setBasket`` (friend access from
        # Basket::performCalculations).
        """
        ...

    def expected_tranche_loss(self, d: Date) -> float:
        """Expected tranche loss at date ``d``.

        # C++ parity: ``DefaultLossModel::expectedTrancheLoss``.
        """
        ...


class DefaultLossModelBase(Observable, ABC):
    """Abstract base for loss models that take the basket state as arguments.

    A subclass overrides ``expected_tranche_loss`` and what else it can
    compute; the rest raises ``NotImplementedError``.
    """

    def __init__(self) -> None:
        super().__init__()

    @abstractmethod
    def expected_tranche_loss(
        self,
        remaining_notional: float,
        prob: float,
        average_rr: float,
        attach: float,
        detach: float,
    ) -> float:
        """Expected loss in the (attach, detach) tranche given live state.

        # C++ parity: defaultlossmodel.hpp:67 expectedTrancheLoss(Date).
        # The Python signature takes the basket state explicitly.
        """

    def prob_over_loss(
        self,
        remaining_notional: float,
        prob: float,
        average_rr: float,
        attach: float,
        detach: float,
        remaining_loss_fraction: float,
    ) -> float:
        """Probability of the tranche losing >= remaining_loss_fraction.

        Default: raises NotImplementedError. Override if a closed form
        is available (LHP), or by sampling the loss distribution.

        # C++ parity: defaultlossmodel.hpp:77 probOverLoss(Date, Real).
        """
        _ = remaining_notional, prob, average_rr, attach, detach, remaining_loss_fraction
        raise NotImplementedError(
            "prob_over_loss not implemented for this model"
        )

    def percentile(
        self,
        remaining_notional: float,
        prob: float,
        average_rr: float,
        attach: float,
        detach: float,
        perctl: float,
    ) -> float:
        """Tranche-loss percentile at ``perctl`` ∈ [0, 1].

        Default: raises NotImplementedError. Each concrete loss model
        overrides this with the model-specific quantile computation.

        # C++ parity: defaultlossmodel.hpp:81 percentile(Date, Real).
        """
        _ = remaining_notional, prob, average_rr, attach, detach, perctl
        raise NotImplementedError(
            "percentile not implemented for this model"
        )

    def expected_shortfall(
        self,
        remaining_notional: float,
        prob: float,
        average_rr: float,
        attach: float,
        detach: float,
        perctl: float,
    ) -> float:
        """Expected shortfall at the ``perctl`` percentile.

        Default: raises NotImplementedError. Override in concrete subclasses
        that can compute it (e.g. LHP via the closed-form integral).

        # C++ parity: defaultlossmodel.hpp:85 expectedShortfall(Date, Real).
        """
        _ = remaining_notional, prob, average_rr, attach, detach, perctl
        raise NotImplementedError(
            "expected_shortfall not implemented for this model"
        )
