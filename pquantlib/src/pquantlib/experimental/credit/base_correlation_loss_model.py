"""BaseCorrelationLossModel — base-correlation tranche loss model.

# C++ parity: ql/experimental/credit/basecorrelationlossmodel.hpp:91-290 (v1.43).

Interpolation is performed by portfolio (live) amount percentage. The tranche
[A, D] expected loss is the difference of two *equity* tranche losses, each
priced by the base model at the correlation the surface quotes for that
attachment level::

    ETL([A, D]) = ETL_base([0, D] @ rho(D)) - ETL_base([0, A] @ rho(A))

For background see chapters 19-21 of "Modelling single name and multi-name
credit derivatives", Dominic O'Kane, Wiley Finance 2008, and the JP Morgan /
Bear Stearns / Lehman / Nomura primers the C++ header lists.

Cross-validated against the ``bclm_*`` keys of
``migration-harness/references/v143/experimental/creditloss.json``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from pquantlib import qassert
from pquantlib.experimental.credit.base_correlation_structure import (
    BaseCorrelationTermStructure,
)
from pquantlib.experimental.credit.basket import Basket
from pquantlib.experimental.credit.binomial_loss_model import BinomialLossModel
from pquantlib.experimental.credit.constant_loss_latent_model import ConstantLossLatentmodel
from pquantlib.experimental.credit.default_loss_model import DefaultLossModel
from pquantlib.experimental.credit.gaussian_lhp_loss_model import GaussianLHPLossModel
from pquantlib.experimental.credit.inhomogeneous_pool import InhomogeneousPoolLossModel
from pquantlib.experimental.math.gaussian_copula_policy import GaussianCopulaPolicy
from pquantlib.experimental.math.latent_model import LatentModelIntegrationType
from pquantlib.experimental.math.t_copula_policy import TCopulaPolicy
from pquantlib.math.ieee import divide
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.quotes.quote import Quote
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.time.date import Date

type BaseModel = Callable[[Quote, Sequence[float]], DefaultLossModel]
"""Makes the model of an equity tranche from a correlation quote and the recovery rates."""


def gaussian_lhp_base(correlation: Quote, recoveries: Sequence[float]) -> DefaultLossModel:
    """Gaussian large homogeneous pool."""
    return GaussianLHPLossModel(correlation, recoveries)


def gaussian_binomial_base(correlation: Quote, recoveries: Sequence[float]) -> DefaultLossModel:
    """Binomial approximation with the Gaussian copula."""
    return BinomialLossModel(
        ConstantLossLatentmodel(correlation, recoveries, GaussianCopulaPolicy, n_variables=len(recoveries))
    )


def t_binomial_base(t_orders: Sequence[int]) -> BaseModel:
    """Binomial approximation with the copula of Student-t factors of these orders."""

    def model(correlation: Quote, recoveries: Sequence[float]) -> DefaultLossModel:
        return BinomialLossModel(
            ConstantLossLatentmodel(
                correlation,
                recoveries,
                lambda weights: TCopulaPolicy(weights, t_orders),
                LatentModelIntegrationType.GaussianQuadrature,
                len(recoveries),
            )
        )

    return model


def gaussian_inhomogeneous_pool_base(correlation: Quote, recoveries: Sequence[float]) -> DefaultLossModel:
    """Inhomogeneous pool with the Gaussian copula and 500 buckets."""
    copula = ConstantLossLatentmodel(correlation, recoveries, GaussianCopulaPolicy, n_variables=len(recoveries))
    return InhomogeneousPoolLossModel(copula, 500)


class BaseCorrelationLossModel(DefaultLossModel):
    """Base-correlation loss model over a scalar-correlation base model.

    # C++ parity: ``template <class BaseModel_T, class Corr2DInt_T>
    # class BaseCorrelationLossModel`` (basecorrelationlossmodel.hpp:91-158,
    # definitions :162-178 and the ``setupModels`` specialisations :191-281).

    C++ has two template arguments: the base loss model and the 2-D
    interpolator of the surface. The interpolator is one of the
    :class:`BaseCorrelationTermStructure` handed in; the base model is what
    ``base_model`` makes. C++ has the four of this module
    (basecorrelationlossmodel.hpp:191-281); the default is that of its typedef
    ``GaussianLHPFlatBCLM``.

    The C++ criticism applies verbatim: "This model is not as generic as it
    could be. In principle a default loss model dependent on a single factor
    correlation parameter is the only restriction on the base loss model(s)
    type."

    Args:
        correl_ts: the base-correlation surface.
        recoveries: one recovery rate per name.
        base_model: makes the loss model of the equity tranches.
    """

    def __init__(
        self,
        correl_ts: BaseCorrelationTermStructure,
        recoveries: Sequence[float],
        base_model: BaseModel = gaussian_lhp_base,
    ) -> None:
        # C++ parity: basecorrelationlossmodel.hpp:97-105.
        super().__init__()
        self._base_model = base_model
        self._local_correlation_attach = SimpleQuote(0.0)
        self._local_correlation_detach = SimpleQuote(0.0)
        self._recoveries = list(recoveries)
        self._correl_ts = correl_ts
        self._basket_attach: Basket | None = None
        self._basket_detach: Basket | None = None
        self._attach_ratio: float = 0.0
        self._detach_ratio: float = 0.0
        correl_ts.register_with(self)
        ObservableSettings().register_with(self)

    # ---- basket wiring ---------------------------------------------------

    def update(self) -> None:
        """React to the surface (quotes or reference date) and the evaluation date.

        # C++ parity: basecorrelationlossmodel.hpp:109-114. C++ dereferences a
        # null pointer here if the model has no basket yet.
        """
        self.setup_models()
        self._notify_basket()

    def reset_model(self) -> None:
        """Rebuild the two equity sub-baskets and their base models.

        # C++ parity: basecorrelationlossmodel.hpp:117-129. The sub-baskets get
        # the whole pool but only the remaining notionals, so a model cannot be
        # given a basket after a default.
        """
        basket = self.basket()
        remaining_notional = basket.remaining_notional()
        self._attach_ratio = divide(basket.remaining_attachment_amount(), remaining_notional)
        self._detach_ratio = divide(basket.remaining_detachment_amount(), remaining_notional)
        self._basket_attach = self._equity_basket(self._attach_ratio)
        self._basket_detach = self._equity_basket(self._detach_ratio)
        self.setup_models()

    def _equity_basket(self, detachment_ratio: float) -> Basket:
        basket = self.basket()
        return Basket(
            basket.ref_date(),
            basket.remaining_names(),
            basket.remaining_notionals(),
            basket.pool(),
            0.0,
            detachment_ratio,
            basket.claim(),
        )

    def setup_models(self) -> None:
        """Give each sub-basket a base model on its local correlation quote.

        # C++ parity: basecorrelationlossmodel.hpp:191-281, one specialisation
        # for each base model.
        """
        for basket, quote in (
            (self._basket_attach, self._local_correlation_attach),
            (self._basket_detach, self._local_correlation_detach),
        ):
            if basket is not None:
                basket.set_loss_model(self._base_model(quote, self._recoveries))

    # ---- statistics ------------------------------------------------------

    def expected_tranche_loss(self, d: Date, /) -> float:
        """Expected loss on the live part of the tranche at ``d``.

        # C++ parity: basecorrelationlossmodel.hpp:162-178.
        """
        qassert.require(
            self._basket_attach is not None and self._basket_detach is not None,
            "the model could not read its basket",
        )
        assert self._basket_attach is not None
        assert self._basket_detach is not None
        correl_k1 = self._correl_ts.correlation(d, self._attach_ratio)
        correl_k2 = self._correl_ts.correlation(d, self._detach_ratio)
        self._local_correlation_attach.set_value(correl_k1)
        exp_loss_k1 = self._basket_attach.expected_tranche_loss(d)
        self._local_correlation_detach.set_value(correl_k2)
        exp_loss_k2 = self._basket_detach.expected_tranche_loss(d)
        return exp_loss_k2 - exp_loss_k1

    # ---- accessors -------------------------------------------------------

    def correlation_term_structure(self) -> BaseCorrelationTermStructure:
        return self._correl_ts

    def recoveries(self) -> list[float]:
        return list(self._recoveries)

    def attach_ratio(self) -> float:
        return self._attach_ratio

    def detach_ratio(self) -> float:
        return self._detach_ratio


# C++ parity: the "Vanilla BC model" typedef (basecorrelationlossmodel.hpp:286-290).
GaussianLHPFlatBCLM = BaseCorrelationLossModel


__all__ = [
    "BaseCorrelationLossModel",
    "BaseModel",
    "GaussianLHPFlatBCLM",
    "gaussian_binomial_base",
    "gaussian_inhomogeneous_pool_base",
    "gaussian_lhp_base",
    "t_binomial_base",
]
