"""Basket — a tranche on a pool of credit issuers.

# C++ parity: ql/experimental/credit/basket.{hpp,cpp} (v1.43).

A basket holds a notional for each issuer of a ``Pool`` and the attachment and
detachment ratio of a tranche. It keeps account of the names that have
defaulted since its inception, and it asks its ``DefaultLossModel`` for the
statistics of the losses to come.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from pquantlib import qassert
from pquantlib.exceptions import LibraryException
from pquantlib.experimental.credit.default_event import DefaultEvent
from pquantlib.experimental.credit.default_probability_key import DefaultProbKey
from pquantlib.experimental.credit.pool import Pool
from pquantlib.instruments.claim import Claim, FaceValueClaim
from pquantlib.math.ieee import divide
from pquantlib.patterns.lazy_object import LazyObject
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.time.date import Date

if TYPE_CHECKING:
    from pquantlib.experimental.credit.default_loss_model import DefaultLossModel


class Basket(LazyObject):
    """Credit basket with a tranche.

    What is left of the basket at the evaluation date is always up to date; only
    the statistics need a loss model.

    # C++ parity: a default that is added to an issuer later on does not notify
    # the basket. It is seen when the evaluation date changes.

    Parameters
    ----------
    ref_date
        Inception date; earlier defaults do not count.
    names
        Not used, as in C++: the names are those of the pool.
    notionals
        One per name of the pool.
    pool
        The issuers.
    attachment_ratio
        Start of the tranche as a fraction of the basket notional.
    detachment_ratio
        End of the tranche.
    claim
        What is lost in a default (default: ``FaceValueClaim``).
    """

    def __init__(
        self,
        ref_date: Date,
        names: list[str],
        notionals: list[float],
        pool: Pool,
        attachment_ratio: float = 0.0,
        detachment_ratio: float = 1.0,
        claim: Claim | None = None,
    ) -> None:
        super().__init__()
        del names
        qassert.require(len(notionals) > 0, "notionals empty")
        qassert.require(
            0.0 <= attachment_ratio <= detachment_ratio <= 1.0,
            "invalid attachment/detachment ratio",
        )
        qassert.require(
            len(notionals) == pool.size(),
            "unmatched data entry sizes in basket",
        )

        self._ref_date: Date = ref_date
        self._notionals: list[float] = list(notionals)
        self._pool: Pool = pool
        self._attachment_ratio: float = attachment_ratio
        self._detachment_ratio: float = detachment_ratio
        self._claim: Claim = claim if claim is not None else FaceValueClaim()
        self._loss_model: DefaultLossModel | None = None

        self._basket_notional: float = 0.0
        self._attachment_amount: float = 0.0
        self._detachment_amount: float = 0.0

        # the loss status depends on these; the expected losses on the model
        ObservableSettings().register_with(self)
        self._claim.register_with(self)
        # C++ parity: the amounts are not known yet, so the remaining ones stay 0
        # until the basket is updated or calculated (basket.cpp:52-68)
        self._compute_basket()

        for notional in self._notionals:
            self._basket_notional += notional
            self._attachment_amount += notional * attachment_ratio
            self._detachment_amount += notional * detachment_ratio
        self._tranche_notional: float = self._detachment_amount - self._attachment_amount

    def _compute_basket(self) -> None:
        """Take stock at the evaluation date; the loss models read this.

        # C++ parity: ``Basket::computeBasket`` (basket.hpp:79-98).
        """
        self._failure: str | None = None
        today = ObservableSettings().evaluation_date_or_today()
        self._live_keys = self.remaining_default_keys(today)
        self._settled_loss = self.settled_loss(today)
        self._remaining_notional = self.remaining_notional(today)
        self._live_notionals = self.remaining_notionals(today)
        self._live_names = self.remaining_names(today)
        self._remaining_attachment = self.remaining_attachment_amount(today)
        self._remaining_detachment = self.remaining_detachment_amount(today)
        self._live_list = self.live_list(today)

    # ---- LazyObject --------------------------------------------------------

    def update(self) -> None:
        # In C++ a failure stops the notification. Here a basket may still wait for the
        # garbage collector, so the message is kept for those who ask this basket. The
        # exception itself would keep the variables of all callers alive.
        try:
            self._compute_basket()
        except LibraryException as e:
            self._failure = str(e)
        super().update()

    def _require_stock(self) -> None:
        if self._failure is not None:
            raise LibraryException(self._failure)

    def _perform_calculations(self) -> None:
        self._compute_basket()
        self._require_loss_model().set_basket(self)

    # ---- inspectors --------------------------------------------------------

    def ref_date(self) -> Date:
        return self._ref_date

    def size(self) -> int:
        """Number of counterparties at inception."""
        return self._pool.size()

    def names(self) -> list[str]:
        """Counterparty names at inception."""
        return self._pool.names()

    def notionals(self) -> list[float]:
        """Notionals at inception."""
        return list(self._notionals)

    def notional(self) -> float:
        """Total notional at inception."""
        return self._basket_notional

    def pool(self) -> Pool:
        return self._pool

    def claim(self) -> Claim:
        return self._claim

    def default_keys(self) -> list[DefaultProbKey]:
        return self._pool.default_keys()

    def attachment_ratio(self) -> float:
        return self._attachment_ratio

    def detachment_ratio(self) -> float:
        return self._detachment_ratio

    def basket_notional(self) -> float:
        """Total notional at inception."""
        return self._basket_notional

    def tranche_notional(self) -> float:
        """Tranche notional at inception."""
        return self._tranche_notional

    def attachment_amount(self) -> float:
        """Attachment amount at inception."""
        return self._attachment_amount

    def detachment_amount(self) -> float:
        """Detachment amount at inception."""
        return self._detachment_amount

    def exposure(self, name: str, d: Date | None = None) -> float:
        """Total notional this basket has against counterparty ``name``.

        # C++ parity: ``Basket::exposure`` (basket.cpp:226-246); the date is
        # ignored there as well ("NOT IMPLEMENTED YET").
        """
        del d
        pool_names = self._pool.names()
        qassert.require(name in pool_names, "Name not in basket.")
        total = 0.0
        for i, n in enumerate(pool_names):
            if n == name:
                total += self._notionals[i]
        return total

    def probabilities(self, d: Date) -> list[float]:
        """Default probability of every name by ``d``."""
        keys = self.default_keys()
        return [
            self._pool.get(name).default_probability(keys[i]).default_probability(d)
            for i, name in enumerate(self._pool.names())
        ]

    # ---- what is left after the defaults -----------------------------------
    #
    # Without a date these answer for the evaluation date.

    def _default_of(self, i: int, d: Date) -> DefaultEvent | None:
        return self._pool.get(self._pool.names()[i]).defaulted_between(
            self._ref_date, d, self._pool.default_keys()[i]
        )

    def _require_after_inception(self, d: Date) -> None:
        qassert.require(d >= self._ref_date, "Target date lies before basket inception")

    def settled_loss(self, d: Date | None = None) -> float:
        """Loss from the defaults that have settled.

        # C++ parity: basket.cpp:146-171.
        """
        if d is None:
            self._require_stock()
            return self._settled_loss
        self._require_after_inception(d)
        loss = 0.0
        names = self._pool.names()
        for i in range(self.size()):
            event = self._default_of(i, d)
            if event is not None and event.has_settled():
                recovery = event.settlement().recovery_rate(self._pool.default_keys()[i].seniority)
                qassert.require(recovery is not None, "no recovery for the seniority of the position")
                assert recovery is not None
                loss += self._claim.amount(event.date(), self.exposure(names[i], event.date()), recovery)
        return loss

    def cumulated_loss(self, d: Date | None = None) -> float:
        """The same as :meth:`settled_loss`.

        # C++ parity: basket.cpp:119-144; it is meant to add the defaults that
        # have not settled, but C++ does not do so either.
        """
        return self.settled_loss(d)

    def live_list(self, d: Date | None = None) -> list[int]:
        """Positions of the names that have not defaulted."""
        if d is None:
            self._require_stock()
            return list(self._live_list)
        return [i for i in range(self.size()) if self._default_of(i, d) is None]

    def remaining_size(self, d: Date | None = None) -> int:
        """Number of names that have not defaulted."""
        if d is None:
            self._require_stock()
            return len(self._live_list)
        return len(self.remaining_default_keys(d))

    def remaining_notional(self, d: Date | None = None) -> float:
        """Notional of the names that have not defaulted."""
        if d is None:
            self._require_stock()
            return self._remaining_notional
        total = 0.0
        for i in self.live_list(d):
            total += self._notionals[i]
        return total

    def remaining_notionals(self, d: Date | None = None) -> list[float]:
        """One notional for each name that has not defaulted.

        # C++ parity: basket.cpp:195-207. As many notionals as names are left,
        # but those of the first names, whichever have defaulted.
        """
        if d is None:
            self._require_stock()
            return list(self._live_notionals)
        self._require_after_inception(d)
        names = self._pool.names()
        return [self.exposure(names[i], d) for i in range(len(self.live_list(d)))]

    def remaining_names(self, d: Date | None = None) -> list[str]:
        """The names that have not defaulted."""
        if d is None:
            self._require_stock()
            return list(self._live_names)
        self._require_after_inception(d)
        names = self._pool.names()
        return [names[i] for i in self.live_list(d)]

    def remaining_default_keys(self, d: Date | None = None) -> list[DefaultProbKey]:
        """Default keys of the names that have not defaulted."""
        if d is None:
            self._require_stock()
            return list(self._live_keys)
        self._require_after_inception(d)
        keys = self._pool.default_keys()
        return [keys[i] for i in self.live_list(d)]

    def remaining_probabilities(self, d: Date) -> list[float]:
        """One default probability by ``d`` for each name alive at the evaluation date.

        # C++ parity: basket.cpp:209-221. As in :meth:`remaining_notionals`
        # these are the probabilities of the first names.
        """
        self._require_after_inception(d)
        self._require_stock()
        names = self._pool.names()
        keys = self._pool.default_keys()
        return [
            self._pool.get(names[i]).default_probability(keys[i]).default_probability(d, True)
            for i in range(len(self._live_list))
        ]

    def remaining_attachment_amount(self, d: Date | None = None) -> float:
        """Attachment amount, or the settled loss if that is more.

        # C++ parity: basket.cpp:290-298.
        """
        if d is None:
            self._require_stock()
            return self._remaining_attachment
        self._require_after_inception(d)
        return min(
            self._detachment_amount,
            self._attachment_amount + max(0.0, self.settled_loss(d) - self._attachment_amount),
        )

    def remaining_detachment_amount(self, d: Date | None = None) -> float:
        """The detachment amount; defaults do not change it."""
        if d is None:
            self._require_stock()
            return self._remaining_detachment
        self._require_after_inception(d)
        return self._detachment_amount

    def remaining_tranche_notional(self, d: Date | None = None) -> float:
        """What is left of the tranche. Needs a loss model, as in C++."""
        self.calculate()
        return self.remaining_detachment_amount(d) - self.remaining_attachment_amount(d)

    # ---- loss model --------------------------------------------------------

    def set_loss_model(self, loss_model: DefaultLossModel | None) -> None:
        """Assign the default loss model; the next statistic hands it this basket."""
        if self._loss_model is not None:
            self._loss_model.unregister_with(self)
        self._loss_model = loss_model
        if loss_model is not None:
            loss_model.register_with(self)
        super().update()

    def loss_model(self) -> DefaultLossModel | None:
        return self._loss_model

    def _require_loss_model(self) -> DefaultLossModel:
        qassert.require(self._loss_model is not None, "Basket has no default loss model assigned.")
        assert self._loss_model is not None
        return self._loss_model

    def _calculated_model(self) -> DefaultLossModel:
        self.calculate()
        return self._require_loss_model()

    # ---- statistics --------------------------------------------------------

    def expected_tranche_loss(self, d: Date) -> float:
        """The loss so far and what the model expects of the rest until ``d``."""
        model = self._calculated_model()
        return self.cumulated_loss() + model.expected_tranche_loss(d)

    def prob_over_loss(self, d: Date, loss_fraction: float) -> float:
        """Probability of losing ``loss_fraction`` or more of the tranche at inception.

        # C++ parity: ``Basket::probOverLoss`` (basket.cpp:301-319), which
        # restates the fraction in units of the remaining tranche.
        """
        model = self._calculated_model()
        if self._remaining_notional == 0.0:
            return 1.0
        width = self._detachment_amount - self._attachment_amount
        x_ptfl = self._attachment_amount + width * loss_fraction
        x_prim = divide(
            x_ptfl - self._remaining_attachment,
            self._detachment_amount - self._remaining_attachment,
        )
        if x_ptfl < 0.0:
            return 1.0
        return model.prob_over_loss(d, x_prim)

    def percentile(self, d: Date, prob: float) -> float:
        """Value at risk at the ``prob`` percentile."""
        return self._calculated_model().percentile(d, prob)

    def expected_shortfall(self, d: Date, prob: float) -> float:
        """Expected shortfall at the ``prob`` percentile."""
        return self._calculated_model().expected_shortfall(d, prob)

    def split_var_level(self, d: Date, loss: float) -> list[float]:
        """Part of each name in a value at risk."""
        return self._calculated_model().split_var_level(d, loss)

    def loss_distribution(self, d: Date) -> dict[float, float]:
        """Full loss distribution, loss to probability."""
        return self._calculated_model().loss_distribution(d)

    def default_correlation(self, d: Date, i_name: int, j_name: int) -> float:
        """Pearson correlation of the defaults of two names by ``d``."""
        return self._calculated_model().default_correlation(d, i_name, j_name)

    def prob_at_least_n_events(self, n: int, d: Date) -> float:
        """Probability of ``n`` or more defaults in the basket by ``d``."""
        return self._calculated_model().prob_at_least_n_events(n, d)

    def probs_being_nth_event(self, n: int, d: Date) -> list[float]:
        """Probability of each name left to be the ``n``-th default by ``d``.

        # C++ parity: ``Basket::probsBeingNthEvent`` (basket.cpp:346-356). The
        # defaults so far count; the model is not needed if there are enough.
        """
        already_defaulted = self._pool.size() - len(self._live_names)
        if already_defaulted >= n:
            return [0.0] * len(self._live_names)
        return self._calculated_model().probs_being_nth_event(n - already_defaulted, d)

    def recovery_rate(self, d: Date, i_name: int) -> float:
        """Expected recovery of name ``i_name`` given it defaults on ``d``."""
        return self._calculated_model().expected_recovery(d, i_name, self._pool.default_keys()[i_name])


__all__ = ["Basket"]
