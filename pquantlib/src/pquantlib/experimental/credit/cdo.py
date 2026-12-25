"""Tranche of a collateralized debt obligation, priced with buckets of losses.

# C++ parity: ql/experimental/credit/cdo.{hpp,cpp}.

:class:`~pquantlib.experimental.credit.synthetic_cdo.SyntheticCDO` is the
instrument that takes a basket, a loss model and a pricing engine. This one
computes everything itself, by the algorithm of Hull and White, "Valuation of
a CDO and nth to default CDS without Monte Carlo simulation", Journal of
Derivatives 12, 2, 2004.
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import pairwise

from pquantlib import qassert
from pquantlib.daycounters.day_counter import DayCounter
from pquantlib.event import SimpleEvent
from pquantlib.experimental.credit.loss_distribution import LossDistBucketing
from pquantlib.experimental.credit.one_factor_copula import OneFactorCopula
from pquantlib.instruments.instrument import Instrument
from pquantlib.math.ieee import divide
from pquantlib.termstructures.credit.default_probability_term_structure import DefaultProbabilityTermStructure
from pquantlib.termstructures.yield_term_structure import YieldTermStructure
from pquantlib.time.calendars.null_calendar import NullCalendar
from pquantlib.time.date import Date
from pquantlib.time.period import Period
from pquantlib.time.schedule import Schedule
from pquantlib.time.time_unit import TimeUnit


class CDO(Instrument):
    """Protection against the losses between two points, paid with a periodic premium.

    # C++ parity: ``class CDO : public Instrument``.

    Args:
        attachment, detachment: where the protection starts and ends, as
            fractions of the nominal.
        nominals: nominal of each name. The last one is repeated for the names
            that have none.
        basket: default probabilities of each name.
        copula: joins the defaults.
        protection_seller: whether the protection is sold, and not bought.
        premium_schedule: dates of the premium.
        premium_rate: annual premium, 0.05 for 5%.
        day_counter: of the premium.
        recovery_rate: same for all names.
        upfront_premium_rate: paid once, as a fraction of the tranche.
        yield_ts: discount curve.
        n_buckets: number of buckets up to the detachment point.
        integration_step: longest step inside of a premium period.
    """

    def __init__(
        self,
        attachment: float,
        detachment: float,
        nominals: Sequence[float],
        basket: Sequence[DefaultProbabilityTermStructure],
        copula: OneFactorCopula,
        protection_seller: bool,
        premium_schedule: Schedule,
        premium_rate: float,
        day_counter: DayCounter,
        recovery_rate: float,
        upfront_premium_rate: float,
        yield_ts: YieldTermStructure,
        n_buckets: int,
        integration_step: Period | None = None,
    ) -> None:
        super().__init__()
        qassert.require(len(basket) > 0, "basket is empty")
        qassert.require(0.0 <= attachment < detachment <= 1.0, "illegal attachment/detachment point")
        yield_ts.register_with(self)
        copula.register_with(self)
        for curve in basket:
            curve.register_with(self)
        qassert.require(len(nominals) <= len(basket), "nominal vector size too large")

        self._attachment: float = attachment
        self._detachment: float = detachment
        self._nominals: list[float] = [*nominals, *[nominals[-1]] * (len(basket) - len(nominals))]
        self._basket: list[DefaultProbabilityTermStructure] = list(basket)
        self._copula: OneFactorCopula = copula
        self._protection_seller: bool = protection_seller
        self._premium_schedule: Schedule = premium_schedule
        self._premium_rate: float = premium_rate
        self._day_counter: DayCounter = day_counter
        self._upfront_premium_rate: float = upfront_premium_rate
        self._yield_ts: YieldTermStructure = yield_ts
        self._n_buckets: int = n_buckets
        self._integration_step: Period = integration_step or Period(10, TimeUnit.Years)

        self._lgds: list[float] = []
        self._nominal: float = 0.0
        self._lgd: float = 0.0
        for nominal in self._nominals:
            self._lgds.append(nominal * (1.0 - recovery_rate))
            self._nominal += nominal
            self._lgd += self._lgds[-1]
        self._x_max: float = detachment * self._nominal
        self._x_min: float = attachment * self._nominal

        self._premium_value: float = 0.0
        self._protection_value: float = 0.0
        self._error: int = 0

    def nominal(self) -> float:
        """Sum of the nominals."""
        return self._nominal

    def lgd(self) -> float:
        """Loss if all names default."""
        return self._lgd

    def attachment(self) -> float:
        return self._attachment

    def detachment(self) -> float:
        return self._detachment

    def nominals(self) -> list[float]:
        return list(self._nominals)

    def size(self) -> int:
        """Number of names."""
        return len(self._basket)

    def is_expired(self) -> bool:
        return SimpleEvent(self._premium_schedule.dates[-1]).has_occurred(self._yield_ts.reference_date())

    def fair_premium(self) -> float:
        """Premium rate for which the premium pays for the protection."""
        self.calculate()
        return divide(-self._premium_rate * self._protection_value, self._premium_value)

    def premium_value(self) -> float:
        """Value of the periodic premium."""
        self.calculate()
        return self._premium_value

    def protection_value(self) -> float:
        self.calculate()
        return self._protection_value

    def error(self) -> int:
        """How many times the expected loss was smaller than at an earlier date."""
        self.calculate()
        return self._error

    def _expected_tranche_loss(self, d: Date) -> float:
        if d <= self._basket[0].reference_date():
            return 0.0
        probabilities = [curve.default_probability(d) for curve in self._basket]
        buckets = LossDistBucketing(self._n_buckets, self._x_max)
        distribution = self._copula.integral_distribution(buckets, self._lgds, probabilities)
        return distribution.tranche_expected_value(self._x_min, self._x_max)

    def _perform_calculations(self) -> None:
        self._error_estimate = None
        self._npv = 0.0
        self._error = 0
        premium_value = 0.0
        protection_value = 0.0
        # the expected losses have the recovery in them already
        e1 = 0.0
        today = self._yield_ts.reference_date()
        dates = self._premium_schedule.dates
        tranche = self._x_max - self._x_min
        if dates[0] > today:
            e1 = self._expected_tranche_loss(dates[0])
        for d1, d2 in pairwise(dates):
            if d2 < today:
                continue
            d0 = d1
            while True:
                d = min(NullCalendar().advance_period(max(d0, today), self._integration_step), d2)
                e2 = self._expected_tranche_loss(d)
                discount = self._yield_ts.discount(d)
                premium_value += (
                    (tranche - e2) * self._premium_rate * self._day_counter.year_fraction(d0, d) * discount
                )
                if e2 < e1:
                    self._error += 1
                protection_value -= (e2 - e1) * discount
                d0 = d
                e1 = e2
                if d >= d2:
                    break

        upfront_value = 0.0
        if dates[0] >= today:
            upfront_value = tranche * self._upfront_premium_rate * self._yield_ts.discount(dates[0])
        if not self._protection_seller:
            premium_value *= -1.0
            upfront_value *= -1.0
            protection_value *= -1.0
        self._premium_value = premium_value
        self._protection_value = protection_value
        self._npv = premium_value + protection_value + upfront_value


__all__ = ["CDO"]
