"""The basket of names that the cases for nth-to-default swaps and for tranches have in common."""

from __future__ import annotations

from pquantlib.currencies.europe import EURCurrency
from pquantlib.experimental.credit.default_probability_key import NorthAmericaCorpDefaultKey
from pquantlib.experimental.credit.default_type import Seniority
from pquantlib.experimental.credit.issuer import Issuer
from pquantlib.experimental.credit.pool import Pool
from pquantlib.termstructures.credit.default_probability_term_structure import DefaultProbabilityTermStructure
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import MakeSchedule, Schedule
from pquantlib.time.time_unit import TimeUnit
from tests.cpp_suite.bonds._tools import date

AS_OF_DATE = date(31, Month.August, 2006)
SENIOR_SECURED = Seniority.SecDom  # C++'s ``SeniorSec`` is another name of it.


def schedule() -> Schedule:
    return (
        MakeSchedule()
        .from_date(date(1, Month.September, 2006))
        .to(date(1, Month.September, 2011))
        .with_tenor(Period(3, TimeUnit.Months))
        .with_calendar(TARGET())
        .build()
    )


def key(grace_period: Period, amount: float) -> NorthAmericaCorpDefaultKey:
    return NorthAmericaCorpDefaultKey(EURCurrency(), SENIOR_SECURED, grace_period, amount)


def pool(
    names: list[str], issuer_key: NorthAmericaCorpDefaultKey, curves: list[DefaultProbabilityTermStructure]
) -> Pool:
    result = Pool()
    for name, curve in zip(names, curves, strict=True):
        result.add(name, Issuer([(issuer_key, curve)]), key(Period(0, TimeUnit.Days), 1.0))
    return result
