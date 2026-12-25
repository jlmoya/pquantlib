"""CDO tranches that compute their distribution of losses with buckets.

References: migration-harness/references/java/credit/cdo.json,
migration-harness/references/java/experimental/credit/cdo/cases.json and the
case "CDOs" of migration-harness/references/java/experimental/credit/credit/messages.json
"""

from __future__ import annotations

from typing import Any

import pytest

from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.daycounters.actual_actual import ActualActual, Convention
from pquantlib.experimental.credit.cdo import CDO
from pquantlib.experimental.credit.one_factor_copula import OneFactorGaussianCopula, OneFactorStudentCopula
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.credit.flat_hazard_rate import FlatHazardRate
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing.reference_reader import load
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import MakeSchedule, Schedule
from pquantlib.time.time_unit import TimeUnit
from tests.outcomes import check, outcome

_TRANCHES: list[dict[str, Any]] = load("java/credit/cdo")["cases"]
_CASES: list[dict[str, Any]] = load("java/experimental/credit/cdo/cases")["cases"]
_MESSAGES: list[str] = next(
    c["expected"] for c in load("java/experimental/credit/credit/messages")["cases"] if c["name"] == "CDOs"
)
_TODAY = Date.from_ymd(16, Month.September, 2015)


def _schedule(start: Date, end: Date, months: int) -> Schedule:
    tenor = Period(months, TimeUnit.Months)
    return MakeSchedule().from_date(start).to(end).with_tenor(tenor).with_calendar(TARGET()).build()


def _hazard(today: Date, rate: float) -> FlatHazardRate:
    return FlatHazardRate(today, SimpleQuote(rate), Actual365Fixed())


@pytest.mark.parametrize("name", sorted({c["name"].rpartition("_")[0] for c in _TRANCHES}))
def test_equal_names(name: str) -> None:
    cases = {c["name"].rpartition("_")[2]: c for c in _TRANCHES if c["name"].rpartition("_")[0] == name}
    p = cases["NPV"]["inputs"]
    today = Date.from_ymd(31, Month.August, 2006)
    ObservableSettings().evaluation_date = today
    hazard = FlatHazardRate(today, SimpleQuote(p["lambda"]), ActualActual(Convention.ISDA))
    size = int(p["poolSize"])
    schedule = _schedule(Date.from_ymd(1, Month.September, 2006), Date.from_ymd(1, Month.September, 2011), 3)
    cdo = CDO(
        p["attachment"],
        p["detachment"],
        [100.0] * size,
        [hazard] * size,
        OneFactorGaussianCopula(SimpleQuote(p["correlation"])),
        p["protectionSeller"],
        schedule,
        p["premium"],
        Actual360(),
        p["recovery"],
        p["upfront"],
        FlatForward.from_rate(today, p["rate"], Actual360()),
        int(p["nBuckets"]),
        Period(1, TimeUnit.Years),
    )
    actual = {
        "premiumValue": cdo.premium_value(),
        "protectionValue": cdo.protection_value(),
        "fairPremium": cdo.fair_premium(),
        "NPV": cdo.npv(),
        "error": cdo.error(),
        "nominal": cdo.nominal(),
    }
    check(actual, {key: cases[key]["expected"] for key in actual}, name)
    # C++ adds the losses to a member that it never sets to 0, so its lgd() has no meaning
    check(cdo.lgd(), 100.0 * size * (1.0 - p["recovery"]))


@pytest.mark.parametrize(
    ("p", "expected"),
    [pytest.param(c["inputs"], c["expected"], id=f"{c['name']}-{c['inputs']['student']}") for c in _CASES],
)
def test_different_names(p: dict[str, Any], expected: list[dict[str, Any]]) -> None:
    correlation = SimpleQuote(0.3)
    copula = (
        OneFactorStudentCopula(correlation, 5, 7, 10.0, 50) if p["student"] else OneFactorGaussianCopula(correlation)
    )
    start = _TODAY + Period(p["start"], TimeUnit.Months)
    end = _TODAY + Period(p["end"], TimeUnit.Months)
    cdo = CDO(
        p["attachment"],
        p["detachment"],
        p["nominals"],
        [_hazard(_TODAY, rate) for rate in (0.01, 0.03, 0.02, 0.05)],
        copula,
        p["seller"],
        _schedule(start, end, 3),
        p["premium"],
        Actual360(),
        0.4,
        p["upfront"],
        FlatForward.from_rate(_TODAY, 0.03, Actual365Fixed()),
        p["buckets"],
        Period(p["step"][0], TimeUnit(p["step"][1])),
    )
    for rho, results in zip((0.3, 0.7), expected, strict=True):
        correlation.set_value(rho)
        actual = {
            "expired": cdo.is_expired(),
            "npv": cdo.npv(),
            "premium": cdo.premium_value(),
            "protection": cdo.protection_value(),
            "error": cdo.error(),
            "nominals": cdo.nominals(),
            "nominal": cdo.nominal(),
            "size": cdo.size(),
            "fair premium": cdo.fair_premium(),
        }
        check(actual, results, f"{rho}")


def test_messages() -> None:
    copula = OneFactorGaussianCopula(SimpleQuote(0.3))
    discount = FlatForward.from_rate(_TODAY, 0.03, Actual360())
    schedule = _schedule(_TODAY, _TODAY + Period(2, TimeUnit.Years), 6)

    def message(attachment: float, detachment: float, nominals: list[float], size: int) -> str:
        basket = [_hazard(_TODAY, 0.02)] * size
        result = outcome(
            lambda: CDO(
                attachment,
                detachment,
                nominals,
                basket,
                copula,
                True,
                schedule,
                0.02,
                Actual360(),
                0.4,
                0.0,
                discount,
                20,
            )
        )
        return result if isinstance(result, str) else "none"

    actual = [
        message(0.0, 0.1, [1.0], 0),
        message(-0.1, 0.1, [1.0], 2),
        message(0.1, 0.1, [1.0], 2),
        message(0.1, 1.5, [1.0], 2),
        message(0.0, 0.1, [1.0, 1.0, 1.0], 2),
        message(0.0, 0.1, [1.0], 2),
    ]
    assert actual == _MESSAGES
