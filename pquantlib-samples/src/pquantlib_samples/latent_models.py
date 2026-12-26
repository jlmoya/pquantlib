"""LatentModels sample: joint defaults of three names with Gaussian and with Student-t factors.

Each model is integrated and simulated. The case is the first one in Table 1 of "Modelling Dependent Defaults: Asset
Correlations Are Not Enough!", R. Frey, A. J. McNeil and M. A. Nyfeler, RiskLab, March 2001. The default correlations of
the simulations are widely dispersed.

With the number of simulations of the C++ example it takes some minutes.

# C++ parity: Examples/LatentModel/LatentModel.cpp (v1.44.1).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Final

from pquantlib.currencies.europe import EURCurrency
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.experimental.credit.basket import Basket
from pquantlib.experimental.credit.default_probability_key import NorthAmericaCorpDefaultKey
from pquantlib.experimental.credit.default_probability_latent_model import DefaultLatentModel
from pquantlib.experimental.credit.default_type import Seniority
from pquantlib.experimental.credit.issuer import Issuer
from pquantlib.experimental.credit.pool import Pool
from pquantlib.experimental.credit.random_default_latent_model import RandomDefaultLM
from pquantlib.experimental.math.gaussian_copula_policy import GaussianCopulaPolicy
from pquantlib.experimental.math.latent_model import LatentModelIntegrationType
from pquantlib.experimental.math.t_copula_policy import TCopulaPolicy
from pquantlib.math import ieee
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.termstructures.credit.flat_hazard_rate import FlatHazardRate
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

SIMULATIONS: Final = 100000

_NAMES: Final = 3

type _Correlations = list[list[float]]


def _basket(todays_date: Date) -> Basket:
    pool = Pool()
    names = [f"Acme{i}" for i in range(_NAMES)]
    key = NorthAmericaCorpDefaultKey(EURCurrency(), Seniority.SeniorSec, Period(), 1.0)
    hazard_rate = -ieee.log(1.0 - 0.01)
    for name in names:
        curve = FlatHazardRate.with_settlement_days(0, TARGET(), hazard_rate, Actual365Fixed())
        pool.add(name, Issuer([(key, curve)]), key)
    return Basket(todays_date, names, [100.0] * _NAMES, pool)


def _at_least(probability: Callable[[int, Date], float], d: Date) -> list[float]:
    return [probability(events, d) for events in range(_NAMES + 1)]


def _correlations(correlation: Callable[[Date, int, int], float], d: Date) -> _Correlations:
    return [[correlation(d, i, j) for j in range(_NAMES)] for i in range(_NAMES)]


def run(simulations: int = SIMULATIONS) -> None:
    print()
    todays_date = TARGET().adjust(Date.from_ymd(19, Month.March, 2014))
    ObservableSettings().evaluation_date = todays_date
    basket = _basket(todays_date)

    # one systemic factor
    weights = [[ieee.sqrt(0.1)]] * _NAMES
    gaussian = DefaultLatentModel(
        weights, GaussianCopulaPolicy(weights), LatentModelIntegrationType.GaussianQuadrature
    )
    # Factors with three degrees of freedom are as far from Gaussian ones as possible.
    student = DefaultLatentModel(weights, TCopulaPolicy(weights, (3, 3)), LatentModelIntegrationType.Trapezoid)

    # Each model gives its results twice: integrated, and simulated through the basket.
    ten_years = TARGET().advance(todays_date, 120, TimeUnit.Months)
    one_year = TARGET().advance(todays_date, 12, TimeUnit.Months)
    probabilities: list[list[float]] = []
    correlations: list[_Correlations] = []
    for model in (gaussian, student):
        simulated = RandomDefaultLM(model, [], simulations, 1.0e-6, 2863311530)
        model.reset_basket(basket)
        probabilities.append(_at_least(model.prob_at_least_n_events, ten_years))
        correlations.append(_correlations(model.default_correlation, one_year))
        basket.set_loss_model(simulated)
        probabilities.append(_at_least(basket.prob_at_least_n_events, ten_years))
        correlations.append(_correlations(basket.default_correlation, one_year))

    gaussian_integrated, gaussian_simulated, student_integrated, student_simulated = range(4)
    print(" Gaussian versus T prob of extreme event (random and integrable)-")
    order = (gaussian_integrated, student_integrated, gaussian_simulated, student_simulated)
    for events in range(_NAMES + 1):
        row = " ** ".join(f"{probabilities[i][events]:g}" for i in order)
        print(f"-Prob of {events} events... {row}")
    print()
    print("-- Default correlations G,T,GRand,TRand--")
    print("-----------------------------------------")
    for position, i in enumerate(order):
        if position > 0:
            print()
        for row in correlations[i]:
            print("".join(f"{x:g} , " for x in row))


if __name__ == "__main__":
    run()
