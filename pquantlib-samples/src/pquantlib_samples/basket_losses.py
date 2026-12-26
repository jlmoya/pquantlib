"""BasketLosses sample: the expected loss of a tranche of ten names after five years, in several loss models.

With the number of simulations of the C++ example it takes some minutes.

# C++ parity: Examples/BasketLosses/BasketLosses.cpp (v1.44.1).
"""

from __future__ import annotations

from typing import Final

from pquantlib.currencies.europe import EURCurrency
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.experimental.credit.base_correlation_loss_model import GaussianLHPFlatBCLM
from pquantlib.experimental.credit.base_correlation_structure import BaseCorrelationTermStructure
from pquantlib.experimental.credit.basket import Basket
from pquantlib.experimental.credit.binomial_loss_model import BinomialLossModel
from pquantlib.experimental.credit.constant_loss_latent_model import ConstantLossLatentmodel
from pquantlib.experimental.credit.default_loss_model import DefaultLossModel
from pquantlib.experimental.credit.default_probability_key import NorthAmericaCorpDefaultKey
from pquantlib.experimental.credit.default_type import Seniority
from pquantlib.experimental.credit.gaussian_lhp_loss_model import GaussianLHPLossModel
from pquantlib.experimental.credit.inhomogeneous_pool import InhomogeneousPoolLossModel
from pquantlib.experimental.credit.issuer import Issuer
from pquantlib.experimental.credit.pool import Pool
from pquantlib.experimental.credit.random_default_latent_model import RandomDefaultLM
from pquantlib.experimental.credit.random_loss_latent_model import RandomLossLM
from pquantlib.experimental.credit.spot_loss_latent_model import SpotRecoveryLatentModel
from pquantlib.experimental.math.gaussian_copula_policy import GaussianCopulaPolicy
from pquantlib.experimental.math.latent_model import LatentModel, LatentModelIntegrationType
from pquantlib.experimental.math.t_copula_policy import TCopulaPolicy
from pquantlib.math import ieee
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.credit.flat_hazard_rate import FlatHazardRate
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

SIMULATIONS: Final = 100000

_HAZARD_RATES: Final = (0.001, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09)
_ACCURACY: Final = 1.0e-6
_SEED: Final = 2863311530


def _basket(todays_date: Date) -> Basket:
    """The part between 3% and 6% of the losses of ten names."""
    pool = Pool()
    names = [f"Acme{i}" for i in range(len(_HAZARD_RATES))]
    key = NorthAmericaCorpDefaultKey(EURCurrency(), Seniority.SeniorSec, Period(), 1.0)
    for name, hazard_rate in zip(names, _HAZARD_RATES, strict=True):
        curve = FlatHazardRate.with_settlement_days(0, TARGET(), hazard_rate, Actual365Fixed())
        curve.enable_extrapolation()
        pool.add(name, Issuer([(key, curve)]), key)
    return Basket(todays_date, names, [100.0] * len(names), pool, 0.03, 0.06)


def run(simulations: int = SIMULATIONS) -> None:
    print()
    todays_date = TARGET().adjust(Date.from_ymd(19, Month.March, 2014))
    ObservableSettings().evaluation_date = todays_date
    basket = _basket(todays_date)
    size = len(_HAZARD_RATES)
    calculation_date = TARGET().advance(todays_date, 60, TimeUnit.Months)

    def show(name: str, model: DefaultLossModel) -> None:
        basket.set_loss_model(model)
        print(f"{name} Expected 5-Yr Losses: ")
        print(f"{basket.expected_tranche_loss(calculation_date):g}")

    recoveries = [0.4] * size
    weight = ieee.sqrt(0.05)
    correlation = weight * weight
    weights = [[weight]] * size
    t_orders = (3, 3)

    show("GLHP", GaussianLHPLossModel(correlation, recoveries))

    def gaussian_copula() -> ConstantLossLatentmodel:
        return ConstantLossLatentmodel(
            weights, recoveries, GaussianCopulaPolicy(weights), LatentModelIntegrationType.GaussianQuadrature
        )

    show("Gaussian Binomial", BinomialLossModel(gaussian_copula()))
    t_copula = ConstantLossLatentmodel(
        weights, recoveries, TCopulaPolicy(weights, t_orders), LatentModelIntegrationType.Trapezoid
    )
    show("T Binomial", BinomialLossModel(t_copula))

    gaussian = gaussian_copula()
    buckets = 100
    show("G Inhomogeneous", InhomogeneousPoolLossModel(gaussian, buckets))

    # defaults that are simulated, with the generators that fit the copulas
    show(
        "Random G",
        RandomDefaultLM(
            gaussian, recoveries, simulations, _ACCURACY, _SEED, LatentModel.BoxMullerFactorSampler
        ),
    )
    show(
        "Random T",
        RandomDefaultLM(
            t_copula, recoveries, simulations, _ACCURACY, _SEED, LatentModel.PolarStudentTFactorSampler
        ),
    )

    # defaults and recoveries that are simulated, with Sobol numbers
    spot_weights = [[weight]] * (2 * size)
    model_a = 2.2
    gaussian_spot = SpotRecoveryLatentModel(
        spot_weights, recoveries, model_a, GaussianCopulaPolicy(spot_weights)
    )
    show("Random Loss G", RandomLossLM(gaussian_spot, simulations, _ACCURACY, _SEED))
    t_spot = SpotRecoveryLatentModel(spot_weights, recoveries, model_a, TCopulaPolicy(spot_weights, t_orders))
    show("Random Loss T", RandomLossLM(t_spot, simulations, _ACCURACY, _SEED))

    # A flat surface of base correlations gives the loss of the first model again.
    surface = BaseCorrelationTermStructure(
        0,
        TARGET(),
        BusinessDayConvention.Unadjusted,
        [Period(1, TimeUnit.Years), Period(5, TimeUnit.Years)],
        [0.03, 0.12],
        [[SimpleQuote(correlation), SimpleQuote(correlation)] for _ in range(2)],
        Actual365Fixed(),
    )
    show("Base Correlation GLHP", GaussianLHPFlatBCLM(surface, recoveries))


if __name__ == "__main__":
    run()
