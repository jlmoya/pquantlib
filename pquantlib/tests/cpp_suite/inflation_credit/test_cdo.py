"""The premium of the tranches of a basket of a hundred names, against the values of Hull and White.

# C++ parity: test-suite/cdo.cpp (v1.44.1).
"""

from __future__ import annotations

from collections.abc import Sequence

import pytest

from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_actual import ActualActual
from pquantlib.daycounters.actual_actual import Convention as ActualActualConvention
from pquantlib.experimental.credit.basket import Basket
from pquantlib.experimental.credit.constant_loss_latent_model import ConstantLossLatentmodel
from pquantlib.experimental.credit.default_loss_model import DefaultLossModel
from pquantlib.experimental.credit.default_probability_latent_model import LatentModelIntegrationType
from pquantlib.experimental.credit.gaussian_lhp_loss_model import GaussianLHPLossModel
from pquantlib.experimental.credit.homogeneous_pool import HomogeneousPoolLossModel
from pquantlib.experimental.credit.inhomogeneous_pool import InhomogeneousPoolLossModel
from pquantlib.experimental.credit.random_default_latent_model import RandomDefaultLM
from pquantlib.experimental.credit.synthetic_cdo import SyntheticCDO
from pquantlib.experimental.math.gaussian_copula_policy import GaussianCopulaPolicy
from pquantlib.experimental.math.latent_model import CopulaPolicy
from pquantlib.experimental.math.t_copula_policy import TCopulaPolicy
from pquantlib.instruments.credit_default_swap import ProtectionSide
from pquantlib.pricingengines.credit.integral_cdo_engine import IntegralCDOEngine
from pquantlib.pricingengines.credit.midpoint_cdo_engine import MidPointCDOEngine
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.credit.flat_hazard_rate import FlatHazardRate
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.compounding import Compounding
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit
from tests.cpp_suite.bonds._tools import Checks, set_evaluation_date
from tests.cpp_suite.inflation_credit._credit_market import AS_OF_DATE, key, pool, schedule

_POOL_SIZE = 100
_RECOVERY = 0.4
_TRANCHES = ((0.00, 0.03), (0.03, 0.06), (0.06, 0.10), (0.10, 1.00))
# Table 7 of Hull and White: the correlation, the degrees of freedom of the market and of the names, where None is a
# Gaussian, and the spread of each tranche in basis points. A Student distribution is integrated with the quadrature of
# the Gaussian, which is good enough for 5 degrees of freedom and would not be for 3.
_HULL_WHITE = [
    (0.1, None, None, (2279, 450, 89, 1)),
    (0.3, None, None, (1487, 472, 203, 7)),
    (0.3, None, 5, (1766, 420, 161, 6)),
    (0.3, 5, None, (1444, 408, 171, 10)),
    (0.3, 5, 5, (1713, 359, 136, 9)),
]


@pytest.mark.parametrize(("correlation", "market_order", "name_order", "spreads"), _HULL_WHITE)
def test_hw(
    correlation: float, market_order: int | None, name_order: int | None, spreads: tuple[int, ...]
) -> None:
    set_evaluation_date(AS_OF_DATE)
    discount_curve = FlatForward.from_rate(AS_OF_DATE, 0.05, Actual360(), Compounding.Continuous)
    default_curve = FlatHazardRate(AS_OF_DATE, SimpleQuote(0.01), ActualActual(ActualActualConvention.ISDA))
    names = [f"issuer-{i}" for i in range(_POOL_SIZE)]
    the_pool = pool(names, key(Period(0, TimeUnit.Weeks), 10.0), [default_curve] * _POOL_SIZE)
    quote = SimpleQuote(correlation)
    recoveries = [_RECOVERY] * _POOL_SIZE
    gaussian = market_order is None and name_order is None

    def copula(weights: Sequence[Sequence[float]]) -> CopulaPolicy:
        # 45 degrees of freedom are close to a Gaussian.
        return (
            GaussianCopulaPolicy(weights) if gaussian else TCopulaPolicy(weights, [market_order or 45, name_order or 45])
        )

    latent_model = ConstantLossLatentmodel(
        quote, recoveries, copula, LatentModelIntegrationType.GaussianQuadrature, _POOL_SIZE
    )
    # with the tolerances in basis points and relative to the spread, of which one is enough
    models: list[tuple[str, DefaultLossModel, float, float]] = [
        ("inhomogeneous", InhomogeneousPoolLossModel(latent_model, 200, 5.0, -5.0, 15), 1.0, 0.04),
        ("homogeneous", HomogeneousPoolLossModel(latent_model, 200, 5.0, -5.0, 15), 1.0, 0.04),
        ("random default", RandomDefaultLM(latent_model, n_sims=5000), 1.0, 0.07),
    ]
    if gaussian:
        models.append(("large homogeneous pool", GaussianLHPLossModel(quote, recoveries), 10.0, 0.5))
    engines = (("mid point", MidPointCDOEngine(discount_curve)), ("integral", IntegralCDOEngine(discount_curve)))

    with Checks() as check:
        for (attachment, detachment), expected in zip(_TRANCHES, spreads, strict=True):
            basket = Basket(AS_OF_DATE, names, [100.0] * _POOL_SIZE, the_pool, attachment, detachment)
            cdo = SyntheticCDO(
                basket,
                ProtectionSide.Seller,
                schedule(),
                0.0,
                0.02,
                Actual360(),
                BusinessDayConvention.Following,
            )
            for model_name, model, basis_points, relative in models:
                basket.set_loss_model(model)
                for engine_name, engine in engines:
                    cdo.set_pricing_engine(engine)
                    spread = cdo.fair_premium() * 1e4
                    difference = abs(spread - expected)
                    check.that(
                        difference < basis_points or difference / expected < relative,
                        f"[{attachment}, {detachment}], {model_name}, {engine_name}: {spread}, expected {expected}",
                    )
