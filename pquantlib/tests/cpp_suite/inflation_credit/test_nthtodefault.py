"""The premium of nth-to-default swaps on a basket of ten names, against the values of Hull and White.

# C++ parity: test-suite/nthtodefault.cpp (v1.44.1).
"""

from __future__ import annotations

from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.experimental.credit.basket import Basket
from pquantlib.experimental.credit.constant_loss_latent_model import ConstantLossModel
from pquantlib.experimental.credit.default_loss_model import DefaultLossModel
from pquantlib.experimental.credit.default_probability_latent_model import LatentModelIntegrationType
from pquantlib.experimental.credit.nth_to_default import NthToDefault
from pquantlib.experimental.math.gaussian_copula_policy import GaussianCopulaPolicy
from pquantlib.experimental.math.t_copula_policy import TCopulaPolicy
from pquantlib.instruments.credit_default_swap import ProtectionSide
from pquantlib.pricingengines.credit.integral_ntd_engine import IntegralNtdEngine
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.credit.default_probability_term_structure import DefaultProbabilityTermStructure
from pquantlib.termstructures.credit.flat_hazard_rate import FlatHazardRate
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.time.compounding import Compounding
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit
from tests.cpp_suite.bonds._tools import Checks, set_evaluation_date
from tests.cpp_suite.inflation_credit._credit_market import AS_OF_DATE, key, pool, schedule

_NAMES = 10
_RECOVERY = 0.4
_NOTIONAL = 100.0
_CORRELATIONS = (0.0, 0.3, 0.6)
# Spread in basis points a year for the protection against the nth default, a column for each correlation. The intensity
# of each name is 0.01, the maturity five years and the notional amounts are equal.
_GAUSSIAN = [
    (603, 440, 293),
    (98, 139, 137),
    (12, 53, 79),
    (1, 21, 49),
    (0, 8, 31),
    (0, 3, 19),
    (0, 1, 12),
    (0, 0, 7),
    (0, 0, 3),
    (0, 0, 1),
]
# Table 3 of Hull and White, correlation 0.3, with 5 degrees of freedom for the market and for the names
_STUDENT = [455, 116, 44, 22, 13, 8, 5, 4, 2, 1]


def _swaps(model: DefaultLossModel) -> list[NthToDefault]:
    set_evaluation_date(AS_OF_DATE)
    day_counter = Actual365Fixed()
    discount_curve = FlatForward.from_rate(AS_OF_DATE, 0.05, day_counter, Compounding.Continuous)
    curves: list[DefaultProbabilityTermStructure] = [
        FlatHazardRate(AS_OF_DATE, SimpleQuote(0.01), day_counter) for _ in range(_NAMES)
    ]
    names = [f"Name{i}" for i in range(_NAMES)]
    basket = Basket(
        AS_OF_DATE,
        names,
        [_NOTIONAL / _NAMES] * _NAMES,
        pool(names, key(Period(0, TimeUnit.Days), 1.0), curves),
        0.0,
        1.0,
    )
    # A week is needed for the accuracy.
    engine = IntegralNtdEngine(Period(1, TimeUnit.Weeks), discount_curve)
    swaps: list[NthToDefault] = []
    for n in range(1, _NAMES + 1):
        swap = NthToDefault(
            basket, n, ProtectionSide.Seller, schedule(), 0.0, 0.02, Actual360(), _NOTIONAL * _NAMES, True
        )
        swap.set_pricing_engine(engine)
        swaps.append(swap)
    basket.set_loss_model(model)
    return swaps


def _check(check: Checks, swap: NthToDefault, rank: int, expected: float, relative: float, what: object) -> None:
    check.equal(swap.rank(), rank, "rank")
    spread = 1e4 * swap.fair_premium()
    difference = abs(spread - expected)
    check.that(
        difference < 1.0 or difference < relative * expected,
        f"rank {rank}, {what}: calculated {spread}, expected {expected}",
    )


def test_gauss() -> None:
    correlation = SimpleQuote(0.0)
    swaps = _swaps(
        ConstantLossModel(
            correlation,
            [_RECOVERY] * _NAMES,
            GaussianCopulaPolicy,
            LatentModelIntegrationType.GaussianQuadrature,
            _NAMES,
        )
    )
    with Checks() as check:
        for j, value in enumerate(_CORRELATIONS):
            correlation.set_value(value)
            for i, swap in enumerate(swaps):
                _check(check, swap, i + 1, _GAUSSIAN[i][j], 0.015, f"correlation {value}")


def test_student() -> None:
    correlation = SimpleQuote(0.0)
    swaps = _swaps(
        ConstantLossModel(
            correlation,
            [_RECOVERY] * _NAMES,
            lambda weights: TCopulaPolicy(weights, [5, 5]),
            LatentModelIntegrationType.GaussianQuadrature,
            _NAMES,
        )
    )
    correlation.set_value(0.3)
    with Checks() as check:
        for i, swap in enumerate(swaps):
            _check(check, swap, i + 1, _STUDENT[i], 0.017, "Student")
