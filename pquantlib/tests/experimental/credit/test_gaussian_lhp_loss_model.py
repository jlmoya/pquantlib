"""Cross-validate GaussianLHPLossModel against the C++ probe.

Probe source: migration-harness/cpp/probes/cluster_w3b/probe.cpp
Reference:    migration-harness/references/cluster/w3b.json

The model at the arguments of its closed form: a basket of equal names with a
notional of 1 gives them the default probability of the probe.
"""

from __future__ import annotations

import math
from typing import Any

import pytest

from pquantlib.currencies.america import USDCurrency
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.experimental.credit.basket import Basket
from pquantlib.experimental.credit.default_probability_key import DefaultProbKey
from pquantlib.experimental.credit.default_type import DefaultType, Seniority
from pquantlib.experimental.credit.gaussian_lhp_loss_model import (
    GaussianLHPLossModel,
)
from pquantlib.experimental.credit.issuer import Issuer
from pquantlib.experimental.credit.pool import Pool
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.credit.flat_hazard_rate import FlatHazardRate
from pquantlib.testing import reference_reader, tolerance
from pquantlib.time.date import Date
from pquantlib.time.month import Month


@pytest.fixture(scope="module")
def cpp_ref() -> dict[str, Any]:
    return reference_reader.load("cluster/w3b")


def _model(
    correlation: float,
    prob: float,
    recovery: float,
    attach: float = 0.0,
    detach: float = 1.0,
) -> tuple[GaussianLHPLossModel, Basket, Date]:
    """A model with its basket, which defaults with ``prob`` by the date."""
    today = Date.from_ymd(15, Month.January, 2024)
    ObservableSettings().evaluation_date = today
    key = DefaultProbKey((DefaultType(),), USDCurrency(), Seniority.SnrFor)
    curve = FlatHazardRate(today, SimpleQuote(-math.log1p(-prob)), Actual365Fixed())
    pool = Pool()
    names = [f"N{i}" for i in range(4)]
    for name in names:
        pool.add(name, Issuer([(key, curve)]), key)
    basket = Basket(today, names, [0.25] * 4, pool, attach, detach)
    model = GaussianLHPLossModel(correlation, [recovery] * 4)
    basket.set_loss_model(model)
    basket.recalculate()
    return model, basket, today + 365


def test_lhp_average_name() -> None:
    model, _basket, d = _model(0.30, 0.05, 0.40)
    tolerance.tight(model.average_prob(d), 0.05)
    tolerance.tight(model.average_recovery(d), 0.40)


# -----------------------------------------------------------------------------
# C++ probe round-trip: ETL @ (corr=0.30, prob=0.05, RR=0.40)
# -----------------------------------------------------------------------------


def _etl(corr: float, prob: float, recovery: float, attach: float, detach: float) -> float:
    _, basket, d = _model(corr, prob, recovery, attach, detach)
    return basket.expected_tranche_loss(d)


def test_lhp_etl_matches_cpp_at_each_tranche(cpp_ref: dict[str, Any]) -> None:
    ref = cpp_ref["lhp_etl"]
    corr, prob, avg_rr = ref["corr"], ref["prob"], ref["avgRR"]
    tolerance.tight(
        _etl(corr, prob, avg_rr, 0.0, 0.03),
        ref["etl_0_3"],
    )
    tolerance.tight(
        _etl(corr, prob, avg_rr, 0.03, 0.06),
        ref["etl_3_6"],
    )
    tolerance.tight(
        _etl(corr, prob, avg_rr, 0.06, 0.09),
        ref["etl_6_9"],
    )
    tolerance.tight(
        _etl(corr, prob, avg_rr, 0.09, 0.12),
        ref["etl_9_12"],
    )
    # # The full 0-100% tranche ETL equals prob * (1 - RR) up to the
    # K=1 clip-to-(1-1e-12) epsilon — the LHP formula reduces to that.
    tolerance.tight(
        _etl(corr, prob, avg_rr, 0.0, 1.0),
        ref["etl_0_100"],
    )


def test_lhp_etl_stress_matches_cpp(cpp_ref: dict[str, Any]) -> None:
    ref = cpp_ref["lhp_etl_stress"]
    tolerance.tight(
        _etl(0.20, 0.15, 0.30, 0.0, 0.05),
        ref["etl_0_5"],
    )
    tolerance.tight(
        _etl(0.20, 0.15, 0.30, 0.05, 0.15),
        ref["etl_5_15"],
    )
    tolerance.tight(
        _etl(0.20, 0.15, 0.30, 0.15, 0.30),
        ref["etl_15_30"],
    )


def test_lhp_percentile_matches_cpp(cpp_ref: dict[str, Any]) -> None:
    ref = cpp_ref["lhp_percentile"]
    model, _basket, d = _model(0.30, 0.05, 0.40)
    tolerance.tight(
        model.percentile_portfolio_loss_fraction(d, 0.995),
        ref["p995"],
    )
    tolerance.tight(
        model.percentile_portfolio_loss_fraction(d, 0.99),
        ref["p990"],
    )
    tolerance.tight(
        model.percentile_portfolio_loss_fraction(d, 0.95),
        ref["p950"],
    )


# -----------------------------------------------------------------------------
# Edge cases
# -----------------------------------------------------------------------------


def test_lhp_etl_of_an_empty_tranche() -> None:
    assert _etl(0.30, 0.05, 0.40, 0.05, 0.05) == 0.0
    model, _basket, _d = _model(0.30, 0.05, 0.40)
    assert model.expected_tranche_loss_impl(1.0, 0.05, 0.40, 0.06, 0.03) == 0.0


def test_lhp_etl_zero_prob_returns_zero() -> None:
    _, basket, _d = _model(0.30, 0.05, 0.40, 0.03, 0.06)
    assert basket.expected_tranche_loss(basket.ref_date()) == 0.0


def test_lhp_etl_zero_notional_returns_zero() -> None:
    model, _basket, _d = _model(0.30, 0.05, 0.40)
    assert model.expected_tranche_loss_impl(0.0, 0.05, 0.40, 0.03, 0.06) == 0.0


def test_lhp_etl_scales_linearly_with_notional() -> None:
    model, _basket, _d = _model(0.30, 0.05, 0.40)
    etl1 = model.expected_tranche_loss_impl(1.0, 0.05, 0.40, 0.03, 0.06)
    etl10 = model.expected_tranche_loss_impl(10.0, 0.05, 0.40, 0.03, 0.06)
    tolerance.tight(etl10, 10.0 * etl1)


# -----------------------------------------------------------------------------
# Percentile + prob over loss + ESF
# -----------------------------------------------------------------------------


def test_lhp_percentile_zero_returns_zero() -> None:
    model, _basket, d = _model(0.30, 0.05, 0.40)
    assert model.percentile_portfolio_loss_fraction(d, 0.0) == 0.0


def test_lhp_percentile_one_returns_one_minus_rr() -> None:
    """At perctl=1, the percentile loss fraction tends to (1-RR)."""
    model, _basket, d = _model(0.30, 0.05, 0.40)
    # CUSTOM 1e-3: the formula is evaluated at 1 - QL_EPSILON instead of 1.
    tolerance.custom(
        model.percentile_portfolio_loss_fraction(d, 1.0),
        1.0 - 0.40,
        abs_tol=1e-3,
        rel_tol=1e-3,
        reason="clip-to-(1-eps) tail truncation in percentile formula",
    )


def test_lhp_percentile_in_tranche_clips_at_detach() -> None:
    _, basket, d = _model(0.30, 0.05, 0.40, 0.03, 0.06)
    tolerance.tight(basket.percentile(d, 0.9999), 0.06 - 0.03)


def test_lhp_prob_over_loss_zero_attach_zero_loss_returns_one() -> None:
    """The probability jumps at no loss, gaussianlhplossmodel.cpp:144."""
    _, basket, d = _model(0.30, 0.05, 0.40, 0.0, 0.06)
    assert basket.prob_over_loss(d, 0.0) == 1.0


def test_lhp_prob_over_loss_above_max_returns_zero() -> None:
    """Above the unrecoverable loss: 0.03 + 1.0 * (0.99 - 0.03) > 1 - 0.40."""
    _, basket, d = _model(0.30, 0.05, 0.40, 0.03, 0.99)
    assert basket.prob_over_loss(d, 1.0) == 0.0


def test_lhp_prob_over_loss_in_range() -> None:
    _, basket, d = _model(0.30, 0.05, 0.40, 0.03, 0.06)
    assert 0.0 <= basket.prob_over_loss(d, 0.5) <= 1.0
    with pytest.raises(LibraryException, match=r"Incorrect loss fraction\."):
        basket.prob_over_loss(d, 1.5)


def test_lhp_expected_shortfall_is_finite() -> None:
    _, basket, d = _model(0.30, 0.05, 0.40, 0.03, 0.06)
    assert 0.0 <= basket.expected_shortfall(d, 0.95) <= 0.03 + 1e-9


def test_lhp_rejects_out_of_range_percentile() -> None:
    model, _basket, d = _model(0.30, 0.05, 0.40)
    for perctl in (1.5, -0.10):
        with pytest.raises(LibraryException, match=r"Percentile argument out of bounds\."):
            model.percentile_portfolio_loss_fraction(d, perctl)
