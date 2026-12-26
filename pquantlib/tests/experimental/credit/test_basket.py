"""Cross-validate Basket structure + tranche fields.

Probe source: migration-harness/cpp/probes/cluster_w3c/probe.cpp
Reference:    migration-harness/references/cluster/w3c.json
"""

from __future__ import annotations

import gc
import weakref
from typing import Any

import pytest

from pquantlib.currencies.america import USDCurrency
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.experimental.credit.basket import Basket
from pquantlib.experimental.credit.default_loss_model import DefaultLossModel
from pquantlib.experimental.credit.default_probability_key import DefaultProbKey
from pquantlib.experimental.credit.default_type import (
    AtomicDefault,
    DefaultType,
    Restructuring,
    Seniority,
)
from pquantlib.experimental.credit.issuer import Issuer
from pquantlib.experimental.credit.pool import Pool
from pquantlib.instruments.claim import FaceValueClaim
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.credit.flat_hazard_rate import FlatHazardRate
from pquantlib.testing import reference_reader, tolerance
from pquantlib.time.date import Date
from pquantlib.time.month import Month


@pytest.fixture(autouse=True)
def _evaluation_date() -> None:  # pyright: ignore[reportUnusedFunction]
    ObservableSettings().evaluation_date = Date.from_ymd(15, Month.January, 2024)


@pytest.fixture(scope="module")
def cpp_ref() -> dict[str, Any]:
    return reference_reader.load("cluster/w3c")


def _make_5_issuer_basket(
    attach: float = 0.0,
    detach: float = 0.1,
) -> Basket:
    today = Date.from_ymd(15, Month.January, 2024)
    usd = USDCurrency()
    dt = DefaultType(AtomicDefault.Bankruptcy, Restructuring.NoRestructuring)
    key = DefaultProbKey(
        event_types=(dt,),
        currency=usd,
        seniority=Seniority.SnrFor,
    )
    curve = FlatHazardRate(today, SimpleQuote(0.02), Actual365Fixed())
    issuer = Issuer(probabilities=[(key, curve)])
    pool = Pool()
    names = [f"N{i}" for i in range(5)]
    notionals = [1.0e6 for _ in range(5)]
    for n in names:
        pool.add(n, issuer, key)
    return Basket(
        today, names, notionals, pool,
        attach, detach,
        FaceValueClaim(),
    )


def test_basket_structure_matches_cpp(cpp_ref: dict[str, Any]) -> None:
    basket = _make_5_issuer_basket()
    ref = cpp_ref["basket"]
    # Structural fields — TIGHT.
    assert basket.size() == ref["size"]
    tolerance.tight(basket.basket_notional(), ref["basket_notional"])
    tolerance.tight(basket.attachment_amount(), ref["attachment_amount"])
    tolerance.tight(basket.detachment_amount(), ref["detachment_amount"])
    tolerance.tight(basket.tranche_notional(), ref["tranche_notional"])
    tolerance.tight(basket.attachment_ratio(), ref["attachment_ratio"])
    tolerance.tight(basket.detachment_ratio(), ref["detachment_ratio"])


def test_basket_empty_notionals_raise() -> None:
    today = Date.from_ymd(15, Month.January, 2024)
    pool = Pool()
    with pytest.raises(LibraryException):
        Basket(today, [], [], pool)


def test_basket_invalid_attach_detach_raises() -> None:
    today = Date.from_ymd(15, Month.January, 2024)
    usd = USDCurrency()
    dt = DefaultType(AtomicDefault.Bankruptcy, Restructuring.NoRestructuring)
    key = DefaultProbKey(
        event_types=(dt,),
        currency=usd,
        seniority=Seniority.SnrFor,
    )
    curve = FlatHazardRate(today, SimpleQuote(0.02), Actual365Fixed())
    issuer = Issuer(probabilities=[(key, curve)])
    pool = Pool()
    pool.add("N0", issuer, key)

    # detach > 1 raises.
    with pytest.raises(LibraryException):
        Basket(today, ["N0"], [1.0e6], pool, 0.0, 1.5)
    # attach > detach raises.
    with pytest.raises(LibraryException):
        Basket(today, ["N0"], [1.0e6], pool, 0.5, 0.3)


def test_basket_notional_mismatch_raises() -> None:
    today = Date.from_ymd(15, Month.January, 2024)
    usd = USDCurrency()
    dt = DefaultType(AtomicDefault.Bankruptcy, Restructuring.NoRestructuring)
    key = DefaultProbKey(
        event_types=(dt,),
        currency=usd,
        seniority=Seniority.SnrFor,
    )
    curve = FlatHazardRate(today, SimpleQuote(0.02), Actual365Fixed())
    issuer = Issuer(probabilities=[(key, curve)])
    pool = Pool()
    pool.add("N0", issuer, key)
    # pool.size() == 1 but 2 notionals.
    with pytest.raises(LibraryException):
        Basket(today, ["N0"], [1.0e6, 1.0e6], pool)


def test_basket_names_match_pool_names() -> None:
    basket = _make_5_issuer_basket()
    assert basket.names() == [f"N{i}" for i in range(5)]


def test_basket_default_keys_match_pool() -> None:
    basket = _make_5_issuer_basket()
    keys = basket.default_keys()
    assert len(keys) == basket.size()


def test_basket_equity_tranche() -> None:
    """attach=0, detach=0.05 -> equity tranche 250k on 5M basket."""
    basket = _make_5_issuer_basket(attach=0.0, detach=0.05)
    tolerance.tight(basket.attachment_amount(), 0.0)
    tolerance.tight(basket.detachment_amount(), 250_000.0)
    tolerance.tight(basket.tranche_notional(), 250_000.0)


def test_basket_senior_tranche() -> None:
    """attach=0.5, detach=1 -> senior tranche 2.5M on 5M basket."""
    basket = _make_5_issuer_basket(attach=0.5, detach=1.0)
    tolerance.tight(basket.attachment_amount(), 2_500_000.0)
    tolerance.tight(basket.detachment_amount(), 5_000_000.0)
    tolerance.tight(basket.tranche_notional(), 2_500_000.0)


class _StubLossModel(DefaultLossModel):
    """A trivial DefaultLossModel for wiring tests."""

    def __init__(self, etl: float) -> None:
        super().__init__()
        self._etl = etl
        self.resets = 0

    def reset_model(self) -> None:
        self.resets += 1

    def expected_tranche_loss(self, d: Date, /) -> float:
        del d
        return self._etl


def test_basket_loss_model_wiring() -> None:
    basket = _make_5_issuer_basket()
    model = _StubLossModel(etl=12345.0)
    basket.set_loss_model(model)
    today = Date.from_ymd(15, Month.January, 2024)
    assert model.resets == 0  # lazy
    tolerance.tight(basket.expected_tranche_loss(today), 12345.0)
    assert model.resets == 1
    assert model.basket() is basket
    basket.recalculate()  # the same basket again
    assert model.resets == 1


def test_basket_without_its_model_again() -> None:
    basket = _make_5_issuer_basket()
    basket.set_loss_model(_StubLossModel(etl=12345.0))
    basket.set_loss_model(None)
    with pytest.raises(LibraryException, match="Basket has no default loss model assigned"):
        basket.expected_tranche_loss(Date.from_ymd(15, Month.January, 2024))


def test_basket_that_is_gone_from_its_model() -> None:
    """The model does not keep the basket alive, so it cannot answer to the settings any more."""
    basket = _make_5_issuer_basket()
    model = _StubLossModel(etl=12345.0)
    basket.set_loss_model(model)
    basket.recalculate()
    del basket
    with pytest.raises(LibraryException, match="No portfolio basket set"):
        model.basket()


def test_basket_expected_tranche_loss_without_model_raises() -> None:
    basket = _make_5_issuer_basket()
    today = Date.from_ymd(15, Month.January, 2024)
    with pytest.raises(LibraryException):
        basket.expected_tranche_loss(today)


def test_basket_refuses_statistics_its_model_lacks() -> None:
    """The texts of the DefaultLossModel defaults, defaultlossmodel.hpp:60-134."""
    basket = _make_5_issuer_basket()
    d = Date.from_ymd(15, Month.January, 2024)
    with pytest.raises(LibraryException, match="Basket has no default loss model assigned"):
        basket.percentile(d, 0.9)
    with pytest.raises(LibraryException, match="Basket has no default loss model assigned"):
        basket.remaining_tranche_notional()
    basket.set_loss_model(_StubLossModel(etl=12345.0))
    for name, call in (
        ("probOverLoss", lambda: basket.prob_over_loss(d, 0.5)),
        ("percentile", lambda: basket.percentile(d, 0.9)),
        ("eSF", lambda: basket.expected_shortfall(d, 0.9)),
        ("splitVaRLevel", lambda: basket.split_var_level(d, 10.0)),
        ("lossDistribution", lambda: basket.loss_distribution(d)),
        ("probsBeingNthEvent", lambda: basket.probs_being_nth_event(1, d)),
        ("defaultCorrelation", lambda: basket.default_correlation(d, 0, 1)),
        ("probAtLeastNEvents", lambda: basket.prob_at_least_n_events(1, d)),
        ("expected recovery", lambda: basket.recovery_rate(d, 0)),
    ):
        with pytest.raises(LibraryException, match=f"{name} Not implemented for this model"):
            call()


def test_a_basket_that_cannot_be_updated_keeps_nothing_of_its_callers_alive() -> None:
    # An exception refers to the functions that were running, with all their variables.
    basket = _make_5_issuer_basket()

    def move_before_inception() -> weakref.ref[SimpleQuote]:
        unrelated = SimpleQuote(1.0)
        message = r"could not notify one or more observers: Target date lies before basket inception$"
        with pytest.raises(LibraryException, match=message):
            ObservableSettings().evaluation_date = Date.from_ymd(15, Month.January, 2023)
        return weakref.ref(unrelated)

    unrelated = move_before_inception()
    gc.collect()
    assert unrelated() is None
    with pytest.raises(LibraryException, match=r"^Target date lies before basket inception$"):
        basket.remaining_size(Date.from_ymd(15, Month.January, 2023))
    assert basket.remaining_size() == 5
