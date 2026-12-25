"""Keep global state from leaking between tests.

The C++ test suite does this with ``TopLevelFixture`` (test-suite/toplevelfixture.hpp):
after every test it clears index fixings and exchange rates and restores the settings.
Without it a test can pass or fail depending on which tests ran before it.

Some fixtures here set up fixings or an evaluation date once per module, so each test
gets back the state it started with, and everything is cleared when the module ends.
"""

# pyright: reportPrivateUsage=false

from __future__ import annotations

import gc
from collections.abc import Iterator

import pytest

from pquantlib.cashflows.ibor_coupon import IborCoupon
from pquantlib.currencies.exchange_rate_manager import ExchangeRateManager
from pquantlib.indexes.index_manager import IndexManager
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.time.time_series import TimeSeries


def _reset_settings() -> None:
    IborCoupon.Settings().create_at_par_coupons()
    settings = ObservableSettings()
    settings.include_reference_date_events = False
    settings.include_todays_cash_flows = None
    settings.enforces_todays_historic_fixings = False
    settings.reset_evaluation_date()


@pytest.fixture(scope="module", autouse=True)
def _clean_module() -> Iterator[None]:  # pyright: ignore[reportUnusedFunction]
    yield
    IndexManager().clear_histories()
    ExchangeRateManager().clear()
    _reset_settings()


class _DeadObservers:
    """Removes the curves and helpers that earlier tests left behind.

    A curve and its helpers refer to each other, so they stay alive until the
    next full collection. Until then each of them works out its dates again
    whenever a test sets the evaluation date.
    """

    alive = 0

    @classmethod
    def collect(cls, settings: ObservableSettings) -> None:
        if len(settings._observers) > 2 * cls.alive + 50:
            gc.collect()
            cls.alive = len(settings._observers)


@pytest.fixture(autouse=True)
def _restore_state() -> Iterator[None]:  # pyright: ignore[reportUnusedFunction]
    settings = ObservableSettings()
    evaluation_date = settings.evaluation_date
    reference_date_events = settings.include_reference_date_events
    todays_cash_flows = settings.include_todays_cash_flows
    todays_historic_fixings = settings.enforces_todays_historic_fixings
    histories: dict[str, TimeSeries[float]] = {
        name: TimeSeries[float].from_pairs(series._values.keys(), series._values.values())
        for name, series in IndexManager()._data.items()
    }
    par_coupons = IborCoupon.Settings().using_at_par_coupons()
    rates = {key: list(entries) for key, entries in ExchangeRateManager()._data.items()}
    yield
    if par_coupons:
        IborCoupon.Settings().create_at_par_coupons()
    else:
        IborCoupon.Settings().create_indexed_coupons()
    IndexManager()._data = histories
    ExchangeRateManager()._data = rates
    settings.include_reference_date_events = reference_date_events
    settings.include_todays_cash_flows = todays_cash_flows
    settings.enforces_todays_historic_fixings = todays_historic_fixings
    _DeadObservers.collect(settings)
    settings.evaluation_date = evaluation_date
