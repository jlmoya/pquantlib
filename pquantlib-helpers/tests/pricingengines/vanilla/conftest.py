"""Use the valuation date of the dividend option scenario, even in a standalone test run."""

from collections.abc import Iterator

import pytest

from pquantlib.patterns.observable_settings import ObservableSettings, SavedSettings
from pquantlib.testing import reference_reader
from pquantlib.time.date import Date

_TODAY = int(reference_reader.load("cluster/ws2_java")["scenario"]["today_serial"])


@pytest.fixture(autouse=True)
def dividend_valuation_date() -> Iterator[None]:
    with SavedSettings():
        ObservableSettings().evaluation_date = Date(_TODAY)
        yield
