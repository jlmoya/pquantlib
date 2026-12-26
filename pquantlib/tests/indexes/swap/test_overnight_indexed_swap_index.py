"""Overnight swap index forecasts and underlying swaps in QuantLib v1.44.1."""

from __future__ import annotations

import pytest

from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.indexes.ibor.eonia import Eonia
from pquantlib.indexes.overnight_indexed_swap_index import OvernightIndexedSwapIndex
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing import tolerance
from pquantlib.time.date_parser import parse_iso
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit


@pytest.fixture
def eonia() -> Eonia:
    today = parse_iso("2024-01-02")
    ObservableSettings().evaluation_date = today
    return Eonia(FlatForward(today, 0.04, Actual360()))


def _index(overnight: Eonia) -> OvernightIndexedSwapIndex:
    return OvernightIndexedSwapIndex(
        "OIS", Period(1, TimeUnit.Years), 0, overnight.currency(), overnight
    )


@pytest.mark.parametrize(
    ("fixing", "maturity", "ois_maturity", "forecast", "ois_rate"),
    [
        ("2024-05-30", "2025-05-30", "2025-05-30", 0.040822188212681007, 0.040822188212680771),
        ("2024-05-31", "2025-06-02", "2025-05-30", 0.04114952046000326, 0.040819905069282986),
        ("2024-06-03", "2025-06-03", "2025-06-03", 0.040822188212681229, 0.040822188212680771),
    ],
)
def test_fixing_uses_vanilla_swap_across_month_end(
    eonia: Eonia, fixing: str, maturity: str, ois_maturity: str, forecast: float, ois_rate: float
) -> None:
    index = _index(eonia)
    date = parse_iso(fixing)
    ois = index.underlying_swap(date)
    assert ois.maturity_date() == parse_iso(ois_maturity)
    assert index.maturity_date(date) == parse_iso(maturity)
    tolerance.tight(ois.fair_rate(), ois_rate)
    tolerance.tight(index.fixing(date), forecast)
