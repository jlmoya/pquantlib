"""Swing, storage and power plant options around their last exercise date against C++.

Reference: migration-harness/references/v143/experimental/extouengines.json
"""

from __future__ import annotations

from typing import Any

import pytest

from pquantlib.exercise import BermudanExercise
from pquantlib.experimental.finitedifferences.swing_exercise import SwingExercise
from pquantlib.experimental.finitedifferences.vanilla_storage_option import VanillaStorageOption
from pquantlib.experimental.finitedifferences.vanilla_swing_option import VanillaSwingOption
from pquantlib.experimental.finitedifferences.vanilla_vpp_option import VanillaVPPOption
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.payoffs import OptionType, PlainVanillaPayoff
from pquantlib.testing import reference_reader
from pquantlib.time.date import Date
from pquantlib.time.month import Month

_TODAY = Date.from_ymd(18, Month.December, 2011)


@pytest.mark.parametrize(
    "case",
    [c for c in reference_reader.load("v143/experimental/extouengines")["cases"] if c["kind"] == "expired"],
    ids=lambda c: c["name"],
)
def test_expired_options_are_worth_nothing(case: dict[str, Any]) -> None:
    ObservableSettings().evaluation_date = _TODAY + case["days"]
    dates = [_TODAY + 10, _TODAY + 20]
    swing = VanillaSwingOption(PlainVanillaPayoff(OptionType.Call, 20.0), SwingExercise(dates), 0, 1)
    storage = VanillaStorageOption(BermudanExercise(dates), 8.0, 3.0, 1.0)
    vpp = VanillaVPPOption(2.5, 8.0, 40.0, 2, 1, 20.0, 100.0, SwingExercise(dates))
    assert swing.is_expired() is case["swing"]
    assert storage.is_expired() is case["storage"]
    assert vpp.is_expired() is case["vpp"]
    if "swing_results" in case:
        # No engine is needed: the values are those of an expired instrument.
        results = [
            swing.npv(),
            swing.delta(),
            swing.gamma(),
            swing.theta(),
            swing.vega(),
            swing.rho(),
            swing.dividend_rho(),
            swing.itm_cash_probability(),
            swing.delta_forward(),
            swing.elasticity(),
            swing.theta_per_day(),
            swing.strike_sensitivity(),
        ]
        assert results == case["swing_results"]
        assert storage.npv() == case["storage_npv"]
        assert [
            vpp.npv(),
            vpp.delta(),
            vpp.gamma(),
            vpp.theta(),
            vpp.vega(),
            vpp.rho(),
            vpp.dividend_rho(),
        ] == case["vpp_results"]
