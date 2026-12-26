"""The Libor forward model swaption engine with swaptions on vanilla and on overnight-indexed swaps.

References: ``migration-harness/cpp/probes/java/legacy/libormarketmodels/lfm_swaption_engine_probe.cpp``.
"""

from __future__ import annotations

from typing import Any, Final

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exercise import EuropeanExercise
from pquantlib.indexes.ibor.eonia import Eonia
from pquantlib.indexes.ibor.euribor import Euribor6M
from pquantlib.instruments.fixed_vs_floating_swap import FixedVsFloatingSwap
from pquantlib.instruments.overnight_indexed_swap import OvernightIndexedSwap
from pquantlib.instruments.swap import SwapType
from pquantlib.instruments.swaption import SettlementMethod, SettlementType, Swaption
from pquantlib.instruments.vanilla_swap import VanillaSwap
from pquantlib.legacy.libormarketmodels.lfm_covar_proxy import LfmCovarianceProxy
from pquantlib.legacy.libormarketmodels.lfm_process import LiborForwardModelProcess
from pquantlib.legacy.libormarketmodels.lfm_swaption_engine import LfmSwaptionEngine
from pquantlib.legacy.libormarketmodels.libor_forward_model import LiborForwardModel
from pquantlib.legacy.libormarketmodels.lm_exp_corr_model import LmExponentialCorrelationModel
from pquantlib.legacy.libormarketmodels.lm_lin_exp_vol_model import LmLinearExponentialVolatilityModel
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing.reference_reader import load
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.date import Date
from pquantlib.time.date_generation import DateGeneration
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.schedule import Schedule
from pquantlib.time.time_unit import TimeUnit
from tests.outcomes import check, outcome

_CASES: Final[dict[str, Any]] = {
    c["name"]: c["expected"] for c in load("java/legacy/libormarketmodels/lfm/swaption/engine")["cases"]
}


def test_swaptions() -> None:
    today = Date.from_ymd(16, Month.September, 2015)
    ObservableSettings().evaluation_date = today
    day_counter = Actual365Fixed()
    curve = FlatForward.from_rate(today + 2, 0.04, day_counter)
    euribor, eonia = Euribor6M(curve), Eonia(curve)
    size = 10
    process = LiborForwardModelProcess(size, euribor)
    correlation = LmExponentialCorrelationModel(size, 0.5)
    volatility = LmLinearExponentialVolatilityModel(process.fixing_times(), 0.291, 1.483, 0.116, 0.00001)
    process.set_covar_param(LfmCovarianceProxy(volatility, correlation))
    engine = LfmSwaptionEngine(LiborForwardModel(process, volatility, correlation), curve)

    start = today + 2 + Period(12, TimeUnit.Months)
    following = BusinessDayConvention.ModifiedFollowing
    schedule = Schedule.from_rule(
        start, start + Period(24, TimeUnit.Months), Period(6, TimeUnit.Months), euribor.fixing_calendar(), following,
        following, DateGeneration.Forward, False,
    )
    exercise = EuropeanExercise(process.fixing_dates()[2])

    def price(swap: FixedVsFloatingSwap, *settlement: Any) -> float:
        swaption = Swaption(swap, exercise, *settlement)
        swaption.set_pricing_engine(engine)
        return swaption.npv()

    seen: dict[str, object] = {}
    for swap_type, side in ((SwapType.Payer, "payer/"), (SwapType.Receiver, "receiver/")):
        for spread, end in ((0.0, ""), (0.002, " with spread")):
            seen[side + "vanilla" + end] = price(
                VanillaSwap(
                    swap_type, 1.0e6, schedule, 0.041, day_counter, schedule, euribor, spread, euribor.day_counter()
                )
            )
            # paid some days after the end of the coupons
            seen[side + "overnight" + end] = price(
                OvernightIndexedSwap(swap_type, 1.0e6, schedule, 0.041, day_counter, eonia, spread, 5)
            )
        cash = OvernightIndexedSwap(swap_type, 1.0e6, schedule, 0.041, day_counter, eonia)
        seen[side + "overnight, par yield curve"] = outcome(
            lambda: price(cash, SettlementType.Cash, SettlementMethod.ParYieldCurve)  # noqa: B023
        )
    check(seen, _CASES, "")
    assert seen.keys() == _CASES.keys()
