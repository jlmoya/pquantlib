"""Barrier options whose barrier is watched during a part of their life.

# C++ parity: test-suite/partialtimebarrieroption.cpp (v1.44.1).
"""

from __future__ import annotations

from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.exercise import EuropeanExercise
from pquantlib.experimental.barrieroption.partial_time_barrier_option import (
    PartialBarrierRange,
    PartialTimeBarrierOption,
)
from pquantlib.instruments.barrier_option import BarrierType
from pquantlib.payoffs import OptionType, PlainVanillaPayoff
from pquantlib.pricingengines.barrier.analytic_partial_time_barrier_option_engine import (
    AnalyticPartialTimeBarrierOptionEngine,
)
from pquantlib.processes.black_scholes_merton_process import BlackScholesMertonProcess

from ._tools import Checks, Market, evaluation_date


def _check(
    option_type: OptionType, barrier_type: BarrierType, cases: list[tuple[float, float, int, float]]
) -> None:
    today = evaluation_date()
    exercise = EuropeanExercise(today + 360)
    barrier = 100.0
    rebate = 0.0
    market = Market(Actual360(), today, q=0.0, r=0.1, vol=0.25)
    engine = AnalyticPartialTimeBarrierOptionEngine(market.process)
    checks = Checks()
    for underlying, strike, days, result in cases:
        option = PartialTimeBarrierOption(
            barrier_type,
            PartialBarrierRange.EndB1,
            barrier,
            rebate,
            today + days,
            PlainVanillaPayoff(option_type, strike),
            exercise,
        )
        option.set_pricing_engine(engine)
        market.spot.set_value(underlying)
        checks.close(option.npv(), result, 1e-4, underlying, strike, days)
    checks.done()


def test_analytic_engine() -> None:
    cases = [
        (95.0, 90.0, 1, 0.0393),
        (95.0, 110.0, 1, 0.0000),
        (105.0, 90.0, 1, 9.8751),
        (105.0, 110.0, 1, 6.2303),

        (95.0, 90.0, 90, 6.2747),
        (95.0, 110.0, 90, 3.7352),
        (105.0, 90.0, 90, 15.6324),
        (105.0, 110.0, 90, 9.6812),

        (95.0, 90.0, 180, 10.3345),
        (95.0, 110.0, 180, 5.8712),
        (105.0, 90.0, 180, 19.2896),
        (105.0, 110.0, 180, 11.6055),

        (95.0, 90.0, 270, 13.4342),
        (95.0, 110.0, 270, 7.1270),
        (105.0, 90.0, 270, 22.0753),
        (105.0, 110.0, 270, 12.7342),

        (95.0, 90.0, 359, 16.8576),
        (95.0, 110.0, 359, 7.5763),
        (105.0, 90.0, 359, 25.1488),
        (105.0, 110.0, 359, 13.1376),
    ]
    _check(OptionType.Call, BarrierType.DownOut, cases)


def test_analytic_engine_put_option() -> None:
    cases = [
        (95.0, 90.0, 1, 1.5551),
        (95.0, 95.0, 1, 2.0589),
        (90.0, 95.0, 1, 4.4512),
        (99.0, 90.0, 1, 0.3404),

        (95.0, 90.0, 90, 2.4181),
        (95.0, 95.0, 90, 3.2257),
        (90.0, 95.0, 90, 5.0624),
        (99.0, 90.0, 90, 1.5992),

        (95.0, 90.0, 180, 3.0021),
        (95.0, 95.0, 180, 4.0617),
        (90.0, 95.0, 180, 5.7960),
        (99.0, 90.0, 180, 2.1903),

        (95.0, 90.0, 270, 3.4194),
        (95.0, 95.0, 270, 4.7362),
        (90.0, 95.0, 270, 6.4370),
        (99.0, 90.0, 270, 2.6025),

        (95.0, 90.0, 359, 3.5965),
        (95.0, 95.0, 359, 5.1865),
        (90.0, 95.0, 359, 6.8782),
        (99.0, 90.0, 359, 2.7759),
    ]
    _check(OptionType.Put, BarrierType.UpOut, cases)


def test_put_call_symmetry() -> None:
    # call_strike, call_barrier, call_type, put_strike, put_barrier, days, put_type
    cases = [
        (105.2631, 95.2380, BarrierType.DownOut, 95.0, 105.0, 1, BarrierType.UpOut),
        (105.2631, 95.2380, BarrierType.DownOut, 95.0, 105.0, 90, BarrierType.UpOut),
        (105.2631, 95.2380, BarrierType.DownOut, 95.0, 105.0, 180, BarrierType.UpOut),
        (105.2631, 95.2380, BarrierType.DownOut, 95.0, 105.0, 270, BarrierType.UpOut),
        (105.2631, 95.2380, BarrierType.DownOut, 95.0, 105.0, 359, BarrierType.UpOut),

        (110.0, 120.0, BarrierType.UpOut, 90.9090, 83.3333, 1, BarrierType.DownOut),
        (110.0, 120.0, BarrierType.UpOut, 90.9090, 83.3333, 90, BarrierType.DownOut),
        (110.0, 120.0, BarrierType.UpOut, 90.9090, 83.3333, 180, BarrierType.DownOut),
        (110.0, 120.0, BarrierType.UpOut, 90.9090, 83.3333, 270, BarrierType.DownOut),
        (110.0, 120.0, BarrierType.UpOut, 90.9090, 83.3333, 359, BarrierType.DownOut),
    ]
    today = evaluation_date()
    exercise = EuropeanExercise(today + 360)
    rebate = 0.0
    spot_price = 100.0
    market = Market(Actual360(), today, q=0.0, r=0.01, vol=0.25)
    put_process = BlackScholesMertonProcess(
        x0=market.spot,
        dividend_ts=market.risk_free_curve,
        risk_free_ts=market.dividend_curve,
        black_vol_ts=market.volatility,
    )
    call_engine = AnalyticPartialTimeBarrierOptionEngine(market.process)
    put_engine = AnalyticPartialTimeBarrierOptionEngine(put_process)
    checks = Checks()
    for call_strike, call_barrier, call_type, put_strike, put_barrier, days, put_type in cases:
        cover_event_date = today + days
        put = PartialTimeBarrierOption(
            put_type,
            PartialBarrierRange.EndB1,
            put_barrier,
            rebate,
            cover_event_date,
            PlainVanillaPayoff(OptionType.Put, put_strike),
            exercise,
        )
        put.set_pricing_engine(put_engine)
        call = PartialTimeBarrierOption(
            call_type,
            PartialBarrierRange.EndB1,
            call_barrier,
            rebate,
            cover_event_date,
            PlainVanillaPayoff(OptionType.Call, call_strike),
            exercise,
        )
        call.set_pricing_engine(call_engine)
        market.spot.set_value(spot_price)
        call_amount = put_strike / spot_price
        checks.close(put.npv(), call_amount * call.npv(), 1e-4, call_strike, call_barrier, days)
    checks.done()
