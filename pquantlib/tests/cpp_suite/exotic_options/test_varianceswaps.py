"""Variance swaps by replication and by Monte Carlo.

# C++ parity: test-suite/varianceswaps.cpp (v1.44.1).
"""

from __future__ import annotations

import numpy as np

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.instruments.variance_swap import VarianceSwap
from pquantlib.payoffs import OptionType
from pquantlib.position import PositionType
from pquantlib.pricingengines.forward.mc_variance_swap_engine import MakeMCVarianceSwapEngine
from pquantlib.pricingengines.forward.replicating_variance_swap_engine import ReplicatingVarianceSwapEngine
from pquantlib.processes.black_scholes_merton_process import BlackScholesMertonProcess
from pquantlib.termstructures.volatility.equity_fx.black_variance_curve import BlackVarianceCurve
from pquantlib.termstructures.volatility.equity_fx.black_variance_surface import BlackVarianceSurface
from pquantlib.time.calendars.null_calendar import NullCalendar

from ..utilities import time_to_days
from ._tools import Market, evaluation_date


def test_replicating_variance_swap() -> None:
    # data from "A Guide to Volatility and Variance Swaps", Derman, Kamal & Zou, 1999
    # with maturity t corrected from 0.25 to 0.246575
    # corresponding to Jan 1, 1999 to Apr 1, 1999
    var_strike = 0.04
    nominal = 50000.0
    t = 0.246575
    replicating_option_data = [
        # data from "A Guide to Volatility and Variance Swaps",
        # Derman, Kamal & Zou, 1999

        # Option::Type, strike, v
        (OptionType.Put, 50, 0.30),
        (OptionType.Put, 55, 0.29),
        (OptionType.Put, 60, 0.28),
        (OptionType.Put, 65, 0.27),
        (OptionType.Put, 70, 0.26),
        (OptionType.Put, 75, 0.25),
        (OptionType.Put, 80, 0.24),
        (OptionType.Put, 85, 0.23),
        (OptionType.Put, 90, 0.22),
        (OptionType.Put, 95, 0.21),
        (OptionType.Put, 100, 0.20),
        (OptionType.Call, 100, 0.20),
        (OptionType.Call, 105, 0.19),
        (OptionType.Call, 110, 0.18),
        (OptionType.Call, 115, 0.17),
        (OptionType.Call, 120, 0.16),
        (OptionType.Call, 125, 0.15),
        (OptionType.Call, 130, 0.14),
        (OptionType.Call, 135, 0.13),
    ]
    today = evaluation_date()
    dc = Actual365Fixed()
    ex_date = today + time_to_days(t, 365)
    market = Market(dc, today, spot=100.0, q=0.00, r=0.05)
    call_strikes = [strike for kind, strike, _ in replicating_option_data if kind == OptionType.Call]
    put_strikes = [strike for kind, strike, _ in replicating_option_data if kind == OptionType.Put]
    # Both sides have the strike 100; it is once in the surface.
    smile = [(strike, vol) for kind, strike, vol in replicating_option_data if (kind, strike) != (OptionType.Call, 100)]
    surface = BlackVarianceSurface(
        reference_date=today,
        calendar=NullCalendar(),
        dates=[ex_date],
        strikes=[strike for strike, _ in smile],
        black_vol_matrix=np.array([[vol] for _, vol in smile]),
        day_counter=dc,
    )
    process = BlackScholesMertonProcess(
        x0=market.spot,
        dividend_ts=market.dividend_curve,
        risk_free_ts=market.risk_free_curve,
        black_vol_ts=surface,
    )
    swap = VarianceSwap(PositionType.Long, var_strike, nominal, today, ex_date)
    swap.set_pricing_engine(ReplicatingVarianceSwapEngine(process, 5.0, call_strikes, put_strikes))
    assert abs(swap.variance() - 0.04189) <= 1.0e-4


def test_mc_variance_swap() -> None:
    # data from "A Guide to Volatility and Variance Swaps", Derman, Kamal & Zou, 1999
    # with maturity t corrected from 0.25 to 0.246575
    # corresponding to Jan 1, 1999 to Apr 1, 1999
    #
    # exercising code using BlackVarianceCurve because BlackVarianceSurface is unreliable
    # Result should be v*v for arbitrary t1 and v1 (as long as 0<=t1<t and 0<=v1<v)
    var_strike = 0.04
    nominal = 50000.0
    t1 = 0.1
    t = 0.246575
    v1 = 0.1
    v = 0.20
    today = evaluation_date()
    dc = Actual365Fixed()
    ex_date = today + time_to_days(t, 365)
    market = Market(dc, today, spot=100.0, q=0.00, r=0.05)
    curve = BlackVarianceCurve(
        reference_date=today,
        dates=[today + time_to_days(t1, 365), ex_date],
        black_vol_curve=[v1, v],
        day_counter=dc,
        force_monotone_variance=True,
    )
    process = BlackScholesMertonProcess(
        x0=market.spot,
        dividend_ts=market.dividend_curve,
        risk_free_ts=market.risk_free_curve,
        black_vol_ts=curve,
    )
    swap = VarianceSwap(PositionType.Long, var_strike, nominal, today, ex_date)
    swap.set_pricing_engine(
        MakeMCVarianceSwapEngine(process).with_steps_per_year(250).with_samples(1023).with_seed(42).engine()
    )
    assert abs(swap.variance() - 0.04) <= 3.0e-4
