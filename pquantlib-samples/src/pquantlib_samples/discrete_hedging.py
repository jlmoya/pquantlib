"""DiscreteHedging sample: the replication error of a discrete hedging strategy.

The sample computes the profit and loss of a strategy that hedges an option at discrete intervals with its
Black-Scholes delta, and compares the standard deviation with the approximation of Derman and Kamal, for 21 and for 84
trades in a month. With the scenarios of C++ it runs for some minutes.

# C++ parity: ``main`` of Examples/DiscreteHedging/DiscreteHedging.cpp (v1.44.1).
"""

from __future__ import annotations

from pquantlib.payoffs import OptionType
from pquantlib_samples.util.replication_error import ReplicationError
from pquantlib_samples.util.stop_clock import StopClock

SCENARIOS: int = 50_000


def run() -> None:
    print("::::: DiscreteHedging :::::")

    clock = StopClock()
    clock.start_clock()

    maturity = 1.0 / 12.0  # 1 month
    strike = 100.0
    underlying = 100.0
    volatility = 0.20  # 20%
    risk_free_rate = 0.05  # 5%
    replication_error = ReplicationError(OptionType.Call, maturity, strike, underlying, volatility, risk_free_rate)
    replication_error.compute(21, SCENARIOS)
    replication_error.compute(84, SCENARIOS)

    clock.stop_clock()
    clock.log()


if __name__ == "__main__":
    run()
