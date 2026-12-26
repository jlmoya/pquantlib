"""The Merton 76 jump-diffusion engine: values of Haug's book and greeks.

# C++ parity: test-suite/jumpdiffusion.cpp (v1.44.1).
"""

from __future__ import annotations

import itertools
import math

from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.exercise import EuropeanExercise
from pquantlib.instruments.european_option import EuropeanOption
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.payoffs import OptionType, PlainVanillaPayoff
from pquantlib.pricingengines.vanilla.jump_diffusion_engine import JumpDiffusionEngine
from pquantlib.processes.merton76_process import Merton76Process
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.time.date import Date
from tests.cpp_suite.utilities import flat_rate, flat_vol, time_to_days

_CALL, _PUT = OptionType.Call, OptionType.Put


class _Market:
    """The quotes of a case; without ``today`` the curves follow the evaluation date."""

    def __init__(self, today: Date | None = None) -> None:
        self.spot, self.q, self.r, self.vol = (SimpleQuote(0.0) for _ in range(4))
        self.jump_intensity, self.mean_log_jump, self.jump_vol = (SimpleQuote(0.0) for _ in range(3))
        day_counter = Actual360()
        self.process = Merton76Process(
            state_variable=self.spot,
            dividend_ts=flat_rate(self.q, day_counter, today),
            risk_free_ts=flat_rate(self.r, day_counter, today),
            black_vol_ts=flat_vol(self.vol, day_counter, today),
            jump_int=self.jump_intensity,
            log_j_mean=self.mean_log_jump,
            log_j_vol=self.jump_vol,
        )

    def __str__(self) -> str:
        return (
            f"spot {self.spot.value()}, q {self.q.value()}, r {self.r.value()}, vol {self.vol.value()}, "
            f"intensity {self.jump_intensity.value()}, mean log-jump {self.mean_log_jump.value()}, "
            f"jump vol {self.jump_vol.value()}"
        )


# "Option pricing formulas", E.G. Haug, McGraw-Hill 1998, pag 9. Haug truncates the sum after 11 terms, which does
# not guarantee convergence up to 1e-2; with his criterium his values have been reproduced. The values below have the
# right 1e-2 accuracy, and any value different from Haug has been noted.
# type, strike, spot, q, r, t, vol, intensity, gamma, value, tolerance
_HAUG_VALUES = [
    # type, strike,   spot,    q,    r,    t,  vol, int, gamma, value, tol
    # gamma = 0.25, strike = 80
    (_CALL, 80.00, 100.00, 0.00, 0.08, 0.10, 0.25, 1.0, 0.25, 20.67, 1e-2),
    (_CALL, 80.00, 100.00, 0.00, 0.08, 0.25, 0.25, 1.0, 0.25, 21.74, 1e-2),
    (_CALL, 80.00, 100.00, 0.00, 0.08, 0.50, 0.25, 1.0, 0.25, 23.63, 1e-2),
    (_CALL, 80.00, 100.00, 0.00, 0.08, 0.10, 0.25, 5.0, 0.25, 20.65, 1e-2),
    (_CALL, 80.00, 100.00, 0.00, 0.08, 0.25, 0.25, 5.0, 0.25, 21.70, 1e-2),
    (_CALL, 80.00, 100.00, 0.00, 0.08, 0.50, 0.25, 5.0, 0.25, 23.61, 1e-2),
    (_CALL, 80.00, 100.00, 0.00, 0.08, 0.10, 0.25, 10.0, 0.25, 20.64, 1e-2),
    (_CALL, 80.00, 100.00, 0.00, 0.08, 0.25, 0.25, 10.0, 0.25, 21.70, 1e-2),
    (_CALL, 80.00, 100.00, 0.00, 0.08, 0.50, 0.25, 10.0, 0.25, 23.61, 1e-2),  # Haug 23.28
    # gamma = 0.25, strike = 90
    (_CALL, 90.00, 100.00, 0.00, 0.08, 0.10, 0.25, 1.0, 0.25, 11.00, 1e-2),
    (_CALL, 90.00, 100.00, 0.00, 0.08, 0.25, 0.25, 1.0, 0.25, 12.74, 1e-2),
    (_CALL, 90.00, 100.00, 0.00, 0.08, 0.50, 0.25, 1.0, 0.25, 15.40, 1e-2),
    (_CALL, 90.00, 100.00, 0.00, 0.08, 0.10, 0.25, 5.0, 0.25, 10.98, 1e-2),
    (_CALL, 90.00, 100.00, 0.00, 0.08, 0.25, 0.25, 5.0, 0.25, 12.75, 1e-2),
    (_CALL, 90.00, 100.00, 0.00, 0.08, 0.50, 0.25, 5.0, 0.25, 15.42, 1e-2),
    (_CALL, 90.00, 100.00, 0.00, 0.08, 0.10, 0.25, 10.0, 0.25, 10.98, 1e-2),
    (_CALL, 90.00, 100.00, 0.00, 0.08, 0.25, 0.25, 10.0, 0.25, 12.75, 1e-2),
    (_CALL, 90.00, 100.00, 0.00, 0.08, 0.50, 0.25, 10.0, 0.25, 15.42, 1e-2),  # Haug 15.20
    # gamma = 0.25, strike = 100
    (_CALL, 100.00, 100.00, 0.00, 0.08, 0.10, 0.25, 1.0, 0.25, 3.42, 1e-2),
    (_CALL, 100.00, 100.00, 0.00, 0.08, 0.25, 0.25, 1.0, 0.25, 5.88, 1e-2),
    (_CALL, 100.00, 100.00, 0.00, 0.08, 0.50, 0.25, 1.0, 0.25, 8.95, 1e-2),
    (_CALL, 100.00, 100.00, 0.00, 0.08, 0.10, 0.25, 5.0, 0.25, 3.51, 1e-2),
    (_CALL, 100.00, 100.00, 0.00, 0.08, 0.25, 0.25, 5.0, 0.25, 5.96, 1e-2),
    (_CALL, 100.00, 100.00, 0.00, 0.08, 0.50, 0.25, 5.0, 0.25, 9.02, 1e-2),
    (_CALL, 100.00, 100.00, 0.00, 0.08, 0.10, 0.25, 10.0, 0.25, 3.53, 1e-2),
    (_CALL, 100.00, 100.00, 0.00, 0.08, 0.25, 0.25, 10.0, 0.25, 5.97, 1e-2),
    (_CALL, 100.00, 100.00, 0.00, 0.08, 0.50, 0.25, 10.0, 0.25, 9.03, 1e-2),  # Haug 8.89
    # gamma = 0.25, strike = 110
    (_CALL, 110.00, 100.00, 0.00, 0.08, 0.10, 0.25, 1.0, 0.25, 0.55, 1e-2),
    (_CALL, 110.00, 100.00, 0.00, 0.08, 0.25, 0.25, 1.0, 0.25, 2.11, 1e-2),
    (_CALL, 110.00, 100.00, 0.00, 0.08, 0.50, 0.25, 1.0, 0.25, 4.67, 1e-2),
    (_CALL, 110.00, 100.00, 0.00, 0.08, 0.10, 0.25, 5.0, 0.25, 0.56, 1e-2),
    (_CALL, 110.00, 100.00, 0.00, 0.08, 0.25, 0.25, 5.0, 0.25, 2.16, 1e-2),
    (_CALL, 110.00, 100.00, 0.00, 0.08, 0.50, 0.25, 5.0, 0.25, 4.73, 1e-2),
    (_CALL, 110.00, 100.00, 0.00, 0.08, 0.10, 0.25, 10.0, 0.25, 0.56, 1e-2),
    (_CALL, 110.00, 100.00, 0.00, 0.08, 0.25, 0.25, 10.0, 0.25, 2.17, 1e-2),
    (_CALL, 110.00, 100.00, 0.00, 0.08, 0.50, 0.25, 10.0, 0.25, 4.74, 1e-2),  # Haug 4.66
    # gamma = 0.25, strike = 120
    (_CALL, 120.00, 100.00, 0.00, 0.08, 0.10, 0.25, 1.0, 0.25, 0.10, 1e-2),
    (_CALL, 120.00, 100.00, 0.00, 0.08, 0.25, 0.25, 1.0, 0.25, 0.64, 1e-2),
    (_CALL, 120.00, 100.00, 0.00, 0.08, 0.50, 0.25, 1.0, 0.25, 2.23, 1e-2),
    (_CALL, 120.00, 100.00, 0.00, 0.08, 0.10, 0.25, 5.0, 0.25, 0.06, 1e-2),
    (_CALL, 120.00, 100.00, 0.00, 0.08, 0.25, 0.25, 5.0, 0.25, 0.63, 1e-2),
    (_CALL, 120.00, 100.00, 0.00, 0.08, 0.50, 0.25, 5.0, 0.25, 2.25, 1e-2),
    (_CALL, 120.00, 100.00, 0.00, 0.08, 0.10, 0.25, 10.0, 0.25, 0.05, 1e-2),
    (_CALL, 120.00, 100.00, 0.00, 0.08, 0.25, 0.25, 10.0, 0.25, 0.62, 1e-2),
    (_CALL, 120.00, 100.00, 0.00, 0.08, 0.50, 0.25, 10.0, 0.25, 2.25, 1e-2),  # Haug 2.21
    # gamma = 0.50, strike = 80
    (_CALL, 80.00, 100.00, 0.00, 0.08, 0.10, 0.25, 1.0, 0.50, 20.72, 1e-2),
    (_CALL, 80.00, 100.00, 0.00, 0.08, 0.25, 0.25, 1.0, 0.50, 21.83, 1e-2),
    (_CALL, 80.00, 100.00, 0.00, 0.08, 0.50, 0.25, 1.0, 0.50, 23.71, 1e-2),
    (_CALL, 80.00, 100.00, 0.00, 0.08, 0.10, 0.25, 5.0, 0.50, 20.66, 1e-2),
    (_CALL, 80.00, 100.00, 0.00, 0.08, 0.25, 0.25, 5.0, 0.50, 21.73, 1e-2),
    (_CALL, 80.00, 100.00, 0.00, 0.08, 0.50, 0.25, 5.0, 0.50, 23.63, 1e-2),
    (_CALL, 80.00, 100.00, 0.00, 0.08, 0.10, 0.25, 10.0, 0.50, 20.65, 1e-2),
    (_CALL, 80.00, 100.00, 0.00, 0.08, 0.25, 0.25, 10.0, 0.50, 21.71, 1e-2),
    (_CALL, 80.00, 100.00, 0.00, 0.08, 0.50, 0.25, 10.0, 0.50, 23.61, 1e-2),  # Haug 23.28
    # gamma = 0.50, strike = 90
    (_CALL, 90.00, 100.00, 0.00, 0.08, 0.10, 0.25, 1.0, 0.50, 11.04, 1e-2),
    (_CALL, 90.00, 100.00, 0.00, 0.08, 0.25, 0.25, 1.0, 0.50, 12.72, 1e-2),
    (_CALL, 90.00, 100.00, 0.00, 0.08, 0.50, 0.25, 1.0, 0.50, 15.34, 1e-2),
    (_CALL, 90.00, 100.00, 0.00, 0.08, 0.10, 0.25, 5.0, 0.50, 11.02, 1e-2),
    (_CALL, 90.00, 100.00, 0.00, 0.08, 0.25, 0.25, 5.0, 0.50, 12.76, 1e-2),
    (_CALL, 90.00, 100.00, 0.00, 0.08, 0.50, 0.25, 5.0, 0.50, 15.41, 1e-2),
    (_CALL, 90.00, 100.00, 0.00, 0.08, 0.10, 0.25, 10.0, 0.50, 11.00, 1e-2),
    (_CALL, 90.00, 100.00, 0.00, 0.08, 0.25, 0.25, 10.0, 0.50, 12.75, 1e-2),
    (_CALL, 90.00, 100.00, 0.00, 0.08, 0.50, 0.25, 10.0, 0.50, 15.41, 1e-2),  # Haug 15.18
    # gamma = 0.50, strike = 100
    (_CALL, 100.00, 100.00, 0.00, 0.08, 0.10, 0.25, 1.0, 0.50, 3.14, 1e-2),
    (_CALL, 100.00, 100.00, 0.00, 0.08, 0.25, 0.25, 1.0, 0.50, 5.58, 1e-2),
    (_CALL, 100.00, 100.00, 0.00, 0.08, 0.50, 0.25, 1.0, 0.50, 8.71, 1e-2),
    (_CALL, 100.00, 100.00, 0.00, 0.08, 0.10, 0.25, 5.0, 0.50, 3.39, 1e-2),
    (_CALL, 100.00, 100.00, 0.00, 0.08, 0.25, 0.25, 5.0, 0.50, 5.87, 1e-2),
    (_CALL, 100.00, 100.00, 0.00, 0.08, 0.50, 0.25, 5.0, 0.50, 8.96, 1e-2),
    (_CALL, 100.00, 100.00, 0.00, 0.08, 0.10, 0.25, 10.0, 0.50, 3.46, 1e-2),
    (_CALL, 100.00, 100.00, 0.00, 0.08, 0.25, 0.25, 10.0, 0.50, 5.93, 1e-2),
    (_CALL, 100.00, 100.00, 0.00, 0.08, 0.50, 0.25, 10.0, 0.50, 9.00, 1e-2),  # Haug 8.85
    # gamma = 0.50, strike = 110
    (_CALL, 110.00, 100.00, 0.00, 0.08, 0.10, 0.25, 1.0, 0.50, 0.53, 1e-2),
    (_CALL, 110.00, 100.00, 0.00, 0.08, 0.25, 0.25, 1.0, 0.50, 1.93, 1e-2),
    (_CALL, 110.00, 100.00, 0.00, 0.08, 0.50, 0.25, 1.0, 0.50, 4.42, 1e-2),
    (_CALL, 110.00, 100.00, 0.00, 0.08, 0.10, 0.25, 5.0, 0.50, 0.58, 1e-2),
    (_CALL, 110.00, 100.00, 0.00, 0.08, 0.25, 0.25, 5.0, 0.50, 2.11, 1e-2),
    (_CALL, 110.00, 100.00, 0.00, 0.08, 0.50, 0.25, 5.0, 0.50, 4.67, 1e-2),
    (_CALL, 110.00, 100.00, 0.00, 0.08, 0.10, 0.25, 10.0, 0.50, 0.57, 1e-2),
    (_CALL, 110.00, 100.00, 0.00, 0.08, 0.25, 0.25, 10.0, 0.50, 2.14, 1e-2),
    (_CALL, 110.00, 100.00, 0.00, 0.08, 0.50, 0.25, 10.0, 0.50, 4.71, 1e-2),  # Haug 4.62
    # gamma = 0.50, strike = 120
    (_CALL, 120.00, 100.00, 0.00, 0.08, 0.10, 0.25, 1.0, 0.50, 0.19, 1e-2),
    (_CALL, 120.00, 100.00, 0.00, 0.08, 0.25, 0.25, 1.0, 0.50, 0.71, 1e-2),
    (_CALL, 120.00, 100.00, 0.00, 0.08, 0.50, 0.25, 1.0, 0.50, 2.15, 1e-2),
    (_CALL, 120.00, 100.00, 0.00, 0.08, 0.10, 0.25, 5.0, 0.50, 0.10, 1e-2),
    (_CALL, 120.00, 100.00, 0.00, 0.08, 0.25, 0.25, 5.0, 0.50, 0.66, 1e-2),
    (_CALL, 120.00, 100.00, 0.00, 0.08, 0.50, 0.25, 5.0, 0.50, 2.23, 1e-2),
    (_CALL, 120.00, 100.00, 0.00, 0.08, 0.10, 0.25, 10.0, 0.50, 0.07, 1e-2),
    (_CALL, 120.00, 100.00, 0.00, 0.08, 0.25, 0.25, 10.0, 0.50, 0.64, 1e-2),
    (_CALL, 120.00, 100.00, 0.00, 0.08, 0.50, 0.25, 10.0, 0.50, 2.24, 1e-2),  # Haug 2.19
    # gamma = 0.75, strike = 80
    (_CALL, 80.00, 100.00, 0.00, 0.08, 0.10, 0.25, 1.0, 0.75, 20.79, 1e-2),
    (_CALL, 80.00, 100.00, 0.00, 0.08, 0.25, 0.25, 1.0, 0.75, 21.96, 1e-2),
    (_CALL, 80.00, 100.00, 0.00, 0.08, 0.50, 0.25, 1.0, 0.75, 23.86, 1e-2),
    (_CALL, 80.00, 100.00, 0.00, 0.08, 0.10, 0.25, 5.0, 0.75, 20.68, 1e-2),
    (_CALL, 80.00, 100.00, 0.00, 0.08, 0.25, 0.25, 5.0, 0.75, 21.78, 1e-2),
    (_CALL, 80.00, 100.00, 0.00, 0.08, 0.50, 0.25, 5.0, 0.75, 23.67, 1e-2),
    (_CALL, 80.00, 100.00, 0.00, 0.08, 0.10, 0.25, 10.0, 0.75, 20.66, 1e-2),
    (_CALL, 80.00, 100.00, 0.00, 0.08, 0.25, 0.25, 10.0, 0.75, 21.74, 1e-2),
    (_CALL, 80.00, 100.00, 0.00, 0.08, 0.50, 0.25, 10.0, 0.75, 23.64, 1e-2),  # Haug 23.30
    # gamma = 0.75, strike = 90
    (_CALL, 90.00, 100.00, 0.00, 0.08, 0.10, 0.25, 1.0, 0.75, 11.11, 1e-2),
    (_CALL, 90.00, 100.00, 0.00, 0.08, 0.25, 0.25, 1.0, 0.75, 12.75, 1e-2),
    (_CALL, 90.00, 100.00, 0.00, 0.08, 0.50, 0.25, 1.0, 0.75, 15.30, 1e-2),
    (_CALL, 90.00, 100.00, 0.00, 0.08, 0.10, 0.25, 5.0, 0.75, 11.09, 1e-2),
    (_CALL, 90.00, 100.00, 0.00, 0.08, 0.25, 0.25, 5.0, 0.75, 12.78, 1e-2),
    (_CALL, 90.00, 100.00, 0.00, 0.08, 0.50, 0.25, 5.0, 0.75, 15.39, 1e-2),
    (_CALL, 90.00, 100.00, 0.00, 0.08, 0.10, 0.25, 10.0, 0.75, 11.04, 1e-2),
    (_CALL, 90.00, 100.00, 0.00, 0.08, 0.25, 0.25, 10.0, 0.75, 12.76, 1e-2),
    (_CALL, 90.00, 100.00, 0.00, 0.08, 0.50, 0.25, 10.0, 0.75, 15.40, 1e-2),  # Haug 15.17
    # gamma = 0.75, strike = 100
    (_CALL, 100.00, 100.00, 0.00, 0.08, 0.10, 0.25, 1.0, 0.75, 2.70, 1e-2),
    (_CALL, 100.00, 100.00, 0.00, 0.08, 0.25, 0.25, 1.0, 0.75, 5.08, 1e-2),
    (_CALL, 100.00, 100.00, 0.00, 0.08, 0.50, 0.25, 1.0, 0.75, 8.24, 1e-2),
    (_CALL, 100.00, 100.00, 0.00, 0.08, 0.10, 0.25, 5.0, 0.75, 3.16, 1e-2),
    (_CALL, 100.00, 100.00, 0.00, 0.08, 0.25, 0.25, 5.0, 0.75, 5.71, 1e-2),
    (_CALL, 100.00, 100.00, 0.00, 0.08, 0.50, 0.25, 5.0, 0.75, 8.85, 1e-2),
    (_CALL, 100.00, 100.00, 0.00, 0.08, 0.10, 0.25, 10.0, 0.75, 3.33, 1e-2),
    (_CALL, 100.00, 100.00, 0.00, 0.08, 0.25, 0.25, 10.0, 0.75, 5.85, 1e-2),
    (_CALL, 100.00, 100.00, 0.00, 0.08, 0.50, 0.25, 10.0, 0.75, 8.95, 1e-2),  # Haug 8.79
    # gamma = 0.75, strike = 110
    (_CALL, 110.00, 100.00, 0.00, 0.08, 0.10, 0.25, 1.0, 0.75, 0.54, 1e-2),
    (_CALL, 110.00, 100.00, 0.00, 0.08, 0.25, 0.25, 1.0, 0.75, 1.69, 1e-2),
    (_CALL, 110.00, 100.00, 0.00, 0.08, 0.50, 0.25, 1.0, 0.75, 3.99, 1e-2),
    (_CALL, 110.00, 100.00, 0.00, 0.08, 0.10, 0.25, 5.0, 0.75, 0.62, 1e-2),
    (_CALL, 110.00, 100.00, 0.00, 0.08, 0.25, 0.25, 5.0, 0.75, 2.05, 1e-2),
    (_CALL, 110.00, 100.00, 0.00, 0.08, 0.50, 0.25, 5.0, 0.75, 4.57, 1e-2),
    (_CALL, 110.00, 100.00, 0.00, 0.08, 0.10, 0.25, 10.0, 0.75, 0.60, 1e-2),
    (_CALL, 110.00, 100.00, 0.00, 0.08, 0.25, 0.25, 10.0, 0.75, 2.11, 1e-2),
    (_CALL, 110.00, 100.00, 0.00, 0.08, 0.50, 0.25, 10.0, 0.75, 4.66, 1e-2),  # Haug 4.56
    # gamma = 0.75, strike = 120
    (_CALL, 120.00, 100.00, 0.00, 0.08, 0.10, 0.25, 1.0, 0.75, 0.29, 1e-2),
    (_CALL, 120.00, 100.00, 0.00, 0.08, 0.25, 0.25, 1.0, 0.75, 0.84, 1e-2),
    (_CALL, 120.00, 100.00, 0.00, 0.08, 0.50, 0.25, 1.0, 0.75, 2.09, 1e-2),
    (_CALL, 120.00, 100.00, 0.00, 0.08, 0.10, 0.25, 5.0, 0.75, 0.15, 1e-2),
    (_CALL, 120.00, 100.00, 0.00, 0.08, 0.25, 0.25, 5.0, 0.75, 0.71, 1e-2),
    (_CALL, 120.00, 100.00, 0.00, 0.08, 0.50, 0.25, 5.0, 0.75, 2.21, 1e-2),
    (_CALL, 120.00, 100.00, 0.00, 0.08, 0.10, 0.25, 10.0, 0.75, 0.11, 1e-2),
    (_CALL, 120.00, 100.00, 0.00, 0.08, 0.25, 0.25, 10.0, 0.75, 0.67, 1e-2),
    (_CALL, 120.00, 100.00, 0.00, 0.08, 0.50, 0.25, 10.0, 0.75, 2.23, 1e-2),  # Haug 2.17
]


def test_merton76() -> None:
    today = ObservableSettings().evaluation_date_or_today()
    market = _Market(today)
    engine = JumpDiffusionEngine(market.process)
    failures: list[str] = []
    for option_type, strike, s, q, r, t, v, intensity, gamma, expected, tolerance in _HAUG_VALUES:
        market.spot.set_value(s)
        market.q.set_value(q)
        market.r.set_value(r)
        market.jump_intensity.set_value(intensity)
        # delta in Haug's notation
        jump_vol = v * math.sqrt(gamma / intensity)
        market.jump_vol.set_value(jump_vol)
        # z in Haug's notation
        diffusion_vol = v * math.sqrt(1.0 - gamma)
        market.vol.set_value(diffusion_vol)
        # Haug is assuming zero mean jump
        market.mean_log_jump.set_value(math.log(1.0 + 0.0) - 0.5 * jump_vol * jump_vol)
        assert abs(math.sqrt(intensity * jump_vol * jump_vol + diffusion_vol * diffusion_vol) - v) < 1e-13

        option = EuropeanOption(
            PlainVanillaPayoff(option_type, strike), EuropeanExercise(today + time_to_days(t))
        )
        option.set_pricing_engine(engine)
        calculated = option.npv()
        if not abs(calculated - expected) <= tolerance:
            failures.append(
                f"{option_type.name} {strike} after {t}, {market}: {calculated}, expected {expected}"
            )
    assert failures == []


def test_greeks() -> None:
    tolerance = {
        "delta": 1.0e-4,
        "gamma": 1.0e-4,
        "theta": 1.1e-4,
        "rho": 1.0e-4,
        "dividend_rho": 1.0e-4,
        "vega": 1.0e-4,
    }
    settings = ObservableSettings()
    today = settings.evaluation_date_or_today()
    settings.evaluation_date = today
    day_counter = Actual360()
    market = _Market()
    # The greeks are very sensitive to the convergence level.
    engine = JumpDiffusionEngine(market.process, 1e-08)
    # With a shorter maturity, i.e. 1 year, the values of the finite differences for theta might be too close to the
    # jump steps.
    exercise = EuropeanExercise(today + time_to_days(5.0))
    failures: list[str] = []

    def bumped(option: EuropeanOption, quote: SimpleQuote, h: float) -> float:
        value = quote.value()
        quote.set_value(value + h)
        up = option.npv()
        quote.set_value(value - h)
        down = option.npv()
        quote.set_value(value)
        return (up - down) / (2 * h)

    for option_type, strike, intensity, mean_log_jump, jump_vol in itertools.product(
        (_PUT, _CALL), (50.0, 100.0, 150.0), (1.0, 5.0), (-0.20, 0.0, 0.20), (0.01, 0.25)
    ):
        market.jump_intensity.set_value(intensity)
        market.mean_log_jump.set_value(mean_log_jump)
        market.jump_vol.set_value(jump_vol)
        option = EuropeanOption(PlainVanillaPayoff(option_type, strike), exercise)
        option.set_pricing_engine(engine)
        for q, r in itertools.product((-0.05, 0.0, 0.05), (0.0, 0.01, 0.2)):
            u, v = 100.0, 0.11
            market.spot.set_value(u)
            market.q.set_value(q)
            market.r.set_value(r)
            market.vol.set_value(v)
            value = option.npv()
            calculated = {
                "delta": option.delta(),
                "gamma": option.gamma(),
                "theta": option.theta(),
                "rho": option.rho(),
                "dividend_rho": option.dividend_rho(),
                "vega": option.vega(),
            }
            if not value > u * 1.0e-5:
                continue
            du = u * 1.0e-5
            market.spot.set_value(u + du)
            value_p, delta_p = option.npv(), option.delta()
            market.spot.set_value(u - du)
            value_m, delta_m = option.npv(), option.delta()
            market.spot.set_value(u)
            expected = {
                "delta": (value_p - value_m) / (2 * du),
                "gamma": (delta_p - delta_m) / (2 * du),
                "rho": bumped(option, market.r, 1.0e-5),
                "dividend_rho": bumped(option, market.q, 1.0e-5),
                "vega": bumped(option, market.vol, v * 1.0e-4),
            }
            dt = day_counter.year_fraction(today - 1, today + 1)
            settings.evaluation_date = today - 1
            value_m = option.npv()
            settings.evaluation_date = today + 1
            value_p = option.npv()
            settings.evaluation_date = today
            expected["theta"] = (value_p - value_m) / dt
            failures += [
                f"{greek} of {option_type.name} {strike}, {market}: {calculated[greek]}, expected {expected[greek]}"
                for greek, limit in tolerance.items()
                if not abs(expected[greek] - calculated[greek]) <= limit
            ]
    assert failures == []
