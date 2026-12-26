"""The SVI smile.

# C++ parity: test-suite/svivolatility.cpp (v1.44.1).
"""

from __future__ import annotations

import math

from pquantlib.experimental.volatility.svi_smile_section import SviSmileSection
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit


def test_svi_smile_section() -> None:
    today = ObservableSettings().evaluation_date_or_today()
    forward = 123.45
    a, b, sigma, rho, m = -0.0666, 0.229, 0.337, 0.439, 0.193
    parameters = [a, b, sigma, rho, m]
    # At the log-moneyness m the variance is a + b sigma.
    strike = forward * math.exp(m)
    expected = a + b * sigma

    from_time = SviSmileSection(exercise_time=11.0 / 365, forward=forward, svi_params=parameters)
    assert from_time.atm_level() == forward
    assert abs(from_time.variance(strike) - expected) <= 1e-12 * expected

    date = today + Period(11, TimeUnit.Days)
    from_date = SviSmileSection(exercise_date=date, forward=forward, svi_params=parameters)
    assert from_date.atm_level() == forward
    assert abs(from_date.variance(strike) - expected) <= 1e-12 * expected
