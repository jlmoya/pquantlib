"""The no-arbitrage SABR model.

# C++ parity: test-suite/noarbsabr.cpp (v1.44.1).
"""

from __future__ import annotations

import pytest

from pquantlib.experimental.volatility.no_arb_sabr import NSIM, D0Interpolator
from pquantlib.experimental.volatility.no_arb_sabr_smile_section import NoArbSabrSmileSection
from pquantlib.termstructures.volatility.sabr_smile_section import SabrSmileSection

# sigmaI, beta, rho, nu, tau, absorptions
_ABSORPTIONS: list[tuple[float, float, float, float, float, int]] = [
    (1, 0.01, 0.75, 0.1, 0.25, 60342),  # upper left corner
    (0.8, 0.01, 0.75, 0.1, 0.25, 12148),
    (0.05, 0.01, 0.75, 0.1, 0.25, 0),
    (1, 0.01, 0.75, 0.1, 10.0, 1890509),
    (0.8, 0.01, 0.75, 0.1, 10.0, 1740233),
    (0.05, 0.01, 0.75, 0.1, 10.0, 0),
    (1, 0.01, 0.75, 0.1, 30.0, 2174176),
    (0.8, 0.01, 0.75, 0.1, 30.0, 2090672),
    (0.05, 0.01, 0.75, 0.1, 30.0, 31),
    (0.35, 0.10, -0.75, 0.1, 0.25, 0),
    (0.35, 0.10, -0.75, 0.1, 14.75, 1087841),
    (0.35, 0.10, -0.75, 0.1, 30.0, 1406569),
    (0.24, 0.90, 0.50, 0.8, 1.25, 27),
    (0.24, 0.90, 0.50, 0.8, 25.75, 167541),
    (0.05, 0.90, -0.75, 0.8, 2.0, 17),
    (0.05, 0.90, -0.75, 0.8, 30.0, 42100),  # lower right corner
]


@pytest.mark.parametrize(("sigma_i", "beta", "rho", "nu", "tau", "absorptions"), _ABSORPTIONS)
def test_absorption_matrix(
    sigma_i: float, beta: float, rho: float, nu: float, tau: float, absorptions: int
) -> None:
    forward = 0.03  # does not matter in the end
    alpha = sigma_i / forward ** (beta - 1.0)
    d = D0Interpolator(forward, tau, alpha, beta, nu, rho)
    assert abs(d() * NSIM - absorptions) <= 0.1


def test_consistency_with_hagan() -> None:
    # parameters taken from Doust's paper, figure 3
    tau = 1.0
    alpha, beta, nu, rho = 0.026, 0.5, 0.4, -0.1
    f = 0.0488
    sabr = SabrSmileSection(exercise_time=tau, forward=f, sabr_params=(alpha, beta, nu, rho))
    no_arb = NoArbSabrSmileSection(exercise_time=tau, forward=f, sabr_params=(alpha, beta, nu, rho))

    failed: list[str] = []
    absorbed = no_arb.model().absorption_probability()
    if not 0.0 <= absorbed <= 1e-10:
        failed.append(f"absorption probability should be close to zero, but is {absorbed}")

    strike = 0.0001
    while strike < 0.15:
        for what, hagan, model, tolerance in (
            ("price", sabr.option_price(strike), no_arb.option_price(strike), 1e-5),
            ("digital", sabr.digital_option_price(strike), no_arb.digital_option_price(strike), 1e-3),
            ("density", sabr.density(strike), no_arb.density(strike), 1e-0),
        ):
            if not abs(hagan - model) <= tolerance:
                failed.append(f"{what} at strike {strike}: Hagan {hagan}, no-arbitrage {model}")
        strike += 0.0001
    assert not failed, "\n".join(failed)
