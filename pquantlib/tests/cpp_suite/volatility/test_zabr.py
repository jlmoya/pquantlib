"""The ZABR smile with gamma one against SABR.

# C++ parity: test-suite/zabr.cpp (v1.44.1).
"""

from __future__ import annotations

from pquantlib.math.interpolations.zabr_formula import ZabrEvaluation
from pquantlib.termstructures.volatility.sabr_smile_section import SabrSmileSection
from pquantlib.termstructures.volatility.zabr_smile_section import ZabrSmileSection


def test_consistency() -> None:
    tol = 1e-4
    alpha, beta, nu, rho = 0.08, 0.70, 0.20, -0.30
    tau = 5.0
    forward = 0.03
    sabr = SabrSmileSection(exercise_time=tau, forward=forward, sabr_params=(alpha, beta, nu, rho))

    def zabr(evaluation: ZabrEvaluation, fd_refinement: int = 5) -> ZabrSmileSection:
        return ZabrSmileSection(
            exercise_time=tau,
            forward=forward,
            zabr_params=(alpha, beta, nu, rho, 1.0),
            evaluation=evaluation,
            fd_refinement=fd_refinement,
        )

    smiles = {
        "short maturity lognormal expansion": zabr(ZabrEvaluation.ShortMaturityLognormal),
        "short maturity normal expansion": zabr(ZabrEvaluation.ShortMaturityNormal),
        "local volatility": zabr(ZabrEvaluation.LocalVolatility),
        # with fewer intermediate points than recommended, for speed
        "full finite difference": zabr(ZabrEvaluation.FullFd, 2),
    }

    failed: list[str] = []
    k = 0.0001
    while k <= 0.70:
        c0 = sabr.option_price(k)
        for name, smile in smiles.items():
            z = smile.option_price(k)
            if not abs(z - c0) <= tol:
                failed.append(f"{name} at {k}: price {z}, {z - c0} from that of Hagan et al. (2002)")
        k += 0.0001
    assert not failed, "\n".join(failed)
