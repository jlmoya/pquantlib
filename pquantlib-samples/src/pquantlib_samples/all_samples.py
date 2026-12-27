"""The names of the samples: modules of this package whose ``run()`` calculates something and prints it."""

from __future__ import annotations

from typing import Final

#: Examples of C++. They print what C++ prints, and the tests compare it.
CPP_EXAMPLES: Final[tuple[str, ...]] = (
    "asian_options",
    "basket_losses",
    "bermudan_swaption",
    "bonds",
    "callable_bonds",
    "cds",
    "convertible_bonds",
    "cvairs",
    "discrete_hedging",
    "equity_options",
    "fitted_bond_curve",
    "fra",
    "gaussian1d_models",
    "global_optimizer",
    "latent_models",
    "market_models",
    "multicurve_bootstrapping",
    "multidim_integrals",
    "replication",
    "repo",
)

#: Samples of JQuantLib that C++ does not have.
JAVA_SAMPLES: Final[tuple[str, ...]] = (
    "calendars",
    "cox_ross_with_hull_white",
    "dates",
    "joint_settlement",
    "processes",
    "sobol_chart_sample",
    "stepwise_yields",
    "stub_coupons",
    "swap",
    "volatility_term_structures",
    "yield_curve_term_structures",
)

__all__ = ["CPP_EXAMPLES", "JAVA_SAMPLES"]
