"""American options with the Longstaff-Schwartz Monte Carlo engine.

# C++ parity: test-suite/mclongstaffschwartzengine.cpp (v1.44.1).
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exercise import AmericanExercise
from pquantlib.instruments.one_asset_option import OneAssetOptionResults
from pquantlib.instruments.vanilla_option import VanillaOption
from pquantlib.math.array import Array
from pquantlib.methods.montecarlo.early_exercise_path_pricer import EarlyExercisePathPricer
from pquantlib.methods.montecarlo.longstaff_schwartz_path_pricer import LongstaffSchwartzPathPricer
from pquantlib.methods.montecarlo.lsm_basis_system import LsmBasisSystem, PolynomialType
from pquantlib.methods.montecarlo.multi_path import MultiPath
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.payoffs import OptionType, Payoff, PlainVanillaPayoff
from pquantlib.pricingengines.mc_longstaff_schwartz_engine import MCLongstaffSchwartzEngine
from pquantlib.pricingengines.vanilla.fd_black_scholes_vanilla_engine import FdBlackScholesVanillaEngine
from pquantlib.pricingengines.vanilla.mc_american_engine import MakeMCAmericanEngine
from pquantlib.processes.generalized_black_scholes_process import GeneralizedBlackScholesProcess
from pquantlib.processes.stochastic_process_array import StochasticProcessArray
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.time.date import Date
from pquantlib.time.month import Month

from ..utilities import flat_vol


class _AmericanMaxPathPricer(EarlyExercisePathPricer[MultiPath, Array]):
    """The payoff on the highest of the assets."""

    def __init__(self, payoff: Payoff) -> None:
        self._payoff = payoff

    def state(self, path: MultiPath, t: int) -> Array:
        return np.array([asset[t] for asset in path], dtype=np.float64)

    def __call__(self, path: MultiPath, t: int) -> float:
        return self._payoff(max(self.state(path, t).tolist()))

    def basis_system(self) -> list[Callable[[Array], float]]:
        return LsmBasisSystem.multi_path_basis_system(2, 2, PolynomialType.Monomial)


class _MCAmericanMaxEngine(MCLongstaffSchwartzEngine[MultiPath, Array, OneAssetOptionResults]):
    """C++ ``MCAmericanMaxEngine<PseudoRandom>``."""

    def __init__(
        self,
        processes: StochasticProcessArray,
        time_steps: int,
        samples: int,
        seed: int,
        calibration_samples: int,
    ) -> None:
        super().__init__(
            processes,
            OneAssetOptionResults(),
            time_steps=time_steps,
            antithetic_variate=True,
            required_samples=samples,
            seed=seed,
            calibration_samples=calibration_samples,
            multi_variate=True,
        )
        self._processes = processes

    def lsm_path_pricer(self) -> LongstaffSchwartzPathPricer[MultiPath, Array]:
        process = self._processes.process(0)
        payoff = self._arguments.payoff
        assert isinstance(process, GeneralizedBlackScholesProcess)
        assert payoff is not None
        return LongstaffSchwartzPathPricer(
            self.time_grid(), _AmericanMaxPathPricer(payoff), process.risk_free_rate()
        )


def test_american_option() -> None:
    underlying = 36.0
    settlement = Date.from_ymd(17, Month.May, 1998)
    ObservableSettings().evaluation_date = Date.from_ymd(15, Month.May, 1998)
    exercise = AmericanExercise(settlement, Date.from_ymd(17, Month.May, 1999))
    risk_free = FlatForward(settlement, 0.06, Actual365Fixed())
    dividends = FlatForward(settlement, 0.00, Actual365Fixed())

    # from a third-party product with a Cox-Rubinstein binomial tree
    expected_exercise_probabilities = (
        (0.48013, 0.51678, 0.54598),
        (0.75549, 0.67569, 0.65562),
    )
    failures: list[str] = []
    for i, row in enumerate(expected_exercise_probabilities):
        for j, expected_probability in enumerate(row):
            process = GeneralizedBlackScholesProcess(
                x0=SimpleQuote(underlying),
                dividend_ts=dividends,
                risk_free_ts=risk_free,
                black_vol_ts=flat_vol(0.20 + 0.1 * j, Actual365Fixed(), settlement),
            )
            option = VanillaOption(PlainVanillaPayoff(OptionType.Put, underlying + 4 * i), exercise)
            # C++ multiplies the index of the polynomial by zero, so it is always the first one
            option.set_pricing_engine(
                MakeMCAmericanEngine(process)
                .with_steps(75)
                .with_antithetic_variate()
                .with_absolute_tolerance(0.02)
                .with_seed(42)
                .with_polynomial_order(3)
                .with_basis_system(PolynomialType.Monomial)
                .engine()
            )
            calculated = option.npv()
            error_estimate = option.error_estimate()
            probability = option.result("exerciseProbability")

            option.set_pricing_engine(FdBlackScholesVanillaEngine(process, 401, 200))
            expected = option.npv()
            if not abs(calculated - expected) <= 2.34 * error_estimate:
                failures.append(f"{i}, {j}: {calculated} +/- {error_estimate} instead of {expected}")
            if not abs(probability - expected_probability) <= 0.015:
                failures.append(
                    f"{i}, {j}: exercise probability {probability} instead of {expected_probability}"
                )
    assert not failures, "\n".join(failures)


def test_american_max_option() -> None:
    """With the values of P. Glasserman, "Monte Carlo Methods in Financial Engineering" (Springer 2004), p. 462."""
    settlement = Date.from_ymd(17, Month.May, 1998)
    ObservableSettings().evaluation_date = Date.from_ymd(15, Month.May, 1998)
    underlying = SimpleQuote(0.0)
    process = GeneralizedBlackScholesProcess(
        x0=underlying,
        dividend_ts=FlatForward(settlement, 0.10, Actual365Fixed()),
        risk_free_ts=FlatForward(settlement, 0.05, Actual365Fixed()),
        black_vol_ts=flat_vol(0.20, Actual365Fixed(), settlement),
    )
    processes = StochasticProcessArray([process, process], np.identity(2))
    option = VanillaOption(
        PlainVanillaPayoff(OptionType.Call, 100.0),
        AmericanExercise(settlement, Date.from_ymd(16, Month.May, 2001)),
    )
    option.set_pricing_engine(
        _MCAmericanMaxEngine(processes, time_steps=25, samples=4096, seed=42, calibration_samples=1024)
    )

    failures: list[str] = []
    for i, expected in enumerate((8.08, 13.90, 21.34)):
        underlying.set_value(90.0 + i * 10.0)
        calculated = option.npv()
        error_estimate = option.error_estimate()
        if not abs(calculated - expected) <= 2.34 * error_estimate:
            failures.append(f"{underlying.value()}: {calculated} +/- {error_estimate} instead of {expected}")
    assert not failures, "\n".join(failures)
