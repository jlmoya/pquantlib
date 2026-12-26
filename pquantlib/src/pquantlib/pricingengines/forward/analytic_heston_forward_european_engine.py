"""AnalyticHestonForwardEuropeanEngine — forward-starting European options under Heston.

# C++ parity: ql/experimental/forward/analytichestonforwardeuropeanengine.{hpp,cpp} (v1.43).

Implements S. Kruse (2003), "On the Pricing of Forward Starting Options under Stochastic Volatility". The strike is
fixed at the reset date, so the two probabilities of the Heston formula are averaged over the variance at that date. Its
density is the ``propagator`` (eq. 18). Both integrals use 128 Gauss-Legendre points.

For small ``kappa`` the density is singular at zero, and the price of C++ is wrong there (it may even be negative). For
a reset within days the density is zero times infinity at large variances, and the price is NaN.
"""

from __future__ import annotations

import cmath
import math
from collections.abc import Callable
from typing import Final

from pquantlib import qassert
from pquantlib.exceptions import LibraryException
from pquantlib.exercise import Exercise
from pquantlib.instruments.forward_vanilla_option import ForwardOptionArguments
from pquantlib.instruments.one_asset_option import OneAssetOptionResults
from pquantlib.math import complex_functions, ieee
from pquantlib.math.ieee import divide, power
from pquantlib.math.integrals.gaussian_quadrature import GaussLegendreIntegration
from pquantlib.math.modified_bessel import modified_bessel_i
from pquantlib.models.equity.heston_model import HestonModel
from pquantlib.payoffs import OptionType, PlainVanillaPayoff
from pquantlib.pricingengines.generic_engine import GenericEngine
from pquantlib.pricingengines.vanilla.analytic_heston_engine import AnalyticHestonEngine
from pquantlib.processes.heston_process import HestonProcess
from pquantlib.quotes.quote import Quote
from pquantlib.quotes.simple_quote import SimpleQuote

_I: Final[complex] = complex(0.0, 1.0)


def _p12_integrand(
    engine: AnalyticHestonEngine, log_k: float, tenor: float, p1: bool, phi_right_limit: float
) -> Callable[[float], float]:
    """# C++ parity: ``P12Integrand`` (cpp:28-61). The two differ only by the shift of the argument."""
    adj = complex(0.0, -1.0) if p1 else complex(0.0, 0.0)

    def integrand(phi: float) -> float:
        phi_dash = (0.5 + 1e-8 + 0.5 * phi) * phi_right_limit
        return (
            0.5
            * phi_right_limit
            * (
                complex_functions.divide(cmath.exp(-phi_dash * log_k * _I), phi_dash * _I)
                * engine.ch_f(phi_dash + adj, tenor)
            ).real
        )

    return integrand


class AnalyticHestonForwardEuropeanEngine(
    GenericEngine[ForwardOptionArguments, OneAssetOptionResults]
):
    """Kruse's engine for forward-starting European options under Heston.

    # C++ parity: ``AnalyticHestonForwardEuropeanEngine``.

    Args:
        process: the Heston process; its volatility of the variance must exceed 0.1.
        integration_order: the order of the engines that ``forward_ch_f`` returns. The prices do not depend on it.
    """

    def __init__(self, process: HestonProcess, integration_order: int = 144) -> None:
        super().__init__(ForwardOptionArguments(), OneAssetOptionResults())
        self._process: HestonProcess = process
        self._integration_order: int = integration_order
        self._outer_integrator: GaussLegendreIntegration = GaussLegendreIntegration(128)
        process.register_with(self)

        self._v0: float = process.v0
        self._rho: float = process.rho
        self._kappa: float = process.kappa
        self._theta: float = process.theta
        self._sigma: float = process.sigma
        self._s0: Quote = process.s0()

        # C++ joins the parts of this message without spaces
        qassert.require(
            self._sigma > 0.1,
            "Very low values (<~10%) for Heston Vol-of-Vol cause numerical issues"
            "in this implementation of the propagator function, try using"
            "MCForwardEuropeanHestonEngine Monte-Carlo engine instead",
        )

        self._risk_free_rate = process.risk_free_rate()
        self._dividend_yield = process.dividend_yield()

        self._kappa_hat: float = self._kappa - self._rho * self._sigma
        self._theta_hat: float = divide(self._kappa * self._theta, self._kappa_hat)
        self._r: float = 4 * self._kappa_hat * self._theta_hat / (self._sigma * self._sigma)

    def propagator(self, reset_time: float, var_reset: float) -> float:
        """The density of the variance at ``reset_time`` (eq. 18).

        # C++ parity: ``AnalyticHestonForwardEuropeanEngine::propagator`` (cpp:252-268).
        """
        decay = ieee.exp(-self._kappa_hat * reset_time)
        b = divide(4 * self._kappa_hat, self._sigma * self._sigma * (1 - decay))
        lam = b * decay * self._v0

        term1 = ieee.exp(-0.5 * (b * var_reset + lam)) * b / 2
        term2 = power(divide(b * var_reset, lam), 0.5 * (self._r / 2 - 1))
        term3 = modified_bessel_i(self._r / 2 - 1, ieee.sqrt(lam * b * var_reset))
        return term1 * term2 * term3

    def forward_ch_f(self, spot_reset: Quote, var_reset: float) -> AnalyticHestonEngine:
        """An engine whose ``ch_f`` starts at the variance ``var_reset``.

        # C++ parity: ``AnalyticHestonForwardEuropeanEngine::forwardChF`` (cpp:270-288).
        """
        process = HestonProcess(
            risk_free_rate=self._risk_free_rate,
            dividend_yield=self._dividend_yield,
            s0=spot_reset,
            v0=var_reset,
            kappa=self._kappa,
            theta=self._theta,
            sigma=self._sigma,
            rho=self._rho,
        )
        return AnalyticHestonEngine(HestonModel(process), self._integration_order)

    def _calculate_p1_p2_hat(
        self,
        tenor: float,
        reset_time: float,
        moneyness: float,
        ratio: float,
        phi_right_limit: float,
        nu_right_limit: float,
    ) -> tuple[float, float]:
        """# C++ parity: ``calculateP1P2Hat`` (cpp:222-250)."""
        unit_quote = SimpleQuote(1.0)
        inner_integrator = GaussLegendreIntegration(128)
        # the strike fixes to the spot, but it is compared with the forward at expiry
        log_moneyness = ieee.log(moneyness * ratio)

        def integral(p1: bool) -> float:
            def integrand(nu: float) -> float:
                """# C++ parity: ``P12HatIntegrand`` (cpp:64-108)."""
                nu_dash = nu_right_limit * (0.5 * nu + 0.5 + 1e-8)
                engine = self.forward_ch_f(unit_quote, nu_dash)
                p1_integral = inner_integrator(
                    _p12_integrand(engine, log_moneyness, tenor, p1, phi_right_limit)
                )
                return self.propagator(reset_time, nu_dash) * (0.5 + p1_integral / math.pi)

            return 0.5 * nu_right_limit * self._outer_integrator(integrand)

        return integral(True), integral(False)

    def _calculate_p1_p2(
        self, tenor: float, st: Quote, k: float, ratio: float, phi_right_limit: float
    ) -> tuple[float, float]:
        """# C++ parity: ``calculateP1P2`` (cpp:291-313)."""
        engine = self.forward_ch_f(st, self._v0)
        log_k = ieee.log(k * ratio / st.value())
        integrator = GaussLegendreIntegration(128)
        p1 = integrator(_p12_integrand(engine, log_k, tenor, True, phi_right_limit))
        p2 = integrator(_p12_integrand(engine, log_k, tenor, False, phi_right_limit))
        return 0.5 + p1 / math.pi, 0.5 + p2 / math.pi

    def calculate(self) -> None:
        """# C++ parity: ``AnalyticHestonForwardEuropeanEngine::calculate`` (cpp:141-219)."""
        args = self._arguments
        results = self._results
        assert args.exercise is not None
        qassert.require(
            args.exercise.type() == Exercise.Type.European, "not an European option"
        )
        payoff = args.payoff
        qassert.require(isinstance(payoff, PlainVanillaPayoff), "non plain vanilla payoff given")
        assert isinstance(payoff, PlainVanillaPayoff)
        assert args.reset_date is not None
        assert args.moneyness is not None

        reset_time = self._process.time(args.reset_date)
        expiry_time = self._process.time(args.exercise.last_date())
        tenor = expiry_time - reset_time
        moneyness = args.moneyness

        # the strike scales with the forward at the reset date, not with the spot
        expiry_dcf = self._risk_free_rate.discount(expiry_time)
        reset_dcf = self._risk_free_rate.discount(reset_time)
        expiry_dividend_discount = self._dividend_yield.discount(expiry_time)
        reset_dividend_discount = self._dividend_yield.discount(reset_time)
        expiry_ratio = expiry_dcf / expiry_dividend_discount
        reset_ratio = reset_dcf / reset_dividend_discount

        qassert.require(reset_time >= 0.0, "Reset Date cannot be in the past")
        qassert.require(expiry_time >= 0.0, "Expiry Date cannot be in the past")

        phi_right_limit = 100.0
        nu_right_limit = max(
            2.0,
            10.0
            * (1 + max(0.0, self._rho))
            * self._sigma
            * ieee.sqrt(reset_time * max(self._v0, self._theta)),
        )

        s0 = self._s0.value()
        if reset_time <= 1e-3:
            p1_hat, p2_hat = self._calculate_p1_p2(
                tenor, SimpleQuote(s0), moneyness * s0, expiry_ratio, phi_right_limit
            )
        else:
            p1_hat, p2_hat = self._calculate_p1_p2_hat(
                tenor,
                reset_time,
                moneyness,
                expiry_ratio / reset_ratio,
                phi_right_limit,
                nu_right_limit,
            )

        fwd = s0 / expiry_ratio
        if payoff.option_type() == OptionType.Call:
            value = expiry_dcf * (fwd * p1_hat - moneyness * s0 * p2_hat / reset_ratio)
        elif payoff.option_type() == OptionType.Put:
            value = expiry_dcf * (
                moneyness * s0 * (1 - p2_hat) / reset_ratio - fwd * (1 - p1_hat)
            )
        else:
            qassert.fail("unknown option type")
            raise LibraryException("unknown option type")

        results.value = value
        results.additional_results.update(
            {
                "dcf": expiry_dcf,
                "qf": expiry_dividend_discount,
                "expiryRatio": expiry_ratio,
                "resetRatio": reset_ratio,
                "moneyness": moneyness,
                "s0": s0,
                "fwd": fwd,
                "resetTime": reset_time,
                "expiryTime": expiry_time,
                "P1Hat": p1_hat,
                "P2Hat": p2_hat,
                "phiRightLimit": phi_right_limit,
                "nuRightLimit": nu_right_limit,
            }
        )


__all__ = ["AnalyticHestonForwardEuropeanEngine"]
