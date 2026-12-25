"""The market of the probes for the engines around the Heston model."""

from __future__ import annotations

from typing import Final

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.models.model import CalibratedModel
from pquantlib.processes.bates_process import BatesProcess
from pquantlib.processes.heston_process import HestonProcess
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.time.date import Date
from pquantlib.time.month import Month

TODAY: Final[Date] = Date.from_ymd(15, Month.January, 2026)


def flat(rate: float) -> FlatForward:
    return FlatForward.from_rate(
        reference_date=TODAY, forward_rate=rate, day_counter=Actual365Fixed()
    )


def heston_process(spot: SimpleQuote | None = None) -> HestonProcess:
    return HestonProcess(
        risk_free_rate=flat(0.05),
        dividend_yield=flat(0.02),
        s0=SimpleQuote(100.0) if spot is None else spot,
        v0=0.04,
        kappa=1.0,
        theta=0.05,
        sigma=0.4,
        rho=-0.6,
    )


def bates_process() -> BatesProcess:
    return BatesProcess(
        risk_free_rate=flat(0.05),
        dividend_yield=flat(0.02),
        s0=SimpleQuote(100.0),
        v0=0.04,
        kappa=1.0,
        theta=0.05,
        sigma=0.4,
        rho=-0.6,
        lambda_=0.3,
        nu=-0.1,
        delta=0.15,
    )


def calibrated[M: CalibratedModel](model: M, changed: bool, *jumps: float) -> M:
    """Set theta, kappa, sigma, rho, v0 and the jump parameters of the model, as a calibration does.

    The parameters of the process that the model was built from stay as they are.
    """
    if changed:
        params = model.params()
        for i, value in enumerate((0.06, 1.5, 0.3, -0.4, 0.05, *jumps)):
            params[i] = value
        model.set_params(params)
    return model
