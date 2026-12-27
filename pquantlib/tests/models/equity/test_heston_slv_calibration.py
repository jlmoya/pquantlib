"""The calibrated leverage functions of the two Heston SLV models against C++.

Reference: migration-harness/references/java/heston-slv/heston/slv/calibration.json
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.math.randomnumbers.sobol_rsg import DirectionIntegers
from pquantlib.methods.finitedifferences.operators.fdm_square_root_fwd_op import TransformationType
from pquantlib.methods.finitedifferences.schemes.fdm_scheme_desc import FdmSchemeDesc
from pquantlib.methods.finitedifferences.utilities.fdm_heston_greens_fct import (
    FdmHestonGreensFctAlgorithm,
)
from pquantlib.models.equity.heston_model import HestonModel
from pquantlib.models.equity.heston_slv_fdm_model import (
    HestonSLVFDMModel,
    HestonSLVFokkerPlanckFdmParams,
)
from pquantlib.models.equity.heston_slv_mc_model import HestonSLVMCModel
from pquantlib.models.marketmodels.browniangenerators.sobol_brownian_generator import (
    SobolBrownianGenerator,
    SobolBrownianGeneratorFactory,
)
from pquantlib.processes.heston_process import HestonProcess
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.equity_fx.fixed_local_vol_surface import (
    FixedLocalVolSurface,
)
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing import reference_reader, tolerance
from pquantlib.time.date import Date
from pquantlib.time.month import Month

_TODAY = Date.from_ymd(15, Month.May, 2026)
_END_DATE = _TODAY + 183
_DC = Actual365Fixed()
_TIMES = (0.0, 0.03, 0.1, 0.17, 0.25, 0.33, 0.42, 0.5)
_STRIKES = (50.0, 70.0, 85.0, 95.0, 99.5, 100.0, 101.0, 107.0, 120.0, 150.0, 250.0)
_CASES = {
    c["name"]: c for c in reference_reader.load("java/heston-slv/heston/slv/calibration")["cases"]
}


def _local_vol() -> FixedLocalVolSurface:
    times = [0.05, 0.3, 1.0]
    strikes = [40.0, 70.0, 90.0, 100.0, 110.0, 140.0, 250.0]
    surface = FixedLocalVolSurface(
        reference_date=_TODAY,
        times=times,
        strikes=strikes,
        local_vol_matrix=np.array(
            [[0.25 - 0.1 * math.log(k / 100.0) + 0.02 * t for t in times] for k in strikes]
        ),
        day_counter=_DC,
    )
    surface.enable_extrapolation()
    return surface


def _heston_model() -> HestonModel:
    return HestonModel(
        HestonProcess(
            risk_free_rate=FlatForward.from_rate(_TODAY, 0.03, _DC),
            dividend_yield=FlatForward.from_rate(_TODAY, 0.01, _DC),
            s0=SimpleQuote(100.0),
            v0=0.06,
            kappa=1.5,
            theta=0.08,
            sigma=0.3,
            rho=-0.6,
        )
    )


@pytest.mark.parametrize("name", ["mc", "mc_mixing"])
def test_monte_carlo_calibration_matches_cpp(name: str) -> None:
    case = _CASES[name]
    model = HestonSLVMCModel(
        _local_vol(),
        _heston_model(),
        SobolBrownianGeneratorFactory(
            SobolBrownianGenerator.Ordering.DIAGONAL, 1234, DirectionIntegers.JoeKuoD7
        ),
        _END_DATE,
        40,
        13,
        517,
        [_TODAY + 50],
        case["inputs"]["mixingFactor"],
    )
    leverage = model.leverage_function()
    for t, row in zip(_TIMES, case["expected"], strict=True):
        for strike, expected in zip(_STRIKES, row, strict=True):
            tolerance.tight(
                leverage.local_vol_at_time(t, strike, extrapolate=True),
                expected,
                reason=f"t={t}, strike={strike}",
            )


_FDM_PARAMS = {
    "fdm_log": HestonSLVFokkerPlanckFdmParams(
        51, 41, 500, 50, 2.0, 0, 2, 0.1, 1e-4, 10000, 1e-5, 1e-5, 0.0000025, 1.0, 0.1, 0.9, 1e-5,
        FdmHestonGreensFctAlgorithm.Gaussian,
        TransformationType.Log,
        FdmSchemeDesc.modified_craig_sneyd(),
    ),
    "fdm_plain": HestonSLVFokkerPlanckFdmParams(
        51, 41, 500, 50, 2.0, 0, 2, 0.1, 1e-4, 10000, 1e-5, 1e-5, 0.0, 1.0, 1.0, 1.0, 1e-6,
        FdmHestonGreensFctAlgorithm.ZeroCorrelation,
        TransformationType.Plain,
        FdmSchemeDesc.hundsdorfer(),
    ),
    "fdm_power": HestonSLVFokkerPlanckFdmParams(
        51, 41, 500, 50, 2.0, 0, 2, 0.1, 1e-3, 10000, 1e-6, 1e-6, 0.001, 1.0, 0.001, 1.0, 1e-5,
        FdmHestonGreensFctAlgorithm.Gaussian,
        TransformationType.Power,
        FdmSchemeDesc.hundsdorfer(),
    ),
}  # fmt: skip


#: (density over its largest value, leverage): C++'s own values of this case move by up to 1.9e-10 and 2e-9 when kappa,
#: theta or sigma changes in its last bit.
_REL_TOL = {"fdm_power": (2e-10, 2e-9)}


@pytest.mark.parametrize("name", sorted(_FDM_PARAMS))
def test_finite_difference_calibration_matches_cpp(name: str) -> None:
    case = _CASES[name]
    expected: dict[str, Any] = case["expected"]
    model = HestonSLVFDMModel(
        _local_vol(),
        _heston_model(),
        _END_DATE,
        _FDM_PARAMS[name],
        True,
        [],
        case["inputs"]["mixingFactor"],
    )
    # asking for the log starts the calibration
    log = model.log_entries()
    assert len(log) == expected["nLogEntries"]
    last = log[-1]
    tolerance.tight(last.t, expected["lastTime"])
    density_tol, leverage_tol = _REL_TOL.get(name, (1e-12, 1e-12))

    # In QuantLib v1.44.1 (hestonslvfdmmodel.cpp:417-529) a one-ulp change
    # in sigma moves an individual power density by up to 4.6e-9 relative.
    density_rel = 4.6e-9 if name == "fdm_power" else 1e-12
    peak_limit = density_tol * max(expected["lastProb"])
    density = [float(p) for p in last.prob[::37]]
    for calculated, p in zip(density, expected["lastProb"], strict=True):
        limit = min(peak_limit, max(1e-14, density_rel * abs(p)))
        tolerance.custom(calculated, p, abs_tol=limit, rel_tol=0.0, reason=f"{name} final density")

    leverage = model.leverage_function()
    for t, row in zip(_TIMES, expected["leverage"], strict=True):
        for strike, value in zip(_STRIKES, row, strict=True):
            tolerance.custom(
                leverage.local_vol_at_time(t, strike, extrapolate=True),
                value,
                abs_tol=1e-14,
                rel_tol=leverage_tol,
                reason=f"t={t}, strike={strike}",
            )
