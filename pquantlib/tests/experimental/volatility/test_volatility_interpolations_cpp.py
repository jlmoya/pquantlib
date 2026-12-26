"""SVI, no-arbitrage SABR and vanna-volga against C++, every value of the reference.

Covers the model policies (SviSpecs, NoArbSabrSpecs), the fits they drive, their
factories, the no-arbitrage traits of the swaption cube, and the guess stream and
error measure that all XABR fits share.

Probe source: migration-harness/cpp/probes/v143_experimental_volatility/probe.cpp
Reference:    migration-harness/references/v143/experimental/volatility.json
"""

from __future__ import annotations

import inspect
from collections.abc import Callable, Sequence
from functools import cache
from typing import Any, cast

import numpy as np
import pytest

from pquantlib.exceptions import LibraryException
from pquantlib.experimental.barrieroption.vanna_volga_interpolation import (
    VannaVolga,
    VannaVolgaInterpolation,
)
from pquantlib.experimental.volatility import no_arb_sabr
from pquantlib.experimental.volatility.no_arb_sabr_interpolation import (
    NoArbSabr,
    NoArbSabrInterpolation,
    NoArbSabrSpecs,
)
from pquantlib.experimental.volatility.no_arb_sabr_smile_section import NoArbSabrSmileSection
from pquantlib.experimental.volatility.svi_interpolation import Svi, SviInterpolation, SviSpecs
from pquantlib.experimental.volatility.svi_smile_section import SviSmileSection
from pquantlib.math.interpolations.sabr_interpolation import NULL_REAL, SABRSpecs
from pquantlib.math.interpolations.xabr_interpolation import XabrInterpolation
from pquantlib.math.randomnumbers.halton import HaltonRsg
from pquantlib.termstructures.volatility.swaption.no_arb_sabr_swaption_volatility_cube import (
    SwaptionVolCubeNoArbSabrModel,
)
from pquantlib.termstructures.volatility.volatility_type import VolatilityType
from pquantlib.testing import reference_reader, tolerance

_REF: dict[str, Any] = reference_reader.load("v143/experimental/volatility")

_SVI_T, _SVI_FWD = 1.5, 0.03
_SVI = [0.005, 0.4, 0.12, -0.3, 0.02]
_SVI_OFF = [0.004, 0.35, 0.10, -0.25, 0.01]
_SVI_STRIKES = [0.010, 0.015, 0.020, 0.025, 0.030, 0.040, 0.050, 0.060, 0.070]
_SVI_OFF_PILLAR = [0.012, 0.0225, 0.0325, 0.045, 0.065]
_NAS_T, _NAS_FWD = 1.0, 0.03
_NAS = (0.03, 0.5, 0.35, -0.20)
_NAS_OFF = (0.028, 0.55, 0.30, -0.10)
_NAS_STRIKES = [0.02, 0.025, 0.03, 0.035, 0.04]
_XS = [
    [0.10, 0.20, 0.30, 0.40, 0.05],
    [-1.50, 2.00, 0.70, -0.90, 1.30],
    [3.00, -4.00, -2.00, 5.00, -0.25],
]
_SPOT, _DOMESTIC, _FOREIGN, _VV_T = 1.30, 0.9851119396030626, 0.9704455335485082, 1.0
_VV_STRIKES, _VV_VOLS = [1.20, 1.30, 1.45], [0.1150, 0.1000, 0.1075]
_VV_QUERY = [1.10, 1.20, 1.25, 1.30, 1.35, 1.40, 1.45, 1.55]
_ERRORS = [1e-3, -2e-3, 5e-4, 3e-3, -1.5e-3, 2.5e-4, -8e-4]
_SHAPED_WEIGHTS = [0.05, 0.10, 0.20, 0.30, 0.20, 0.10, 0.05]

_Specs = SviSpecs | NoArbSabrSpecs
_Values = dict[str, Callable[[], object]]


def _floats(values: Any) -> list[float]:
    return [float(v) for v in values]


def _svi_section(params: Sequence[float] = tuple(_SVI)) -> SviSmileSection:
    a, b, sigma, rho, m = params
    return SviSmileSection(
        forward=_SVI_FWD, svi_params=(a, b, sigma, rho, m), exercise_time=_SVI_T
    )


def _nas_section() -> NoArbSabrSmileSection:
    alpha, beta, nu, rho = _NAS
    return NoArbSabrSmileSection(
        forward=_NAS_FWD, sabr_params=(alpha, beta, nu, rho), exercise_time=_NAS_T
    )


@cache
def _svi_vols() -> list[float]:
    return [_svi_section().volatility(k) for k in _SVI_STRIKES]


@cache
def _nas_vols() -> list[float]:
    return [_nas_section().volatility(k) for k in _NAS_STRIKES]


def _defaults(
    specs: _Specs, params: list[float], forward: float, t: float, fixed: list[bool] | None = None
) -> list[float]:
    out = list(params)
    specs.default_values(out, fixed or [False] * len(out), forward, t, ())
    return out


def _guess(specs: _Specs, start: Sequence[float], fixed: list[bool], t: float) -> list[float]:
    values = np.array(start)
    specs.guess(values, fixed, 0.03, t, [0.10, 0.30, 0.70, 0.55, 0.90, 0.25], ())
    return _floats(values)


def _direct(specs: _Specs, x: Sequence[float], fixed: list[bool], p: Sequence[float]) -> list[float]:
    return _floats(specs.direct(np.array(x), fixed, p, 0.03))


def _inverse(specs: _Specs, y: Sequence[float], p: Sequence[float]) -> list[float]:
    return _floats(specs.inverse(np.array(y), [False] * len(p), p, 0.03))


def _sigma_i(params: Sequence[float]) -> float:
    return params[0] * _NAS_FWD ** (params[1] - 1.0)


def _weights(specs: _Specs, strikes: list[float], vols: list[float], t: float) -> list[float]:
    return [
        specs.weight(k, 0.03, float(np.sqrt(v * v * t)), ())
        for k, v in zip(strikes, vols, strict=True)
    ]


def _normalised(weights: list[float]) -> list[float]:
    return [w / sum(weights) for w in weights]


def _round_trip(tag: str, specs: _Specs, params: Sequence[float]) -> _Values:
    n = len(params)
    free = [False] * n
    values: _Values = {}
    for i, x in enumerate(_XS):
        values |= {
            f"{tag}_direct_free_{i}": lambda x=x: _direct(specs, x[:n], free, params),
            f"{tag}_inverse_of_direct_{i}": lambda x=x: _inverse(
                specs, _direct(specs, x[:n], free, params), params
            ),
            f"{tag}_direct_roundtrip_{i}": lambda x=x: _direct(
                specs, _inverse(specs, _direct(specs, x[:n], free, params), params), free, params
            ),
        }
    return values


def _svi_specs_values() -> _Values:
    specs = SviSpecs()
    null5 = [NULL_REAL] * 5
    partly = [0.0075, 0.55, 0.0, 0.0, 0.0]

    def section() -> SviSmileSection:
        return specs.instance(_SVI_T, _SVI_FWD, _SVI, ())

    return {
        "A_svi_dimension": specs.dimension,
        "A_svi_eps1": specs.eps1,
        "A_svi_eps2": specs.eps2,
        "A_svi_defaultValues_allNull_t1p5": lambda: _defaults(specs, null5, _SVI_FWD, _SVI_T),
        "A_svi_defaultValues_allNull_t10": lambda: _defaults(specs, null5, _SVI_FWD, 10.0),
        "A_svi_defaultValues_rho0p8": lambda: _defaults(
            specs, [NULL_REAL, NULL_REAL, NULL_REAL, 0.8, NULL_REAL], _SVI_FWD, _SVI_T
        ),
        "A_svi_defaultValues_aFloorArm": lambda: _defaults(
            specs, [NULL_REAL, 3.0, 0.9, -0.9, 2.0], _SVI_FWD, 0.05
        ),
        "A_svi_defaultValues_noop": lambda: _defaults(specs, _SVI, _SVI_FWD, _SVI_T),
        "A_svi_guess_allFree": lambda: _guess(specs, _SVI, [False] * 5, _SVI_T),
        "A_svi_guess_sigmaFixed": lambda: _guess(
            specs, _SVI, [False, False, True, False, False], _SVI_T
        ),
        "A_svi_guess_abFixed": lambda: _guess(
            specs, _SVI, [True, True, False, False, False], _SVI_T
        ),
        **_round_trip("A_svi", specs, _SVI),
        "A_svi_direct_abFixed": lambda: _direct(
            specs, _XS[0], [True, True, False, False, False], partly
        ),
        "A_svi_direct_bFixed": lambda: _direct(
            specs, _XS[0], [False, True, False, False, False], partly
        ),
        "A_svi_inverse_generating": lambda: _inverse(specs, _SVI, _SVI),
        "A_svi_weight_raw": lambda: _weights(specs, _SVI_STRIKES, _svi_vols(), _SVI_T),
        "A_svi_weight_normalised": lambda: _normalised(
            _weights(specs, _SVI_STRIKES, _svi_vols(), _SVI_T)
        ),
        "A_svi_instance_volatility": lambda: [section().volatility(k) for k in _SVI_STRIKES],
        "A_svi_instance_atmLevel": lambda: section().atm_level(),
        "A_svi_instance_minStrike": lambda: section().min_strike(),
        "A_svi_instance_exerciseTime": lambda: section().exercise_time(),
    }


@cache
def _svi_fit(
    params: tuple[float, ...] = (NULL_REAL,) * 5, fixed: bool = False, vega: bool = False
) -> SviInterpolation:
    a, b, sigma, rho, m = params
    return SviInterpolation(
        _SVI_STRIKES, _svi_vols(), _SVI_T, _SVI_FWD, a, b, sigma, rho, m,
        fixed, fixed, fixed, fixed, fixed, vega,
    )


@cache
def _svi_factory_fit() -> SviInterpolation:
    null = NULL_REAL
    factory = Svi(
        _SVI_T, _SVI_FWD, null, null, null, null, null, False, False, False, False, False
    )
    return factory.interpolate(_SVI_STRIKES, _svi_vols())


def _default_of(function: Callable[..., object], argument: str) -> object:
    return inspect.signature(function).parameters[argument].default


def _svi_fit_values() -> _Values:
    exact = tuple(_SVI)
    off = tuple(_SVI_OFF)

    def params(fit: SviInterpolation) -> list[float]:
        return [fit.a(), fit.b(), fit.sigma(), fit.rho(), fit.m()]

    def curve(fit: SviInterpolation, strikes: list[float]) -> list[float]:
        return [fit(k) for k in strikes]

    return {
        "B_svi_factory_global": lambda: Svi.global_,
        "B_svi_slice_strikes": lambda: _SVI_STRIKES,
        "B_svi_slice_vols": _svi_vols,
        "B_svi_slice_t": lambda: _SVI_T,
        "B_svi_slice_forward": lambda: _SVI_FWD,
        "B_svi_slice_params": lambda: _SVI,
        "B1_allfixed_rmsError": lambda: _svi_fit(exact, True).rms_error(),
        "B1_allfixed_maxError": lambda: _svi_fit(exact, True).max_error(),
        "B1_allfixed_endCriteria": lambda: _svi_fit(exact, True).end_criteria(),
        "B1_allfixed_weights": lambda: _floats(_svi_fit(exact, True).interpolation_weights()),
        "B1_allfixed_params": lambda: params(_svi_fit(exact, True)),
        "B1_allfixed_curve": lambda: curve(_svi_fit(exact, True), _SVI_STRIKES),
        "B1b_offparams_rmsError": lambda: _svi_fit(off, True).rms_error(),
        "B1b_offparams_maxError": lambda: _svi_fit(off, True).max_error(),
        "B1b_offparams_curve": lambda: curve(_svi_fit(off, True), _SVI_STRIKES),
        "B1b_offparams_residuals": lambda: [
            x - v
            for x, v in zip(curve(_svi_fit(off, True), _SVI_STRIKES), _svi_vols(), strict=True)
        ],
        "B2_vegaweighted_rmsError": lambda: _svi_fit(off, True, True).rms_error(),
        "B2_vegaweighted_maxError": lambda: _svi_fit(off, True, True).max_error(),
        "B2_vegaweighted_weights": lambda: _floats(
            _svi_fit(off, True, True).interpolation_weights()
        ),
        "B3_fit_params": lambda: params(_svi_fit()),
        "B3_fit_rmsError": lambda: _svi_fit().rms_error(),
        "B3_fit_maxError": lambda: _svi_fit().max_error(),
        "B3_fit_endCriteria": lambda: _svi_fit().end_criteria(),
        "B3_fit_curve": lambda: curve(_svi_fit(), _SVI_STRIKES),
        "B3_fit_offpillar_strikes": lambda: _SVI_OFF_PILLAR,
        "B3_fit_offpillar_curve": lambda: curve(_svi_fit(), _SVI_OFF_PILLAR),
        "B4_factory_curve": lambda: curve(_svi_factory_fit(), _SVI_STRIKES),
        "B4_factory_offpillar_curve": lambda: curve(_svi_factory_fit(), _SVI_OFF_PILLAR),
        "B5_factory_vegaWeighted_default_is_false": lambda: not _default_of(
            Svi, "vega_weighted"
        ),
        "B5_interpolation_vegaWeighted_default_is_true": lambda: _default_of(
            SviInterpolation, "vega_weighted"
        ),
        "B5_errorAccept_default": lambda: _default_of(SviInterpolation, "error_accept"),
        "B5_maxGuesses_default": lambda: _default_of(SviInterpolation, "max_guesses"),
        "B5_useMaxError_default": lambda: _default_of(SviInterpolation, "use_max_error"),
    }


def _nas_specs_values() -> _Values:
    specs = NoArbSabrSpecs()
    null4 = [NULL_REAL] * 4
    low = [0.001, 0.5, NULL_REAL, NULL_REAL]
    high = [0.9, 0.5, NULL_REAL, NULL_REAL]
    alpha_fixed = [True, False, False, False]
    x = _XS[0][:4]

    def defaults(params: list[float], fixed: list[bool] | None = None) -> list[float]:
        return _defaults(specs, params, _NAS_FWD, _NAS_T, fixed)

    def with_alpha(alpha: float) -> list[float]:
        return _direct(specs, x, alpha_fixed, [alpha, *_NAS[1:]])

    def section() -> NoArbSabrSmileSection:
        return specs.instance(_NAS_T, _NAS_FWD, _NAS, ())

    return {
        "C_nas_dimension": specs.dimension,
        "C_nas_eps": specs.eps,
        "C_nas_beta_min": lambda: no_arb_sabr.BETA_MIN,
        "C_nas_beta_max": lambda: no_arb_sabr.BETA_MAX,
        "C_nas_sigmaI_min": lambda: no_arb_sabr.SIGMA_I_MIN,
        "C_nas_sigmaI_max": lambda: no_arb_sabr.SIGMA_I_MAX,
        "C_nas_nu_min": lambda: no_arb_sabr.NU_MIN,
        "C_nas_nu_max": lambda: no_arb_sabr.NU_MAX,
        "C_nas_rho_min": lambda: no_arb_sabr.RHO_MIN,
        "C_nas_rho_max": lambda: no_arb_sabr.RHO_MAX,
        "C_nas_defaultValues_allNull": lambda: defaults(null4),
        "C_nas_defaultValues_allNull_sigmaI": lambda: _sigma_i(defaults(null4)),
        "C_nas_defaultValues_sigmaLow_alphaFree": lambda: defaults(low),
        "C_nas_defaultValues_sigmaLow_alphaFree_sigmaI": lambda: _sigma_i(defaults(low)),
        "C_nas_defaultValues_sigmaLow_alphaFixed": lambda: defaults(low, alpha_fixed),
        "C_nas_defaultValues_sigmaLow_alphaFixed_sigmaI": lambda: _sigma_i(
            defaults(low, alpha_fixed)
        ),
        "C_nas_defaultValues_sigmaHigh_alphaFree": lambda: defaults(high),
        "C_nas_defaultValues_sigmaHigh_alphaFree_sigmaI": lambda: _sigma_i(defaults(high)),
        "C_nas_defaultValues_sigmaHigh_alphaFixed": lambda: defaults(high, alpha_fixed),
        "C_nas_defaultValues_bothFixed_unadjusted": lambda: defaults(
            low, [True, True, False, False]
        ),
        "C_nas_guess_allFree": lambda: _guess(specs, _NAS, [False] * 4, _NAS_T),
        "C_nas_guess_betaFixed": lambda: _guess(specs, _NAS, [False, True, False, False], _NAS_T),
        "C_nas_guess_alphaNuFixed": lambda: _guess(
            specs, _NAS, [True, False, True, False], _NAS_T
        ),
        **_round_trip("C_nas", specs, _NAS),
        "C_nas_direct_alphaFixed_inBand": lambda: with_alpha(_NAS[0]),
        "C_nas_direct_alphaFixed_belowBand": lambda: with_alpha(0.0005),
        "C_nas_direct_alphaFixed_belowBand_sigmaI": lambda: _sigma_i(with_alpha(0.0005)),
        "C_nas_direct_alphaFixed_aboveBand": lambda: with_alpha(0.9),
        "C_nas_direct_alphaFixed_aboveBand_sigmaI": lambda: _sigma_i(with_alpha(0.9)),
        "C_nas_direct_betaNuRhoFixed": lambda: _direct(
            specs, x, [False, True, True, True], [_NAS[0], 0.7, 0.25, 0.15]
        ),
        "C_nas_inverse_generating": lambda: _inverse(specs, _NAS, _NAS),
        "C_nas_weight_raw": lambda: _weights(specs, _NAS_STRIKES, _nas_vols(), _NAS_T),
        "C_nas_weight_normalised": lambda: _normalised(
            _weights(specs, _NAS_STRIKES, _nas_vols(), _NAS_T)
        ),
        "C_nas_instance_volatility": lambda: [section().volatility(k) for k in _NAS_STRIKES],
        "C_nas_instance_atmLevel": lambda: section().atm_level(),
        "C_nas_instance_absorptionProbability": lambda: section().model().absorption_probability(),
        "C_nas_instance_numericalForward": lambda: section().model().numerical_forward(),
        "C_nas_instance_optionPrice_atm": lambda: section().model().option_price(_NAS_FWD),
    }


@cache
def _nas_fit(
    params: tuple[float, ...], fixed: bool = True, vega: bool = False
) -> NoArbSabrInterpolation:
    """``fixed`` pins alpha as well; the other three are always pinned."""
    alpha, beta, nu, rho = params
    return NoArbSabrInterpolation(
        _NAS_STRIKES, _nas_vols(), _NAS_T, _NAS_FWD, alpha, beta, nu, rho,
        fixed, True, True, True, vega, max_guesses=50 if fixed else 1,
    )


def _nas_fit_values() -> _Values:
    exact = tuple(_NAS)
    off = _NAS_OFF
    start = (0.025, *_NAS[1:])

    def curve(fit: NoArbSabrInterpolation) -> list[float]:
        return [fit(k) for k in _NAS_STRIKES]

    def params(fit: NoArbSabrInterpolation) -> list[float]:
        return [fit.alpha(), fit.beta(), fit.nu(), fit.rho()]

    def factory_fit() -> NoArbSabrInterpolation:
        factory = NoArbSabr(
            _NAS_T, _NAS_FWD, *start, False, True, True, True, False, None, None, 0.0020, False, 1
        )
        return factory.interpolate(_NAS_STRIKES, _nas_vols())

    def shift_is_refused() -> bool:
        with pytest.raises(LibraryException, match="non zero shift not implemented"):
            NoArbSabrInterpolation(
                _NAS_STRIKES, _nas_vols(), _NAS_T, _NAS_FWD, *_NAS, True, True, True, True,
                False, None, None, 0.0020, False, 50, 0.01,
            )
        return True

    return {
        "D_nas_factory_global": lambda: NoArbSabr.global_,
        "D_nas_slice_strikes": lambda: _NAS_STRIKES,
        "D_nas_slice_vols": _nas_vols,
        "D_nas_slice_t": lambda: _NAS_T,
        "D_nas_slice_forward": lambda: _NAS_FWD,
        "D_nas_slice_params": lambda: _NAS,
        "D1_allfixed_rmsError": lambda: _nas_fit(exact).rms_error(),
        "D1_allfixed_maxError": lambda: _nas_fit(exact).max_error(),
        "D1_allfixed_endCriteria": lambda: _nas_fit(exact).end_criteria(),
        "D1_allfixed_weights": lambda: _floats(_nas_fit(exact).interpolation_weights()),
        "D1_allfixed_params": lambda: params(_nas_fit(exact)),
        "D1_allfixed_curve": lambda: curve(_nas_fit(exact)),
        "D1b_offparams_rmsError": lambda: _nas_fit(off).rms_error(),
        "D1b_offparams_maxError": lambda: _nas_fit(off).max_error(),
        "D1b_offparams_curve": lambda: curve(_nas_fit(off)),
        "D1b_offparams_residuals": lambda: [
            x - v for x, v in zip(curve(_nas_fit(off)), _nas_vols(), strict=True)
        ],
        "D2_vegaweighted_rmsError": lambda: _nas_fit(off, True, True).rms_error(),
        "D2_vegaweighted_maxError": lambda: _nas_fit(off, True, True).max_error(),
        "D2_vegaweighted_weights": lambda: _floats(
            _nas_fit(off, True, True).interpolation_weights()
        ),
        "D3_fit_params": lambda: params(_nas_fit(start, False)),
        "D3_fit_rmsError": lambda: _nas_fit(start, False).rms_error(),
        "D3_fit_maxError": lambda: _nas_fit(start, False).max_error(),
        "D3_fit_endCriteria": lambda: _nas_fit(start, False).end_criteria(),
        "D3_fit_curve": lambda: curve(_nas_fit(start, False)),
        "D4_factory_curve": lambda: curve(factory_fit()),
        "D5_nonzero_shift_throws": shift_is_refused,
        "D5_factory_vegaWeighted_default_is_false": lambda: not _default_of(
            NoArbSabr, "vega_weighted"
        ),
    }


def _vanna_volga_values() -> _Values:
    market = (_SPOT, _DOMESTIC, _FOREIGN, _VV_T)

    def interpolation() -> VannaVolgaInterpolation:
        return VannaVolgaInterpolation(_VV_STRIKES, _VV_VOLS, *market)

    def refused(call: Callable[[], object]) -> bool:
        with pytest.raises(LibraryException):
            call()
        return True

    return {
        "E_vv_requiredPoints": lambda: VannaVolga.required_points,
        "E_vv_spot": lambda: _SPOT,
        "E_vv_dDiscount": lambda: _DOMESTIC,
        "E_vv_fDiscount": lambda: _FOREIGN,
        "E_vv_T": lambda: _VV_T,
        "E_vv_strikes": lambda: _VV_STRIKES,
        "E_vv_vols": lambda: _VV_VOLS,
        "E_vv_fwd": lambda: _SPOT * _FOREIGN / _DOMESTIC,
        "E_vv_query_strikes": lambda: _VV_QUERY,
        "E_vv_interpolation_values": lambda: [interpolation()(k) for k in _VV_QUERY],
        "E_vv_pillar_values": lambda: [interpolation()(k) for k in _VV_STRIKES],
        "E_vv_factory_values": lambda: [
            VannaVolga(*market).interpolate(_VV_STRIKES, _VV_VOLS)(k) for k in _VV_QUERY
        ],
        "E_vv_primitive_throws": lambda: refused(lambda: interpolation().primitive(1.3)),
        "E_vv_derivative_throws": lambda: refused(lambda: interpolation().derivative(1.3)),
        "E_vv_secondDerivative_throws": lambda: refused(
            lambda: interpolation().second_derivative(1.3)
        ),
        "E_vv_four_points_throws": lambda: refused(
            lambda: VannaVolgaInterpolation(
                [1.20, 1.30, 1.40, 1.50], [0.115, 0.10, 0.105, 0.11], *market
            )
        ),
    }


def _cube_traits_values() -> _Values:
    traits = SwaptionVolCubeNoArbSabrModel

    def section() -> NoArbSabrSmileSection:
        return traits.create_smile_section(_NAS_T, _NAS_FWD, _NAS)

    @cache
    def interpolation(volatility_type: VolatilityType) -> NoArbSabrInterpolation:
        return traits.create_interpolation(
            _NAS_STRIKES, _nas_vols(), _NAS_T, _NAS_FWD, _NAS, [True] * 4, False,
            None, None, 0.0020, False, 50, 0.0, volatility_type,
        )

    def curve(volatility_type: VolatilityType) -> list[float]:
        return [interpolation(volatility_type)(k) for k in _NAS_STRIKES]

    lognormal, normal = VolatilityType.ShiftedLognormal, VolatilityType.Normal
    return {
        "F_cube_nParams": lambda: traits.n_params,
        "F1_createSmileSection_volatility": lambda: [
            section().volatility(k) for k in _NAS_STRIKES
        ],
        "F1_createSmileSection_atmLevel": lambda: section().atm_level(),
        "F1_createSmileSection_minStrike": lambda: section().min_strike(),
        "F1_createSmileSection_optionPrice_atm": lambda: section().option_price(_NAS_FWD),
        "F1_createSmileSection_digital_atm": lambda: section().digital_option_price(_NAS_FWD),
        "F2_createInterpolation_lognormal_curve": lambda: curve(lognormal),
        "F2_createInterpolation_normal_curve": lambda: curve(normal),
        "F2_volatilityType_is_ignored": lambda: curve(lognormal) == curve(normal),
        "F2_createInterpolation_rmsError": lambda: interpolation(lognormal).rms_error(),
        "F2_createInterpolation_maxError": lambda: interpolation(lognormal).max_error(),
        "F3_extractGamma": lambda: traits.extract_gamma(interpolation(lognormal)),
        "F4_sabr_traits_nParams": lambda: SABRSpecs().dimension(),
    }


def _guess_stream_values() -> _Values:
    def draws(dimension: int) -> list[Sequence[float]]:
        halton = HaltonRsg(dimension, 42)
        return [halton.next_sequence().value.tolist() for _ in range(4)]

    def stream(specs: _Specs, forward: float, t: float) -> list[float]:
        n = specs.dimension()
        guess = np.array(_defaults(specs, [NULL_REAL] * n, forward, t))
        out: list[float] = []
        for draw in draws(n):
            specs.guess(guess, [False] * n, forward, t, draw, ())
            out += _floats(guess)
        return out

    return {
        "G_halton_seed42_dim4_first4": lambda: [x for d in draws(4) for x in d],
        "G_halton_seed42_dim5_first4": lambda: [x for d in draws(5) for x in d],
        "G_svi_guess_stream_first4": lambda: stream(SviSpecs(), _SVI_FWD, _SVI_T),
        "G_nas_guess_stream_first4": lambda: stream(NoArbSabrSpecs(), _NAS_FWD, _NAS_T),
    }


class _GivenErrors(SABRSpecs):
    """A model with given volatilities at the strikes 0, 1, ... and given weights."""

    __slots__ = ("_weights",)

    def __init__(self, weights: Sequence[float]) -> None:
        self._weights: Sequence[float] = weights

    def weight(
        self, strike: float, forward: float, std_dev: float, add_params: Sequence[float]
    ) -> float:
        return self._weights[int(strike)]

    def instance(
        self, t: float, forward: float, params: Sequence[float], add_params: Sequence[float]
    ) -> Any:
        return self

    def volatility(self, strike: float) -> float:
        return _ERRORS[int(strike)]


def _error_measure_values() -> _Values:
    errors = np.array(_ERRORS)
    n = len(_ERRORS)

    def plain() -> float:
        return float(np.sqrt(sum(e * e for e in _ERRORS) / n))

    def measure(weights: Sequence[float]) -> float:
        return XabrInterpolation(
            _GivenErrors(weights), [float(i) for i in range(n)], [0.0] * n, 1.0, 1.0,
            [0.1, 0.5, 0.4, 0.0], [True] * 4, True, None, None, 0.0020, False, 50,
        ).rms_error()

    flat = [1.0 / n] * n
    return {
        "H_errors": lambda: _ERRORS,
        "H_flat_weights": lambda: flat,
        "H_flat_interpolationError": lambda: measure(flat),
        "H_plain_rms_for_contrast": plain,
        "H_ratio_cpp_over_plain_rms": lambda: measure(flat) / plain(),
        "H_shaped_weights": lambda: _SHAPED_WEIGHTS,
        "H_shaped_interpolationError": lambda: measure(_SHAPED_WEIGHTS),
        "H_maxError_is_unweighted": lambda: float(np.max(np.abs(errors))),
        "H_max_of_weighted_residual_for_contrast": lambda: float(
            np.max(np.abs(errors) * np.sqrt(_SHAPED_WEIGHTS))
        ),
        "H_n": lambda: n,
    }


_VALUES: _Values = {
    **_svi_specs_values(),
    **_svi_fit_values(),
    **_nas_specs_values(),
    **_nas_fit_values(),
    **_vanna_volga_values(),
    **_cube_traits_values(),
    **_guess_stream_values(),
    **_error_measure_values(),
}


@pytest.mark.parametrize("key", [k for k in _REF if k != "H_note"])
def test_volatility_interpolation_matches_cpp(key: str) -> None:
    expected = _REF[key]
    actual = _VALUES[key]()
    if isinstance(expected, list):
        pairs = zip(cast("list[float]", actual), cast("list[float]", expected), strict=True)
        for i, (a, e) in enumerate(pairs):
            tolerance.tight(a, e, reason=f"{key}[{i}]")
    elif isinstance(actual, int):
        assert actual == expected
    else:
        tolerance.tight(cast("float", actual), float(expected), reason=key)
