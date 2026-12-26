"""The cube of swaption volatilities, interpolated and with a SABR or ZABR smile.

# C++ parity: test-suite/swaptionvolatilitycube.cpp (v1.44.1). Two of its cases,
# testSabrNormalTwoPassUsesStrikeSpreadMoneyness and testSabrAtmCalibrationWithAsymmetricSmile, are in
# tests/termstructures/volatility/swaption/test_swaption_volatility_cube_cpp.py.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.indexes.swap.euribor_swap_isda_fix_a import EuriborSwapIsdaFixA
from pquantlib.math.interpolations.zabr_formula import ZabrEvaluation
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.sabr_smile_section import SabrSmileSection
from pquantlib.termstructures.volatility.swaption.interpolated_swaption_volatility_cube import (
    InterpolatedSwaptionVolatilityCube,
)
from pquantlib.termstructures.volatility.swaption.sabr_swaption_volatility_cube import (
    SabrSwaptionVolatilityCube,
)
from pquantlib.termstructures.volatility.swaption.spreaded_swaption_vol import SpreadedSwaptionVolatility
from pquantlib.termstructures.volatility.swaption.swaption_volatility_cube import SwaptionVolatilityCube
from pquantlib.termstructures.volatility.swaption.swaption_volatility_structure import (
    SwaptionVolatilityStructure,
)
from pquantlib.termstructures.volatility.swaption.zabr_swaption_volatility_cube import (
    ZabrSwaptionVolatilityCube,
)
from pquantlib.termstructures.volatility.volatility_type import VolatilityType
from pquantlib.termstructures.volatility.zabr_smile_section import ZabrSmileSection
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

from ..utilities import Flag, flat_rate
from .swaption_market import AtmVolatility, SwaptionMarketConventions, VolatilityCube, years


class _CommonVars:
    def __init__(self) -> None:
        self.atm = AtmVolatility()
        self.atm_vol_matrix = self.atm.matrix()
        self.normal_vol_matrix = self.atm.matrix(volatility_type=VolatilityType.Normal)
        self.cube = VolatilityCube()
        term_structure = flat_rate(0.05, Actual365Fixed())
        self.swap_index_base = EuriborSwapIsdaFixA(years(2), term_structure)
        self.short_swap_index_base = EuriborSwapIsdaFixA(years(1), term_structure)
        self.vega_weighted_smile_fit = False

    def _market(self, atm_vol_structure: SwaptionVolatilityStructure | None) -> dict[str, Any]:
        return {
            "atm_vol_structure": self.atm_vol_matrix if atm_vol_structure is None else atm_vol_structure,
            "option_tenors": self.cube.options,
            "swap_tenors": self.cube.swaps,
            "strike_spreads": self.cube.strike_spreads,
            "vol_spreads": self.cube.vol_spreads_handle,
            "swap_index_base": self.swap_index_base,
            "short_swap_index_base": self.short_swap_index_base,
            "vega_weighted_smile_fit": self.vega_weighted_smile_fit,
        }

    def _guess(self, parameters: Sequence[float]) -> list[list[list[SimpleQuote]]]:
        """One set of quotes for each node."""
        return [[[SimpleQuote(p) for p in parameters] for _ in self.cube.swaps] for _ in self.cube.options]

    def interpolated_cube(self) -> InterpolatedSwaptionVolatilityCube:
        return InterpolatedSwaptionVolatilityCube(**self._market(None))

    def sabr_cube(
        self, atm_vol_structure: SwaptionVolatilityStructure | None = None
    ) -> SabrSwaptionVolatilityCube:
        """The cube of every SABR case, with no parameter fixed."""
        return SabrSwaptionVolatilityCube(
            **self._market(atm_vol_structure),
            sabr_initial_guess=self._guess((0.2, 0.5, 0.4, 0.0)),
            is_parameter_fixed=(False, False, False, False),
            is_atm_calibrated=True,
        )

    def zabr_cube(
        self,
        atm_vol_structure: SwaptionVolatilityStructure | None = None,
        *,
        gamma: float = 1.0,
        gamma_fixed: bool = True,
        kernel: ZabrEvaluation = ZabrEvaluation.ShortMaturityLognormal,
    ) -> ZabrSwaptionVolatilityCube:
        """The cube of every ZABR case; beta is fixed in all of them."""
        return ZabrSwaptionVolatilityCube(
            **self._market(atm_vol_structure),
            zabr_initial_guess=self._guess((0.2, 0.5, 0.4, 0.0, gamma)),
            is_parameter_fixed=(False, True, False, False, gamma_fixed),
            is_atm_calibrated=True,
            zabr_evaluation=kernel,
        )

    def atm_vol_failures(self, vol_cube: SwaptionVolatilityCube, tolerance: float) -> list[str]:
        """``makeAtmVolTest``, which compares with the lognormal matrix also for the normal cube."""
        failures: list[str] = []
        for option in self.atm.options:
            for swap in self.atm.swaps:
                strike = vol_cube.atm_strike(option, swap)
                expected = self.atm_vol_matrix.volatility(option, swap, strike, True)
                actual = vol_cube.volatility(option, swap, strike, True)
                if not abs(expected - actual) <= tolerance:
                    failures.append(f"atm vol of {option} x {swap} at {strike}: {actual}, not {expected}")
        return failures

    def vol_spreads_failures(self, vol_cube: SwaptionVolatilityCube, tolerance: float) -> list[str]:
        """``makeVolSpreadsTest``."""
        cube = self.cube
        failures: list[str] = []
        for i, option in enumerate(cube.options):
            for j, swap in enumerate(cube.swaps):
                for k, strike_spread in enumerate(cube.strike_spreads):
                    atm_strike = vol_cube.atm_strike(option, swap)
                    atm_vol = self.atm_vol_matrix.volatility(option, swap, atm_strike, True)
                    vol = vol_cube.volatility(option, swap, atm_strike + strike_spread, True)
                    spread = vol - atm_vol
                    expected = cube.vol_spreads[i * len(cube.swaps) + j][k]
                    if not abs(expected - spread) <= tolerance:
                        failures.append(
                            f"vol spread of {option} x {swap} at {atm_strike} + {strike_spread}: "
                            f"{spread}, not {expected}"
                        )
        return failures

    def difference_failures(
        self, before: SwaptionVolatilityCube, after: SwaptionVolatilityCube, tolerance: float = 1e-14
    ) -> list[str]:
        """Where two cubes do not have the same volatility."""
        dummy_strike = 0.03
        failures: list[str] = []
        for option in self.cube.options:
            for swap in self.cube.swaps:
                for spread in self.cube.strike_spreads:
                    v0 = before.volatility(option, swap, dummy_strike + spread, False)
                    v1 = after.volatility(option, swap, dummy_strike + spread, False)
                    if not abs(v0 - v1) <= tolerance:
                        failures.append(f"{option} x {swap} at {dummy_strike + spread}: v0 = {v0}, v1 = {v1}")
        return failures


def _move_to_the_next_day() -> None:
    settings = ObservableSettings()
    settings.evaluation_date = SwaptionMarketConventions.calendar.advance_period(
        settings.evaluation_date_or_today(), Period(1, TimeUnit.Days), SwaptionMarketConventions.option_bdc
    )


def _interpolation_failures(name: str, values: Sequence[float], tolerance: float = 1.0e-4) -> list[str]:
    """Where the value for a swap of three years is not the mean of those for two and for four years."""
    at_2y, at_4y, at_3y = values
    expected = 0.5 * (at_2y + at_4y)
    return [] if abs(at_3y - expected) <= tolerance else [f"{name}: {at_3y}, not {expected}"]


@pytest.mark.slow  # over a minute: no fit is good enough, so every node tries 50 starts
def test_sabr_normal_volatility() -> None:
    variables = _CommonVars()
    vol_cube = variables.sabr_cube(variables.normal_vol_matrix)
    failures = variables.atm_vol_failures(vol_cube, 7.0e-4)
    assert not failures, "\n".join(failures)


def test_atm_vols() -> None:
    variables = _CommonVars()
    failures = variables.atm_vol_failures(variables.interpolated_cube(), 1.0e-16)
    assert not failures, "\n".join(failures)


def test_smile() -> None:
    variables = _CommonVars()
    failures = variables.vol_spreads_failures(variables.interpolated_cube(), 1.0e-16)
    assert not failures, "\n".join(failures)


def test_sabr_vols() -> None:
    variables = _CommonVars()
    vol_cube = variables.sabr_cube()
    failures = variables.atm_vol_failures(vol_cube, 3.0e-4)
    failures += variables.vol_spreads_failures(vol_cube, 12.0e-4)
    assert not failures, "\n".join(failures)


def test_spreaded_cube() -> None:
    variables = _CommonVars()
    vol_cube = variables.sabr_cube()
    spread = SimpleQuote(0.0001)
    spreaded_vol_cube = SpreadedSwaptionVolatility(vol_cube, spread)

    failures: list[str] = []
    for option in variables.cube.options:
        for swap in variables.cube.swaps:
            section_by_cube = vol_cube.smile_section(option, swap)
            section_by_spreaded_cube = spreaded_vol_cube.smile_section(option, swap)
            for k in range(1, 100):
                strike = k * 0.01
                where = f"{option} x {swap} at {strike}"
                diff = spreaded_vol_cube.volatility(option, swap, strike) - vol_cube.volatility(option, swap, strike)
                if not abs(diff - spread.value()) <= 1e-16:
                    failures.append(f"{where}: the volatilities differ by {diff}")
                diff = section_by_spreaded_cube.volatility(strike) - section_by_cube.volatility(strike)
                if not abs(diff - spread.value()) <= 1e-16:
                    failures.append(f"{where}: the smile sections differ by {diff}")

    flag = Flag()
    spreaded_vol_cube.register_with(flag)
    vol_cube.update()
    if not flag.is_up():
        failures.append("the spreaded cube does not forward the notifications of the cube")
    flag.lower()
    spread.set_value(0.001)
    if not flag.is_up():
        failures.append("the spreaded cube does not forward the notifications of the spread")
    assert not failures, "\n".join(failures)


def test_observability() -> None:
    variables = _CommonVars()
    settings = ObservableSettings()
    reference_date = settings.evaluation_date_or_today()

    failures: list[str] = []
    for make_cube in (variables.sabr_cube, variables.interpolated_cube):
        before = make_cube()
        _move_to_the_next_day()
        after = make_cube()
        failures += variables.difference_failures(before, after)
        settings.evaluation_date = reference_date
    assert not failures, "\n".join(failures)


def test_sabr_parameters() -> None:
    vol_cube = _CommonVars().sabr_cube()
    sections: list[SabrSmileSection] = []
    for swap in (years(2), years(4), years(3)):
        section = vol_cube.smile_section(years(10), swap)
        assert isinstance(section, SabrSmileSection)
        sections.append(section)

    failures = _interpolation_failures("alpha", [s.alpha() for s in sections])
    failures += _interpolation_failures("beta", [s.beta() for s in sections])
    failures += _interpolation_failures("rho", [s.rho() for s in sections])
    failures += _interpolation_failures("nu", [s.nu() for s in sections])
    failures += _interpolation_failures("forward", [s.atm_level() for s in sections])
    assert not failures, "\n".join(failures)


def test_zabr_vols() -> None:
    variables = _CommonVars()
    vol_cube = variables.zabr_cube()
    failures = variables.atm_vol_failures(vol_cube, 5.0e-4)
    failures += variables.vol_spreads_failures(vol_cube, 15.0e-4)
    assert not failures, "\n".join(failures)

    vol_cube.smile_section(years(10), years(2))
    atm_strike = vol_cube.atm_strike(years(10), years(2))
    assert vol_cube.volatility(years(10), years(2), atm_strike, True) > 0.0


def test_zabr_smile_section() -> None:
    section = _CommonVars().zabr_cube().smile_section(years(5), years(5))
    atm_strike = section.atm_level()
    assert atm_strike > 0.0
    volatilities = [section.volatility(strike) for strike in (atm_strike * 0.8, atm_strike, atm_strike * 1.2)]
    assert min(volatilities) > 0.0, volatilities


def test_zabr_parameters() -> None:
    vol_cube = _CommonVars().zabr_cube()
    sections: list[ZabrSmileSection] = []
    for swap in (years(2), years(4), years(3)):
        section = vol_cube.smile_section(years(10), swap)
        assert isinstance(section, ZabrSmileSection)
        sections.append(section)

    failures = _interpolation_failures("forward", [s.atm_level() for s in sections])
    failures += _interpolation_failures("atm volatility", [s.volatility(s.atm_level()) for s in sections], 5.0e-3)
    models = [s.model() for s in sections]
    failures += _interpolation_failures("alpha", [m.alpha() for m in models])
    failures += _interpolation_failures("nu", [m.nu() for m in models])
    failures += _interpolation_failures("rho", [m.rho() for m in models])
    assert not failures, "\n".join(failures)


def test_zabr_with_non_unit_gamma() -> None:
    variables = _CommonVars()
    vol_cube = variables.zabr_cube(gamma=0.75)
    failures = variables.atm_vol_failures(vol_cube, 8.0e-4)
    assert not failures, "\n".join(failures)

    section = vol_cube.smile_section(years(5), years(5))
    atm_strike = section.atm_level()
    volatilities = [section.volatility(strike) for strike in (atm_strike, atm_strike * 1.2, atm_strike * 0.8)]
    assert min(volatilities) > 0.0, volatilities


def test_zabr_with_free_gamma() -> None:
    variables = _CommonVars()
    vol_cube = variables.zabr_cube(gamma_fixed=False)
    section = vol_cube.smile_section(variables.cube.options[0], variables.cube.swaps[0])
    assert isinstance(section, ZabrSmileSection)

    calibrated_gamma = section.model().gamma()
    assert 0.1 < calibrated_gamma < 1.9
    assert abs(calibrated_gamma - 1.0) > 1e-6
    assert section.volatility(section.atm_level()) > 0.0


def test_zabr_shifted_vol_throws() -> None:
    variables = _CommonVars()
    shifts = [[0.02] * len(variables.atm.swaps) for _ in variables.atm.options]
    vol_cube = variables.zabr_cube(variables.atm.matrix(shifts=shifts))
    option, swap = variables.cube.options[0], variables.cube.swaps[0]
    strike = vol_cube.atm_strike(option, swap)
    with pytest.raises(LibraryException):
        vol_cube.volatility(option, swap, strike, True)


def test_zabr_alternative_kernel() -> None:
    vol_cube = _CommonVars().zabr_cube(kernel=ZabrEvaluation.ShortMaturityNormal)
    section = vol_cube.smile_section(years(5), years(5))
    atm_strike = section.atm_level()
    assert atm_strike > 0.0
    assert section.volatility(atm_strike) > 0.0


def test_zabr_observability() -> None:
    variables = _CommonVars()
    before = variables.zabr_cube()
    _move_to_the_next_day()
    after = variables.zabr_cube()
    failures = variables.difference_failures(before, after)
    assert not failures, "\n".join(failures)
