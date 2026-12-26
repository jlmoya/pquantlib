"""QuantLib v1.44.1 cevrndcalculator.cpp:38-63, absorption at zero."""

import pytest

from pquantlib.exceptions import LibraryException
from pquantlib.methods.finitedifferences.utilities.cev_rnd_calculator import CEVRNDCalculator


def test_cev_unit_beta_refused() -> None:
    with pytest.raises(LibraryException, match="beta can not be one"):
        CEVRNDCalculator(1.0, 0.2, 1.0)


def test_cev_zero_time_mass() -> None:
    assert CEVRNDCalculator(1.0, 0.2, 0.5).mass_at_zero(0.0) == 0.0


def test_cev_zero_alpha_mass() -> None:
    assert CEVRNDCalculator(1.0, 0.0, 0.5).mass_at_zero(1.0) == 0.0
