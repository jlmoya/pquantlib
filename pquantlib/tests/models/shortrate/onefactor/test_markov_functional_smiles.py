"""MarkovFunctional with a shifted smile and with a custom smile, against C++.

``ProbeCustomSmileSection.inverse_digital_call`` mirrors the closed form of the probe: two root searches would
agree to the accuracy of the solver only.

# C++ parity: ql/models/shortrate/onefactormodels/markovfunctional.{hpp,cpp} (v1.43).
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from typing import Any, Final

import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.indexes.swap.euribor_swap_isda_fix_a import EuriborSwapIsdaFixA
from pquantlib.models.shortrate.onefactor.markov_functional import (
    Adjustments,
    CustomSmileFactory,
    CustomSmileSection,
    MarkovFunctional,
    MarkovFunctionalSettings,
)
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.processes.mf_state_process import MfStateProcess
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.smile_section import SmileSection
from pquantlib.termstructures.volatility.swaption.swaption_constant_vol import ConstantSwaptionVolatility
from pquantlib.termstructures.volatility.volatility_type import VolatilityType
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing.reference_reader import load as load_reference
from pquantlib.testing.tolerance import tight
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

_REF: Final[dict[str, Any]] = load_reference("v143/models/markovfunctional")
_TODAY: Final[Date] = Date(int(_REF["today_serial"]))
_REVERSION: Final[float] = 0.01


@pytest.fixture(autouse=True)
def _pinned_evaluation_date() -> Iterator[None]:  # pyright: ignore[reportUnusedFunction]
    settings = ObservableSettings()
    previous = settings.evaluation_date
    settings.evaluation_date = _TODAY
    try:
        yield
    finally:
        settings.evaluation_date = previous


class ProbeCustomSmileSection(CustomSmileSection):
    """Mirror of the probe's ``ProbeCustomSmileSection``."""

    def __init__(self, source: SmileSection, atm: float) -> None:
        super().__init__(
            exercise_date=source.exercise_date(),
            day_counter=source.day_counter(),
            reference_date=source.reference_date(),
            volatility_type=source.volatility_type(),
            shift=source.shift(),
        )
        self._source = source
        self._atm = atm

    def min_strike(self) -> float:
        return self._source.min_strike()

    def max_strike(self) -> float:
        return self._source.max_strike()

    def atm_level(self) -> float:
        return self._atm

    def _volatility_impl(self, strike: float) -> float:
        return self._source.volatility(strike)

    def inverse_digital_call(self, price: float, discount: float = 1.0) -> float:
        # probe.cpp ProbeCustomSmileSection::inverseDigitalCall, verbatim.
        return self._atm * math.exp(-(price / discount - 0.5))


class ProbeCustomSmileFactory(CustomSmileFactory):
    def smile_section(self, source: SmileSection, atm: float) -> CustomSmileSection:
        return ProbeCustomSmileSection(source, atm)


def _build(section: dict[str, Any], *, factory: bool = True) -> MarkovFunctional:
    custom = bool(section["custom_smile"])
    dc = Actual365Fixed()
    yts = FlatForward(_TODAY, SimpleQuote(0.03), dc)
    cal = TARGET()
    expiries = [cal.advance_period(_TODAY, Period(n, TimeUnit.Years)) for n in (1, 2, 3)]
    tenor = Period(int(section["tenor_years"]), TimeUnit.Years)
    adjustments = Adjustments.NoPayoffExtrapolation
    if custom:
        adjustments |= Adjustments.CustomSmile
    return MarkovFunctional(
        yts,
        _REVERSION,
        expiries[:2],
        [0.01] * 3,
        ConstantSwaptionVolatility(
            reference_date=_TODAY,
            calendar=cal,
            business_day_convention=BusinessDayConvention.ModifiedFollowing,
            volatility=0.20,
            day_counter=dc,
            volatility_type=VolatilityType.ShiftedLognormal,
            shift=float(section["shift"]),
        ),
        expiries,
        [tenor] * 3,
        EuriborSwapIsdaFixA(tenor, yts, yts),
        MarkovFunctionalSettings(
            y_grid_points=32,
            y_std_devs=5.0,
            gauss_hermite_points=16,
            lower_rate_bound=0.001,
            upper_rate_bound=1.5,
            adjustments=adjustments,
            custom_smile_factory=ProbeCustomSmileFactory() if custom and factory else None,
        ),
    )


@pytest.mark.parametrize("key", [k for k in _REF if k != "today_serial"])
def test_against_cpp(key: str) -> None:
    """With swaps of 10 years C++ adds nine calibration points to the three given, with 1 year none."""
    section = _REF[key]
    model = _build(section)
    assert model.get_numeraire_date().serial_number() == section["numeraire_date_serial"]
    expiries = [d.serial_number() for d in model.model_outputs().expiries]
    assert len(expiries) == section["n_calibration_points"]
    assert expiries == section["calibration_expiry_serials"]
    tight(model.numeraire_time(), section["numeraire_time"])
    for row in section["numeraire"]:
        tight(
            model.numeraire(row["t"], row["y"]),
            row["value"],
            reason=f"{key} numeraire(t={row['t']}, y={row['y']})",
        )
    for row in section["zerobond_t0"]:
        tight(model.zerobond(row["T"], 0.0, 0.0), row["value"], reason=f"{key} zerobond(T={row['T']})")
    process = model.state_process()
    assert isinstance(process, MfStateProcess)
    for row in section["state_process_std_dev"]:
        tight(
            process.std_deviation_1d(row["t0"], 0.0, row["dt"]),
            row["value"],
            reason=f"{key} stdDeviation(t0={row['t0']}, dt={row['dt']})",
        )


def test_the_shift_is_not_discarded() -> None:
    """A port that accepted `shift` and dropped it would give baseline == shifted."""
    baseline = [row["value"] for row in _REF["baseline_1y"]["numeraire"]]
    shifted = [row["value"] for row in _REF["shifted_1y"]["numeraire"]]
    assert baseline != shifted

    got_baseline = _build(_REF["baseline_1y"])
    got_shifted = _build(_REF["shifted_1y"])
    assert [
        got_baseline.numeraire(r["t"], r["y"]) for r in _REF["baseline_1y"]["numeraire"]
    ] != [got_shifted.numeraire(r["t"], r["y"]) for r in _REF["shifted_1y"]["numeraire"]]


def test_the_custom_smile_branch_is_taken() -> None:
    """Likewise: a port that ignored the factory would give baseline == custom."""
    baseline = [row["value"] for row in _REF["baseline_1y"]["numeraire"]]
    custom = [row["value"] for row in _REF["custom_smile_1y"]["numeraire"]]
    assert baseline != custom

    got_baseline = _build(_REF["baseline_1y"])
    got_custom = _build(_REF["custom_smile_1y"])
    assert [
        got_baseline.numeraire(r["t"], r["y"]) for r in _REF["baseline_1y"]["numeraire"]
    ] != [
        got_custom.numeraire(r["t"], r["y"]) for r in _REF["custom_smile_1y"]["numeraire"]
    ]


def test_custom_smile_requires_a_factory() -> None:
    with pytest.raises(LibraryException, match="missing CustomSmileFactory"):
        _build(_REF["custom_smile_1y"], factory=False)
