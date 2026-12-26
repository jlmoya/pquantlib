"""Cross-validate SmileSectionRNDCalculator against C++ v1.44.1.

Reference: ``migration-harness/references/v143/smilesection/rnd``.

Each probe case carries its smile, grid parameters and abscissa, so the sweeps
below reconstruct the case rather than restating it. Four smiles are covered: a
flat section and three SVI shapes, one of them steeply skewed and off-centre,
where a wrong finite-difference gap or a mishandled wing shows up first.

Two properties the class is easy to get wrong are asserted directly rather than
inferred from agreement: ``pdf``/``cdf`` must be independent of ``n_strikes`` /
``n_std`` because they never build the grid, and ``invcdf`` beyond the surviving
range of the grid must clamp onto its endpoints rather than extrapolate.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.experimental.volatility.svi_smile_section import SviSmileSection
from pquantlib.methods.finitedifferences.utilities.smile_section_rnd_calculator import (
    SmileSectionRNDCalculator,
)
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.termstructures.volatility.atm_smile_section import AtmSmileSection
from pquantlib.termstructures.volatility.flat_smile_section import FlatSmileSection
from pquantlib.termstructures.volatility.smile_section import SmileSection
from pquantlib.testing import reference_reader, tolerance
from pquantlib.time.date import Date
from pquantlib.time.month import Month

TODAY = Date.from_ymd(1, Month.March, 2025)
MATURITY = Date.from_ymd(1, Month.March, 2026)


def _check(actual: float, expected: float, *, what: str) -> None:
    tolerance.exact(actual, expected, reason=what)


@pytest.fixture(autouse=True)
def _set_eval_date() -> None:  # pyright: ignore[reportUnusedFunction]
    ObservableSettings().evaluation_date = TODAY


@pytest.fixture(scope="module")
def cpp() -> dict[str, Any]:
    return reference_reader.load("v143/smilesection/rnd")


# --- smiles: mirror the probe's definitions exactly --------------------------


def _flat_smile(atm: float) -> SmileSection:
    return FlatSmileSection(
        volatility=0.20,
        exercise_date=MATURITY,
        day_counter=Actual365Fixed(),
        reference_date=TODAY,
        atm_level=atm,
    )


def _flat_smile_without_atm() -> SmileSection:
    return FlatSmileSection(
        volatility=0.20,
        exercise_date=MATURITY,
        day_counter=Actual365Fixed(),
        reference_date=TODAY,
    )


def _svi_smile(
    forward: float, params: tuple[float, float, float, float, float]
) -> SmileSection:
    t = Actual365Fixed().year_fraction(TODAY, MATURITY)
    return SviSmileSection(forward=forward, svi_params=params, exercise_time=t)


def _smile_for(name: str) -> SmileSection:
    match name:
        case "flat":
            return _flat_smile(100.0)
        case "svi1":
            return _svi_smile(100.0, (0.04, 0.10, 0.30, -0.40, 0.0))
        case "svi2":
            return _svi_smile(96.0, (0.02, 0.08, 0.25, -0.30, 0.0))
        case "svi_steep":
            return _svi_smile(100.0, (0.03, 0.25, 0.15, -0.75, -0.10))
        case _:
            raise AssertionError(f"unknown smile: {name}")


def _calculator_for(inputs: dict[str, Any]) -> SmileSectionRNDCalculator:
    return SmileSectionRNDCalculator(
        _smile_for(str(inputs["smile"])),
        int(inputs["n_strikes"]),
        float(inputs["n_std"]),
    )


# --- pdf / cdf ---------------------------------------------------------------


def test_pdf_and_cdf(cpp: dict[str, Any]) -> None:
    """Density and cumulative probability across the strike ladder, per smile."""
    checked = 0
    for name, case in cpp.items():
        if "_pdf_cdf_" not in name:
            continue
        inputs, expected = case["inputs"], case["expected"]
        rnd = _calculator_for(inputs)
        x = float(inputs["x"])
        t = float(inputs["t"])

        _check(rnd.pdf(x, t), float(expected["pdf"]), what=f"{name}: pdf")
        _check(rnd.cdf(x, t), float(expected["cdf"]), what=f"{name}: cdf")
        _check(
            _smile_for(str(inputs["smile"])).volatility(math.exp(x)),
            float(expected["smile_volatility"]),
            what=f"{name}: smile volatility",
        )
        checked += 1
    assert checked >= 40, f"expected pdf/cdf cases in the reference, got {checked}"


# --- invcdf ------------------------------------------------------------------


def test_invcdf(cpp: dict[str, Any]) -> None:
    """The quantile function across the probability ladder.

    Includes the extreme tails where the grid clamp bites and the coarse grids
    (``n_strikes`` 4 and 8) where the spline's own algorithm dominates.
    """
    checked = 0
    for name, case in cpp.items():
        if "_invcdf_" not in name or "rejects" in name:
            continue
        inputs, expected = case["inputs"], case["expected"]
        rnd = _calculator_for(inputs)
        q = rnd.invcdf(float(inputs["p"]), float(inputs["t"]))
        _check(q, float(expected["invcdf"]), what=f"{name}: invcdf")
        _check(math.exp(q), float(expected["strike"]), what=f"{name}: strike")
        checked += 1
    assert checked >= 40, f"expected invcdf cases in the reference, got {checked}"


# --- grid --------------------------------------------------------------------


def test_grid_endpoints(cpp: dict[str, Any]) -> None:
    """The surviving grid endpoints, reached through the ``invcdf`` clamp.

    The grid is private, so ``invcdf`` at 1e-12 and 1 - 1e-12 returning exactly
    its first and last node is the sharpest available pin on how it was built.
    """
    checked = 0
    for name, case in cpp.items():
        if not name.endswith("_grid_endpoints"):
            continue
        inputs, expected = case["inputs"], case["expected"]
        smile = _smile_for(str(inputs["smile"]))
        rnd = _calculator_for(inputs)

        _check(smile.atm_level(), float(expected["atm_level"]), what=f"{name}: atm")
        _check(
            smile.exercise_time(),
            float(expected["exercise_time"]),
            what=f"{name}: exercise time",
        )
        _check(
            smile.volatility(smile.atm_level()),
            float(expected["sigma_atm"]),
            what=f"{name}: sigma atm",
        )

        for p, end in ((1.0e-12, "min"), (1.0 - 1.0e-12, "max")):
            x = rnd.invcdf(p)
            _check(x, float(expected[f"invcdf_at_p_{end}"]), what=f"{name}: p {end}")
            _check(math.exp(x), float(expected[f"strike_at_p_{end}"]), what=f"{name}: strike at p {end}")
        checked += 1
    assert checked >= 4, f"expected grid-endpoint cases in the reference, got {checked}"


def test_pdf_and_cdf_are_grid_independent(cpp: dict[str, Any]) -> None:
    """``pdf``/``cdf`` never build the grid, so its parameters cannot matter.

    A port that eagerly initialised and then read off the spline would pass
    every other case here and fail this one.
    """
    checked = 0
    for name, case in cpp.items():
        if not name.endswith("_grid_independent_pdf_cdf"):
            continue
        inputs, expected = case["inputs"], case["expected"]
        smile_name = str(inputs["smile"])
        grid_a, grid_b = inputs["grid_a"], inputs["grid_b"]
        x = float(inputs["x"])
        t = float(inputs["t"])
        a = SmileSectionRNDCalculator(
            _smile_for(smile_name), int(grid_a["n_strikes"]), float(grid_a["n_std"])
        )
        b = SmileSectionRNDCalculator(
            _smile_for(smile_name), int(grid_b["n_strikes"]), float(grid_b["n_std"])
        )
        _check(a.pdf(x, t), float(expected["pdf_grid_a"]), what=f"{name}: pdf a")
        _check(b.pdf(x, t), float(expected["pdf_grid_b"]), what=f"{name}: pdf b")
        _check(a.cdf(x, t), float(expected["cdf_grid_a"]), what=f"{name}: cdf a")
        _check(b.cdf(x, t), float(expected["cdf_grid_b"]), what=f"{name}: cdf b")

        # The claim of this case: the grid parameters must not touch pdf/cdf
        # at all.
        tolerance.exact(a.pdf(x, t), b.pdf(x, t))
        tolerance.exact(a.cdf(x, t), b.cdf(x, t))
        checked += 1
    assert checked >= 4, f"expected grid-independence cases, got {checked}"


# --- overloads ---------------------------------------------------------------


def test_overloads_agree(cpp: dict[str, Any]) -> None:
    """The time-defaulting overloads equal the explicit ones at the smile's own time."""
    checked = 0
    for name, case in cpp.items():
        if not name.endswith("_overloads_agree"):
            continue
        inputs, expected = case["inputs"], case["expected"]
        rnd = _calculator_for(inputs)
        x = float(inputs["x"])
        p = float(inputs["p"])
        t = float(inputs["t"])

        _check(rnd.pdf(x), float(expected["pdf_1arg"]), what=f"{name}: pdf 1-arg")
        _check(rnd.pdf(x, t), float(expected["pdf_2arg"]), what=f"{name}: pdf 2-arg")
        _check(rnd.cdf(x), float(expected["cdf_1arg"]), what=f"{name}: cdf 1-arg")
        _check(rnd.cdf(x, t), float(expected["cdf_2arg"]), what=f"{name}: cdf 2-arg")
        _check(rnd.invcdf(p), float(expected["invcdf_1arg"]), what=f"{name}: inv 1-arg")
        _check(rnd.invcdf(p, t), float(expected["invcdf_2arg"]), what=f"{name}: inv 2-arg")

        # The claim of this case: the two forms agree bit for bit.
        tolerance.exact(rnd.pdf(x), rnd.pdf(x, t))
        tolerance.exact(rnd.cdf(x), rnd.cdf(x, t))
        tolerance.exact(rnd.invcdf(p), rnd.invcdf(p, t))
        checked += 1
    assert checked == 4, f"expected one overload case per smile, got {checked}"


# --- AtmSmileSection wrapping ------------------------------------------------


def test_atm_smile_section_wrapping_matches_direct(cpp: dict[str, Any]) -> None:
    """Wrapping an ATM-less smile must reproduce the directly-built one exactly.

    That is the documented way to satisfy the calculator's ATM requirement, so
    a discrepancy would make the documentation wrong rather than merely
    imprecise.
    """
    case = cpp["flat_via_atmsmilesection_matches_direct"]
    inputs, expected = case["inputs"], case["expected"]
    n_strikes = int(inputs["n_strikes"])
    n_std = float(inputs["n_std"])
    x = float(inputs["x"])
    p = float(inputs["p"])
    fwd = float(inputs["forward"])

    wrapper = AtmSmileSection(base=_flat_smile_without_atm(), atm=fwd)
    wrapped = SmileSectionRNDCalculator(wrapper, n_strikes, n_std)
    direct = SmileSectionRNDCalculator(_flat_smile(fwd), n_strikes, n_std)

    # The wrapper must expose the base's exercise time and the supplied ATM.
    _check(
        wrapper.exercise_time(),
        float(expected["wrapped_exercise_time"]),
        what="wrapped exercise time",
    )
    _check(
        wrapper.atm_level(), float(expected["wrapped_atm_level"]), what="wrapped atm level"
    )

    _check(wrapped.pdf(x), float(expected["pdf_wrapped"]), what="pdf wrapped")
    _check(direct.pdf(x), float(expected["pdf_direct"]), what="pdf direct")
    _check(wrapped.cdf(x), float(expected["cdf_wrapped"]), what="cdf wrapped")
    _check(direct.cdf(x), float(expected["cdf_direct"]), what="cdf direct")
    _check(wrapped.invcdf(p), float(expected["invcdf_wrapped"]), what="inv wrapped")
    _check(direct.invcdf(p), float(expected["invcdf_direct"]), what="inv direct")

    # The claim of this case: wrapping reproduces the direct construction.
    tolerance.exact(wrapped.pdf(x), direct.pdf(x))
    tolerance.exact(wrapped.cdf(x), direct.cdf(x))
    tolerance.exact(wrapped.invcdf(p), direct.invcdf(p))


# --- guards ------------------------------------------------------------------


def _expected_throws(cpp: dict[str, Any], case_name: str) -> bool:
    return bool(cpp[case_name]["expected"]["throws"])


def _throws(f: Callable[[], object]) -> bool:
    try:
        f()
    except LibraryException:
        return True
    return False


@pytest.mark.parametrize(
    ("case_name", "action"),
    [
        ("ctor_rejects_n_strikes_3", lambda: SmileSectionRNDCalculator(_flat_smile(100.0), 3, 5.0)),
        ("ctor_accepts_n_strikes_4", lambda: SmileSectionRNDCalculator(_flat_smile(100.0), 4, 5.0)),
        ("ctor_rejects_n_std_zero", lambda: SmileSectionRNDCalculator(_flat_smile(100.0), 200, 0.0)),
        (
            "ctor_rejects_n_std_negative",
            lambda: SmileSectionRNDCalculator(_flat_smile(100.0), 200, -1.0),
        ),
        ("invcdf_rejects_p_zero", lambda: SmileSectionRNDCalculator(_flat_smile(100.0)).invcdf(0.0)),
        ("invcdf_rejects_p_one", lambda: SmileSectionRNDCalculator(_flat_smile(100.0)).invcdf(1.0)),
        (
            "invcdf_rejects_p_negative",
            lambda: SmileSectionRNDCalculator(_flat_smile(100.0)).invcdf(-0.25),
        ),
        (
            "pdf_rejects_time_mismatch",
            lambda: SmileSectionRNDCalculator(_flat_smile(100.0)).pdf(math.log(100.0), 0.5),
        ),
        (
            "cdf_rejects_time_mismatch",
            lambda: SmileSectionRNDCalculator(_flat_smile(100.0)).cdf(math.log(100.0), 0.5),
        ),
        (
            "invcdf_rejects_time_mismatch",
            lambda: SmileSectionRNDCalculator(_flat_smile(100.0)).invcdf(0.5, 2.0),
        ),
        (
            "invcdf_rejects_missing_atm_level",
            lambda: SmileSectionRNDCalculator(_flat_smile_without_atm()).invcdf(0.5),
        ),
        (
            "cdf_rejects_missing_atm_level",
            lambda: SmileSectionRNDCalculator(_flat_smile_without_atm()).cdf(math.log(100.0)),
        ),
        (
            "pdf_rejects_missing_atm_level",
            lambda: SmileSectionRNDCalculator(_flat_smile_without_atm()).pdf(math.log(100.0)),
        ),
    ],
)
def test_guards(cpp: dict[str, Any], case_name: str, action: Callable[[], object]) -> None:
    """Each guard behaves exactly as the probe recorded C++ behaving.

    Tying the assertion to the reference rather than to a hard-coded ``True``
    means the test tracks C++ if upstream changes its mind — and it is what
    makes ``ctor_accepts_n_strikes_4`` (which must *not* throw) part of the
    same sweep.
    """
    assert _throws(action) is _expected_throws(cpp, case_name)


def test_null_smile_guard_has_no_python_analogue(cpp: dict[str, Any]) -> None:
    """C++ rejects a null SmileSection; the typed parameter here cannot be one.

    The probe records the case, so it is acknowledged rather than silently
    dropped: an ``ext::shared_ptr<SmileSection>`` can be empty and the class
    dereferences it, whereas a ``SmileSection`` parameter statically excludes
    ``None``. This port therefore has no runtime check to exercise.
    """
    assert _expected_throws(cpp, "ctor_rejects_null_smile")


def test_guard_messages(cpp: dict[str, Any]) -> None:
    """The probe also pins the message substrings C++ produces."""
    with pytest.raises(LibraryException, match="at least 4 strikes required"):
        SmileSectionRNDCalculator(_flat_smile(100.0), 3, 5.0)
    with pytest.raises(LibraryException, match="nStd must be positive"):
        SmileSectionRNDCalculator(_flat_smile(100.0), 200, 0.0)
    with pytest.raises(LibraryException, match=r"p must be in \(0, 1\)"):
        SmileSectionRNDCalculator(_flat_smile(100.0)).invcdf(0.0)
    with pytest.raises(LibraryException, match="does not match smile exercise time"):
        SmileSectionRNDCalculator(_flat_smile(100.0)).cdf(math.log(100.0), 0.5)
    with pytest.raises(LibraryException, match="wrap with AtmSmileSection"):
        SmileSectionRNDCalculator(_flat_smile_without_atm()).invcdf(0.5)
    with pytest.raises(LibraryException, match="smile section must provide atm level"):
        SmileSectionRNDCalculator(_flat_smile_without_atm()).cdf(math.log(100.0))
    assert cpp["invcdf_rejects_missing_atm_level"]["expected"][
        "message_contains_substring"
    ]


def test_invcdf_atm_check_precedes_p_check(cpp: dict[str, Any]) -> None:
    """``invcdf`` builds the grid before range-checking ``p``.

    So on an ATM-less smile an out-of-range probability is reported as the
    missing ATM level, not as a bad probability. The ordering is the only
    reason this is observable at all.
    """
    expected = cpp["invcdf_atm_check_precedes_p_check"]["expected"]
    assert expected["throws"] is True
    assert expected["message_contains_atm_substring"] is True
    assert expected["message_contains_p_range_substring"] is False

    with pytest.raises(LibraryException) as excinfo:
        SmileSectionRNDCalculator(_flat_smile_without_atm()).invcdf(-1.0)
    message = str(excinfo.value)
    assert "wrap with AtmSmileSection" in message
    assert "p must be in (0, 1)" not in message
