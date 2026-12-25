"""Both optionlet strippers, optionlet by optionlet, on the market data of the C++ test suite."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.indexes.ibor.euribor import Euribor
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.termstructures.volatility.capfloor.cap_floor_term_vol_curve import CapFloorTermVolCurve
from pquantlib.termstructures.volatility.capfloor.cap_floor_term_vol_surface import CapFloorTermVolSurface
from pquantlib.termstructures.volatility.optionlet.optionlet_stripper import OptionletStripper
from pquantlib.termstructures.volatility.optionlet.optionlet_stripper_1 import OptionletStripper1
from pquantlib.termstructures.volatility.optionlet.optionlet_stripper_2 import OptionletStripper2
from pquantlib.termstructures.volatility.volatility_type import VolatilityType
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.termstructures.yield_.interpolated_zero_curve import InterpolatedZeroCurve
from pquantlib.testing.reference_reader import load
from pquantlib.testing.tolerance import custom, tight
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

_CASES = {c["name"]: c for c in load("java/termstructures/volatility/optionlet/stripper")["cases"]}


def _anchor(inputs: dict[str, Any]) -> dict[str, Any]:
    return {
        "settlement_days": 0,
        "calendar": TARGET(),
        "business_day_convention": BusinessDayConvention.Following,
        "option_tenors": [
            Period(m // 12, TimeUnit.Years) if m % 12 == 0 else Period(m, TimeUnit.Months)
            for m in inputs["tenors_in_months"]
        ],
        "day_counter": Actual365Fixed(),
    }


def _surface(inputs: dict[str, Any]) -> CapFloorTermVolSurface:
    vols, n = [v / inputs["scale"] for v in inputs["volatilities"]], len(inputs["strikes"])
    rows = [vols[i : i + n] for i in range(0, len(vols), n)]
    return CapFloorTermVolSurface(strikes=inputs["strikes"], volatilities=rows, **_anchor(inputs))


def _zero_curve(inputs: dict[str, Any], name: str) -> InterpolatedZeroCurve:
    return InterpolatedZeroCurve(
        [Date(d) for d in inputs[f"{name}_dates"]], inputs[f"{name}_rates"], Actual365Fixed(), TARGET()
    )


def _build(name: str, inputs: dict[str, Any]) -> OptionletStripper:
    six_months = Period(6, TimeUnit.Months)
    if name.startswith("lognormal"):
        curve = FlatForward.from_rate(Date(inputs["evaluation_date"]), inputs["flat_rate"], Actual365Fixed())
        first = OptionletStripper1(_surface(inputs), Euribor(six_months, curve), accuracy=1.0e-6)
        if "atm_volatilities" not in inputs:
            return first
        return OptionletStripper2(
            optionlet_stripper_1=first,
            atm_cap_floor_term_vol_curve=CapFloorTermVolCurve(vols=inputs["atm_volatilities"], **_anchor(inputs)),
        )
    normal = name.startswith("normal")
    return OptionletStripper1(
        _surface(inputs),
        Euribor(six_months, _zero_curve(inputs, "forward")),
        switch_strike=0.01 if name.endswith("switch_at_1_percent") else None,
        accuracy=1.0e-6,
        max_iter=100,
        discount_curve=_zero_curve(inputs, "discount"),
        volatility_type=VolatilityType.Normal if normal else VolatilityType.ShiftedLognormal,
        displacement=0.0 if normal else 0.03,
        dont_throw=not normal,
    )


def _list(what: str, actual: Sequence[float], expected: Sequence[float]) -> None:
    for i, (value, cpp) in enumerate(zip(actual, expected, strict=True)):
        tight(value, cpp, reason=f"{what} {i}")


def _rows(what: str, actual: Sequence[Sequence[float]], expected: Sequence[Sequence[float]]) -> None:
    for i, (row, cpp_row) in enumerate(zip(actual, expected, strict=True)):
        for j, (value, cpp) in enumerate(zip(row, cpp_row, strict=True)):
            # many optionlets cost less than 1e-10, so the usual absolute tolerance would accept any price
            custom(value, cpp, abs_tol=1e-16, rel_tol=1e-12, reason=f"{what} {i} {j}")


@pytest.mark.parametrize("name", list(_CASES))
def test_matches_cpp(name: str, subtests: pytest.Subtests) -> None:
    inputs, cpp = _CASES[name]["inputs"], _CASES[name]["expected"]
    ObservableSettings().evaluation_date = Date(inputs["evaluation_date"])
    s = _build(name, inputs)
    n = len(cpp["tenors_in_months"])
    checked = {"tenors_in_months", "fixing_dates", "payment_dates", "strikes", "volatilities"}

    with subtests.test("dates"):
        assert [(p.length, p.units) for p in s.optionlet_fixing_tenors()] == [
            (m, TimeUnit.Months) for m in cpp["tenors_in_months"]
        ]
        assert [d.serial_number() for d in s.optionlet_fixing_dates()] == cpp["fixing_dates"]
        assert [d.serial_number() for d in s.optionlet_payment_dates()] == cpp["payment_dates"]
    lists: dict[str, Sequence[float]] = {
        "fixing_times": s.optionlet_fixing_times(),
        "accrual_periods": s.optionlet_accrual_periods(),
        "atm_rates": s.atm_optionlet_rates(),
    }
    matrices: dict[str, Sequence[Sequence[float]]] = {}
    if isinstance(s, OptionletStripper1):
        lists["switch_strike"] = [s.switch_strike()]
        matrices["cap_floor_volatilities"] = s.cap_floor_volatilities()
        matrices["cap_floor_prices"] = s.cap_floor_prices()
        matrices["optionlet_prices"] = s.optionlet_prices()
    elif isinstance(s, OptionletStripper2):
        lists |= {
            "atm_strikes": s.atm_cap_floor_strikes(),
            "atm_prices": s.atm_cap_floor_prices(),
            "spreads": s.spreads_vol(),
        }
    assert checked | lists.keys() | matrices.keys() == cpp.keys()
    for what, values in lists.items():
        with subtests.test(what):
            _list(what, values, cpp[what] if isinstance(cpp[what], list) else [cpp[what]])
    for what, rows in matrices.items():
        with subtests.test(what):
            _rows(what, rows, cpp[what])
    for i in range(n):
        with subtests.test(f"strikes {i}"):
            _list("strikes", s.optionlet_strikes(i), cpp["strikes"][i])
        for j, (value, expected) in enumerate(
            zip(s.optionlet_volatilities(i), cpp["volatilities"][i], strict=True)
        ):
            with subtests.test(f"volatility {i} {j}"):
                tight(value, expected)
