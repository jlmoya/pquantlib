"""What the discretized assets refuse, with the texts of C++.

Reference: migration-harness/references/java/methods/lattices/lattice/messages.json
"""

from __future__ import annotations

from typing import Any

import pytest

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.instruments.fixed_vs_floating_swap import FixedVsFloatingSwapArguments
from pquantlib.methods.lattices.discretized_asset import CouponAdjustment
from pquantlib.methods.lattices.discretized_swap import DiscretizedSwap
from pquantlib.testing.reference_reader import load
from pquantlib.time.date import Date
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit
from tests.outcomes import outcome

_CASES: list[dict[str, Any]] = load("java/methods/lattices/lattice/messages")["cases"]
_TODAY = Date.from_ymd(16, Month.September, 2015)


@pytest.mark.parametrize("case", _CASES, ids=[c["name"] for c in _CASES])
def test_adjustments_of_a_swap(case: dict[str, Any]) -> None:
    arguments = FixedVsFloatingSwapArguments()
    arguments.fixed_reset_dates = [_TODAY + Period(i, TimeUnit.Years) for i in range(2)]
    arguments.fixed_pay_dates = [_TODAY + Period(i + 1, TimeUnit.Years) for i in range(2)]
    arguments.floating_reset_dates = [_TODAY + Period(6 * i, TimeUnit.Months) for i in range(4)]
    arguments.floating_pay_dates = [_TODAY + Period(6 * i + 6, TimeUnit.Months) for i in range(4)]
    sizes = case["inputs"]
    result = outcome(
        lambda: DiscretizedSwap(
            arguments,
            _TODAY,
            Actual365Fixed(),
            [CouponAdjustment.Pre] * sizes["fixed"],
            [CouponAdjustment.Post] * sizes["floating"],
        )
    )
    assert (result if isinstance(result, str) else "none") == case["expected"]
