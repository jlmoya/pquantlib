"""Forward-rate agreement on a curve whose quotes get their values later.

# C++ parity: test-suite/forwardrateagreement.cpp (v1.44.1).
"""

from __future__ import annotations

import pytest

from pquantlib.indexes.ibor.usd_libor import USDLibor
from pquantlib.instruments.forward_rate_agreement import ForwardRateAgreement
from pquantlib.math.interpolations.cubic_interpolation import Cubic
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.position import PositionType
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.bootstrap_helper import PillarChoice
from pquantlib.termstructures.yield_.fra_rate_helper import FraRateHelper
from pquantlib.termstructures.yield_.piecewise_yield_curve import PiecewiseYieldCurve
from pquantlib.termstructures.yield_.yield_traits import ForwardRate
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit


@pytest.mark.parametrize("use_indexed_fra", [True, False])
def test_construction_without_a_curve(use_indexed_fra: bool) -> None:
    """C++ has the indexed helpers, or the others if it is built with ``QL_USE_INDEXED_COUPON``."""
    today = ObservableSettings().evaluation_date_or_today()
    index = USDLibor(Period(3, TimeUnit.Months))
    settlement_date = index.fixing_calendar().advance(today, index.fixing_days(), TimeUnit.Days)

    quotes = [SimpleQuote(), SimpleQuote(), SimpleQuote()]
    helpers = [
        FraRateHelper(
            quote,
            period_to_start=Period(i + 1, TimeUnit.Years),
            ibor_index=index,
            pillar=PillarChoice.LastRelevantDate,
            use_indexed_coupon=use_indexed_fra,
        )
        for i, quote in enumerate(quotes)
    ]
    curve = PiecewiseYieldCurve(ForwardRate, today, helpers, index.day_counter(), interpolator=Cubic())
    index_on_curve = index.clone(curve)

    # the index gives the maturity
    fra = ForwardRateAgreement(
        index_on_curve,
        settlement_date + Period(12, TimeUnit.Months),
        PositionType.Long,
        0.0,
        1.0,
        discount_curve=curve,
    )

    for quote, value in zip(quotes, (0.01, 0.02, 0.03), strict=True):
        quote.set_value(value)

    assert abs(fra.forward_rate().rate() - 0.01) <= 1e-6

    fra2 = ForwardRateAgreement(
        index_on_curve,
        settlement_date + Period(12, TimeUnit.Months),
        PositionType.Long,
        0.0,
        1.0,
        maturity_date=settlement_date + Period(15, TimeUnit.Months),
        discount_curve=curve,
    )
    assert abs(fra2.forward_rate().rate() - 0.01) <= 1e-6
