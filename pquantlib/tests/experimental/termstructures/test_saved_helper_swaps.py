"""Saved and current swap values from QuantLib v1.44.1 after a date roll and relink."""

from __future__ import annotations

import weakref

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.experimental.termstructures.cross_currency_rate_helpers import (
    ConstNotionalCrossCurrencyBasisSwapRateHelper,
    ConstNotionalCrossCurrencySwapRateHelper,
    MtMCrossCurrencyBasisSwapRateHelper,
)
from pquantlib.experimental.termstructures.overnight_indexed_funding_rate_helper import (
    OvernightIndexedFundingRateHelper,
)
from pquantlib.indexes.ibor.euribor import Euribor3M
from pquantlib.indexes.ibor.sofr import Sofr
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.termstructures.relinkable_yield_term_structure import RelinkableYieldTermStructure
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.testing import tolerance
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendars.target import TARGET
from pquantlib.time.date import Date
from pquantlib.time.frequency import Frequency
from pquantlib.time.month import Month
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

_TODAY = Date.from_ymd(29, Month.January, 2025)
_TENOR = Period(17, TimeUnit.Months)
_CONVENTION = BusinessDayConvention.ModifiedFollowing


def _flat(rate: float) -> FlatForward:
    return FlatForward(_TODAY, rate, Actual365Fixed())


def _check_relink(
    helper: OvernightIndexedFundingRateHelper
    | ConstNotionalCrossCurrencyBasisSwapRateHelper
    | MtMCrossCurrencyBasisSwapRateHelper
    | ConstNotionalCrossCurrencySwapRateHelper,
    forecast: RelinkableYieldTermStructure,
    same_date: float,
    before_relink: float,
    saved_npv: float,
    current_npv: float,
    quote: float,
    pillar: int,
) -> None:
    first, second = _flat(0.03), _flat(0.06)
    helper.set_term_structure(first)
    saved = helper.swap()
    dates = [cf.date() for cf in saved.leg(0)]
    helper.set_term_structure(second)
    assert helper.swap() is saved
    tolerance.tight(saved.npv(), same_date)
    helper.set_term_structure(first)
    forecast.link_to(_flat(0.05))
    tolerance.tight(saved.npv(), before_relink)

    ObservableSettings().evaluation_date = _TODAY + 1
    current = helper.swap()
    assert current is not saved
    tolerance.tight(saved.npv(), before_relink)
    helper.set_term_structure(second)
    assert helper.swap() is current
    assert helper.pillar_date().serial == pillar
    assert [cf.date() for cf in saved.leg(0)] == dates
    tolerance.tight(current.npv(), current_npv)
    tolerance.tight(helper.implied_quote(), quote)
    tolerance.tight(saved.npv(), saved_npv)
    saved.recalculate()
    tolerance.tight(saved.npv(), saved_npv)
    assert not second.observers()
    previous = weakref.ref(saved)
    del saved
    assert previous() is None


def test_saved_funding_swap() -> None:
    ObservableSettings().evaluation_date = _TODAY
    forecast = RelinkableYieldTermStructure(_flat(0.04))
    helper = OvernightIndexedFundingRateHelper(
        0.0, _TENOR, 2, TARGET(), _CONVENTION, True, Sofr(forecast),
        Period(3, TimeUnit.Months), Actual365Fixed(), 2,
    )
    _check_relink(
        helper, forecast, 2.7584697001654668, -2.7000217478523894,
        1.4203257403241718, 1.483455204495117, 0.011059362997296466, 46210,
    )


def test_saved_basis_swap() -> None:
    ObservableSettings().evaluation_date = _TODAY
    forecast = RelinkableYieldTermStructure(_flat(0.04))
    helper = ConstNotionalCrossCurrencyBasisSwapRateHelper(
        0.0, _TENOR, 3, TARGET(), _CONVENTION, True, Euribor3M(_flat(0.02)),
        Sofr(forecast), forecast, False, True, Frequency.Quarterly, 2,
    )
    _check_relink(
        helper, forecast, 0.05419519208718894, 0.013819420240961435,
        0.054184306865937164, 0.054380886979905459, 0.03984120331099647, 46211,
    )


def test_saved_basis_swap_with_base_collateral() -> None:
    ObservableSettings().evaluation_date = _TODAY
    forecast = RelinkableYieldTermStructure(_flat(0.04))
    helper = ConstNotionalCrossCurrencyBasisSwapRateHelper(
        0.0, _TENOR, 3, TARGET(), _CONVENTION, True, Euribor3M(_flat(0.03)),
        Sofr(forecast), forecast, True, True, Frequency.Quarterly, 2,
    )
    _check_relink(
        helper, forecast, -0.01341881809770863, 0.05511064379829575,
        0.013709094066623618, 0.013763222936699437, 0.009998742694055452, 46211,
    )


def test_saved_mtm_swap() -> None:
    ObservableSettings().evaluation_date = _TODAY
    forecast = RelinkableYieldTermStructure(_flat(0.04))
    helper = MtMCrossCurrencyBasisSwapRateHelper(
        0.0, _TENOR, 3, TARGET(), _CONVENTION, True, Euribor3M(_flat(0.02)),
        Sofr(forecast), forecast, False, True, True, Frequency.Quarterly, 2,
    )
    _check_relink(
        helper, forecast, 0.054840173518445404, 0.01365614340773948,
        0.054505419594052799, 0.054705840088872054, 0.039841370407721434, 46211,
    )


def test_saved_fixed_vs_floating_swap() -> None:
    ObservableSettings().evaluation_date = _TODAY
    forecast = RelinkableYieldTermStructure(_flat(0.04))
    helper = ConstNotionalCrossCurrencySwapRateHelper(
        0.035, _TENOR, 3, TARGET(), _CONVENTION, True, Frequency.Semiannual,
        Actual365Fixed(), Sofr(forecast), forecast, False, 2, None, Frequency.Quarterly,
    )
    _check_relink(
        helper, forecast, 0.067767245480062702, 0.027689934658140396,
        0.067756360258810933, 0.068003035993027053, 0.060871713179031207, 46211,
    )
