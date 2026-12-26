"""FraRateHelper — bootstrap Forward Rate Agreement quote.

# C++ parity: ql/termstructures/yield/ratehelpers.{hpp,cpp} class FraRateHelper.

The dates follow the evaluation date when the start is given as a period, as months
or as a number of IMM dates; with ``start_date`` and ``end_date`` they are fixed.

``use_indexed_coupon`` switches between the fixing of the index and the par rate
``(d(t_start)/d(t_end) - 1) / yearFraction``.
"""

from __future__ import annotations

from pquantlib import qassert
from pquantlib.currencies.currency import Currency
from pquantlib.daycounters.day_counter import DayCounter
from pquantlib.indexes.ibor_index import IborIndex
from pquantlib.patterns.observer import observe
from pquantlib.patterns.visitor import AcyclicVisitor, visit_as
from pquantlib.quotes.quote import Quote
from pquantlib.termstructures.bootstrap_helper import PillarChoice, RelativeDateBootstrapHelper
from pquantlib.termstructures.protocols import YieldTermStructureProtocol
from pquantlib.time import imm
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendar import Calendar
from pquantlib.time.date import Date
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit


def _nth_imm_date(start: Date, n: int) -> Date:
    for _ in range(n):
        start = imm.next_date(start, True)
    return start


class FraRateHelper(RelativeDateBootstrapHelper[YieldTermStructureProtocol]):
    """FRA rate helper. Supports both useIndexedCoupon branches."""

    def __init__(
        self,
        rate: Quote | float,
        months_to_start: int | None = None,
        months_to_end: int | None = None,
        period_to_start: Period | None = None,
        length_in_months: int | None = None,
        fixing_days: int | None = None,
        calendar: Calendar | None = None,
        convention: BusinessDayConvention | None = None,
        end_of_month: bool | None = None,
        day_counter: DayCounter | None = None,
        ibor_index: IborIndex | None = None,
        pillar: PillarChoice = PillarChoice.LastRelevantDate,
        custom_pillar_date: Date | None = None,
        use_indexed_coupon: bool = True,
        evaluation_date: Date | None = None,
        *,
        imm_offset_start: int | None = None,
        imm_offset_end: int | None = None,
        start_date: Date | None = None,
        end_date: Date | None = None,
    ) -> None:
        if months_to_start is not None and months_to_end is not None:
            qassert.require(
                months_to_end > months_to_start,
                f"monthsToEnd ({months_to_end}) must be grater than monthsToStart ({months_to_start})",
            )
        # Map months_to_start → period_to_start for both modes.
        if period_to_start is None and months_to_start is not None:
            period_to_start = Period(months_to_start, TimeUnit.Months)
        if length_in_months is None and months_to_end is not None and months_to_start is not None:
            length_in_months = months_to_end - months_to_start
        # Mode A: explicit conventions.
        if ibor_index is None:
            qassert.require(
                period_to_start is not None and length_in_months is not None
                and fixing_days is not None and calendar is not None
                and convention is not None and end_of_month is not None
                and day_counter is not None,
                "FraRateHelper: provide either ibor_index OR all of (period_to_start, "
                "length_in_months, fixing_days, calendar, convention, end_of_month, "
                "day_counter)",
            )
            assert period_to_start is not None
            assert length_in_months is not None
            assert fixing_days is not None
            assert calendar is not None
            assert convention is not None
            assert end_of_month is not None
            assert day_counter is not None
            index = IborIndex(
                "no-fix", Period(length_in_months, TimeUnit.Months),
                fixing_days, Currency(),
                calendar, convention, end_of_month, day_counter,
            )
        else:
            index = ibor_index.clone(None)
        super().__init__(rate, start_date is None, evaluation_date)
        self._ibor_index: IborIndex = index
        self._index_on_curve: IborIndex = index
        if ibor_index is not None:
            # The helper hears of new fixings, but not of the curve being bootstrapped.
            observe(self, index)
        self._period_to_start: Period | None = period_to_start
        self._imm_offset_start: int | None = imm_offset_start
        self._imm_offset_end: int | None = imm_offset_end
        self._start_date: Date | None = start_date
        self._end_date: Date | None = end_date
        self._pillar_choice: PillarChoice = pillar
        self._use_indexed_coupon: bool = use_indexed_coupon
        self._spanning_time: float = 0.0
        self._fixing_date: Date
        self._pillar_date = custom_pillar_date
        self._initialize_dates_at_construction()

    # --- BootstrapHelper interface --------------------------------------------

    def implied_quote(self) -> float:
        """Return the model-implied FRA rate.

        # C++ parity: ``FraRateHelper::impliedQuote``:
        #   - useIndexedCoupon=true  → index.fixing(fixingDate, true)
        #   - useIndexedCoupon=false → discount-factor par approximation
        """
        qassert.require(self._term_structure is not None, "term structure not set")
        assert self._term_structure is not None
        if self._use_indexed_coupon:
            return self._index_on_curve.fixing(self._fixing_date, forecast_todays_fixing=True)

        return (
            self._term_structure.discount(self.earliest_date())
            / self._term_structure.discount(self.maturity_date()) - 1.0
        ) / self._spanning_time

    def set_term_structure(self, ts: YieldTermStructureProtocol) -> None:
        super().set_term_structure(ts)
        self._index_on_curve = self._ibor_index.clone(ts)

    # --- dates ----------------------------------------------------------------

    def _initialize_dates(self) -> None:
        """# C++ parity: ``FraRateHelper::initializeDates`` (ratehelpers.cpp:392-451)."""
        index = self._ibor_index
        cal = index.fixing_calendar()
        if self._start_date is not None and self._end_date is not None:
            earliest, maturity = self._start_date, self._end_date
        else:
            # from the evaluation date itself, also when it is not a business day
            spot = cal.advance(self._today(), index.fixing_days(), TimeUnit.Days)
            if self._period_to_start is not None:
                end_period = self._period_to_start + index.tenor()
                # the maturity counts from the spot date too
                earliest, maturity = (
                    cal.advance(spot, p.length, p.units, index.business_day_convention(), index.end_of_month())
                    for p in (self._period_to_start, end_period)
                )
            elif self._imm_offset_start is not None and self._imm_offset_end is not None:
                earliest = cal.adjust(_nth_imm_date(spot, self._imm_offset_start))
                maturity = cal.adjust(_nth_imm_date(spot, self._imm_offset_end))
            else:
                qassert.fail("neither periodToStart nor immOffsetStart/End given")
        self._earliest_date = earliest
        self._maturity_date = maturity

        if self._use_indexed_coupon:
            self._latest_relevant_date = index.maturity_date(earliest)
        else:
            self._latest_relevant_date = maturity
            self._spanning_time = index.day_counter().year_fraction(earliest, maturity)

        self._apply_pillar_choice(self._pillar_choice)
        self._fixing_date = index.fixing_date(earliest)

    def accept(self, visitor: AcyclicVisitor) -> None:
        if not visit_as(FraRateHelper, self, visitor):
            super().accept(visitor)
