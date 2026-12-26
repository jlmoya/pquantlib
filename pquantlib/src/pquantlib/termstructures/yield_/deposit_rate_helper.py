"""DepositRateHelper — bootstrap deposit (cash) rate.

# C++ parity: ql/termstructures/yield/ratehelpers.{hpp,cpp} class DepositRateHelper.

Wraps an IborIndex (or constructs a no-fix one from explicit tenor /
fixing days / calendar / convention / EOM / day_counter). The implied
quote is simply ``iborIndex.fixing(fixingDate, forecast_todays_fixing=True)``.

The dates follow the evaluation date of the settings, unless a fixing date or an
evaluation date is given.
"""

from __future__ import annotations

from pquantlib import qassert
from pquantlib.currencies.currency import Currency
from pquantlib.daycounters.day_counter import DayCounter
from pquantlib.indexes.ibor_index import IborIndex
from pquantlib.indexes.index_manager import IndexManager
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.patterns.visitor import AcyclicVisitor, visit_as
from pquantlib.quotes.quote import Quote
from pquantlib.termstructures.bootstrap_helper import RelativeDateBootstrapHelper
from pquantlib.termstructures.protocols import YieldTermStructureProtocol
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.calendar import Calendar
from pquantlib.time.date import Date
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit


class DepositRateHelper(RelativeDateBootstrapHelper[YieldTermStructureProtocol]):
    """Deposit rate helper. Bootstraps a single discount-curve pillar from a deposit quote."""

    def __init__(
        self,
        rate: Quote | float,
        tenor: Period | None = None,
        fixing_days: int | None = None,
        calendar: Calendar | None = None,
        convention: BusinessDayConvention | None = None,
        end_of_month: bool | None = None,
        day_counter: DayCounter | None = None,
        ibor_index: IborIndex | None = None,
        evaluation_date: Date | None = None,
        fixing_date: Date | None = None,
    ) -> None:
        # Two construction modes — mirror the C++ overload set:
        # - explicit (tenor / days / cal / conv / eom / dc), where we
        #   synthesize a "no-fix" IborIndex.
        # - given IborIndex, with a fixing date or without.
        if ibor_index is None:
            qassert.require(
                tenor is not None and fixing_days is not None and calendar is not None
                and convention is not None and end_of_month is not None
                and day_counter is not None,
                "DepositRateHelper: provide either ibor_index OR all of "
                "(tenor, fixing_days, calendar, convention, end_of_month, day_counter)",
            )
            assert tenor is not None
            assert fixing_days is not None
            assert calendar is not None
            assert convention is not None
            assert end_of_month is not None
            assert day_counter is not None
            index = IborIndex(
                "no-fix", tenor, fixing_days, Currency(),
                calendar, convention, end_of_month, day_counter,
            )
        else:
            index = ibor_index.clone(None)

        super().__init__(rate, fixing_date is None, evaluation_date)
        self._ibor_index: IborIndex = index
        self._index_on_curve: IborIndex = index
        self._given_fixing_date: Date | None = fixing_date
        self._fixing_date: Date
        try:
            self._initialize_dates_at_construction()
        except Exception:
            # A traceback keeps the private index alive after the helper detaches.
            # QuantLib v1.44.1 unwinds both observers (ql/patterns/observable.hpp:232-235).
            if index is not ibor_index:
                ObservableSettings().unregister_with(index)
                IndexManager().notifier(index.name()).unregister_with(index)
            raise

    # --- BootstrapHelper interface --------------------------------------------

    def implied_quote(self) -> float:
        """C++ parity: ``DepositRateHelper::impliedQuote``.

        Calls the index's fixing with ``forecast_todays_fixing=True`` to
        bypass historical-fixing lookup.
        """
        qassert.require(self._term_structure is not None, "term structure not set")
        return self._index_on_curve.fixing(self._fixing_date, forecast_todays_fixing=True)

    def set_term_structure(self, ts: YieldTermStructureProtocol) -> None:
        """C++ does linkable-handle swap; PQuantLib just rebinds the index curve."""
        super().set_term_structure(ts)
        self._index_on_curve = self._ibor_index.clone(ts)

    # --- dates ----------------------------------------------------------------

    def _initialize_dates(self) -> None:
        """# C++ parity: ``DepositRateHelper::initializeDates`` (ratehelpers.cpp:228-242)."""
        index = self._ibor_index
        if self._given_fixing_date is None:
            # From the evaluation date itself, also when it is not a business day, and on
            # the fixing calendar alone, also when the index has another one for value dates.
            earliest = index.fixing_calendar().advance(self._today(), index.fixing_days(), TimeUnit.Days)
            self._fixing_date = index.fixing_date(earliest)
        else:
            earliest = index.value_date(self._given_fixing_date)
            self._fixing_date = self._given_fixing_date
        maturity = index.maturity_date(earliest)
        self._earliest_date = earliest
        self._maturity_date = maturity
        self._latest_date = maturity
        self._latest_relevant_date = maturity
        self._pillar_date = maturity

    def accept(self, visitor: AcyclicVisitor) -> None:
        if not visit_as(DepositRateHelper, self, visitor):
            super().accept(visitor)
