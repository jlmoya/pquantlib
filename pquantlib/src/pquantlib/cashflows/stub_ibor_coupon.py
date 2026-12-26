"""StubIborCoupon and StubIndexSelection: an Ibor coupon of a broken period, which fixes on selected indices.

# C++ parity: ql/cashflows/stubiborcoupon.hpp + .cpp (v1.44.1).

:class:`StubIndexSelection` has the candidates. They are complete indices, each with its own conventions, fixings and
forecast curve. :meth:`pquantlib.cashflows.ibor_coupon.IborLeg.with_stub_index_selection` applies it to the periods
that the schedule marks as irregular.
"""

from __future__ import annotations

import bisect
from collections.abc import Sequence
from enum import IntEnum
from functools import reduce
from itertools import pairwise
from typing import TYPE_CHECKING

from pquantlib import qassert
from pquantlib.cashflows.ibor_coupon import IborCoupon
from pquantlib.indexes.ibor_index import IborIndex
from pquantlib.indexes.index_manager import IndexManager
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.patterns.observer import KeepsObservables, observe
from pquantlib.patterns.visitor import AcyclicVisitor, visit_as
from pquantlib.time.business_day_convention import BusinessDayConvention
from pquantlib.time.date import Date
from pquantlib.time.time_unit import TimeUnit

if TYPE_CHECKING:
    from pquantlib.daycounters.day_counter import DayCounter
    from pquantlib.termstructures.protocols import YieldTermStructureProtocol


class StubIndexSelection:
    """How a broken period chooses the indices that it fixes on, and from which ones.

    ``StubIndexSelection()`` is empty: broken periods then fix on the index of the leg.

    # C++ parity: ``StubIndexSelection`` (stubiborcoupon.hpp:46-69, stubiborcoupon.cpp:128-134).
    """

    class Convention(IntEnum):
        """``ClosestIndex`` takes the index whose maturity is closest to the end of the coupon; the shorter one if
        two are. ``Interpolated`` takes the two maturities around it, linearly in calendar days.
        """

        ClosestIndex = 0
        Interpolated = 1

    def __init__(
        self, convention: Convention = Convention.ClosestIndex, indices: Sequence[IborIndex | None] | None = None
    ) -> None:
        self._convention: StubIndexSelection.Convention = convention
        self._indices: tuple[IborIndex, ...] = ()
        if indices is not None:
            qassert.require(indices, "no candidate indices provided for stub index selection")
            self._indices = tuple(index for index in indices if index is not None)
            qassert.require(
                len(self._indices) == len(indices), "null candidate index for stub index selection"
            )

    def empty(self) -> bool:
        return not self._indices

    def convention(self) -> Convention:
        return self._convention

    def indices(self) -> tuple[IborIndex, ...]:
        return self._indices


class StubIborCoupon(IborCoupon):
    """Ibor coupon that fixes on a combination of the indices of a :class:`StubIndexSelection`.

    # C++ parity: ``StubIborCoupon`` (stubiborcoupon.hpp:72-166, stubiborcoupon.cpp:228-296).
    """

    class WeightedIndex(IborIndex, KeepsObservables):
        """Linear combination of Ibor indices with fixed weights.

        It has neither fixings nor a forecast curve: both are those of its components. They differ only in their
        tenors; the maturity is that of the longest.

        # C++ parity: ``StubIborCoupon::WeightedIndex`` (stubiborcoupon.hpp:88-127, stubiborcoupon.cpp:32-125).
        """

        def __init__(self, components: Sequence[tuple[IborIndex, float]]) -> None:
            qassert.require(components, "no components given for weighted index")
            first = components[0][0]
            tenor = reduce(lambda a, b: b if a < b else a, (index.tenor() for index, _ in components))
            # Validate before the base class subscribes. A traceback can retain a rejected index
            # after C++ would have detached it (v1.44.1 stubiborcoupon.cpp:47-75, observable.hpp:232-235).
            for index, _ in components:
                qassert.require(
                    index.fixing_days() == first.fixing_days(),
                    f"{index.name()} fixing days ({index.fixing_days()}) do not match {first.name()} "
                    f"({first.fixing_days()})",
                )
                qassert.require(
                    index.fixing_calendar() == first.fixing_calendar(),
                    f"{index.name()} fixing calendar does not match {first.name()}",
                )
                qassert.require(
                    index.day_counter() == first.day_counter(),
                    f"{index.name()} day counter does not match {first.name()}",
                )
                qassert.require(
                    index.currency() == first.currency(), f"{index.name()} currency does not match {first.name()}"
                )

            super().__init__(
                "Weighted",
                tenor,
                first.fixing_days(),
                first.currency(),
                first.fixing_calendar(),
                first.business_day_convention(),
                first.end_of_month(),
                first.day_counter(),
            )
            self._components: tuple[tuple[IborIndex, float], ...] = tuple(components)
            for index, _ in self._components:
                observe(self, index)
            self._name = " + ".join(f"{index.name()}({weight:.4f})" for index, weight in components)
            observe(self, IndexManager().notifier(self._name))

        def maturity_date(self, value_date: Date) -> Date:
            return max(index.maturity_date(value_date) for index, _ in self._components)

        def forecast_fixing(self, fixing_date: Date) -> float:
            """The combined fixings; a component that has already fixed on the evaluation date gives that fixing."""
            fixing = 0.0
            for index, weight in self._components:
                fixing += weight * index.fixing(fixing_date, False)
            return fixing

        def past_fixing(self, fixing_date: Date) -> float | None:
            """The combined stored fixings, or ``None`` if one of them is missing."""
            fixing = 0.0
            for index, weight in self._components:
                component_fixing = index.past_fixing(fixing_date)
                if component_fixing is None:
                    return None
                fixing += weight * component_fixing
            return fixing

        def allows_native_fixings(self) -> bool:
            return False

        def clone(self, forecast_term_structure: YieldTermStructureProtocol | None) -> IborIndex:
            """Refused: a combination has no curve of its own. Give the components other curves instead."""
            qassert.fail(
                "StubIborCoupon::WeightedIndex cannot be relinked to a single forwarding curve; "
                "relink its components instead"
            )

        def components(self) -> tuple[tuple[IborIndex, float], ...]:
            """The indices, each with its weight in the fixing."""
            return self._components

    def __init__(
        self,
        payment_date: Date,
        nominal: float,
        accrual_start_date: Date,
        accrual_end_date: Date,
        fixing_days: int,
        stub_index_selection: StubIndexSelection,
        gearing: float = 1.0,
        spread: float = 0.0,
        ref_period_start: Date | None = None,
        ref_period_end: Date | None = None,
        day_counter: DayCounter | None = None,
        is_in_arrears: bool = False,
        ex_coupon_date: Date | None = None,
        fixing_convention: BusinessDayConvention = BusinessDayConvention.Preceding,
    ) -> None:
        self._stub_index_selection: StubIndexSelection = stub_index_selection
        self._weighted_index: StubIborCoupon.WeightedIndex = _make_stub_index(
            stub_index_selection, accrual_start_date, accrual_end_date, fixing_days, is_in_arrears, fixing_convention
        )
        try:
            super().__init__(
                payment_date, nominal, accrual_start_date, accrual_end_date, fixing_days, self._weighted_index, gearing,
                spread, ref_period_start, ref_period_end, day_counter, is_in_arrears, ex_coupon_date, fixing_convention,
            )
            # The selected calendar can differ from the first candidate's calendar.
            for index, _ in self._weighted_index.components():
                qassert.require(
                    index.value_date(self.fixing_date()) == accrual_start_date,
                    f"{index.name()} value date for the coupon fixing date {self.fixing_date()} does not match accrual "
                    f"start date {accrual_start_date}",
                )
        except BaseException:
            # A traceback can keep both observers alive past C++ unwinding
            # (v1.44.1 stubiborcoupon.cpp:238-269, observable.hpp:232-235).
            self.unregister_with_all()
            self._weighted_index.unregister_with_all()
            raise

    def stub_index_selection(self) -> StubIndexSelection:
        return self._stub_index_selection

    def index_fixing(self) -> float:
        """The fixing of the weighted index. It covers the periods of the indices, also with a par-coupon pricer."""
        return self._weighted_index.fixing(self.fixing_date())

    def has_fixed(self) -> bool:
        """Whether every selected index has fixed."""
        settings = ObservableSettings()
        today, fixing_date = settings.evaluation_date_or_today(), self.fixing_date()
        if fixing_date != today:
            return fixing_date < today
        return settings.enforces_todays_historic_fixings or all(
            index.has_historical_fixing(fixing_date) for index, _ in self._weighted_index.components()
        )

    def accept(self, visitor: AcyclicVisitor) -> None:
        if not visit_as(StubIborCoupon, self, visitor):
            super().accept(visitor)


def _select_components(
    selection: StubIndexSelection, fixing_date: Date, start: Date, end: Date
) -> list[tuple[IborIndex, float]]:
    """The indices that a period fixes on, with their weights.

    # C++ parity: ``selectComponents`` (stubiborcoupon.cpp:139-203).
    """
    candidates: list[tuple[Date, IborIndex]] = []
    for index in selection.indices():
        value_date = index.value_date(fixing_date)
        qassert.require(
            value_date == start, f"{index.name()} value date {value_date} does not match accrual start date {start}"
        )
        candidates.append((index.maturity_date(value_date), index))
    candidates.sort(key=lambda candidate: candidate[0])
    maturities = [maturity for maturity, _ in candidates]
    for previous, maturity in pairwise(maturities):
        qassert.require(previous < maturity, f"duplicate candidate index maturity {maturity}")

    if selection.convention() == StubIndexSelection.Convention.ClosestIndex:
        return [(min(candidates, key=lambda candidate: abs(candidate[0] - end))[1], 1.0)]

    longer = bisect.bisect_left(maturities, end)
    if longer < len(candidates) and maturities[longer] == end:
        return [(candidates[longer][1], 1.0)]
    qassert.require(
        0 < longer < len(candidates), f"index maturities do not bracket irregular coupon end date {end}"
    )
    shorter = longer - 1
    weight = (end - maturities[shorter]) / (maturities[longer] - maturities[shorter])
    return [(candidates[shorter][1], 1.0 - weight), (candidates[longer][1], weight)]


def _make_stub_index(
    selection: StubIndexSelection,
    start: Date,
    end: Date,
    fixing_days: int,
    is_in_arrears: bool,
    fixing_convention: BusinessDayConvention,
) -> StubIborCoupon.WeightedIndex:
    """# C++ parity: ``makeStubIndex`` (stubiborcoupon.cpp:205-224)."""
    qassert.require(not selection.empty(), "StubIborCoupon requires a non-empty stub index selection")
    qassert.require(not is_in_arrears, "stub index selection is not supported for in-arrears coupons")
    calendar = selection.indices()[0].fixing_calendar()
    fixing_date = calendar.advance(start, -fixing_days, TimeUnit.Days, fixing_convention)
    return StubIborCoupon.WeightedIndex(_select_components(selection, fixing_date, start, end))


__all__ = ["StubIborCoupon", "StubIndexSelection"]
