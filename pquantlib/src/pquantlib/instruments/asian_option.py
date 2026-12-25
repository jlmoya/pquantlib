"""DiscreteAveragingAsianOption — discrete-average Asian option.

# C++ parity: ql/instruments/asianoption.{hpp,cpp} (v1.42.1).

A discrete-average Asian option pays
``max(opt * (A_n - K), 0)`` where ``A_n`` is the arithmetic (or
geometric) mean of the underlying asset at ``n`` fixing dates.

The instrument supports two construction modes:

* ``DiscreteAveragingAsianOption(average_type, running_accumulator,
  past_fixings, fixing_dates, payoff, exercise)`` — the traditional
  interface used by C++ test suite: caller provides a
  ``running_accumulator`` (running sum for arithmetic, running
  product for geometric) and the number of past fixings already
  observed.  If ``past_fixings == 0`` the accumulator is forced to
  the algebraic identity (1 for geometric, 0 for arithmetic), even
  if a non-default value was passed.

* ``DiscreteAveragingAsianOption.with_all_past_fixings(...)`` —
  caller provides *all* fixing dates, already sorted, and the past
  observations.  The option compares the dates with the evaluation
  date when it is priced and takes as many observations as needed.

The Python port keeps the same engine-argument bundle
(``DiscreteAveragingAsianOptionArguments``) so MC engines can pull
``average_type`` / ``running_accumulator`` / ``past_fixings`` /
``fixing_dates`` per the same pattern as C++ ``arguments_``.
"""

from __future__ import annotations

from collections.abc import Sequence

from pquantlib import qassert
from pquantlib.exercise import Exercise
from pquantlib.instruments.average_type import AverageType
from pquantlib.instruments.one_asset_option import OneAssetOption
from pquantlib.option import OptionArguments
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.payoffs import StrikedTypePayoff
from pquantlib.pricingengines.pricing_engine import PricingEngineArguments
from pquantlib.time.date import Date

_UNRECOGNISED = "Unrecognised average type, must be Average::Arithmetic or Average::Geometric"


class DiscreteAveragingAsianOptionArguments(OptionArguments):
    """Engine argument bundle for discrete-average Asian options.

    # C++ parity: ``DiscreteAveragingAsianOption::arguments``
    # (asianoption.hpp:115-126).
    """

    def __init__(self) -> None:
        super().__init__()
        # average_type defaults to None (C++ uses -1 as sentinel).
        self.average_type: AverageType | None = None
        self.running_accumulator: float | None = None
        self.past_fixings: int | None = None
        self.fixing_dates: list[Date] = []

    def validate(self) -> None:
        # OneAssetOption::arguments::validate -> OptionArguments::validate
        super().validate()
        qassert.require(self.average_type is not None, "unspecified average type")
        qassert.require(self.past_fixings is not None, "null past-fixing number")
        qassert.require(self.running_accumulator is not None, "null running product")
        assert self.running_accumulator is not None
        if self.average_type == AverageType.Arithmetic:
            qassert.require(
                self.running_accumulator >= 0.0,
                f"non negative running sum required: {self.running_accumulator:g} not allowed",
            )
        elif self.average_type == AverageType.Geometric:
            qassert.require(
                self.running_accumulator > 0.0,
                f"positive running product required: {self.running_accumulator:g} not allowed",
            )
        else:
            qassert.fail("invalid average type")


class DiscreteAveragingAsianOption(OneAssetOption):
    """Discrete-average Asian option on a single underlying asset.

    # C++ parity: ``DiscreteAveragingAsianOption`` (asianoption.{hpp,cpp}).
    """

    def __init__(
        self,
        average_type: AverageType,
        running_accumulator: float,
        past_fixings: int,
        fixing_dates: list[Date],
        payoff: StrikedTypePayoff,
        exercise: Exercise,
    ) -> None:
        super().__init__(payoff, exercise)
        self._all_past_fixings: list[float] | None = None
        self._average_type: AverageType = average_type
        self._past_fixings: int = past_fixings
        # Per C++ ctor: sort the fixing-dates list.
        self._fixing_dates: list[Date] = sorted(fixing_dates)
        # Per C++ ctor: if past_fixings == 0 force the algebraic identity
        # even if caller passed a non-default accumulator.
        if past_fixings == 0:
            if average_type == AverageType.Geometric:
                self._running_accumulator: float = 1.0
            elif average_type == AverageType.Arithmetic:
                self._running_accumulator = 0.0
            else:
                qassert.fail(_UNRECOGNISED)
        else:
            self._running_accumulator = running_accumulator

    @classmethod
    def with_all_past_fixings(
        cls,
        average_type: AverageType,
        fixing_dates: Sequence[Date],
        payoff: StrikedTypePayoff,
        exercise: Exercise,
        all_past_fixings: Sequence[float] = (),
    ) -> DiscreteAveragingAsianOption:
        """An option with all its fixing dates, those in the past included.

        # C++ parity: the constructor with ``allPastFixings``
        # (asianoption.cpp:56-64). The dates have to be sorted.
        """
        option = cls(average_type, 0.0, 0, [], payoff, exercise)
        option._running_accumulator = 0.0
        option._fixing_dates = list(fixing_dates)
        option._all_past_fixings = list(all_past_fixings)
        return option

    # --- inspectors ------------------------------------------------------

    def average_type(self) -> AverageType:
        return self._average_type

    def running_accumulator(self) -> float:
        return self._running_accumulator

    def past_fixings(self) -> int:
        return self._past_fixings

    def fixing_dates(self) -> list[Date]:
        return list(self._fixing_dates)

    # --- argument setup --------------------------------------------------

    def setup_arguments(self, args: PricingEngineArguments) -> None:
        """Populate the engine arguments bundle with our extra fields.

        # C++ parity: ``DiscreteAveragingAsianOption::setupArguments``
        # (asianoption.cpp:65-116).
        """
        accumulator = self._running_accumulator
        past_fixings = self._past_fixings
        fixing_dates = list(self._fixing_dates)
        if self._all_past_fixings is not None:
            today = ObservableSettings().evaluation_date_or_today()
            fixing_dates = [d for d in self._fixing_dates if d >= today]
            past_fixings = len(self._fixing_dates) - len(fixing_dates)
            qassert.require(
                past_fixings <= len(self._all_past_fixings),
                "Not enough past fixings have been provided for the required historical fixing dates",
            )
            past = self._all_past_fixings[:past_fixings]
            if self._average_type == AverageType.Geometric:
                accumulator = 1.0
                for fixing in past:
                    accumulator *= fixing
            elif self._average_type == AverageType.Arithmetic:
                accumulator = 0.0
                for fixing in past:
                    accumulator += fixing
            else:
                qassert.fail(_UNRECOGNISED)
        super().setup_arguments(args)
        qassert.require(
            isinstance(args, DiscreteAveragingAsianOptionArguments),
            "wrong argument type",
        )
        assert isinstance(args, DiscreteAveragingAsianOptionArguments)
        args.average_type = self._average_type
        args.running_accumulator = accumulator
        args.past_fixings = past_fixings
        args.fixing_dates = fixing_dates


class ContinuousAveragingAsianOptionArguments(OptionArguments):
    """Engine arguments for continuous-averaging Asian options.

    # C++ parity: ``ContinuousAveragingAsianOption::arguments``
    # (asianoption.hpp, v1.42.1).
    """

    def __init__(self) -> None:
        super().__init__()
        self.average_type: AverageType | None = None
        self.start_date: Date = Date()

    def validate(self) -> None:
        super().validate()
        qassert.require(self.average_type is not None, "unspecified average type")


class ContinuousAveragingAsianOption(OneAssetOption):
    """Continuous-averaging Asian option (one asset).

    # C++ parity: ``ContinuousAveragingAsianOption(averageType, payoff,
    # exercise)`` (unseasoned) and ``(averageType, startDate, payoff,
    # exercise)`` (seasoned). The Python port collapses these into one
    # constructor with an optional ``start_date``.
    """

    def __init__(
        self,
        average_type: AverageType,
        payoff: StrikedTypePayoff,
        exercise: Exercise,
        start_date: Date | None = None,
    ) -> None:
        super().__init__(payoff, exercise)
        self._average_type: AverageType = average_type
        self._start_date: Date = start_date if start_date is not None else Date()

    def average_type(self) -> AverageType:
        return self._average_type

    def start_date(self) -> Date:
        return self._start_date

    def setup_arguments(self, args: PricingEngineArguments) -> None:
        super().setup_arguments(args)
        qassert.require(
            isinstance(args, ContinuousAveragingAsianOptionArguments), "wrong argument type"
        )
        assert isinstance(args, ContinuousAveragingAsianOptionArguments)
        args.average_type = self._average_type
        args.start_date = self._start_date


__all__ = [
    "ContinuousAveragingAsianOption",
    "ContinuousAveragingAsianOptionArguments",
    "DiscreteAveragingAsianOption",
    "DiscreteAveragingAsianOptionArguments",
]
