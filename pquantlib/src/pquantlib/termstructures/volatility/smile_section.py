"""SmileSection — abstract volatility smile at one expiry.

# C++ parity: ql/termstructures/volatility/smilesection.hpp + smilesection.cpp (v1.42.1).

The C++ base supports both *date-anchored* construction (an exercise
``Date`` plus an optional reference ``Date``; if the reference is left
default, the section *floats* by registering with
``Settings::instance().evaluationDate()``) and *time-anchored*
construction (a raw ``Time`` exercise).

PQuantLib L2-E ported both modes, but kept the floating variant
disabled pending L3-A's Settings.evaluation_date observable wiring.
Floating mode now works: construct with ``exercise_date`` AND
``day_counter`` but leave ``reference_date=None``; the section
registers with ``ObservableSettings()`` so its reference date and
exercise time re-snap on every eval-date change.

Notes:

- ``variance(strike)`` is provided by the base as
  ``volatility(strike)^2 * exercise_time``. Subclasses override
  ``_volatility_impl`` only; ``_variance_impl`` is overridable for the
  rare cases where the variance is computed directly.
- ``atm_level()`` is abstract — concretes either store it (as
  ``FlatSmileSection`` does) or derive it from a referenced curve.
- The methods that need a Black formula — ``option_price``,
  ``digital_option_price``, ``density``, ``vega`` and ``volatility`` for
  another volatility type — need an ``atm_level()``.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod

from pquantlib import qassert
from pquantlib.daycounters.day_counter import DayCounter
from pquantlib.math.closeness import close
from pquantlib.math.constants import QL_EPSILON, QL_MAX_REAL
from pquantlib.math.ieee import divide, sqrt
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.patterns.observer import Observable
from pquantlib.payoffs import OptionType
from pquantlib.pricingengines.black_formula import (
    bachelier_black_formula,
    bachelier_black_formula_implied_vol,
    black_formula,
    black_formula_implied_std_dev,
    black_formula_implied_std_dev_chambers,
    black_formula_vol_derivative,
)
from pquantlib.termstructures.volatility.volatility_type import VolatilityType
from pquantlib.time.date import Date


class SmileSection(Observable, ABC):
    """Abstract volatility smile at a single expiry.

    Subclasses MUST override ``min_strike()``, ``max_strike()``,
    ``atm_level()``, and ``_volatility_impl(strike)``. They MAY override
    ``_variance_impl(strike)`` if the variance is computed directly
    rather than as ``vol^2 * t``.
    """

    def __init__(
        self,
        *,
        exercise_date: Date | None = None,
        exercise_time: float | None = None,
        day_counter: DayCounter | None = None,
        reference_date: Date | None = None,
        volatility_type: VolatilityType = VolatilityType.ShiftedLognormal,
        shift: float = 0.0,
    ) -> None:
        """Construct a smile section.

        Three construction modes:

        - **Date-anchored, fixed reference**: pass ``exercise_date`` AND
          ``day_counter`` AND ``reference_date``. ``exercise_time`` is
          derived as
          ``day_counter.year_fraction(reference_date, exercise_date)``.
          ``exercise_date >= reference_date`` is enforced.
        - **Date-anchored, floating reference**: pass ``exercise_date``
          AND ``day_counter``, leave ``reference_date=None``. The section
          registers with ``ObservableSettings()`` so the reference date
          re-snaps to ``evaluation_date_or_today()`` whenever the global
          eval date moves; the cached ``exercise_time`` is recomputed
          lazily on each read.
        - **Time-anchored**: pass ``exercise_time`` (a non-negative
          float). ``day_counter`` is optional in this mode.
          ``exercise_date`` and ``reference_date`` remain ``None``.
        """
        Observable.__init__(self)

        self._floating: bool = False
        if exercise_date is not None:
            qassert.require(
                day_counter is not None,
                "SmileSection date-anchored mode requires a day_counter",
            )
            assert day_counter is not None
            if reference_date is None:
                # Floating mode — register with Settings to invalidate
                # the cached exercise_time on eval-date changes.
                self._floating = True
                ObservableSettings().register_with(self)
                self._exercise_date: Date | None = exercise_date
                self._reference_date: Date | None = None
                self._day_counter: DayCounter | None = day_counter
                self._exercise_time: float = 0.0  # filled by _refresh_floating
                self._refresh_floating()
            else:
                qassert.require(
                    exercise_date >= reference_date,
                    f"expiry date ({exercise_date}) must be greater than reference date ({reference_date})",
                )
                self._exercise_date = exercise_date
                self._reference_date = reference_date
                self._day_counter = day_counter
                self._exercise_time = day_counter.year_fraction(reference_date, exercise_date)
        else:
            qassert.require(
                exercise_time is not None,
                "SmileSection time-anchored mode requires an exercise_time",
            )
            assert exercise_time is not None
            qassert.require(
                exercise_time >= 0.0,
                f"expiry time must be positive: {exercise_time:g} not allowed",
            )
            self._exercise_date = None
            self._reference_date = None
            self._day_counter = day_counter
            self._exercise_time = exercise_time

        self._volatility_type: VolatilityType = volatility_type
        self._shift: float = shift

    # --- floating-mode helper ----------------------------------------------

    def _refresh_floating(self) -> None:
        """Re-snap the floating reference date + exercise time."""
        assert self._exercise_date is not None
        assert self._day_counter is not None
        ref = ObservableSettings().evaluation_date_or_today()
        qassert.require(
            self._exercise_date >= ref,
            f"expiry date ({self._exercise_date}) must be greater than reference date ({ref})",
        )
        self._reference_date = ref
        self._exercise_time = self._day_counter.year_fraction(ref, self._exercise_date)

    # --- subclass-implemented hooks ----------------------------------------

    @abstractmethod
    def min_strike(self) -> float:
        """Smallest strike for which the smile returns volatilities."""

    @abstractmethod
    def max_strike(self) -> float:
        """Largest strike for which the smile returns volatilities."""

    @abstractmethod
    def atm_level(self) -> float:
        """At-the-money level. May raise if the section can't supply one."""

    @abstractmethod
    def _volatility_impl(self, strike: float) -> float:
        """Subclass: return the volatility at ``strike``."""

    def _variance_impl(self, strike: float) -> float:
        """Default variance impl: ``vol(strike)^2 * exercise_time``.

        # C++ parity: SmileSection::varianceImpl
        """
        v = self._volatility_impl(strike)
        return v * v * self._exercise_time

    # --- public API --------------------------------------------------------

    def volatility(
        self, strike: float, volatility_type: VolatilityType | None = None, shift: float = 0.0
    ) -> float:
        """The volatility at a strike, as one of another type or shift if a type is given.

        # C++ parity: both ``SmileSection::volatility`` (smilesection.cpp:119-148).
        """
        if volatility_type is None or (
            volatility_type == self._volatility_type and close(shift, self.shift())
        ):
            return self._volatility_impl(strike)
        atm = self.atm_level()
        qassert.require(
            not math.isnan(atm), "smile section must provide atm level to compute converted volatilties"
        )
        option_type = OptionType.Call if strike >= atm else OptionType.Put
        premium = self.option_price(strike, option_type)
        premium_atm = self.option_price(atm, option_type)
        if volatility_type != VolatilityType.ShiftedLognormal:
            return bachelier_black_formula_implied_vol(option_type, strike, atm, self.exercise_time(), premium)
        try:
            deviation = black_formula_implied_std_dev(option_type, strike, atm, premium, 1.0, shift)
        except Exception:  # as in C++, whatever it is
            deviation = black_formula_implied_std_dev_chambers(
                option_type, strike, atm, premium, premium_atm, 1.0, shift
            )
        return divide(deviation, sqrt(self.exercise_time()))

    def variance(self, strike: float) -> float:
        return self._variance_impl(strike)

    def shift(self) -> float:
        return self._shift

    def volatility_type(self) -> VolatilityType:
        return self._volatility_type

    def exercise_time(self) -> float:
        return self._exercise_time

    def exercise_date(self) -> Date:
        qassert.require(
            self._exercise_date is not None,
            "exercise date not available for this time-anchored SmileSection",
        )
        assert self._exercise_date is not None
        return self._exercise_date

    def reference_date(self) -> Date:
        qassert.require(
            self._reference_date is not None,
            "referenceDate not available for this instance",
        )
        assert self._reference_date is not None
        return self._reference_date

    def day_counter(self) -> DayCounter:
        qassert.require(
            self._day_counter is not None,
            "day counter not available for this SmileSection",
        )
        assert self._day_counter is not None
        return self._day_counter

    def update(self) -> None:
        """Follow the evaluation date if there is no reference date. As in C++ the observers are not told."""
        if self._floating:
            self._refresh_floating()

    # --- pricing helpers (require atm_level) --------------------------------
    #
    # The C++ base provides four pricing helpers that use the smile's
    # variance plus the appropriate Black / Bachelier closed form. They
    # require ``atm_level()`` to be a real number (not NaN).

    def option_price(
        self,
        strike: float,
        option_type: int = 1,
        discount: float = 1.0,
    ) -> float:
        """Black or Bachelier option price using the smile's variance.

        # C++ parity: SmileSection::optionPrice (smilesection.cpp:72-86).

        ``option_type`` is 1 for Call, -1 for Put — matches the
        ``OptionType`` integer encoding.
        """
        atm = self.atm_level()
        qassert.require(
            not math.isnan(atm),
            "smile section must provide atm level to compute option price",
        )
        ot = OptionType(option_type)
        if self.volatility_type() != VolatilityType.ShiftedLognormal:
            return bachelier_black_formula(ot, strike, atm, sqrt(self.variance(strike)), discount)
        # a strike of minus the shift has a price also where the smile has no volatility for it
        at_the_shift = abs(strike + self.shift()) < QL_EPSILON
        deviation = 0.2 if at_the_shift else sqrt(self.variance(strike))
        return black_formula(ot, strike, atm, deviation, discount, self.shift())

    def digital_option_price(
        self,
        strike: float,
        option_type: int = 1,
        discount: float = 1.0,
        gap: float = 1.0e-5,
    ) -> float:
        """Digital option price via call-spread approximation.

        A gap below ``1e-10`` of the strike is widened to that, since the digits of a large strike would swallow it.

        # C++ parity: SmileSection::digitalOptionPrice (smilesection.cpp:91-104, v1.44.1).
        """
        g = max(gap, abs(strike) * 1.0e-10)
        kl = max(strike - g / 2.0, self._lowest_strike())
        kr = kl + g
        sign = 1.0 if option_type == 1 else -1.0
        return sign * (
            self.option_price(kl, option_type, discount)
            - self.option_price(kr, option_type, discount)
        ) / g

    def _lowest_strike(self) -> float:
        """The lowest strike a difference quotient can reach."""
        return -self.shift() if self.volatility_type() == VolatilityType.ShiftedLognormal else -QL_MAX_REAL

    def vega(self, strike: float, discount: float = 1.0) -> float:
        """Black vega of the option struck at ``strike``, per 1% of vol.

        # C++ parity: SmileSection::vega (smilesection.cpp:105-116) —
        # ``blackFormulaVolDerivative(strike, atmLevel(), sqrt(variance(strike)),
        # exerciseTime(), discount, shift()) * 0.01``. The trailing ``* 0.01``
        # rescales the derivative to "per volatility point", which is what
        # makes a vega *ratio* dimensionless.

        Normal (Bachelier) sections raise, exactly as C++ does.
        """
        atm = self.atm_level()
        qassert.require(
            not math.isnan(atm),
            "smile section must provide atm level to compute option vega",
        )
        qassert.require(
            self.volatility_type() == VolatilityType.ShiftedLognormal,
            "vega for normal smilesection not yet implemented",
        )
        # Accessors, not the private fields: C++ dispatches through the
        # virtuals here, which matters for adapters such as AtmSmileSection
        # that delegate exercise_time / shift / volatility_type to a base.
        return (
            black_formula_vol_derivative(
                strike,
                atm,
                sqrt(self.variance(strike)),
                self.exercise_time(),
                discount,
                self.shift(),
            )
            * 0.01
        )

    def density(self, strike: float, discount: float = 1.0, gap: float = 1.0e-4) -> float:
        """Risk-neutral density of the underlying at ``strike``.

        # C++ parity: SmileSection::density (smilesection.cpp:106-117, v1.44.1).

        Computed as the (centered) finite difference of the digital
        call price wrt strike. As a second difference it needs a wider gap
        than the digital price, at least ``1e-6`` of the strike.
        """
        g = max(gap, abs(strike) * 1.0e-6)
        kl = max(strike - g / 2.0, self._lowest_strike())
        kr = kl + g
        return (
            self.digital_option_price(kl, 1, discount, g)
            - self.digital_option_price(kr, 1, discount, g)
        ) / g
