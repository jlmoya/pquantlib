"""MarkovFunctional — the one-factor Markov functional model.

# C++ parity: ql/models/shortrate/onefactormodels/markovfunctional.{hpp,cpp} (v1.43).

The numeraire is not known in closed form but tabulated over time and state. The
table is found backwards: at each calibration date the digital prices of the
market smile, of swaptions or of caplets, give the rate of every state and with
it the numeraire there.

References:
- Hunt, Kennedy, Pelsser. "Markov-Functional Interest Rate Models."
  Finance and Stochastics (2000).
- Caspers (2013). "Markov Functional 1F." http://ssrn.com/abstract=2183721

C++ tells its two constructors apart by the type of the volatility structure.
Here ``MarkovFunctional(...)`` takes swaptions and ``MarkovFunctional.from_caplets``
caplets.
"""

from __future__ import annotations

import bisect
import dataclasses
import math
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import IntFlag
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import numpy.typing as npt

from pquantlib import qassert
from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.exceptions import LibraryException
from pquantlib.math import ieee
from pquantlib.math.constants import M_1_SQRTPI, M_SQRT2, QL_EPSILON
from pquantlib.math.ieee import divide
from pquantlib.math.integrals.gaussian_quadrature import GaussHermiteIntegration
from pquantlib.math.interpolations.cubic_interpolation import CubicInterpolation
from pquantlib.math.optimization.constraint import PositiveConstraint
from pquantlib.math.solvers1d.brent import Brent
from pquantlib.models.model import CalibratedModel
from pquantlib.models.parameter import PiecewiseConstantParameter
from pquantlib.models.shortrate.gaussian1d_model import (
    EXTRAPOLATION_BOUND,
    Gaussian1dModel,
    payoff_interpolation,
)
from pquantlib.patterns.lazy_object import LazyObject
from pquantlib.payoffs import OptionType
from pquantlib.processes.mf_state_process import MfStateProcess
from pquantlib.termstructures.relinkable_yield_term_structure import linked
from pquantlib.termstructures.volatility.atm_smile_section import AtmSmileSection
from pquantlib.termstructures.volatility.kahale_smile_section import KahaleSmileSection
from pquantlib.termstructures.volatility.sabr_interpolated_smile_section import (
    SabrInterpolatedSmileSection,
)
from pquantlib.termstructures.volatility.smile_section import SmileSection
from pquantlib.termstructures.volatility.smile_section_utils import SmileSectionUtils
from pquantlib.termstructures.volatility.volatility_type import VolatilityType
from pquantlib.time.compounding import Compounding
from pquantlib.time.date import Date
from pquantlib.time.frequency import Frequency
from pquantlib.time.period import Period
from pquantlib.time.time_unit import TimeUnit

if TYPE_CHECKING:
    from pquantlib.indexes.ibor_index import IborIndex
    from pquantlib.indexes.swap_index import SwapIndex
    from pquantlib.math.optimization.constraint import Constraint
    from pquantlib.math.optimization.end_criteria import EndCriteria
    from pquantlib.math.optimization.optimization_method import OptimizationMethod
    from pquantlib.termstructures.protocols import YieldTermStructureProtocol
    from pquantlib.termstructures.volatility.optionlet.optionlet_volatility_structure import (
        OptionletVolatilityStructure,
    )
    from pquantlib.termstructures.volatility.swaption.swaption_volatility_structure import (
        SwaptionVolatilityStructure,
    )
    from pquantlib.termstructures.yield_term_structure import YieldTermStructure

_Array = npt.NDArray[np.float64]


class Adjustments(IntFlag):
    """How the smiles are treated and the numeraire is adjusted.

    # C++ parity: ``ModelSettings::Adjustments`` (markovfunctional.hpp:118-131).
    ``NoPayoffExtrapolation`` overrides ``ExtrapolatePayoffFlat``.
    """

    AdjustNone = 0
    AdjustDigitals = 1 << 0
    AdjustYts = 1 << 1
    ExtrapolatePayoffFlat = 1 << 2
    NoPayoffExtrapolation = 1 << 3
    KahaleSmile = 1 << 4
    SmileExponentialExtrapolation = 1 << 5
    KahaleInterpolation = 1 << 6
    SmileDeleteArbitragePoints = 1 << 7
    SabrSmile = 1 << 8
    CustomSmile = 1 << 9


class CustomSmileSection(SmileSection, ABC):
    """An arbitrage-free smile section that inverts its own digital prices.

    # C++ parity: ``MarkovFunctional::CustomSmileSection`` (markovfunctional.hpp:103-106).
    """

    @abstractmethod
    def inverse_digital_call(self, price: float, discount: float = 1.0) -> float:
        """Strike at which the digital call has the given price."""


class CustomSmileFactory(ABC):
    """Makes a :class:`CustomSmileSection` of the section of the market.

    # C++ parity: ``MarkovFunctional::CustomSmileFactory`` (markovfunctional.hpp:108-113).
    """

    @abstractmethod
    def smile_section(self, source: SmileSection, atm: float) -> CustomSmileSection:
        """The section for a source and its at-the-money level."""


@dataclass(slots=True)
class MarkovFunctionalSettings:
    """Numerical settings of the model.

    # C++ parity: ``MarkovFunctional::ModelSettings`` (markovfunctional.hpp:115-258).
    The keywords stand for the ``withXxx`` methods of C++.
    """

    y_grid_points: int = 64
    y_std_devs: float = 7.0
    gauss_hermite_points: int = 32
    digital_gap: float = 1.0e-5
    market_rate_accuracy: float = 1.0e-7
    lower_rate_bound: float = 0.0
    upper_rate_bound: float = 2.0
    adjustments: int = Adjustments.KahaleSmile | Adjustments.SmileExponentialExtrapolation
    smile_moneyness_checkpoints: Sequence[float] = ()
    custom_smile_factory: CustomSmileFactory | None = None

    def has(self, adjustment: Adjustments) -> bool:
        return (self.adjustments & adjustment) != 0

    def add_adjustment(self, adjustment: int) -> None:
        self.adjustments |= adjustment

    def remove_adjustment(self, adjustment: int) -> None:
        self.adjustments &= ~adjustment

    def validate(self) -> None:
        """Complete the adjustments and check the settings."""
        if self.has(Adjustments.KahaleInterpolation):
            self.add_adjustment(Adjustments.KahaleSmile)
        if self.has(Adjustments.KahaleSmile) and self.has(Adjustments.SmileDeleteArbitragePoints):
            self.add_adjustment(Adjustments.KahaleInterpolation)
        # As in C++, only all three together are refused.
        qassert.require(
            not (
                self.has(Adjustments.SabrSmile)
                and self.has(Adjustments.KahaleSmile)
                and self.has(Adjustments.CustomSmile)
            ),
            "Only one of KahaleSmile, SabrSmile and CustomSmilecan be specified at the same time",
        )
        qassert.require(
            self.y_grid_points > 0,
            f"At least one grid point ({self.y_grid_points}) for the state process discretization must be given",
        )
        qassert.require(
            self.y_std_devs > 0.0,
            f"Multiple of standard deviations covered by state process discretization ({self.y_std_devs:g}) "
            "must be positive",
        )
        qassert.require(
            self.gauss_hermite_points > 0,
            f"Number of gauss hermite integration points ({self.gauss_hermite_points}) must be positive",
        )
        qassert.require(self.digital_gap > 0.0, f"Digital gap ({self.digital_gap:g}) must be positive")
        qassert.require(
            self.market_rate_accuracy > 0.0,
            f"Market rate accuracy ({self.market_rate_accuracy:g}) must be positive",
        )
        qassert.require(
            not self.has(Adjustments.KahaleSmile) or self.lower_rate_bound == 0.0,
            f"If Kahale extrapolation is used, the lower rate bound ({self.lower_rate_bound:g}) must be zero.",
        )
        qassert.require(
            self.lower_rate_bound < self.upper_rate_bound,
            f"Lower rate bound ({self.lower_rate_bound:g}) must be strictly less than upper rate bound "
            f"({self.upper_rate_bound:g})",
        )
        qassert.require(
            not self.has(Adjustments.CustomSmile) or self.custom_smile_factory is not None,
            "missing CustomSmileFactoy",
        )


@dataclass(slots=True)
class CalibrationPoint:
    """An instrument of the calibration.

    # C++ parity: ``MarkovFunctional::CalibrationPoint`` (markovfunctional.hpp:260-271).
    """

    is_caplet: bool
    tenor: Period
    payment_dates: list[Date] = field(default_factory=lambda: [])
    year_fractions: list[float] = field(default_factory=lambda: [])
    atm: float = math.nan
    annuity: float = math.nan
    smile_section: SmileSection | None = None
    raw_smile_section: SmileSection | None = None
    min_rate_digital: float = math.nan
    max_rate_digital: float = math.nan


_ADJUSTMENT_TEXTS = {
    Adjustments.AdjustDigitals: "Digitals ",
    Adjustments.AdjustYts: "Yts ",
    Adjustments.ExtrapolatePayoffFlat: "FlatPayoffExt ",
    Adjustments.NoPayoffExtrapolation: "NoPayoffExt ",
    Adjustments.KahaleSmile: "Kahale ",
    Adjustments.SmileExponentialExtrapolation: "SmileExp ",
    Adjustments.KahaleInterpolation: "KahaleInt ",
    Adjustments.SmileDeleteArbitragePoints: "SmileDelArb ",
    Adjustments.SabrSmile: "Sabr",
}


def _row(numbers: Sequence[float]) -> str:
    return ";".join(f"{x:.16g}" for x in numbers)


@dataclass(slots=True)
class ModelOutputs:
    """Diagnostics of the calibration, by expiry and strike.

    # C++ parity: ``MarkovFunctional::ModelOutputs`` (markovfunctional.hpp:282-302).
    """

    settings: MarkovFunctionalSettings
    dirty: bool = True
    expiries: list[Date] = field(default_factory=lambda: [])
    tenors: list[Period] = field(default_factory=lambda: [])
    atm: list[float] = field(default_factory=lambda: [])
    annuity: list[float] = field(default_factory=lambda: [])
    adjustment_factors: list[float] = field(default_factory=lambda: [])
    digitals_adjustment_factors: list[float] = field(default_factory=lambda: [])
    messages: list[str] = field(default_factory=lambda: [])
    smile_strikes: list[list[float]] = field(default_factory=lambda: [])
    market_raw_call_premium: list[list[float]] = field(default_factory=lambda: [])
    market_raw_put_premium: list[list[float]] = field(default_factory=lambda: [])
    market_call_premium: list[list[float]] = field(default_factory=lambda: [])
    market_put_premium: list[list[float]] = field(default_factory=lambda: [])
    model_call_premium: list[list[float]] = field(default_factory=lambda: [])
    model_put_premium: list[list[float]] = field(default_factory=lambda: [])
    market_vega: list[list[float]] = field(default_factory=lambda: [])
    market_zerorate: list[float] = field(default_factory=lambda: [])
    model_zerorate: list[float] = field(default_factory=lambda: [])

    def __str__(self) -> str:
        """The trace that C++ prints.

        # C++ parity: ``operator<<`` (markovfunctional.cpp:816-945).
        """
        s = self.settings
        adjustments = "".join(text for flag, text in _ADJUSTMENT_TEXTS.items() if s.has(flag))
        lines = [
            "Markov functional model trace output ",
            "Model settings",
            f"Grid points y        : {s.y_grid_points}",
            f"Std devs y           : {s.y_std_devs:g}",
            f"Lower rate bound     : {s.lower_rate_bound:g}",
            f"Upper rate bound     : {s.upper_rate_bound:g}",
            f"Gauss Hermite points : {s.gauss_hermite_points}",
            f"Digital gap          : {s.digital_gap:g}",
            f"Adjustments          : {adjustments}",
            f"Smile moneyness checkpoints: {';'.join(f'{m:g}' for m in s.smile_moneyness_checkpoints)}",
        ]
        qassert.require(not self.dirty, "model outputs are dirty")
        if self.expiries:
            lines += ["", "Messages:", *self.messages, "", "Yield termstructure fit:", *self._yield_fit()]
            lines += ["", "Volatility smile fit:", *self._smile_fit()]
        return "\n".join(lines) + "\n"

    def _yield_fit(self) -> list[str]:
        lines = ["expiry;tenor;atm;annuity;digitalAdj;ytsAdj;marketzerorate;modelzerorate;diff(bp)"]
        for i, (expiry, tenor) in enumerate(zip(self.expiries, self.tenors, strict=True)):
            market, model = self.market_zerorate[i], self.model_zerorate[i]
            numbers = [
                self.atm[i],
                self.annuity[i],
                self.digitals_adjustment_factors[i],
                self.adjustment_factors[i],
                market,
                model,
                (market - model) * 10000.0,
            ]
            lines.append(f"{expiry};{tenor};{_row(numbers)}")
        return lines

    def _smile_fit(self) -> list[str]:
        columns = (
            self.smile_strikes,
            self.market_raw_call_premium,
            self.market_call_premium,
            self.model_call_premium,
            self.market_raw_put_premium,
            self.market_put_premium,
            self.model_put_premium,
            self.market_vega,
        )
        names = [f"{expiry}/{tenor}" for expiry, tenor in zip(self.expiries, self.tenors, strict=True)]
        header = ";".join(
            f"strike({p});marketCallRaw({p};marketCall({p});modelCall({p});marketPutRaw({p});"
            f"marketPut({p});modelPut({p});marketVega({p})"
            for p in names
        )
        rows = [
            _row([column[i][j] for i in range(len(names)) for column in columns])
            for j in range(len(self.smile_strikes[0]))
        ]
        return [header, *rows]


class ZeroHelper:
    """Difference of the digital price at a strike to the given one.

    # C++ parity: ``MarkovFunctional::ZeroHelper`` (markovfunctional.hpp:480-495).
    """

    __slots__ = ("_cp", "_expiry", "_market_price", "_model")

    def __init__(
        self, model: MarkovFunctional, expiry: Date, cp: CalibrationPoint, market_price: float
    ) -> None:
        self._model = model
        self._expiry = expiry
        self._cp = cp
        self._market_price = market_price

    def __call__(self, strike: float) -> float:
        return (
            self._model.market_digital_price(self._expiry, self._cp, OptionType.Call, strike)
            - self._market_price
        )


class _NumeraireRow:
    """The numeraire of one date by state: a cubic, flat outside of the grid.

    # C++ parity: ``FlatExtrapolator`` over the cubic of markovfunctional.cpp:221-229,
    evaluated for many states at once.
    """

    __slots__ = ("_a", "_b", "_c", "_x", "_y")

    def __init__(self, x: _Array, y: _Array) -> None:
        cubic: CubicInterpolation = payoff_interpolation(x, y)
        self._x = x
        self._y = y.copy()
        self._a = np.asarray(cubic.a_coefficients(), dtype=np.float64)
        self._b = np.asarray(cubic.b_coefficients(), dtype=np.float64)
        self._c = np.asarray(cubic.c_coefficients(), dtype=np.float64)

    def __call__(self, y: _Array) -> _Array:
        bound = np.clip(y, self._x[0], self._x[-1])
        j = np.searchsorted(self._x[:-1], bound, side="right") - 1
        dx = bound - self._x[j]
        return self._y[j] + dx * (self._a[j] + dx * (self._b[j] + dx * self._c[j]))


class MarkovFunctional(Gaussian1dModel, CalibratedModel):
    """One-factor Markov functional model calibrated to swaptions or caplets.

    # C++ parity: ``class MarkovFunctional`` (markovfunctional.hpp:99-536).
    """

    _settings: MarkovFunctionalSettings
    _model_outputs: ModelOutputs
    _reversion: float
    _volstepdates: list[Date]
    _volatilities: list[float]
    _swaption_vol: SwaptionVolatilityStructure | None
    _swaption_expiries: list[Date]
    _swaption_tenors: list[Period]
    _swap_index_base: SwapIndex | None
    _caplet_vol: OptionletVolatilityStructure | None
    _caplet_expiries: list[Date]
    _ibor_index: IborIndex
    _volsteptimes: list[float]
    _times: list[float]
    _numeraire_date: Date
    _numeraire_time: float
    _calibration_points: dict[Date, CalibrationPoint]
    _arbitrage_indices: list[tuple[int, int]]
    _forced_arbitrage_indices: list[tuple[int, int]]

    def __init__(
        self,
        term_structure: YieldTermStructure,
        reversion: float,
        volstepdates: Sequence[Date],
        volatilities: Sequence[float],
        swaption_vol: SwaptionVolatilityStructure,
        swaption_expiries: Sequence[Date],
        swaption_tenors: Sequence[Period],
        swap_index_base: SwapIndex,
        model_settings: MarkovFunctionalSettings | None = None,
    ) -> None:
        """A model calibrated to the smiles of swaptions."""
        qassert.require(
            len(swaption_expiries) == len(swaption_tenors),
            f"number of swaption expiries ({len(swaption_expiries)}) is differnt from number of "
            f"swaption tenors ({len(swaption_tenors)})",
        )
        qassert.require(
            len(swaption_expiries) > 0, "need at least one swaption expiry to calibrate numeraire"
        )
        self._swaption_vol = swaption_vol
        self._swaption_expiries = list(swaption_expiries)
        self._swaption_tenors = list(swaption_tenors)
        self._swap_index_base = swap_index_base
        self._caplet_vol = None
        self._caplet_expiries = []
        self._ibor_index = swap_index_base.ibor_index()
        self._construct(term_structure, reversion, volstepdates, volatilities, model_settings)

    @classmethod
    def from_caplets(
        cls,
        term_structure: YieldTermStructure,
        reversion: float,
        volstepdates: Sequence[Date],
        volatilities: Sequence[float],
        caplet_vol: OptionletVolatilityStructure,
        caplet_expiries: Sequence[Date],
        ibor_index: IborIndex,
        model_settings: MarkovFunctionalSettings | None = None,
    ) -> MarkovFunctional:
        """A model calibrated to the smiles of caplets."""
        qassert.require(
            len(caplet_expiries) > 0, "need at least one caplet expiry to calibrate numeraire"
        )
        model = cls.__new__(cls)
        model._swaption_vol = None
        model._swaption_expiries = []
        model._swaption_tenors = []
        model._swap_index_base = None
        model._caplet_vol = caplet_vol
        model._caplet_expiries = list(caplet_expiries)
        model._ibor_index = ibor_index
        model._construct(term_structure, reversion, volstepdates, volatilities, model_settings)
        return model

    def _construct(
        self,
        term_structure: YieldTermStructure,
        reversion: float,
        volstepdates: Sequence[Date],
        volatilities: Sequence[float],
        model_settings: MarkovFunctionalSettings | None,
    ) -> None:
        qassert.require(linked(term_structure) is not None, "yield term structure handle is empty")
        Gaussian1dModel.__init__(self, term_structure=term_structure)
        CalibratedModel.__init__(self, n_arguments=1)
        # C++ takes the settings by value, and validate() can change them.
        self._settings = (
            MarkovFunctionalSettings() if model_settings is None else dataclasses.replace(model_settings)
        )
        self._settings.validate()
        self._reversion = reversion
        self._volstepdates = list(volstepdates)
        self._volatilities = list(volatilities)
        self._calibration_points = {}
        self._arbitrage_indices = []
        self._forced_arbitrage_indices = []
        self._initialize()

    # --- LazyObject and CalibratedModel ---

    def update(self) -> None:
        LazyObject.update(self)

    def _perform_calculations(self) -> None:
        Gaussian1dModel._perform_calculations(self)
        self._update_times()
        self._update_smiles()
        self._update_numeraire_tabulation()

    def generate_arguments(self) -> None:
        self._mf_process()._set_vols(self._arguments[0].params)  # pyright: ignore[reportPrivateUsage]
        if self.is_calculated():
            self._update_numeraire_tabulation()
        else:
            self.calculate()
        self.notify_observers()

    def calibrate(
        self,
        instruments: Sequence[Any],
        method: OptimizationMethod,
        end_criteria: EndCriteria,
        constraint: Constraint | None = None,
        weights: list[float] | None = None,
        fix_parameters: list[bool] | None = None,
    ) -> None:
        """Calibrate the volatilities, by default all but the first one."""
        if not fix_parameters:
            fix_parameters = [i == 0 for i in range(len(self._volatilities))]
        CalibratedModel.calibrate(
            self, instruments, method, end_criteria, constraint, weights, fix_parameters
        )

    def _mf_process(self) -> MfStateProcess:
        assert isinstance(self._state_process, MfStateProcess)
        return self._state_process

    # --- set-up (markovfunctional.cpp:87-286) ---

    def _update_times(self) -> None:
        self._model_outputs.messages.append("updating times")
        self._update_times1()
        self._update_times2()

    def _update_times1(self) -> None:
        ts = self.term_structure
        self._volsteptimes = [ts.time_from_reference(d) for d in self._volstepdates]
        for j, t in enumerate(self._volsteptimes):
            if j == 0:
                qassert.require(t > 0.0, f"volsteptimes must be positive ({t:g})")
            else:
                previous = self._volsteptimes[j - 1]
                qassert.require(
                    t > previous,
                    f"volsteptimes must be strictly increasing ({previous:g}@{j - 1}, {t:g}@{j})",
                )
        if self._state_process is not None:
            self._mf_process()._set_times(self._volsteptimes)  # pyright: ignore[reportPrivateUsage]

    def _update_times2(self) -> None:
        ts = self.term_structure
        self._numeraire_time = ts.time_from_reference(self._numeraire_date)
        expiries = sorted(self._calibration_points)
        self._times = [0.0, *(ts.time_from_reference(d) for d in expiries), self._numeraire_time]
        self._model_outputs.expiries = expiries
        self._model_outputs.tenors = [self._calibration_points[d].tenor for d in expiries]
        qassert.require(
            len(self._volatilities) == len(self._volsteptimes) + 1,
            f"there must be n+1 volatilities ({len(self._volatilities)}) for n volatility step times "
            f"({len(self._volsteptimes)})",
        )

    def _initialize(self) -> None:
        self._model_outputs = ModelOutputs(settings=self._settings, messages=["initializing"])

        gauss_hermite = GaussHermiteIntegration(self._settings.gauss_hermite_points)
        x = np.array(gauss_hermite.x(), dtype=np.float64)
        w = np.array(gauss_hermite.weights(), dtype=np.float64)
        self._normal_integral_w: _Array = np.array(
            [wi * (ieee.exp(-xi * xi) * M_1_SQRTPI) for xi, wi in zip(x, w, strict=True)]
        )
        self._normal_integral_x: _Array = x * M_SQRT2

        self._update_times1()

        for expiry in self._caplet_expiries:
            self._make_caplet_calibration_point(expiry)
        for expiry, tenor in zip(self._swaption_expiries, self._swaption_tenors, strict=True):
            self._make_swaption_calibration_point(expiry, tenor)
        self._numeraire_date = Date.min_date()
        while not self._fill_calibration_points():
            pass

        self._update_times2()

        sigma = PiecewiseConstantParameter(self._volsteptimes, PositiveConstraint())
        for i, v in enumerate(self._volatilities):
            sigma.set_param(i, v)
        self._arguments[0] = sigma
        self._state_process = MfStateProcess(
            reversion=self._reversion, times=self._volsteptimes, vols=sigma.params
        )

        self._y: _Array = self.y_grid(self._settings.y_std_devs, self._settings.y_grid_points)
        self._discrete_numeraire: _Array = np.ones((len(self._times), self._y.size), dtype=np.float64)
        self._numeraire: list[_NumeraireRow] = [
            _NumeraireRow(self._y, row) for row in self._discrete_numeraire
        ]

        for observable in (self.term_structure, self._swaption_vol, self._caplet_vol):
            if observable is not None:
                observable.register_with(self)

    def _fill_calibration_points(self) -> bool:
        """Add a point at the last payment date that no other one covers; ``True`` when there is none."""
        known = self._numeraire_date
        for n, (expiry, point) in enumerate(sorted(self._calibration_points.items(), reverse=True)):
            if point.payment_dates[-1] > self._numeraire_date:
                self._numeraire_date = known = point.payment_dates[-1]
                if n > 0:
                    return False
            for d in reversed(point.payment_dates):
                if d < known:
                    if self._swap_index_base is None:
                        self._make_caplet_calibration_point(d)
                    else:
                        months = max(1, int(((known - d) / 365.25) * 12.0))
                        while self._underlying(d, _months(months)).maturity_date() < known:
                            months += 1
                        self._make_swaption_calibration_point(d, _months(months))
                    return False
            known = expiry
        return True

    def _underlying(self, fixing: Date, tenor: Period, swap_index: SwapIndex | None = None) -> Any:
        index = self._swap_index_base if swap_index is None else swap_index
        qassert.require(index is not None, "No swap index given")
        assert index is not None
        return cast("Any", self._cached_underlying_swap(index, fixing, tenor))

    def _make_swaption_calibration_point(self, expiry: Date, tenor: Period) -> None:
        qassert.require(
            expiry not in self._calibration_points,
            f"swaption expiry ({expiry}) occurs more than once in calibration set",
        )
        assert self._swap_index_base is not None
        underlying = self._underlying(expiry, tenor)
        schedule = underlying.fixed_schedule()
        dates: list[Date] = list(schedule.dates)
        day_counter = self._swap_index_base.day_counter()
        p = CalibrationPoint(is_caplet=False, tenor=tenor)
        for k in range(1, len(dates)):
            p.year_fractions.append(day_counter.year_fraction(expiry if k == 1 else dates[k - 1], dates[k]))
            p.payment_dates.append(schedule.calendar.adjust(dates[k], underlying.payment_convention()))
        self._calibration_points[expiry] = p

    def _make_caplet_calibration_point(self, expiry: Date) -> None:
        qassert.require(
            expiry not in self._calibration_points,
            f"caplet expiry ({expiry}) occurs more than once in calibration set",
        )
        end_date = self._caplet_end_date(expiry, self._ibor_index)
        # the first period is adjusted to start on expiry
        self._calibration_points[expiry] = CalibrationPoint(
            is_caplet=True,
            tenor=self._ibor_index.tenor(),
            payment_dates=[end_date],
            year_fractions=[self._ibor_index.day_counter().year_fraction(expiry, end_date)],
        )

    @staticmethod
    def _caplet_end_date(fixing: Date, index: IborIndex) -> Date:
        return index.fixing_calendar().advance_period(
            index.value_date(fixing), index.tenor(), index.business_day_convention(), index.end_of_month()
        )

    # --- smiles (markovfunctional.cpp:288-441) ---

    def _update_smiles(self) -> None:
        self._model_outputs.messages.append("updating smiles")
        self._model_outputs.dirty = True
        self._arbitrage_indices = []
        s = self._settings
        ts = self.term_structure
        for n, (expiry, p) in enumerate(sorted(self._calibration_points.items(), reverse=True)):
            annuity = 0.0
            for year_fraction, d in zip(p.year_fractions, p.payment_dates, strict=True):
                annuity += year_fraction * ts.discount(d, True)
            p.annuity = annuity
            p.atm = (ts.discount(expiry, True) - ts.discount(p.payment_dates[-1], True)) / annuity
            if p.is_caplet:
                assert self._caplet_vol is not None
                section = self._caplet_vol.smile_section(expiry, True)
            else:
                assert self._swaption_vol is not None
                section = self._swaption_vol.smile_section(expiry, p.tenor, True)
            raw = AtmSmileSection(base=section, atm=p.atm)
            p.raw_smile_section = raw

            left, right = -1, 2**31 - 1
            if n < len(self._forced_arbitrage_indices):
                left, right = self._forced_arbitrage_indices[n]
            p.smile_section = self._treated_section(expiry, p, raw, left, right)

            # a custom smile takes care of this itself
            if not s.has(Adjustments.CustomSmile):
                shift = p.smile_section.shift()
                p.min_rate_digital = p.smile_section.digital_option_price(
                    s.lower_rate_bound - shift, OptionType.Call, p.annuity, s.digital_gap
                )
                p.max_rate_digital = p.smile_section.digital_option_price(
                    s.upper_rate_bound - shift, OptionType.Call, p.annuity, s.digital_gap
                )

    def _treated_section(
        self, expiry: Date, p: CalibrationPoint, raw: SmileSection, left: int, right: int
    ) -> SmileSection:
        s = self._settings
        source = raw
        if s.has(Adjustments.KahaleSmile):
            interpolate = s.has(Adjustments.KahaleInterpolation)
        elif s.has(Adjustments.SabrSmile):
            source = self._sabr_section(expiry, p, raw)
            interpolate = False
        elif s.has(Adjustments.CustomSmile):
            assert s.custom_smile_factory is not None
            # C++ stores null indices, the largest unsigned integers
            self._arbitrage_indices.append((-1, -1))
            return s.custom_smile_factory.smile_section(raw, p.atm)
        else:
            return raw
        kahale = KahaleSmileSection(
            base=source,
            atm=p.atm,
            interpolate=interpolate,
            exponential_extrapolation=s.has(Adjustments.SmileExponentialExtrapolation),
            delete_arbitrage_points=s.has(Adjustments.SmileDeleteArbitragePoints),
            moneyness_grid=s.smile_moneyness_checkpoints,
            gap=s.digital_gap,
            forced_left_index=left,
            forced_right_index=right,
        )
        self._arbitrage_indices.append(kahale.core_indices())
        return kahale

    def _sabr_section(self, expiry: Date, p: CalibrationPoint, raw: SmileSection) -> SmileSection:
        # the first strike is zero, which is not wanted in the calibration
        k = SmileSectionUtils(raw, self._settings.smile_moneyness_checkpoints).strike_grid()[1:]
        qassert.require(
            raw.volatility_type() == VolatilityType.ShiftedLognormal,
            "MarkovFunctional: SABR calibration to normal input volatilities is not supported",
        )
        qassert.require(
            len(k) >= 4, f"for sabr calibration at least 4 points are needed (is {len(k)})"
        )
        vols = [raw.volatility(strike) for strike in k]

        return SabrInterpolatedSmileSection(
            option_date=expiry,
            forward=p.atm,
            strikes=k,
            vols=vols,
            alpha=0.03,
            beta=0.80,
            nu=0.50,
            rho=0.00,
            vega_weighted=True,
            day_counter=Actual365Fixed(),
            shift=raw.shift(),
        )

    # --- numeraire (markovfunctional.cpp:443-609) ---

    def _update_numeraire_tabulation(self) -> None:
        o = self._model_outputs
        o.messages.append("updating numeraire tabulation")
        o.dirty = True
        o.adjustment_factors = []
        o.digitals_adjustment_factors = []
        ts = self.term_structure
        numeraire0 = ts.discount(self._numeraire_time, True)
        points = sorted(self._calibration_points.items(), reverse=True)
        for idx, (expiry, p) in zip(range(len(self._times) - 2, 0, -1), points, strict=True):
            t = self._times[idx]
            annuities = np.zeros(self._y.size, dtype=np.float64)
            final_payments = annuities
            for year_fraction, d in zip(p.year_fractions, p.payment_dates, strict=True):
                final_payments = self._deflated_zerobond_array(ts.time_from_reference(d), t, self._y)
                annuities = annuities + final_payments * year_fraction
            integrals = self._annuity_integrals(annuities)

            factor = 1.0
            digital = self._sweep(idx, expiry, p, annuities, final_payments, integrals, numeraire0, factor)
            if self._settings.has(Adjustments.AdjustDigitals):
                factor = divide(p.annuity, digital)
                self._sweep(idx, expiry, p, annuities, final_payments, integrals, numeraire0, factor)
            o.digitals_adjustment_factors.insert(0, factor)

            adjustment = 1.0
            if self._settings.has(Adjustments.AdjustYts):
                self._numeraire[idx] = _NumeraireRow(self._y, self._discrete_numeraire[idx])
                model = float(self._deflated_zerobond_array(t, 0.0, np.zeros(1))[0])
                market = ts.discount(t, True) / ts.discount(self._numeraire_time, True)
                adjustment = model / market
                self._discrete_numeraire[idx] *= adjustment
            o.adjustment_factors.insert(0, adjustment)
            self._numeraire[idx] = _NumeraireRow(self._y, self._discrete_numeraire[idx])

    def _annuity_integrals(self, annuities: _Array) -> list[float]:
        """Integral of the deflated annuity from each state to the next one, and from the last one on."""
        y = self._y
        cubic = payoff_interpolation(y, annuities)
        a, b, c = cubic.a_coefficients(), cubic.b_coefficients(), cubic.c_coefficients()
        result = [
            self.gaussian_shifted_polynomial_integral(
                0.0, c[j], b[j], a[j], float(annuities[j]), float(y[j]), float(y[j]), float(y[j + 1])
            )
            for j in range(y.size - 1)
        ]
        result.append(self._upper_tail(a, b, c, annuities, y))
        return result

    def _upper_tail(self, a: Any, b: Any, c: Any, p: _Array, y: _Array) -> float:
        """Integral above the grid of the last segment, or of the value at its left end."""
        s = self._settings
        if s.has(Adjustments.NoPayoffExtrapolation):
            return 0.0
        i = y.size - 2
        flat = s.has(Adjustments.ExtrapolatePayoffFlat)
        cubic = (0.0, 0.0, 0.0) if flat else (c[i], b[i], a[i])
        return self.gaussian_shifted_polynomial_integral(
            0.0, *cubic, float(p[i]), float(y[i]), float(y[i + 1]), EXTRAPOLATION_BOUND
        )

    def _sweep(
        self,
        idx: int,
        expiry: Date,
        p: CalibrationPoint,
        annuities: _Array,
        final_payments: _Array,
        integrals: list[float],
        numeraire0: float,
        factor: float,
    ) -> float:
        """Fill the numeraires of a date from the highest state down; return the digital price at the lowest."""
        normalization = self.term_structure.discount(self._times[idx], True) / numeraire0
        digital = 0.0
        swap_rate0 = self._settings.upper_rate_bound / 2.0
        last = self._y.size - 1
        for j in range(last, -1, -1):
            integral = integrals[j]
            if integral < 0:
                self._model_outputs.messages.append(
                    f"WARNING: integral for digitalPrice is negative for j={j} ({integral:g}) --- reset it to zero."
                )
                integral = 0.0
            digital += integral * numeraire0 * factor
            swap_rate, check = self._market_rate(expiry, p, digital, swap_rate0)
            if check and j < last and swap_rate > swap_rate0:
                self._model_outputs.messages.append(
                    f"WARNING: swap rate is decreasing in y for t={self._times[idx]:g}, j={j} (y, swap rate) "
                    f"is ({self._y[j]:g},{swap_rate:g}) but for j={j + 1} it is ({self._y[j + 1]:g},{swap_rate0:g}) "
                    f"--- reset rate to {swap_rate0:g} in node j={j}"
                )
                swap_rate = swap_rate0
            swap_rate0 = swap_rate
            numeraire = 1.0 / max(swap_rate * float(annuities[j]) + float(final_payments[j]), 1e-6)
            self._discrete_numeraire[idx, j] = numeraire * normalization
        return digital

    def _market_rate(
        self, expiry: Date, p: CalibrationPoint, digital: float, guess: float
    ) -> tuple[float, bool]:
        """The rate for a digital price, and whether it has to fall with the state."""
        s = self._settings
        assert p.raw_smile_section is not None
        shift = p.raw_smile_section.shift()
        if s.has(Adjustments.CustomSmile):
            qassert.require(
                isinstance(p.smile_section, CustomSmileSection),
                "no CustomSmileSection given, this is unexpected...",
            )
            assert isinstance(p.smile_section, CustomSmileSection)
            return p.smile_section.inverse_digital_call(digital, p.annuity), True
        if digital >= p.min_rate_digital:
            return s.lower_rate_bound - shift, False
        if digital <= p.max_rate_digital:
            return s.upper_rate_bound, False
        return self._market_swap_rate(expiry, p, digital, guess, shift), True

    def _market_swap_rate(
        self, expiry: Date, p: CalibrationPoint, digital_price: float, guess: float, shift: float
    ) -> float:
        s = self._settings
        return Brent().solve(
            ZeroHelper(self, expiry, p, digital_price),
            s.market_rate_accuracy,
            max(min(guess, s.upper_rate_bound - 0.00001), s.lower_rate_bound - shift + 0.00001),
            s.lower_rate_bound - shift,
            s.upper_rate_bound,
        )

    def market_digital_price(
        self, expiry: Date, cp: CalibrationPoint, option_type: int, strike: float
    ) -> float:
        """Digital price of the smile section of a calibration point."""
        _ = expiry  # not used in C++ either
        assert cp.smile_section is not None
        return cp.smile_section.digital_option_price(
            strike, option_type, cp.annuity, self._settings.digital_gap
        )

    # --- numeraire and discount bonds by state (markovfunctional.cpp:704-808) ---

    def _numeraire_array(self, t: float, y: _Array) -> _Array:
        self.calculate()
        ts = self.term_structure
        discount = ts.discount(self._numeraire_time, True)
        if t < QL_EPSILON:
            return np.full(y.size, discount)
        inverse_normalization = discount / ts.discount(t, True)
        tz = min(t, self._times[-1])
        i = bisect.bisect_right(self._times, t, 0, len(self._times) - 1)
        ta, tb = self._times[i - 1], self._times[i]
        na, nb = self._numeraire[i - 1](y), self._numeraire[i](y)
        return inverse_normalization / ((tz - ta) / nb + (tb - tz) / na) * (tb - ta)

    def _deflated_zerobond_array(self, T: float, t: float, y: _Array) -> _Array:  # noqa: N803
        self.calculate()
        process = self.state_process()
        std_dev_0_t = process.std_deviation_1d(0.0, 0.0, t)
        # the standard deviation does not depend on the state
        std_dev_0_T = process.std_deviation_1d(0.0, 0.0, T)  # noqa: N806
        std_dev_t_T = process.std_deviation_1d(t, 0.0, T - t)  # noqa: N806
        ya = (y[:, None] * std_dev_0_t + std_dev_t_T * self._normal_integral_x) / std_dev_0_T
        numeraires = self._numeraire_array(T, ya.ravel()).reshape(ya.shape)
        result = np.zeros(y.size, dtype=np.float64)
        for i in range(self._normal_integral_w.size):
            result += self._normal_integral_w[i] / numeraires[:, i]
        return result

    def _zerobond_array(self, T: float, t: float, y: _Array) -> _Array:  # noqa: N803
        if t == 0.0:
            return np.full(y.size, self.term_structure.discount(T, True))
        return self._deflated_zerobond_array(T, t, y) * self._numeraire_array(t, y)

    def numeraire_impl(self, t: float, y: float, yts: YieldTermStructureProtocol | None) -> float:
        return float(self.numeraires_impl(t, np.array([y], dtype=np.float64), yts)[0])

    def numeraires_impl(self, t: float, states: _Array, yts: YieldTermStructureProtocol | None) -> _Array:
        ts = self.term_structure
        if t == 0.0:
            return np.full(
                states.size,
                ts.discount(self._numeraire_time, True) if yts is None else yts.discount(self._numeraire_time),
            )
        base = self._numeraire_array(t, states)
        if yts is None:
            return base
        return base * (
            yts.discount(self._numeraire_time)
            / yts.discount(t)
            * ts.discount(t)
            / ts.discount(self._numeraire_time)
        )

    def zerobond_impl(
        self,
        T: float,  # noqa: N803 — math symbol
        t: float,
        y: float,
        yts: YieldTermStructureProtocol | None,
    ) -> float:
        return float(self.zerobonds_impl(T, t, np.array([y], dtype=np.float64), yts)[0])

    def zerobonds_impl(
        self,
        T: float,  # noqa: N803 — math symbol
        t: float,
        states: _Array,
        yts: YieldTermStructureProtocol | None,
    ) -> _Array:
        ts = self.term_structure
        if t == 0.0:
            return np.full(states.size, (ts if yts is None else yts).discount(T, True))
        base = self._zerobond_array(T, t, states)
        if yts is None:
            return base
        return base * (yts.discount(T) / yts.discount(t) * ts.discount(t) / ts.discount(T))

    # --- outputs (markovfunctional.cpp:611-702 and 974-1175) ---

    def model_outputs(self) -> ModelOutputs:
        """The diagnostics, brought up to date after a new calibration."""
        o = self._model_outputs
        if not o.dirty:
            return o
        self.calculate()
        ts = self.term_structure
        times = self._times[1:-1]
        o.market_zerorate = [
            ts.zero_rate(t, Compounding.Continuous, Frequency.Annual).rate() for t in times
        ]
        # A small positive time, as the curve is used at 0.
        o.model_zerorate = [-ieee.log(self.zerobond(t, 1.0e-10)) / t for t in times]
        for rows in (
            o.smile_strikes,
            o.market_call_premium,
            o.market_put_premium,
            o.model_call_premium,
            o.model_put_premium,
            o.market_vega,
            o.market_raw_call_premium,
            o.market_raw_put_premium,
        ):
            rows.clear()
        for expiry, p in sorted(self._calibration_points.items()):
            # C++ never clears these two, so they grow with every new calibration.
            o.atm.append(p.atm)
            o.annuity.append(p.annuity)
            section, raw = p.smile_section, p.raw_smile_section
            assert section is not None
            assert raw is not None
            shift = section.shift()
            money = SmileSectionUtils(section, self._settings.smile_moneyness_checkpoints, p.atm).money_grid()
            normal = section.volatility_type() == VolatilityType.Normal
            strikes = [p.atm + m if normal else m * (p.atm + shift) - shift for m in money]
            o.smile_strikes.append(strikes)
            raw_call: list[float] = []
            raw_put: list[float] = []
            for k in strikes:
                try:
                    raw_call.append(raw.option_price(k, OptionType.Call, p.annuity))
                    raw_put.append(raw.option_price(k, OptionType.Put, p.annuity))
                except LibraryException:
                    # the section might have no at-the-money level
                    raw_call.append(0.0)
                    raw_put.append(0.0)
            o.market_raw_call_premium.append(raw_call)
            o.market_raw_put_premium.append(raw_put)
            o.market_call_premium.append([section.option_price(k, OptionType.Call, p.annuity) for k in strikes])
            o.market_put_premium.append([section.option_price(k, OptionType.Put, p.annuity) for k in strikes])
            o.model_call_premium.append(self._model_prices(OptionType.Call, expiry, p, strikes))
            o.model_put_premium.append(self._model_prices(OptionType.Put, expiry, p, strikes))
            o.market_vega.append([section.vega(k, p.annuity) for k in strikes])
        o.dirty = False
        return o

    def _model_prices(
        self, option_type: OptionType, expiry: Date, p: CalibrationPoint, strikes: list[float]
    ) -> list[float]:
        """Prices today of the instrument of the calibration, which starts on its expiry.

        # C++ parity: ``swaptionPriceInternal`` and ``capletPriceInternal`` with
        # zeroFixingDays; C++ works out the rates again for each strike.
        """
        ts = self.term_structure
        s = self._settings
        t = ts.time_from_reference(expiry)
        yg = self.y_grid(s.y_std_devs, s.y_grid_points, t)
        z = self.y_grid(s.y_std_devs, s.y_grid_points)
        annuity = np.zeros(yg.size, dtype=np.float64)
        last = annuity
        for year_fraction, d in zip(p.year_fractions, p.payment_dates, strict=True):
            last = self._zerobond_array(ts.time_from_reference(d), t, yg)
            annuity = annuity + last * year_fraction
        rate = (self._zerobond_array(t, t, yg) - last) / annuity
        numeraire = self._numeraire_array(t, yg)
        sign = 1.0 if option_type == OptionType.Call else -1.0
        return [
            self.numeraire(0.0)
            * self._payoff_integral(option_type, z, annuity * np.maximum(sign * (rate - k), 0.0) / numeraire)
            for k in strikes
        ]

    def _payoff_integral(self, option_type: OptionType, z: _Array, p: _Array) -> float:
        s = self._settings
        cubic = payoff_interpolation(z, p)
        a, b, c = cubic.a_coefficients(), cubic.b_coefficients(), cubic.c_coefficients()
        integral = self.gaussian_shifted_polynomial_integral
        price = 0.0
        for i in range(z.size - 1):
            price += integral(0.0, c[i], b[i], a[i], float(p[i]), float(z[i]), float(z[i]), float(z[i + 1]))
        if s.has(Adjustments.NoPayoffExtrapolation):
            return price
        flat = s.has(Adjustments.ExtrapolatePayoffFlat)
        if flat or option_type == OptionType.Call:
            price += self._upper_tail(a, b, c, p, z)
        if flat or option_type == OptionType.Put:
            first = (0.0, 0.0, 0.0) if flat else (c[0], b[0], a[0])
            price += integral(0.0, *first, float(p[0]), float(z[0]), -EXTRAPOLATION_BOUND, float(z[0]))
        return price

    # --- inspectors ---

    def settings(self) -> MarkovFunctionalSettings:
        """# C++ parity: ``modelSettings()``."""
        return self._settings

    def get_numeraire_date(self) -> Date:
        """# C++ parity: ``numeraireDate()``; that name is the numeraire at a date in ``Gaussian1dModel``."""
        return self._numeraire_date

    def numeraire_time(self) -> float:
        return self._numeraire_time

    def volatility(self) -> _Array:
        return self._arguments[0].params

    def reversion_value(self) -> float:
        return self._reversion

    def swap_index_base(self) -> SwapIndex | None:
        """The index of the swaptions, ``None`` for a model calibrated to caplets."""
        return self._swap_index_base

    def arbitrage_indices(self) -> list[tuple[int, int]]:
        """The arbitrage-free cores of the smiles, from the last expiry to the first."""
        self.calculate()
        return list(self._arbitrage_indices)

    def force_arbitrage_indices(self, indices: Sequence[tuple[int, int]]) -> None:
        """Set the cores of the smiles from the last expiry on; an empty list lets them be found again."""
        self._forced_arbitrage_indices = list(indices)
        self.update()


def _months(n: int) -> Period:
    return Period(n, TimeUnit.Months)


__all__ = [
    "Adjustments",
    "CalibrationPoint",
    "CustomSmileFactory",
    "CustomSmileSection",
    "MarkovFunctional",
    "MarkovFunctionalSettings",
    "ModelOutputs",
    "ZeroHelper",
]
