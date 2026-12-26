"""What the cases of this area repeat: a market behind quotes, greeks by differences, and a list of what went wrong."""

from __future__ import annotations

from collections.abc import Callable, Iterable

from pquantlib.daycounters.actual_360 import Actual360
from pquantlib.daycounters.day_counter import DayCounter
from pquantlib.instruments.instrument import Instrument
from pquantlib.instruments.one_asset_option import OneAssetOption
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.processes.black_scholes_merton_process import BlackScholesMertonProcess
from pquantlib.processes.stochastic_process_array import StochasticProcessArray
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.time.date import Date

from ..utilities import flat_rate, flat_vol, relative_error


def evaluation_date() -> Date:
    """The date of the settings; also for the cases where C++ takes ``Date::todaysDate()``."""
    return ObservableSettings().evaluation_date_or_today()


def set_evaluation_date(date: Date) -> None:
    ObservableSettings().evaluation_date = date


class Market:
    """A spot, two flat rates and a flat volatility behind quotes, and the process on them.

    Without ``today`` the curves move with the evaluation date.
    """

    def __init__(
        self,
        day_counter: DayCounter,
        today: Date | None = None,
        *,
        spot: float = 0.0,
        q: float = 0.0,
        r: float = 0.0,
        vol: float = 0.0,
    ) -> None:
        self.day_counter = day_counter
        self.spot, self.q, self.r, self.vol = SimpleQuote(spot), SimpleQuote(q), SimpleQuote(r), SimpleQuote(vol)
        self.dividend_curve = flat_rate(self.q, day_counter, today)
        self.risk_free_curve = flat_rate(self.r, day_counter, today)
        self.volatility = flat_vol(self.vol, day_counter, today)
        self.process = BlackScholesMertonProcess(
            x0=self.spot,
            dividend_ts=self.dividend_curve,
            risk_free_ts=self.risk_free_curve,
            black_vol_ts=self.volatility,
        )

    def set(self, spot: float, q: float, r: float, vol: float) -> None:
        self.spot.set_value(spot)
        self.q.set_value(q)
        self.r.set_value(r)
        self.vol.set_value(vol)


def four_assets(today: Date, spots: tuple[float, float, float, float]) -> StochasticProcessArray:
    """The correlated assets of the Everest, Himalaya and pagoda cases."""
    dc = Actual360()
    risk_free_curve = flat_rate(0.05, dc, today)
    processes = [
        BlackScholesMertonProcess(
            x0=SimpleQuote(spot),
            dividend_ts=flat_rate(q, dc, today),
            risk_free_ts=risk_free_curve,
            black_vol_ts=flat_vol(vol, dc, today),
        )
        for spot, q, vol in zip(spots, (0.01, 0.05, 0.04, 0.03), (0.30, 0.35, 0.25, 0.20), strict=True)
    ]
    correlation = [
        [1.00, 0.50, 0.30, 0.10],
        [0.50, 1.00, 0.20, 0.40],
        [0.30, 0.20, 1.00, 0.60],
        [0.10, 0.40, 0.60, 1.00],
    ]
    return StochasticProcessArray(processes, correlation)


def slopes(
    option: Instrument, names: Iterable[str], set_value: Callable[[float], object], x: float, h: float
) -> list[float]:
    """Central differences of the named results of ``option`` when x moves by h; x is set back."""
    names = tuple(names)
    set_value(x + h)
    up = [getattr(option, name)() for name in names]
    set_value(x - h)
    down = [getattr(option, name)() for name in names]
    set_value(x)
    return [(u - d) / (2 * h) for u, d in zip(up, down, strict=True)]


def quote_slope(option: Instrument, quote: SimpleQuote) -> float:
    """The derivative of the value by a quote, with the step that C++'s cases use."""
    x = quote.value()
    return slopes(option, ("npv",), quote.set_value, x, x * 1.0e-4)[0]


def date_slope(option: Instrument, day_counter: DayCounter) -> float:
    """The derivative of the value by time, from the day before to the day after."""
    today = evaluation_date()
    set_evaluation_date(today - 1)
    before = option.npv()
    set_evaluation_date(today + 1)
    after = option.npv()
    set_evaluation_date(today)
    return (after - before) / day_counter.year_fraction(today - 1, today + 1)


def analytic_greeks(option: Instrument, names: Iterable[str]) -> dict[str, float]:
    return {name: getattr(option, name)() for name in names}


def numerical_greeks(option: OneAssetOption, market: Market, names: Iterable[str]) -> dict[str, float]:
    """The same greeks as :func:`analytic_greeks` by differences; gamma is the difference of delta."""
    u = market.spot.value()
    delta, gamma = slopes(option, ("npv", "delta"), market.spot.set_value, u, u * 1.0e-4)
    by_name: dict[str, Callable[[], float]] = {
        "delta": lambda: delta,
        "gamma": lambda: gamma,
        "rho": lambda: quote_slope(option, market.r),
        "dividend_rho": lambda: quote_slope(option, market.q),
        "vega": lambda: quote_slope(option, market.vol),
        "theta": lambda: date_slope(option, market.day_counter),
    }
    return {name: by_name[name]() for name in names}


class Checks:
    """Collects what is wrong, so that one run shows all of it."""

    def __init__(self) -> None:
        self._failures: list[str] = []
        self._count = 0

    def error(self, error: float, tolerance: float, *context: object) -> None:
        self._count += 1
        if not error <= tolerance:
            self._failures.append(f"{' '.join(map(str, context))}: error {error}, tolerance {tolerance}")

    def close(self, calculated: float, expected: float, tolerance: float, *context: object) -> None:
        self.error(abs(calculated - expected), tolerance, *context, f"calculated {calculated}, expected {expected}")

    def greeks(
        self,
        calculated: dict[str, float],
        expected: dict[str, float],
        *context: object,
        reference: float,
        tolerance: float,
    ) -> None:
        """Compares the greeks relative to a price."""
        for greek, value in calculated.items():
            error = relative_error(expected[greek], value, reference)
            self.error(error, tolerance, greek, *context, f"calculated {value}, expected {expected[greek]}")

    def that(self, condition: bool, *context: object) -> None:
        self._count += 1
        if not condition:
            self._failures.append(" ".join(map(str, context)))

    def done(self) -> None:
        assert self._count > 0, "nothing was checked"
        assert not self._failures, f"{len(self._failures)} failures\n" + "\n".join(self._failures)
