"""The matrix of at-the-money swaption volatilities.

# C++ parity: test-suite/swaptionvolatilitymatrix.cpp (v1.44.1). As there, the evaluation date is the business day
# on or after today.
"""

from __future__ import annotations

from pquantlib.daycounters.actual_365_fixed import Actual365Fixed
from pquantlib.indexes.swap.euribor_swap_isda_fix_a import EuriborSwapIsdaFixA
from pquantlib.instruments.make_swaption import MakeSwaption
from pquantlib.math.closeness import close
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.pricingengines.swaption.black_swaption_engine import BlackSwaptionEngine
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.volatility.swaption.swaption_volatility_matrix import SwaptionVolatilityMatrix
from pquantlib.termstructures.volatility.volatility_type import VolatilityType
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.time import period
from pquantlib.time.date import Date

from .swaption_market import AtmVolatility, SwaptionMarketConventions, years


class _CommonVars:
    def __init__(self) -> None:
        self.atm = AtmVolatility()
        calendar = SwaptionMarketConventions.calendar
        ObservableSettings().evaluation_date = calendar.adjust(Date.todays_date())
        self.term_structure = FlatForward(
            None, SimpleQuote(0.05), Actual365Fixed(), settlement_days=0, calendar=calendar
        )

    def structures(self) -> list[tuple[str, SwaptionVolatilityMatrix, bool, bool]]:
        """Description, structure, whether the market data and whether the reference date are floating.

        C++ gives the same quotes to all four: with "fixed market data" the case does not move them.
        """
        today = ObservableSettings().evaluation_date_or_today()
        return [
            ("floating reference date, floating market data", self.atm.matrix(), True, True),
            ("fixed reference date, floating market data", self.atm.matrix(today), True, False),
            ("floating reference date, fixed market data", self.atm.matrix(), False, True),
            ("fixed reference date, fixed market data", self.atm.matrix(today), False, False),
        ]


def _observability_failures(
    variables: _CommonVars,
    description: str,
    vol: SwaptionVolatilityMatrix,
    market_data_floating: bool,
    reference_date_floating: bool,
) -> list[str]:
    settings = ObservableSettings()
    atm = variables.atm
    dummy_strike = 0.02
    reference_date = settings.evaluation_date_or_today()

    def volatility() -> float:
        return vol.volatility(reference_date + atm.options[0], atm.swaps[0], dummy_strike, False)

    failures: list[str] = []
    initial_vol = volatility()
    settings.evaluation_date = reference_date - years(1)
    new_vol = volatility()
    settings.evaluation_date = reference_date
    if reference_date_floating and initial_vol == new_vol:
        failures.append(f"{description}: the volatility should change when the reference date is changed")
    if not reference_date_floating and initial_vol != new_vol:
        failures.append(f"{description}: the volatility should not change when the reference date is changed")

    if market_data_floating:
        quote = atm.vols_handle[0][0]
        initial_volatility = quote.value()
        quote.set_value(10)
        new_vol = volatility()
        quote.set_value(initial_volatility)
        if initial_vol == new_vol:
            failures.append(f"{description}: the volatility should change when the market data is changed")
    return failures


def _coherence_failures(variables: _CommonVars, description: str, vol: SwaptionVolatilityMatrix) -> list[str]:
    atm, term_structure = variables.atm, variables.term_structure
    failures: list[str] = []

    for i, option in enumerate(atm.options):
        option_date = vol.option_date_from_tenor(option)
        if option_date != vol.option_dates()[i]:
            failures.append(f"{description}, {option}: option date {option_date}, not {vol.option_dates()[i]}")
        option_time = vol.time_from_reference(option_date)
        if not close(option_time, vol.option_times()[i]):
            failures.append(f"{description}, {option}: option time {option_time}, not {vol.option_times()[i]}")

    engine = BlackSwaptionEngine(term_structure, vol)
    for j, swap in enumerate(atm.swaps):
        swap_length = vol.swap_length(swap)
        if not close(swap_length, period.years(swap)):
            failures.append(f"{description}, {swap}: swap length {swap_length}")
        swap_index = EuriborSwapIsdaFixA(swap, term_structure)

        for i, option in enumerate(atm.options):
            where = f"{description}, {option} x {swap}"
            exp_vol = atm.vols[i][j]
            option_date = vol.option_date_from_tenor(option)
            option_time = vol.time_from_reference(option_date)
            for act_vol in (
                vol.volatility(option, swap, 0.05, True),
                vol.volatility(option_date, swap, 0.05, True),
                vol.volatility(option_time, swap_length, 0.05, True),
            ):
                if not abs(exp_vol - act_vol) <= 1.0e-16:
                    failures.append(f"{where}: volatility {act_vol}, not {exp_vol}")

            swaption = MakeSwaption(swap_index, option).with_pricing_engine(engine).build()
            exercise_date = swaption.exercise().dates()[0]
            if exercise_date != vol.option_dates()[i]:
                failures.append(f"{where}: exercise date {exercise_date}, not {vol.option_dates()[i]}")

            underlying = swaption.underlying_swap()
            swap_length_2 = vol.swap_length(underlying.start_date(), underlying.maturity_date())
            if not close(swap_length_2, swap_length):
                failures.append(f"{where}: swap length {swap_length_2} from the dates, not {swap_length}")

            act_vol = swaption.implied_volatility(
                swaption.npv(),
                term_structure,
                exp_vol * 0.98,
                1e-6,
                100,
                10.0e-7,
                4.0,
                VolatilityType.ShiftedLognormal,
                0.0,
            )
            if not abs(exp_vol - act_vol) <= 0.000001:
                failures.append(f"{where}: implied volatility {act_vol}, not {exp_vol}")
    return failures


def test_swaption_vol_matrix_observability() -> None:
    variables = _CommonVars()
    failures: list[str] = []
    for case in variables.structures():
        failures += _observability_failures(variables, *case)
    assert not failures, "\n".join(failures)


def test_swaption_vol_matrix_coherence() -> None:
    variables = _CommonVars()
    failures: list[str] = []
    for description, vol, _, _ in variables.structures():
        failures += _coherence_failures(variables, description, vol)
    assert not failures, "\n".join(failures)
