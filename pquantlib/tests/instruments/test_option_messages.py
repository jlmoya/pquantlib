"""Options and payoffs refuse the same things as C++, with the same words.

Reference: ``migration-harness/cpp/probes/java/instruments/option_messages_probe.cpp``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any

import pytest

from pquantlib.exceptions import LibraryException
from pquantlib.exercise import AmericanExercise, BermudanExercise, EuropeanExercise, Exercise
from pquantlib.instruments.asian_option import (
    ContinuousAveragingAsianOption,
    ContinuousAveragingAsianOptionArguments,
    DiscreteAveragingAsianOption,
    DiscreteAveragingAsianOptionArguments,
)
from pquantlib.instruments.average_type import AverageType
from pquantlib.instruments.barrier_option import BarrierOption, BarrierOptionArguments, BarrierType
from pquantlib.instruments.basket_option import (
    AverageBasketPayoff,
    BasketOption,
    MinBasketPayoff,
    SpreadBasketPayoff,
)
from pquantlib.instruments.cliquet_option import CliquetOption, CliquetOptionArguments
from pquantlib.instruments.double_barrier_option import DoubleBarrierOption, DoubleBarrierType
from pquantlib.instruments.european_option import EuropeanOption
from pquantlib.instruments.forward_vanilla_option import ForwardOptionArguments
from pquantlib.instruments.holder_extensible_option import HolderExtensibleOptionArguments
from pquantlib.instruments.instrument import Instrument, InstrumentResults
from pquantlib.instruments.lookback_option import (
    ContinuousFixedLookbackOption,
    ContinuousFixedLookbackOptionArguments,
    ContinuousFloatingLookbackOption,
    ContinuousFloatingLookbackOptionArguments,
    ContinuousPartialFixedLookbackOption,
    ContinuousPartialFloatingLookbackOption,
)
from pquantlib.instruments.one_asset_option import OneAssetOptionResults
from pquantlib.instruments.two_asset_barrier_option import (
    TwoAssetBarrierOption,
    TwoAssetBarrierOptionArguments,
)
from pquantlib.instruments.two_asset_correlation_option import (
    TwoAssetCorrelationOption,
    TwoAssetCorrelationOptionArguments,
)
from pquantlib.instruments.variance_swap import VarianceSwap
from pquantlib.option import Greeks, OptionArguments
from pquantlib.patterns.observable_settings import ObservableSettings
from pquantlib.payoffs import (
    FloatingTypePayoff,
    NullPayoff,
    OptionType,
    PercentageStrikePayoff,
    PlainVanillaPayoff,
    SuperFundPayoff,
    SuperSharePayoff,
)
from pquantlib.position import PositionType
from pquantlib.pricingengines.generic_engine import GenericEngine
from pquantlib.pricingengines.pricing_engine import PricingEngineArguments, PricingEngineResults
from pquantlib.testing.reference_reader import load
from pquantlib.testing.tolerance import exact
from pquantlib.time.date import Date
from pquantlib.time.month import Month

_CASES: dict[str, Any] = {
    c["name"]: c["expected"] for c in load("java/instruments/option/messages")["cases"]
}
_TODAY = Date.from_ymd(16, Month.September, 2015)
_EXPIRY = _TODAY + 365
_CALL = PlainVanillaPayoff(OptionType.Call, 100.0)
_FLOATING = FloatingTypePayoff(OptionType.Call)
_EUROPEAN = EuropeanExercise(_EXPIRY)
_FIXINGS = [_TODAY + 100, _TODAY + 200]


@pytest.fixture(autouse=True)
def _evaluation_date() -> Iterator[None]:  # pyright: ignore[reportUnusedFunction]
    settings = ObservableSettings()
    before = settings.evaluation_date
    settings.evaluation_date = _TODAY
    yield
    settings.evaluation_date = before


class _BareArguments(PricingEngineArguments):
    def validate(self) -> None:
        pass


class _BareResults(PricingEngineResults):
    def reset(self) -> None:
        pass


class _Idle(GenericEngine[PricingEngineArguments, PricingEngineResults]):
    """An engine that calculates nothing."""

    def calculate(self) -> None:
        pass


class _Plain(Instrument):
    """An instrument that says nothing about its arguments."""

    def is_expired(self) -> bool:
        return False


def _filled[A: OptionArguments](arguments: A, **fields: Any) -> A:
    arguments.payoff = _CALL
    arguments.exercise = _EUROPEAN
    for name, value in fields.items():
        assert hasattr(arguments, name)
        setattr(arguments, name, value)
    return arguments


def _barrier(**fields: Any) -> Callable[[], object]:
    return _filled(BarrierOptionArguments(), **fields).validate


def _two_asset_barrier(**fields: Any) -> Callable[[], object]:
    return _filled(TwoAssetBarrierOptionArguments(), **fields).validate


def _extensible(premium: float, second: Date) -> Callable[[], object]:
    return _filled(
        HolderExtensibleOptionArguments(),
        premium=premium,
        second_expiry_date=second,
        second_strike=105.0,
    ).validate


def _forward(reset_date: Date) -> Callable[[], object]:
    return _filled(ForwardOptionArguments(), moneyness=1.1, reset_date=reset_date).validate


def _priced(
    instrument: Instrument,
    arguments: PricingEngineArguments | None = None,
    results: PricingEngineResults | None = None,
) -> Instrument:
    instrument.set_pricing_engine(
        _Idle(arguments or OptionArguments(), results or OneAssetOptionResults())
    )
    return instrument


def _vanilla(results: PricingEngineResults | None = None) -> EuropeanOption:
    option = EuropeanOption(_CALL, _EUROPEAN)
    _priced(option, results=results)
    return option


_REFUSED: dict[str, Callable[[], object]] = {
    "barrier: nothing": BarrierOptionArguments().validate,
    "barrier: no type": _barrier(),
    "barrier: no barrier": _barrier(barrier_type=BarrierType.DownIn),
    "barrier: no rebate": _barrier(barrier_type=BarrierType.DownIn, barrier=-90.0),
    "barrier: negative barrier and rebate": _barrier(
        barrier_type=BarrierType.DownIn, barrier=-90.0, rebate=-3.0
    ),
    "barrier: no height": _barrier(barrier_type=BarrierType.DownIn, barrier=0.0, rebate=-3.0),
    "two asset barrier: no type": _two_asset_barrier(),
    "two asset barrier: no barrier": _two_asset_barrier(barrier_type=BarrierType.UpOut),
    "two asset barrier: negative barrier": _two_asset_barrier(
        barrier_type=BarrierType.UpOut, barrier=-90.0
    ),
    "two asset correlation: no strike": _filled(TwoAssetCorrelationOptionArguments()).validate,
    "discrete Asian: no type": _filled(DiscreteAveragingAsianOptionArguments()).validate,
    "continuous Asian: no type": _filled(ContinuousAveragingAsianOptionArguments()).validate,
    "cliquet: other payoff": _filled(CliquetOptionArguments()).validate,
    "cliquet: negative moneyness": _filled(
        CliquetOptionArguments(), payoff=PercentageStrikePayoff(OptionType.Call, -1.5)
    ).validate,
    "holder extensible: negative premium": _extensible(-1.0, _EXPIRY + 30),
    "holder extensible: free": _extensible(0.0, _EXPIRY + 30),
    "holder extensible: no date": _extensible(1.0, Date()),
    "holder extensible: early date": _extensible(1.0, _EXPIRY - 1),
    "holder extensible: same date": _extensible(1.0, _EXPIRY),
    "forward option: reset in the past": _forward(_TODAY - 1),
    "forward option: reset today": _forward(_TODAY),
    "engine: plain instrument": lambda: _priced(_Plain()).npv(),
    "engine: option": lambda: _priced(EuropeanOption(_CALL, _EUROPEAN), _BareArguments()).npv(),
    "engine: barrier": lambda: _priced(
        BarrierOption(BarrierType.DownIn, 90.0, 0.0, _CALL, _EUROPEAN)
    ).npv(),
    "engine: double barrier": lambda: _priced(
        DoubleBarrierOption(DoubleBarrierType.KnockIn, 90.0, 110.0, 0.0, _CALL, _EUROPEAN)
    ).npv(),
    "engine: two asset barrier": lambda: _priced(
        TwoAssetBarrierOption(BarrierType.DownIn, 90.0, _CALL, _EUROPEAN)
    ).npv(),
    "engine: two asset correlation": lambda: _priced(
        TwoAssetCorrelationOption(OptionType.Call, 90.0, 95.0, _EUROPEAN)
    ).npv(),
    "engine: basket": lambda: _priced(
        BasketOption(MinBasketPayoff(_CALL), _EUROPEAN), _BareArguments()
    ).npv(),
    "engine: discrete Asian": lambda: _priced(
        DiscreteAveragingAsianOption(AverageType.Geometric, 1.0, 0, _FIXINGS, _CALL, _EUROPEAN)
    ).npv(),
    "engine: continuous Asian": lambda: _priced(
        ContinuousAveragingAsianOption(AverageType.Geometric, _CALL, _EUROPEAN)
    ).npv(),
    "engine: cliquet": lambda: _priced(
        CliquetOption(PercentageStrikePayoff(OptionType.Call, 1.1), _EUROPEAN, _FIXINGS)
    ).npv(),
    "engine: floating lookback": lambda: _priced(
        ContinuousFloatingLookbackOption(100.0, _FLOATING, _EUROPEAN)
    ).npv(),
    "engine: fixed lookback": lambda: _priced(
        ContinuousFixedLookbackOption(100.0, _CALL, _EUROPEAN)
    ).npv(),
    "engine: partial floating lookback": lambda: _priced(
        ContinuousPartialFloatingLookbackOption(100.0, 1.0, _TODAY + 100, _FLOATING, _EUROPEAN),
        ContinuousFloatingLookbackOptionArguments(),
    ).npv(),
    "engine: partial fixed lookback": lambda: _priced(
        ContinuousPartialFixedLookbackOption(_TODAY + 100, _CALL, _EUROPEAN),
        ContinuousFixedLookbackOptionArguments(),
    ).npv(),
    "engine: variance swap": lambda: _priced(
        VarianceSwap(PositionType.Long, 0.04, 100.0, _TODAY, _EXPIRY)
    ).npv(),
    "results: none": lambda: _vanilla(_BareResults()).npv(),
    "results: no greeks": lambda: _vanilla(InstrumentResults()).npv(),
    "results: no more greeks": lambda: _vanilla(Greeks()).npv(),
    "results: no value": lambda: _vanilla().npv(),
    "results: no cash probability": lambda: _vanilla().itm_cash_probability(),
    "results: no forward delta": lambda: _vanilla().delta_forward(),
    "results: no theta per day": lambda: _vanilla().theta_per_day(),
    "results: no strike sensitivity": lambda: _vanilla().strike_sensitivity(),
    "results: no elasticity": lambda: _vanilla().elasticity(),
    "results: unknown tag": lambda: _vanilla().result("vega bucket"),
    "payoff: null": lambda: NullPayoff()(100.0),
    "payoff: floating": lambda: _FLOATING(100.0),
    "payoff: spread of three": lambda: SpreadBasketPayoff(_CALL).accumulate([1.0, 2.0, 3.0]),
    "payoff: superfund strike": lambda: SuperFundPayoff(-1.5, 2.0),
    "payoff: superfund strikes": lambda: SuperFundPayoff(1.5, 1.25),
    "payoff: supershare strikes": lambda: SuperSharePayoff(1.5, 1.25, 10.0),
    "past fixings: too few": lambda: _averaged(AverageType.Geometric, [101.1]),
    "exercise: American": lambda: AmericanExercise(_EXPIRY, _TODAY),
    "exercise: Bermudan": lambda: BermudanExercise([]),
    "exercise: empty": lambda: Exercise(Exercise.Type.European).last_date(),
}


@pytest.mark.parametrize("name", _REFUSED)
def test_refusal(name: str) -> None:
    if _CASES[name] == "no error":
        _REFUSED[name]()
        return
    with pytest.raises(LibraryException) as error:
        _REFUSED[name]()
    assert str(error.value) == _CASES[name]


def test_every_refusal_of_the_probe_is_here() -> None:
    assert {name for name, expected in _CASES.items() if isinstance(expected, str)} == set(_REFUSED)


@pytest.mark.parametrize(
    ("name", "payoff", "prices"),
    [
        ("average of longer prices", AverageBasketPayoff(_CALL, [0.1, 0.2]), [110.0, 120.0, 130.0]),
        (
            "average of five",
            AverageBasketPayoff(_CALL, [0.1, 0.2, 0.3, 0.15, 0.25]),
            [101.1, 99.3, 87.7, 143.9, 0.3],
        ),
        ("equal average of five", AverageBasketPayoff(_CALL, n=5), [101.1, 99.3, 87.7, 143.9, 0.3]),
    ],
)
def test_average_basket(name: str, payoff: AverageBasketPayoff, prices: list[float]) -> None:
    exact(payoff.accumulate(prices), _CASES[name])


def _averaged(average_type: AverageType, past: list[float]) -> DiscreteAveragingAsianOptionArguments:
    dates = [_TODAY + 50, _TODAY - 20, _TODAY - 40, _TODAY, _TODAY + 10]
    option = DiscreteAveragingAsianOption.with_all_past_fixings(
        average_type, dates, _CALL, _EUROPEAN, past
    )
    arguments = DiscreteAveragingAsianOptionArguments()
    option.setup_arguments(arguments)
    return arguments


@pytest.mark.parametrize(
    ("name", "average_type"),
    [
        ("past fixings: arithmetic", AverageType.Arithmetic),
        ("past fixings: geometric", AverageType.Geometric),
    ],
)
def test_past_fixings_are_split_at_the_evaluation_date(name: str, average_type: AverageType) -> None:
    arguments = _averaged(average_type, [101.1, 99.3, 87.7])
    expected = _CASES[name]
    assert arguments.running_accumulator is not None
    exact(arguments.running_accumulator, expected["accumulator"])
    assert arguments.past_fixings == expected["past"]
    assert [d.serial_number() for d in arguments.fixing_dates] == expected["dates"]
