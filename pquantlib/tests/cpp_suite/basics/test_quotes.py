"""Quotes.

# C++ parity: test-suite/quotes.cpp (v1.44.1).
"""

from __future__ import annotations

from collections.abc import Callable
from functools import reduce

import numpy as np

from pquantlib.daycounters.actual_actual import ActualActual
from pquantlib.daycounters.actual_actual import Convention as ActualActualConvention
from pquantlib.indexes.ibor.euribor import Euribor
from pquantlib.math.array import Array, norm2
from pquantlib.payoffs import OptionType
from pquantlib.pricingengines.black_formula import black_formula_implied_std_dev
from pquantlib.quotes.composite_quote import CompositeQuote
from pquantlib.quotes.derived_quote import DerivedQuote
from pquantlib.quotes.forward_value_quote import ForwardValueQuote
from pquantlib.quotes.implied_std_dev_quote import ImpliedStdDevQuote
from pquantlib.quotes.multi_composite_quote import MultiCompositeQuote
from pquantlib.quotes.simple_quote import SimpleQuote
from pquantlib.termstructures.yield_.flat_forward import FlatForward
from pquantlib.time.calendars.target import TARGET

from ..utilities import Flag
from ._tools import evaluation_date, years


def _add_all(x: Array) -> float:
    return reduce(lambda a, b: a + b, x.tolist(), 0.0)


def _mul_all(x: Array) -> float:
    return reduce(lambda a, b: a * b, x.tolist(), 1.0)


def test_observable() -> None:
    me = SimpleQuote(0.0)
    f = Flag()
    me.register_with(f)
    me.set_value(3.14)
    assert f.is_up(), "the observer was not notified of the change of the quote"


def test_derived() -> None:
    functions: list[Callable[[float], float]] = [lambda x: x + 10, lambda x: x * 10, lambda x: x - 10]
    me = SimpleQuote()
    for i, function in enumerate(functions):
        derived = DerivedQuote(me, function)
        for value in (12.0, 23.0, 34.0):
            me.set_value(value)
            assert abs(derived.value() - function(value)) <= 1.0e-10, f"function {i} of {value}"


def test_composite() -> None:
    functions: list[Callable[[float, float], float]] = [lambda x, y: x + y, lambda x, y: x * y, lambda x, y: x - y]
    me1 = SimpleQuote()
    me2 = SimpleQuote()
    for i, function in enumerate(functions):
        composite = CompositeQuote(me1, me2, function)
        for value in (12.0, 23.0, 34.0):
            me1.set_value(value)
            me2.set_value(value + 1)
            assert abs(composite.value() - function(value, value + 1)) <= 1.0e-10, f"function {i} of {value}"


def test_multi_composite() -> None:
    for function in (_add_all, _mul_all, norm2):
        quotes: list[SimpleQuote] = []
        for i in range(3):
            quotes.append(SimpleQuote(i + 1))
            composite = MultiCompositeQuote(quotes, function)
            for j in range(i + 1):
                quotes[j].set_value(j * 10 + 1)
                args = np.array([q.value() for q in quotes], dtype=np.float64)
                assert abs(composite.value() - function(args)) <= 1.0e-10, f"{function.__name__}, {i}, {j}"
                assert [composite.input_value(k) for k in range(len(quotes))] == [q.value() for q in quotes]


def test_forward_value_quote_and_implied_stdev_quote() -> None:
    forward_quote = SimpleQuote(0.05)
    today = evaluation_date()
    curve = FlatForward(today, forward_quote, ActualActual(ActualActualConvention.ISDA))
    tenor = years(1)
    euribor = Euribor(tenor, curve)
    fixing_date = TARGET().advance_period(today, tenor)

    # the quote agrees with the index
    forward_value_quote = ForwardValueQuote(euribor, fixing_date)
    assert abs(forward_value_quote.value() - euribor.fixing(fixing_date, True)) <= 1.0e-15

    f = Flag()
    forward_value_quote.register_with(f)
    forward_quote.set_value(0.04)
    assert f.is_up(), "the observer was not notified of the change of the forward rate"
    assert abs(forward_value_quote.value() - euribor.fixing(fixing_date, True)) <= 1.0e-15

    # the implied standard deviation
    forward_value_quote.unregister_with(f)
    f.lower()
    price = 0.02
    strike = 0.04
    guess = 0.15
    price_quote = SimpleQuote(price)
    implied_stdev_quote = ImpliedStdDevQuote(OptionType.Call, forward_quote, price_quote, strike, guess, 1.0e-6)
    expected = black_formula_implied_std_dev(
        OptionType.Call, strike, forward_quote.value(), price, 1.0, 0.0, guess, 1.0e-6
    )
    assert abs(implied_stdev_quote.value() - expected) <= 1.0e-15

    implied_stdev_quote.register_with(f)
    forward_quote.set_value(0.05)
    assert f.is_up(), "the observer was not notified of the change of the forward rate"
    implied_stdev_quote.value()
    f.lower()
    implied_stdev_quote.value()
    price_quote.set_value(0.11)
    assert f.is_up(), "the observer was not notified of the change of the price"
