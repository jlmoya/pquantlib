"""The traits of the pseudo-random generators, and the Ranlux generators.

# C++ parity: test-suite/rngtraits.cpp (v1.44.1).
"""

from __future__ import annotations

import pytest

from pquantlib.math.array import total
from pquantlib.math.closeness import close, close_enough
from pquantlib.math.distributions.poisson_distribution import InverseCumulativePoisson
from pquantlib.math.randomnumbers.ranlux import Ranlux3UniformRng, Ranlux4UniformRng
from pquantlib.math.randomnumbers.rng_traits import PoissonPseudoRandom, PseudoRandom


def test_gaussian() -> None:
    rsg = PseudoRandom.make_sequence_generator(100, 1234)
    assert abs(total(rsg.next_sequence().value) - 4.09916) <= 1.0e-5


def test_default_poisson(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(PoissonPseudoRandom, "ic_instance", None)
    rsg = PoissonPseudoRandom.make_sequence_generator(100, 1234)
    assert close(total(rsg.next_sequence().value), 108.0)


def test_custom_poisson(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(PoissonPseudoRandom, "ic_instance", InverseCumulativePoisson(4.0))
    rsg = PoissonPseudoRandom.make_sequence_generator(100, 1234)
    assert close(total(rsg.next_sequence().value), 409.0)


def test_ran_lux() -> None:
    ranlux3 = Ranlux3UniformRng(2938723)
    ranlux4 = Ranlux4UniformRng(4390109)
    expected3 = (
        *(0.307448851544538826, 0.666313657894363587, 0.698528013702823358, 0.0217381272445322793),
        *(0.862964516238161394, 0.909193419106014034, 0.674484308686746914, 0.849607570377191479),
        *(0.054626078713596371, 0.416474163715683687),
    )
    expected4 = (
        *(0.222209169374078641, 0.420181950405986271, 0.0302156663005135329, 0.0836259809475237148),
        *(0.480549766594993599, 0.723472021829124401, 0.905819507194266293, 0.54072519936540786),
        *(0.445908421479817463, 0.651084788437518824),
    )
    for _ in range(10010):
        ranlux3.next()
        ranlux4.next()
    failures: list[str] = []
    for i, (x3, x4) in enumerate(zip(expected3, expected4, strict=True)):
        for name, rng, expected in (("ranlux3", ranlux3, x3), ("ranlux4", ranlux4, x4)):
            value = rng.next().value
            if not close_enough(value, expected):
                failures.append(f"{name}, number {i}: {value} instead of {expected}")
    assert not failures, "\n".join(failures)
