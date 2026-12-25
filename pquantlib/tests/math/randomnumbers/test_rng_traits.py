"""The sequences that the random-number traits produce, against C++.

Reference: migration-harness/references/java/math/randomnumbers/rng/traits.json
Probe:     migration-harness/cpp/probes/java/math/randomnumbers/rng_traits_probe.cpp
"""

from __future__ import annotations

from typing import Any

import pytest

from pquantlib.math.distributions.inverse_cumulative_normal import InverseCumulativeNormal
from pquantlib.math.distributions.poisson_distribution import InverseCumulativePoisson
from pquantlib.math.randomnumbers.lecuyer import LecuyerUniformRng
from pquantlib.math.randomnumbers.random_number_generator import (
    InverseCumulative,
    RandomNumberGenerator,
    UniformSequenceGenerator,
)
from pquantlib.math.randomnumbers.rng_traits import (
    GenericLowDiscrepancy,
    GenericPseudoRandom,
    LowDiscrepancy,
    PoissonPseudoRandom,
    PseudoRandom,
)
from pquantlib.math.randomnumbers.sobol_rsg import SobolRsg
from pquantlib.pricingengines.mc_rng_traits import RngTraits
from pquantlib.testing import reference_reader, tolerance

_CASES: dict[str, dict[str, Any]] = {
    c["name"]: c for c in reference_reader.load("java/math/randomnumbers/rng/traits")["cases"]
}


class _Lecuyer(GenericPseudoRandom[RandomNumberGenerator, InverseCumulative]):
    urng_type = LecuyerUniformRng


class _PoissonSobol(GenericLowDiscrepancy[UniformSequenceGenerator, InverseCumulative]):
    ursg_type = SobolRsg
    ic_type = InverseCumulativePoisson


_TRAITS: dict[str, tuple[RngTraits, InverseCumulative]] = {
    "PseudoRandom": (PseudoRandom, InverseCumulativeNormal(1.0, 2.0)),
    "PoissonPseudoRandom": (PoissonPseudoRandom, InverseCumulativePoisson(4.0)),
    "LowDiscrepancy": (LowDiscrepancy, InverseCumulativeNormal(1.0, 2.0)),
    "Lecuyer": (_Lecuyer, InverseCumulativeNormal(1.0, 2.0)),
    "PoissonSobol": (_PoissonSobol, InverseCumulativePoisson(4.0)),
}


def test_every_case_has_traits() -> None:
    assert _CASES.keys() == {name + suffix for name in _TRAITS for suffix in ("", "/custom")}


@pytest.mark.parametrize("name", _CASES)
def test_sequences_match_cpp(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    traits, custom = _TRAITS[name.removesuffix("/custom")]
    if name.endswith("/custom"):
        monkeypatch.setattr(traits, "ic_instance", custom)
    inputs, expected = _CASES[name]["inputs"], _CASES[name]["expected"]
    generator = traits.make_sequence_generator(inputs["dimension"], inputs["seed"])
    assert generator.dimension() == expected["dimension"]
    assert bool(traits.allows_error_estimate) == expected["allows_error_estimate"]
    first, second = generator.next_sequence(), generator.next_sequence()
    for key, sample in (("first", first), ("second", second)):
        for i, (a, e) in enumerate(zip(sample.value.tolist(), expected[key], strict=True)):
            tolerance.tight(a, e, reason=f"{key}[{i}]")
    tolerance.exact(second.weight, float(expected["weight"]))
