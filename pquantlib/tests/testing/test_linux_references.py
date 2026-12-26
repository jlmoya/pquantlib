"""Which C++ numbers ``migration-harness/regenerate.py`` keeps for Linux."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

_SCRIPT = Path(__file__).parents[3] / "migration-harness/regenerate.py"


@pytest.fixture(scope="module")
def script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("regenerate", _SCRIPT)
    assert spec
    assert spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _kept(script: ModuleType, folder: Path, name: str, mac: dict[str, Any], linux: dict[str, Any]) -> Any:
    (folder / name).parent.mkdir(parents=True, exist_ok=True)
    documents = [{"cases": [{"name": k, "expected": v} for k, v in d.items()]} for d in (mac, linux)]
    (folder / name).write_text(json.dumps(documents[0]))
    text = script.for_linux(name, json.dumps(documents[1]), folder)
    return None if text is None else {c["name"]: c["expected"] for c in json.loads(text)["cases"]}


def test_only_references_that_move(script: ModuleType, tmp_path: Path) -> None:
    assert _kept(script, tmp_path, "a.json", {"x": 1.0}, {"x": 1.0 + 1e-14}) is None
    assert _kept(script, tmp_path, "a.json", {"x": 1.0}, {"x": 1.0 + 1e-12}) == {"x": 1.0 + 1e-12}


def test_random_numbers_of_the_standard_library_stay_those_of_macos(script: ModuleType, tmp_path: Path) -> None:
    name = "java/experimental/math/annealing/functors.json"
    mac = {"SamplerGaussian, seed 0": 0.6, "SamplerLogNormal, seed 0": 0.5, "SphereUntilCold": 0.4, "SamplerCauchy, seed 0": 0.25}
    linux = {"SamplerGaussian, seed 0": 0.9, "SamplerLogNormal, seed 0": 0.7, "SphereUntilCold": 0.1, "SamplerCauchy, seed 0": 0.2500001}
    expected = {**mac, "SamplerCauchy, seed 0": 0.2500001}
    assert _kept(script, tmp_path, name, mac, linux) == expected
    assert _kept(script, tmp_path, name, mac, {**linux, "SamplerCauchy, seed 0": 0.25}) is None


def test_isotropic_walk_keeps_even_one_bit(script: ModuleType, tmp_path: Path) -> None:
    """GlobalOptimizer follows a different path after a single changed bit."""
    name = "java/experimental/math/isotropic/walk.json"
    mac = {"dimension 2": [[1.2905059800886667, 2.5154019236038994]]}
    linux = {"dimension 2": [[1.2905059800886665, 2.5154019236038994]]}
    assert _kept(script, tmp_path, name, mac, linux) == linux
    assert _kept(script, tmp_path, name, mac, mac) is None
