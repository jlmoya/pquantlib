"""Tests for pquantlib.testing.reference_reader."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from pquantlib.testing import reference_reader, tolerance

# --- happy path: loads the Stage 0 sentinel emitted by the C++ harness ------


def test_load_returns_dict() -> None:
    data = reference_reader.load("harness/sentinel")
    assert isinstance(data, dict)


def test_load_carries_quantlib_version() -> None:
    data = reference_reader.load("harness/sentinel")
    assert data["quantlib_version"] == "1.44.1"


def test_load_carries_sqrt_two_at_full_precision() -> None:
    data = reference_reader.load("harness/sentinel")
    tolerance.exact(data["sqrt_two"], 1.4142135623730951)


def test_load_carries_pi_at_full_precision() -> None:
    data = reference_reader.load("harness/sentinel")
    tolerance.tight(data["pi"], 3.141592653589793)


# --- error paths ------------------------------------------------------------


def test_load_missing_key_raises_filenotfound() -> None:
    with pytest.raises(FileNotFoundError):
        reference_reader.load("does/not/exist")


def test_load_with_explicit_start_walks_up_to_find_references_root(tmp_path: Path) -> None:
    # Create a fake nested directory that lives under the real repo. The loader
    # must walk up until it finds migration-harness/references.
    nested = tmp_path / "a" / "b" / "c"
    nested.mkdir(parents=True)
    with pytest.raises(FileNotFoundError):
        reference_reader.load("harness/sentinel", start=nested)


def test_load_raw_json_matches_disk(tmp_path: Path) -> None:
    """Loader must return the same dict json.load would, no munging."""
    data = reference_reader.load("harness/sentinel")
    # Locate the file via the same upward-walk logic and compare.
    cur = Path(__file__).resolve()
    for ancestor in (cur, *cur.parents):
        candidate = ancestor / "migration-harness" / "references" / "harness" / "sentinel.json"
        if candidate.is_file():
            with candidate.open("r", encoding="utf-8") as f:
                raw = json.load(f)
            assert data == raw
            return
    pytest.fail("could not locate sentinel.json from test file location")


@pytest.fixture
def two_systems(tmp_path: Path) -> Path:
    """A harness whose reference a/moves differs on Linux and whose a/same does not."""
    for folder, key, value in (
        ("references", "moves", 1.0),
        ("references", "same", 2.0),
        ("references-linux", "moves", 1.5),
    ):
        path = tmp_path / "migration-harness" / folder / "a" / f"{key}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"value": value}))
    return tmp_path


@pytest.mark.parametrize(
    ("platform", "key", "value"),
    [("linux", "a/moves", 1.5), ("linux", "a/same", 2.0), ("darwin", "a/moves", 1.0)],
)
def test_load_prefers_the_reference_made_on_linux_there(
    two_systems: Path, monkeypatch: pytest.MonkeyPatch, platform: str, key: str, value: float
) -> None:
    monkeypatch.setattr(sys, "platform", platform)
    assert reference_reader.load(key, start=two_systems) == {"value": value}


@pytest.mark.parametrize(("key", "values"), [("a/moves", [1.0, 1.5]), ("a/same", [2.0])])
def test_load_every_system(two_systems: Path, key: str, values: list[float]) -> None:
    assert [r["value"] for r in reference_reader.load_every_system(key, start=two_systems)] == values


@pytest.mark.parametrize("every_system", [False, True], ids=["load", "load_every_system"])
def test_preserves_signed_zero_and_exact_integers(two_systems: Path, every_system: bool) -> None:
    # C++ streams accrued amounts as bare -0 and Faure sequences as long integers.
    for folder in ("references", "references-linux"):
        path = two_systems / "migration-harness" / folder / "a" / "numbers.json"
        path.write_text('{"zeros": [-0, -0.0, 0], "sequence": 1350851717672992089, "text": "-0"}')

    if every_system:
        records = reference_reader.load_every_system("a/numbers", start=two_systems)
        assert len(records) == 2
    else:
        records = [reference_reader.load("a/numbers", start=two_systems)]
    for data in records:
        bare, decimal, zero = data["zeros"]
        tolerance.exact(bare, -0.0)
        tolerance.exact(decimal, -0.0)
        assert type(zero) is int
        assert zero == 0
        assert type(data["sequence"]) is int
        assert data["sequence"] == 1350851717672992089
        assert data["text"] == "-0"
