#!/usr/bin/env python3
"""Every case of the C++ test suite must have a test in this port.

A C++ case ``testFooBar`` of ``test-suite/swap.cpp`` counts as ported when a function ``test_foo_bar`` stands in a
test file that names ``test-suite/swap.cpp``. Most of these files are in ``pquantlib/tests/cpp_suite``. The case
``test`` of ``optimizers.cpp`` is a function ``test``.

A case that cannot have a counterpart stands in ``cases-without-a-test.csv`` with the reason. A line there for a case
that is ported, or that C++ does not have, is an error too.

Usage: check_test_cases.py [--source <folder of the C++ sources>] [--list]
Exit 0 if every case is accounted for.
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

HARNESS = Path(__file__).resolve().parent
PORT = HARNESS.parent
REASONS = HARNESS / "cases-without-a-test.csv"

CASE = re.compile(r"BOOST_(?:AUTO|FIXTURE|DATA)_TEST_CASE(?:_TEMPLATE)?\s*\(\s*(\w+)")
COMMENT = re.compile(r"/\*.*?\*/|//[^\n]*", re.DOTALL)
TEST = re.compile(r"^\s*def (test|test_\w+)\s*\(", re.MULTILINE)
SOURCE = re.compile(r"test-suite/(\w+)\.cpp")


def plain(name: str) -> str:
    """``testFooBar`` and ``test_foo_bar`` are the same name, and so are ``fooBar`` and ``test_foo_bar``."""
    return name.replace("_", "").lower().removeprefix("test")


def cpp_cases(suite: Path) -> list[tuple[str, str]]:
    return [
        (file.stem, case)
        for file in sorted(suite.glob("*.cpp"))
        for case in CASE.findall(COMMENT.sub("", file.read_text(errors="replace")))
    ]


def ported_cases() -> set[tuple[str, str]]:
    ported: set[tuple[str, str]] = set()
    for file in PORT.glob("*/tests/**/test_*.py"):
        text = file.read_text()
        names = {plain(name) for name in TEST.findall(text)}
        ported |= {(stem, name) for stem in SOURCE.findall(text) for name in names}
    return ported


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=HARNESS / "cpp" / "quantlib")
    parser.add_argument("--list", action="store_true", help="name every missing case")
    args = parser.parse_args()

    cases = cpp_cases(args.source / "test-suite")
    if not cases:
        print(f"no C++ test cases below {args.source}: is the submodule checked out?")
        return 2
    ported = ported_cases()
    with REASONS.open(newline="") as f:
        reasons = {(row["file"], row["case"]): row["reason"] for row in csv.DictReader(f)}

    missing: dict[str, list[str]] = defaultdict(list)
    for file, case in cases:
        if (file, plain(case)) not in ported and (file, case) not in reasons:
            missing[file].append(case)
    wrong = [
        key for key, reason in reasons.items()
        if not reason.strip() or key not in cases or (key[0], plain(key[1])) in ported
    ]

    count = sum(map(len, missing.values()))
    print(f"{len(cases)} C++ cases, {len(reasons)} with a reason, {count} missing, {len(wrong)} wrong reasons")
    for file, names in missing.items():
        print(f"  {file}: {len(names)}" + (": " + " ".join(names) if args.list else ""))
    for file, case in wrong:
        print(f"  a reason that does not hold: {file} {case}")
    return 1 if count or wrong else 0


if __name__ == "__main__":
    sys.exit(main())
