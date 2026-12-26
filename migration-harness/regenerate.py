#!/usr/bin/env python3
"""Run the C++ probes and compare what they print with the committed references.

    regenerate.py                 compare only; exit 1 if anything is wrong or has moved
    regenerate.py --write         also replace the references that changed
    regenerate.py heston          only the probes whose name contains "heston"

A probe prints one JSON document. The name of its target says where that belongs: v143_math_halton_probe writes
references/v143/math/halton.json.

The references are made on macOS. On Linux the script keeps references-linux instead: the references that C++ gives
differently there. The math libraries of the two systems round exp, log and pow differently in the last bit, and a fit or
a finite difference amplifies that. The ports call the same library, so each system compares with C++ on that system.

Every probe runs several times, and nothing in the repository changes unless --write is given. A reference that could
not be trusted is reported: a target without a binary, a binary without a target, a reference no probe writes, and a
probe that fails, prints no JSON or prints something else from one run to the next.
"""

import argparse
import json
import math
import os
import re
import subprocess
import sys
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from functools import partial
from pathlib import Path
from typing import Any

HARNESS = Path(__file__).resolve().parent

# Written by the programs in java/, for classes that exist in JQuantLib and not in C++.
FROM_JAVA = {"cluster/ws1.json", "cluster/ws2_java.json"}

# A reference is kept for Linux if a value moves by more than this, a tenth of what the tight tier allows.
LINUX_MOVE = 1e-13
# The distributions of the C++ standard library are implemented differently on the two systems, and the port follows macOS:
# cases with these names (a regular expression) keep the numbers of macOS.
NOT_FOR_LINUX = {"v143/experimental/pso.json": "", "java/experimental/math/annealing/functors.json": "Gaussian|LogNormal|SphereUntilCold"}


def targets(build: Path) -> set[str]:
    """The probe targets of the configured build."""
    done = subprocess.run(["make", "help"], cwd=build, capture_output=True, text=True, check=True)
    names = {line.removeprefix("... ").strip() for line in done.stdout.splitlines()}
    return {n for n in names if n.endswith("_probe")}


def run_probe(binary: Path, runs: int, timeout: int) -> tuple[str, str | None]:
    """Return (output, problem or None)."""
    if runs < 1:
        return "", "runs must be positive"
    first = ""
    for i in range(runs):
        try:
            done = subprocess.run([str(binary)], capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return "", f"still running after {timeout} s"
        if done.returncode != 0:
            return "", f"exit code {done.returncode}: {done.stderr.strip()[-200:]}"
        if i == 0:
            first = done.stdout
            try:
                json.loads(first)
            except ValueError as e:
                return "", f"prints no JSON: {e}"
        elif done.stdout != first:
            return "", "gives different output from one run to the next"
    return first, None


JsonValue = dict[str, Any] | list[Any] | int | float | str | None


def load_values(text: str) -> Any:
    # C++ streams can print negative floating-point zero without a decimal point.
    return json.loads(text, parse_int=lambda token: -0.0 if token == "-0" else int(token))


def scaled_difference(old: int | float, new: int | float) -> float:
    """Distance between finite values, scaled by their magnitude with a floor near zero."""
    scale = max(abs(old), abs(new), 1e-2)
    if type(old) is not type(new) and scale >= 2**53:
        # Subtracting a float would first round the integer or overflow converting it.
        return float(abs(Fraction(old) - Fraction(new)) / Fraction(scale))
    delta = abs(old - new)
    if delta == math.inf:
        return abs(old / scale - new / scale)
    return delta / scale


def differences(
    old: JsonValue, new: JsonValue, path: str = "", *, exact_integers: bool = False
) -> Iterator[tuple[str, float | None]]:
    """Yield (path, size) for each value that differs; None means the change is not subject to a threshold."""
    if isinstance(old, dict) and isinstance(new, dict):
        for key in sorted(old.keys() | new.keys()):
            if key in old and key in new:
                yield from differences(old[key], new[key], f"{path}/{key}", exact_integers=exact_integers)
            else:
                yield f"{path}/{key}", None
    elif isinstance(old, list) and isinstance(new, list):
        if len(old) != len(new):
            yield path, None
        else:
            for i, (a, b) in enumerate(zip(old, new, strict=True)):
                yield from differences(a, b, f"{path}[{i}]", exact_integers=exact_integers)
    elif isinstance(old, bool) or isinstance(new, bool):
        if old is not new:
            yield path, None
    elif isinstance(old, (int, float)) and isinstance(new, (int, float)):
        if old == new:
            if old == 0 and math.copysign(1, old) != math.copysign(1, new):
                yield path, None
            return
        if exact_integers and isinstance(old, int) and isinstance(new, int):
            yield path, None
            return
        if (isinstance(old, float) and not math.isfinite(old)) or (isinstance(new, float) and not math.isfinite(new)):
            if not (isinstance(old, float) and isinstance(new, float) and math.isnan(old) and math.isnan(new)):
                yield path, None
        else:
            yield path, scaled_difference(old, new)
    elif old != new:
        yield path, None


def platform_report(produced: dict[str, str], references: Path) -> dict[str, dict[str, Any]]:
    """Report raw cross-platform moves, including those below the overlay threshold."""
    report: dict[str, dict[str, Any]] = {}
    for rel, raw in sorted(produced.items()):
        base = references / rel
        if not base.exists():
            report[rel] = {"missing_baseline": True}
            continue
        numeric = other = 0
        largest, location = 0.0, ""
        for path, size in differences(load_values(base.read_text()), load_values(raw)):
            if size is None or not math.isfinite(size):
                other += 1
            else:
                numeric += 1
                if size > largest:
                    largest, location = size, path
        report[rel] = {
            "numeric_differences": numeric, "other_differences": other,
            "max_scaled_difference": largest, "largest_at": location,
        }
    return report


def for_linux(rel: str, text: str, references: Path) -> str | None:
    """The text to keep in references-linux, or None if the reference made on macOS serves there too."""
    text = text.replace("-nan", "nan")  # in messages: only the C library of Linux prints the sign of a NaN
    mac, new = load_values((references / rel).read_text()), load_values(text)
    if rel in NOT_FOR_LINUX:
        if not NOT_FOR_LINUX[rel]:
            return None
        same = {c["name"]: c for c in mac["cases"] if re.search(NOT_FOR_LINUX[rel], c["name"])}
        new["cases"] = [same.get(c["name"], c) for c in new["cases"]]
        text = json.dumps(new, indent=1) + "\n"
    # The isotropic walk driving GlobalOptimizer is checked bit for bit.
    threshold = 0.0 if rel == "java/experimental/math/isotropic/walk.json" else LINUX_MOVE
    changes = differences(mac, new, exact_integers=True)
    return text if any(size is None or size > threshold for _, size in changes) else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pattern", nargs="?", default="", help="part of a probe name")
    parser.add_argument("--write", action="store_true", help="replace the references that changed")
    parser.add_argument("--runs", type=int, default=3, help="runs per probe (default 3)")
    parser.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 4) // 2))
    parser.add_argument("--timeout", type=int, default=600, help="seconds allowed for one run")
    parser.add_argument("--probes", type=Path, default=HARNESS / "cpp/build/probes", help="folder of the built probes")
    parser.add_argument("--references", type=Path, default=HARNESS / "references")
    parser.add_argument("--platform-report", type=Path, help="raw differences before choosing platform overrides")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")
    if args.jobs < 1:
        parser.error("--jobs must be positive")

    declared = targets(args.probes)
    binaries = {p.name: p for p in args.probes.glob("*_probe") if os.access(p, os.X_OK)}
    missing = sorted(n for n in declared - binaries.keys() if args.pattern in n)
    orphans = sorted(n for n in binaries.keys() - declared if args.pattern in n)
    problems = [f"{n}: no binary, so it does not compile or was never built" for n in missing]
    problems += [f"{n}: a binary without a target" for n in orphans]
    selected = [binaries[n] for n in sorted(declared & binaries.keys()) if args.pattern in n]
    if not selected:
        problems.append(f"no probe matches {args.pattern!r}")

    produced: dict[str, str] = {}
    with ThreadPoolExecutor(args.jobs) as pool:
        results = list(pool.map(partial(run_probe, runs=args.runs, timeout=args.timeout), selected))
    for binary, (text, problem) in zip(selected, results, strict=True):
        if problem:
            problems.append(f"{binary.name}: {problem}")
        else:
            produced[binary.name.removesuffix("_probe").replace("_", "/") + ".json"] = text

    if not args.pattern:
        committed = {str(p.relative_to(args.references)) for p in args.references.rglob("*.json")}
        problems += [f"{r}: no probe writes this reference" for r in sorted(committed - produced.keys() - FROM_JAVA)]

    if args.platform_report:
        report = platform_report(produced, args.references)
        args.platform_report.write_text(json.dumps(report, indent=2) + "\n")

    folder = args.references
    wanted: dict[str, str | None] = dict(produced)
    if sys.platform == "linux":
        folder = args.references.with_name("references-linux")
        if not args.pattern:
            overlays = {str(p.relative_to(folder)) for p in folder.rglob("*.json")}
            problems += [f"{r}: no probe writes this Linux overlay" for r in sorted(overlays - produced.keys())]
        wanted = {}
        for rel, raw in produced.items():
            if not (args.references / rel).is_file():
                # None in wanted would remove an existing overlay on --write.
                problems.append(f"{rel}: missing baseline for Linux comparison")
                continue
            wanted[rel] = for_linux(rel, raw, args.references)

    moved: list[tuple[float, str, str]] = []
    for rel, text in sorted(wanted.items()):
        target = folder / rel
        old = target.read_text() if target.exists() else None
        if old == text:
            continue
        if text is None:
            moved.append((0.0, rel, "no longer needed"))
            if args.write:
                target.unlink()
            continue
        found = [] if old is None else list(differences(load_values(old), load_values(text)))
        numbers = [(path, size) for path, size in found if size is not None]
        worst = max(numbers, key=lambda d: d[1], default=None)
        note = "new" if old is None else f"{len(found)} values"
        if worst:
            note += f", largest move {worst[1]:.1e} at {worst[0]}"
        if len(numbers) < len(found):
            note += f", not a number: {next(path for path, size in found if size is None)}"
        moved.append((worst[1] if worst else 0.0, rel, note))
        if args.write:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text)

    print(f"{len(selected)} probes, {args.runs} runs each; {len(produced)} references, {len(moved)} changed")
    for _, rel, note in sorted(moved, reverse=True):
        print(f"  {rel}: {note}")
    for p in problems:
        print(f"PROBLEM {p}")
    if problems or (moved and not args.write):
        sys.exit(1)


if __name__ == "__main__":
    main()
