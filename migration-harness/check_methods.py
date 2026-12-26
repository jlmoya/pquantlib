#!/usr/bin/env python3
"""Audit named public C++ methods and Python stubs without importing the port.

This complements check_coverage.py (which owns missing/renamed classes).
Compare method names, not overload counts, signatures or numerical behaviour.
A small lexical scanner ignores bodies and inaccessible members. Python names
come from the owning class and its bases, never arbitrary text in its module.
Use a Python interpreter that understands the project's syntax. By default
read cpp/quantlib/ql, or pass --source pointing at a QuantLib checkout.

method_equivalents.tsv lists Python symbols to check instead of literal name
matches. Use Reason: only when no run-time symbol exists. method_refusals.tsv
pins individual diagnostics or empty hooks to a C++ source or language reason.
Both tables are checked for stale entries. Changing a diagnostic, adding a
second identical refusal, or removing a mapped method requires review.
"""

from __future__ import annotations

import argparse
import ast
import re
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOTS = [HERE.parent / pkg / "src" for pkg in ("pquantlib", "pquantlib-helpers", "pquantlib-contrib")]

CLASS = re.compile(
    r"\b(class|struct)\s+(?:(?:\[\[.*?\]\]|QL_DEPRECATED)\s+)?"
    r"(\w+)\s*(?:final\s*)?(?::(?!:)[^;{}]*)?\{"
)
BOUNDARY = re.compile(r"[{}]|\b(public|protected|private)\s*:")
METHOD = re.compile(r"(?:^|[\s&*>])(\w+)\s*\(")
EXCLUDE = {"operator", "noexcept", "explicit", "static_assert", "decltype", "defined", "sizeof", "alignof"}


def declarations(text: str) -> Iterator[tuple[str, str]]:
    """Walk top-level declaration fragments within each class, including nested classes."""
    text = re.sub(r'/\*.*?\*/|//[^\n]*|"(?:\\.|[^"\\])*"', " ", text, flags=re.S)
    text = re.sub(r"^\s*#.*$", "", text, flags=re.M)
    text = text.replace("BOOST_PREVENT_MACRO_SUBSTITUTION", "")
    for match in CLASS.finditer(text):
        name = match[2]
        public = match[1] == "struct"
        start = match.end()
        depth = 0
        for token in BOUNDARY.finditer(text, start):
            if depth == 0:
                if public:
                    for part in text[start : token.start()].split(";"):
                        method = METHOD.search(part)
                        # Constructor initializers and template aliases are not methods.
                        if (
                            method
                            and method[1][0].islower()
                            and method[1] != name
                            and not method[1].endswith("_")
                            and method[1] not in EXCLUDE
                            and not part.lstrip().startswith(("using ", "typedef ", "friend "))
                        ):
                            yield name, method[1]
                if token[0] == "}":
                    break
                if token[1]:
                    public = token[1] == "public"
            if token[0] == "{":
                depth += 1
            elif token[0] == "}":
                depth -= 1
            start = token.end()


def plain(name: str) -> str:
    return name.replace("_", "").lower()


def base_name(node: ast.expr) -> str:
    if isinstance(node, ast.Subscript):
        return base_name(node.value)
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return ""


GAP = re.compile(
    r"not (?:yet )?(?:implemented|ported|supported|handled)|does not implement|"
    r"unimplemented|unsupported|not yet available|must override|^stub$|\btodo\b|not (?:provided|available)$",
    re.I,
)


def placeholders(fn: ast.FunctionDef | ast.AsyncFunctionDef, protocol: bool) -> Iterator[tuple[int, str]]:
    """Report even conditional refusals. Ignore documentation, comments and type signatures."""
    body = [
        stmt
        for stmt in fn.body
        if not (isinstance(stmt, ast.Delete) and all(isinstance(t, ast.Name) for t in stmt.targets))
    ]
    if ast.get_docstring(fn) is not None:
        body = body[1:]
    contract = protocol or any(base_name(d) in {"overload", "abstractmethod"} for d in fn.decorator_list)
    if not contract and all(
        isinstance(s, ast.Pass)
        or (
            isinstance(s, (ast.Expr, ast.Return))
            and isinstance(s.value, ast.Constant)
            and s.value.value is Ellipsis
        )
        for s in body
    ):
        yield fn.lineno, "empty"
    for stmt in body:
        for node in ast.walk(stmt):
            if (
                isinstance(node, ast.Return)
                and isinstance(node.value, ast.Name)
                and node.value.id == "NotImplemented"
                and not fn.name.startswith("__")
            ):
                yield node.lineno, "return NotImplemented"
            if isinstance(node, ast.Raise) and node.exc:
                exc = node.exc.func if isinstance(node.exc, ast.Call) else node.exc
                if base_name(exc) in {"NotImplementedError", "NotImplemented"}:
                    yield node.lineno, "NotImplementedError"
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and GAP.search(node.value):
                if re.search(r"not (?:provided|available)$", node.value) and not (
                    len(body) <= 2 and isinstance(body[-1], (ast.Raise, ast.Expr))
                ):
                    continue
                yield node.lineno, " ".join(node.value.split())


def public_fields(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> Iterator[str]:
    if fn.name == "__init__":
        for attr in ast.walk(fn):
            if (
                isinstance(attr, ast.Attribute)
                and isinstance(attr.ctx, ast.Store)
                and isinstance(attr.value, ast.Name)
                and attr.value.id == "self"
                and not attr.attr.startswith("_")
            ):
                yield plain(attr.attr)


def python_index(roots: list[Path]) -> tuple[dict[str, set[str]], dict[str, int]]:
    """Index symbols and report each occurrence of a placeholder independently."""
    members: dict[str, set[str]] = defaultdict(set)
    parents: dict[str, set[str]] = defaultdict(set)
    refusals: dict[str, int] = {}
    occurrences: dict[str, int] = defaultdict(int)
    for root in roots:
        for file in sorted(root.rglob("*.py")):
            tree = ast.parse(file.read_text(encoding="utf-8"), str(file))
            for owner in ast.walk(tree):
                if isinstance(owner, ast.ClassDef):
                    name = owner.name
                    parents[name].update(base_name(base) for base in owner.bases)
                    members.setdefault(name, set())
                elif isinstance(owner, ast.Module):
                    name = ""
                else:
                    continue
                for node in owner.body:
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        members[name].add(plain(node.name))
                        members[name].update(public_fields(node))
                        for line, reason in placeholders(node, "Protocol" in parents[name]):
                            key = f"{file.relative_to(root).as_posix()} {name}.{node.name} {reason}"
                            occurrences[key] += 1
                            if occurrences[key] > 1:
                                key += f" #{occurrences[key]}"
                            refusals[key] = line
                    elif isinstance(node, (ast.AnnAssign, ast.Assign)):
                        for target in [node.target] if isinstance(node, ast.AnnAssign) else node.targets:
                            if isinstance(target, ast.Name):
                                members[name].add(plain(target.id))

    def inherited(name: str, visited: set[str]) -> set[str]:
        if name in visited or not name:
            return set()
        visited.add(name)
        result = set(members.get(name, ()))
        for base in parents.get(name, ()):
            result.update(inherited(base, visited))
        return result

    available = {name: inherited(name, set()) for name in members}
    available[""] = members[""]
    return available, refusals


def audit(ql: Path, roots: list[Path], equivalents: dict[str, str], exceptions: dict[str, str]) -> list[str]:
    if not ql.is_dir():
        return [f"No C++ source at {ql}. Initialize the pinned submodule or pass --source."]
    available, refusals = python_index(roots)
    issues: list[str] = []
    seen: set[str] = set()
    for refusal, line in refusals.items():
        if exceptions.get(refusal):
            seen.add(refusal)
        else:
            path, detail = refusal.split(" ", 1)
            issues.append(f"{path}:{line} {detail}")

    # Nested C++ Impl classes have no common interface. Python implements
    # them directly on the public calendar, day counter or interpolation.
    # Comparing all of them with a single unrelated Python Impl is unsound.
    methods = {
        (file.relative_to(ql).as_posix(), name, method)
        for file in ql.rglob("*.hpp")
        if file.name != "all.hpp"
        for name, method in declarations(file.read_text(errors="replace"))
        if name in available and name != "Impl"
    }
    if not methods:
        issues.append(f"No matching C++ methods in {ql}. Check the pinned submodule and Python sources.")
    for header, name, method in sorted(methods):
        key = f"{header} {name}.{method}"
        if plain(method) in available[name]:
            continue
        target = equivalents.get(key)
        if not target:
            issues.append(key)
            continue
        seen.add(key)
        if target.startswith("Reason: "):
            continue
        for symbol in target.split():
            owner_name, _, member_name = symbol.partition(".")
            if plain(member_name) not in available.get(owner_name, set()):
                issues.append(f"{key}: missing Python equivalent {symbol}")
    issues.extend(
        f"Stale exception: {key}" for key in sorted((exceptions.keys() | equivalents.keys()) - seen)
    )
    return issues


def read_rules(filename: str) -> dict[str, str]:
    """Tab-separated, exact matches. Blank, duplicate and stale reasons fail the gate."""
    rules: dict[str, str] = {}
    for number, line in enumerate((HERE / filename).read_text(encoding="utf-8").splitlines(), 1):
        if not line or line.startswith("#"):
            continue
        key, _, value = line.partition("\t")
        if not key.strip() or not value.removeprefix("Reason: ").strip() or key in rules:
            raise ValueError(f"{filename}:{number}: invalid or duplicate rule")
        rules[key] = value
    return rules


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=HERE / "cpp" / "quantlib")
    args = parser.parse_args()
    issues = audit(
        args.source / "ql", ROOTS, read_rules("method_equivalents.tsv"), read_rules("method_refusals.tsv")
    )
    for issue in issues:
        print(issue)
    print(f"{len(issues)} method coverage issue(s)")
    return int(bool(issues))


if __name__ == "__main__":
    raise SystemExit(main())
