# Claude Code bootstrap — PQuantLib migration

## What this repo is

PQuantLib is a Python port of the C++ [QuantLib](https://github.com/lballabio/QuantLib) quantitative finance library — a sister project to **JQuantLib** (Java port at `/Users/josemoya/Projects/IdeaProjects/jquantlib`).

The port started on 2026-05-23. It uses the **same migration patterns** that JQuantLib refined over its multi-session migration:

- C++ v1.44.1 is source of truth (commit `3d3fd3ba`)
- Tier-stratified tolerances (EXACT / TIGHT / LOOSE) with per-test inline justification
- Cross-validation against C++ probe values (no inline hand-derived expected values)
- Subagent-driven development with two-stage review (spec compliance + code quality)
- Direct-to-main per layer (no PRs; solo single-owner repo)
- Phase tags + completion docs in `docs/migration/`

## Read this first, every session

**`docs/migration/v1.44-plan.md` in the Java repo** (`/Users/josemoya/Projects/IdeaProjects/jquantlib`) is the plan of the finished migration of
both ports to v1.44.1: goal, phases, decisions and a status section. The per-area findings are beside it in `v1.44-analysis/`.
The `phase*` documents in this repo are finished history, summed up in `docs/migration/history.md`. `docs/differences.md` says what is
deliberately different from C++; keep it true.

## Ground-truth principle

**C++ QuantLib v1.44.1 is source of truth.** Where Python idioms force divergence (no inheritance from generics, dataclass-vs-Pydantic, async vs threads), the divergence is documented inline with a `# C++ parity:` comment citing the C++ source line.

Target: `v1.44.1` @ `3d3fd3babb3c629e03b6f5dce71cc2907fbf723b` (2026-12-17). The harness submodule is at this commit; check with `git submodule status`.

## Current state

- **Published:** `pquantlib 1.44.1` on PyPI (2026-12-27, tag `v1.44.1`); the Java port is on Maven Central with the same version. v1.43 was never released.
- **Branch:** `main`, the only branch in both repos besides those of Dependabot.
- **Work:** maintenance. The next migration starts with the next C++ release. When a version changes, bring every README, the wiki, the guides, the examples and the package description up to date.
- **Postponed to the next QuantLib release** (Jose, 2026-12-29), together with the same item in JQuantLib: the branch `migration/deps` has Ruff 0.17.8, numpy 2.6, plotly 7, python-dateutil 4 and websockets 17. Ruff is clean and the showcase tests pass; pyright reports 20 errors, mostly unknown argument types (CI run 52589843290). Start from that branch, fix these, and run everything again. It also removes the rule in `.github/dependabot.yml` that keeps Ruff below 0.16.
- **CI:** `.github/workflows/ci.yml` runs on pushes to `main` and `migration/**`, on pull requests to `main`, and when called by `release.yml`. Publication requires these checks to pass.
- **Workspace:** uv-managed monorepo: `pquantlib` (the only published package), `-contrib`, `-helpers`, `-samples`, `-showcase`.
- **Python:** 3.15.3. **Type checker:** pyright strict. **Lint+format:** ruff. **Test framework:** pytest 9+.

## Sibling repo (read-only reference)

`/Users/josemoya/Projects/IdeaProjects/jquantlib` is the Java port, migrated in step with this one. When in doubt about migration discipline, look at how jquantlib handled the equivalent C++ class. Don't blindly translate Java → Python — adapt to Python idioms — but match the layer sequencing (L1 math → L2 termstructures+indexes → L3 instruments+pricingengines → L4 models → L5 experimental → L6 test-suite parity).

## Operational rules (binding)

Same as JQuantLib's:

- **Push direct to `main` per cluster** (fast-forward only, no squash). No PRs.
- **No `Co-authored-by: Claude` trailer.** `-s` Signed-off-by trailer yes. Unsigned commits (no GPG/SSH).
- **One stub (or cluster-batch) = one commit.** Every commit passes `uv run pytest` + `uv run pyright` + `uv run ruff check`.
- **TDD + cross-validation.** Every functional change is backed by a C++ probe at `migration-harness/cpp/probes/` that emits reference values to `migration-harness/references/<topic>.json`. Tests load the JSON and compare via the tolerance helpers in `pquantlib.testing.tolerance`.
- **Tolerance tiers:**
  - `exact(actual, expected)` — bit-identical via `struct.pack('!d', x)` comparison.
  - `tight(actual, expected)` — `math.isclose(abs_tol=1e-14, rel_tol=1e-12)`.
  - Anything looser: no wider than what C++'s own result moves by when its inputs change in the last bit, with the measured number beside the
    limit. Never above 1e-8 without asking.
- **Divergence found mid-stub** → separate preceding `align(<module>): ...` commit, not folded into the implementation commit.
- **API changes to match v1.44.1 are automatic.** No per-change approval needed.

## Python-specific translation cheatsheet (Java → Python)

| Java concept | Python analogue |
|---|---|
| `JUnit @Test` | `pytest` `def test_xxx()` |
| `JUnit assertEquals(expected, actual, tol)` | `pquantlib.testing.tolerance.tight(actual, expected)` |
| `QL.require(cond, msg)` | `if not cond: raise LibraryException(msg)` |
| `LibraryException` | `pquantlib.exceptions.LibraryException` (RuntimeError subclass) |
| `@Deprecated` | `@deprecated("reason")` (PEP 702, 3.13+) |
| `@SuppressWarnings("deprecation")` | `# pyright: ignore[reportDeprecated]` |
| Record (JDK 16+) | `@dataclass(frozen=True, slots=True)` |
| Sealed interface (JDK 17+) | `Union[A, B, C]` + `typing.assert_never(default_arm)` |
| Pattern matching (JDK 21+) | `match-case` (PEP 634+) |
| `var` | type inference — just omit annotation on locals |
| `JDK 25 t-strings` | Python 3.14 PEP 750 t-strings |
| `Maven mvn test` | `uv run pytest` |
| `Maven multi-module` | uv workspace (`[tool.uv.workspace]` in root pyproject) |
| Javadoc | Google-style or reStructuredText docstrings |
| `Cells.$ raw double[] access` | `numpy.ndarray[float64]` (cleaner — no Address-mapping needed) |
| `JQuantMath` | `pquantlib.math.ieee` (the C library, with C++'s infinities and NaN), `pquantlib.math.elementwise` for arrays |
| `Java Date` | Use `pquantlib.time.Date` (port the C++ Date class, don't use stdlib `datetime`) |

## When to pause and ask the user

Default: autonomous work. Pause only for these triggers:

| Trigger | Condition |
|---------|-----------|
| A2 | Tolerance looser than 1e-8 needed |
| A3 | Cross-validation suggests v1.44.1 itself is wrong |
| A4 | Stub needs a Python dep not in the locked workspace |
| Release | Publishing to PyPI: Jose confirms once, at the end of the plan |
| Upstream | Anything sent to `lballabio/QuantLib` needs Jose's explicit yes first |

## Environment gotchas

- **uv workspace:** run `uv run <cmd>` from repo root; uv resolves the correct member package automatically. To target one package: `uv run --package pquantlib pytest`.
- **C++ clone:** the `migration-harness/cpp/quantlib/` submodule is independent. Build it once with `migration-harness/build-cpp.sh` (creates `migration-harness/cpp/build/`).
- **macOS and Linux:** C++ itself gives other last digits on them. `migration-harness/references-linux` has Linux's numbers where they differ by more than
  1e-13; `reference_reader.load` takes the right one. New or changed probes need both (workflow `oracle.yml`, branches `oracle/**`).
- **GH account:** the `jlmoya` GitHub account owns this repo. If multiple `gh` accounts are configured, run `gh auth switch -u jlmoya` first.
- **Remote URL is SSH** (`git@github.com:jlmoya/pquantlib.git`).
- **PyCharm:** the `.idea/` and `.venv/` directories are PyCharm-managed; don't commit anything inside `.venv/`.

## Quick resume checklist for a fresh session

1. `git status`, `git branch --show-current`: confirm on `main`.
2. Read the status section of `docs/migration/v1.44-plan.md` in the Java repo.
3. `uv sync`, then the tests of the area you are going to change, `uv run pyright` and `uv run ruff check`.
