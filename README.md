# PQuantLib

[![PyPI](https://img.shields.io/pypi/v/pquantlib)](https://pypi.org/project/pquantlib/)
[![CI](https://github.com/jlmoya/pquantlib/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/jlmoya/pquantlib/actions/workflows/ci.yml)
[![Python](https://img.shields.io/pypi/pyversions/pquantlib)](https://pypi.org/project/pquantlib/)
[![License](https://img.shields.io/pypi/l/pquantlib)](pquantlib/LICENSE.TXT)

[PQuantLib 1.44.1](https://pypi.org/project/pquantlib/1.44.1/) is a pure-Python port of [QuantLib](https://www.quantlib.org/) for pricing instruments, building yield curves and measuring risk.
It follows **C++ QuantLib v1.44.1**. You can inspect and debug the pricing code directly in Python.
The package includes type information and requires no C++ build.

[User guide](https://github.com/jlmoya/pquantlib/wiki) · [Pricing tutorial](https://github.com/jlmoya/pquantlib/wiki/First-option) · [API index](https://github.com/jlmoya/pquantlib/wiki/API-index) · [Sample catalog](https://github.com/jlmoya/pquantlib/wiki/Sample-catalog)

## Install

Use Python 3.14 or later. The workspace and CI use CPython 3.15.3.

```bash
python -m pip install pquantlib==1.44.1
```

With uv, run `uv add pquantlib==1.44.1`. [Price a European option](pquantlib/README.md#quick-start--price-a-european-option)
or read the [upgrade guide](docs/migration/v1.44-release-notes.md) for changes since 1.42.1.

## Try the new 1.44.1 features

Run these examples from the repository root. Each uses fixed dates and the same inputs as its JQuantLib counterpart.

| Run | What it demonstrates |
|---|---|
| `uv run python -m pquantlib_samples.joint_settlement` | Find a settlement date when both exchanges are open. |
| `uv run python -m pquantlib_samples.stepwise_yields` | Compare price, duration and convexity when the first or last interval uses simple interest. |
| `uv run python -m pquantlib_samples.stub_coupons` | Compare the closest Euribor tenor with interpolation for an 82-day coupon. |

The [sample catalog](pquantlib-samples/README.md) covers all 20 QuantLib examples and 11 additional programs shared with JQuantLib.

## How it is checked

QuantLib v1.44.1 is the reference for results and error messages. See [differences from C++](docs/differences.md) for Python conventions and exceptions.

- **Numbers.** Small C++ programs (`migration-harness/cpp/probes`) are built against the pinned QuantLib and write their results to JSON files
  (`migration-harness/references`). The tests compare with these numbers. No expected value comes from the port itself.
- **Limits.** A comparison is exact, or within 1e-12 relative or 1e-14 absolute. Where that is impossible, the limit is no wider than what C++'s own
  result moves by when its inputs change in the last bit, and the measured number stands beside it.
- **C++'s own tests.** The test suite of QuantLib is ported case by case (`pquantlib/tests/cpp_suite`).
- **Completeness.** The migration checks cover C++ classes, public method names, Python stubs and all 1,564 test cases. A missing counterpart requires a documented reason.
- **Systems.** The core tests run on Linux and macOS. Static checks, coverage, packaging and showcase tests run on Linux.
  The C libraries of the two systems round `exp`, `log` and `pow` differently, so C++ itself
  gives slightly different numbers on them; `migration-harness/references-linux` has those of Linux where they differ.

## The repository

| Folder | Content |
|---|---|
| `pquantlib/` | the library, the only package that is published |
| `pquantlib-contrib/`, `pquantlib-helpers/` | additions of the Java port that C++ QuantLib does not have, and classes that it no longer has |
| [`pquantlib-samples/`](pquantlib-samples/README.md) | All 20 QuantLib examples and 11 more programs shared with JQuantLib |
| `pquantlib-showcase/` | an interactive demo: `uv run streamlit run pquantlib-showcase/app.py` |
| `migration-harness/` | the pinned C++ library (a git submodule), the probes, their results and the checks |
| `docs/migration/` | plans and notes; [`history.md`](docs/migration/history.md) tells how the port was built |

## More sample programs

From a checkout, try a credit curve, a swap valuation or a swaption calibration.

```bash
uv run python -m pquantlib_samples.cds
uv run python -m pquantlib_samples.swap
uv run python -m pquantlib_samples.gaussian1d_models
```

The [sample catalog](pquantlib-samples/README.md) lists every module and shows how to run the longer simulations with fewer paths.

## Working on it

```bash
git clone git@github.com:jlmoya/pquantlib.git
cd pquantlib
uv sync
uv run pytest pquantlib/tests/time     # one area; the whole suite takes about an hour on one core
uv run pyright
uv run ruff check
```

The tests do not need C++. To build the C++ side, for new probes only: `git submodule update --init`, then
`./migration-harness/build-cpp.sh`. [`RELEASING.md`](RELEASING.md) describes a release.

## Sister project

[JQuantLib](https://github.com/jlmoya/jquantlib) is the Java port of the same version of QuantLib. The two ports share many C++ probes. Each also has
its own fixtures and tests. A defect found in one port is checked in the other.

## License and thanks

BSD-3-Clause, like QuantLib. Classes that follow parts of [Boost](https://www.boost.org/) carry its notice too. Thanks to the
[QuantLib](https://www.quantlib.org/) team, whose work this is a translation of.
