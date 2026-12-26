#!/usr/bin/env bash
# Build QuantLib v1.44.1 submodule + all probe binaries.
# Run once after `git submodule update --init`.

set -euo pipefail

HARNESS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
QL_SRC="$HARNESS_DIR/cpp/quantlib"
QL_BUILD="$HARNESS_DIR/cpp/build/quantlib"
PROBES_BUILD="$HARNESS_DIR/cpp/build/probes"

# On ARM, clang fuses a*b+c into one operation with one rounding. Python rounds
# twice, so a library built that way differs from the port in the last digits,
# and results that stop on a tolerance differ by much more.
CXX_FLAGS="-ffp-contract=off"

# On x86, Boost computes the special functions of a double in the 80 bits of a long double. macOS on ARM has no such
# type and Python has none anywhere, so there the same formulas give other last digits, and 0 instead of 1e-266.
CXX_FLAGS="$CXX_FLAGS -DBOOST_MATH_PROMOTE_DOUBLE_POLICY=false"

# On x86, Boost also sums the Lanczos approximation of the gamma function in another order, with SSE2 instructions.
# This is the include guard of that code: defined, Boost uses the generic sum, as on ARM and in the port.
CXX_FLAGS="$CXX_FLAGS -DBOOST_MATH_SPECIAL_FUNCTIONS_LANCZOS_SSE2"

if [ ! -d "$QL_SRC" ]; then
  echo "ERROR: QuantLib submodule not initialized."
  echo "Run: git submodule update --init --recursive"
  exit 1
fi

mkdir -p "$QL_BUILD" "$PROBES_BUILD"

echo "=== Building QuantLib v1.44.1 ==="
cd "$QL_BUILD"
cmake "$QL_SRC" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_FLAGS="$CXX_FLAGS" \
  -DQL_BUILD_EXAMPLES=OFF \
  -DQL_BUILD_BENCHMARK=OFF \
  -DQL_BUILD_TEST_SUITE=OFF
cmake --build . --parallel "$(sysctl -n hw.ncpu 2>/dev/null || nproc)"

echo ""
echo "=== Checking probe registration ==="
# Every declared probe must have a source and vice versa. The if(EXISTS) guard
# on the foreach blocks means a declared area whose source was never written
# produces no CMake target at all -- invisible to the target-vs-binary check
# below, and invisible to the orphan guard in regenerate.py.
"$HARNESS_DIR/check_probe_registration.py" || exit 1

echo ""
echo "=== Building probes ==="
cd "$PROBES_BUILD"
cmake "$HARNESS_DIR/cpp/probes" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_FLAGS="$CXX_FLAGS" \
  -DQUANTLIB_BUILD_DIR="$QL_BUILD" \
  -DQUANTLIB_SRC_DIR="$QL_SRC"

# Keep going past a failure rather than dying on the first one.
#
# WHY THIS EXISTS. This script runs under `set -e`, so a single probe that
# failed to compile used to abort the entire build. Every probe later in the
# build order was then silently absent -- for reasons having nothing to do
# with its own health -- and regenerate.py would happily run the
# partial set and emit a reference tree that looked complete.
#
# Measured on 2026-08-11: 107 binaries existed, 2 probes were actually
# broken, and 118 perfectly good probes had simply never been reached.
# Rebuilding with -k took the count to 225.
#
# Failures are collected and reported together at the end instead.
set +e
cmake --build . --parallel "$(sysctl -n hw.ncpu 2>/dev/null || nproc)" -- -k
build_status=$?
set -e

# Every registered target must have produced a binary. This catches both a
# genuine compile failure and a target whose link step never ran.
missing=()
while IFS= read -r target; do
  [ -x "$PROBES_BUILD/$target" ] || missing+=("$target")
done < <(make help 2>/dev/null | sed -n 's/^\.\.\. \([A-Za-z0-9_]*_probe\)$/\1/p' | sort -u)

if [ "${#missing[@]}" -gt 0 ]; then
  echo ""
  echo "ERROR: ${#missing[@]} probe target(s) registered in CMake produced no binary:"
  printf '  %s\n' "${missing[@]}"
  echo ""
  echo "References generated now would silently cover only the probes that built."
  echo "Fix these, or remove their add_executable() with a stated reason."
  exit 1
fi

if [ "$build_status" -ne 0 ]; then
  echo ""
  echo "ERROR: the probe build reported failures (exit $build_status) even though"
  echo "every registered target has a binary. Investigate before generating"
  echo "references -- a stale binary can mask a source that no longer compiles."
  exit 1
fi

echo ""
echo "=== Build complete ==="
echo "QuantLib library: $QL_BUILD/ql/libQuantLib.dylib (or .so on Linux)"
echo "Probe binaries:    $PROBES_BUILD/<topic>_<class>_probe"
echo ""
echo "Next: ./migration-harness/regenerate.py"
