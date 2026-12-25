"""pytest plugin: record every comparison of the tolerance helpers and let the test go on after a mismatch.

Row per call site: count, not bit-equal, largest difference in units of tight, largest relative difference,
mismatches, and the worst mismatch (actual, expected, reason, test)."""
import json
import math
import os
import sys

from pquantlib.testing import tolerance

rows = {}


def wrap(name):
    real = getattr(tolerance, name)

    def spy(actual, expected, *a, **k):
        f = sys._getframe(1)
        e = rows.setdefault(f"{f.f_code.co_filename}:{f.f_lineno}:{name}", [0, 0, 0.0, 0.0, 0, None])
        e[0] += 1
        units = rel = 0.0
        x, y = float(actual), float(expected)
        if x != y:
            e[1] += 1
            d = abs(x - y)
            if math.isfinite(d):
                rel = d / max(abs(x), abs(y))
                units = min(d / 1e-14, rel / 1e-12)
            else:
                units = rel = 1e300
        try:
            real(actual, expected, *a, **k)
        except AssertionError:
            e[4] += 1
            if units >= e[2]:
                e[5] = [x, y, str(k.get("reason"))[:80], os.environ.get("PYTEST_CURRENT_TEST", "")]
        e[2] = max(e[2], units)
        e[3] = max(e[3], rel)

    spy.__name__ = name
    setattr(tolerance, name, spy)


for n in ("exact", "tight", "loose", "custom"):
    wrap(n)


def pytest_sessionfinish(session):
    with open(os.environ["TOLSPY_OUT"], "w") as f:
        json.dump(rows, f)
