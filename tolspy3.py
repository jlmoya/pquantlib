"""pytest plugin of the measuring branch: for every place in the tests that compares two numbers, how often it did, how
often the numbers were not the same bits, and the largest difference: in units of the tight tier, relative, absolute, and
as a part of the limit that is written there."""
import json, math, os, pathlib, sys
from pquantlib.testing import tolerance

ROOT = str(pathlib.Path(__file__).resolve().parent) + "/"
rows = {}
_isclose = math.isclose

def note(where, kind, x, y, limit=None, given=None):
    e = rows.setdefault(f"{where}:{kind}", [0, 0, 0.0, 0.0, 0.0, 0.0, given])
    e[0] += 1
    try:
        d = float(abs(x - y)); size = max(float(abs(x)), float(abs(y)))
    except (TypeError, ValueError, OverflowError):
        return
    if d == 0.0 or x == y:
        return
    e[1] += 1
    if not math.isfinite(d):
        e[2] = math.inf
        return
    r = d / size if size else math.inf
    e[2] = max(e[2], min(d / 1e-14, r / 1e-12)); e[3] = max(e[3], r); e[4] = max(e[4], d)
    if limit:
        e[5] = max(e[5], d / limit)

def caller(depth=2):
    f = sys._getframe(depth); return f.f_code.co_filename.replace(ROOT, ""), f.f_lineno

def under(x, y, limit, strict, where):
    """``abs(x - y) < limit`` or ``<= limit``."""
    d = abs(x - y)
    try:
        note(where, "abs", x, y, float(limit), float(limit))
    except (TypeError, ValueError):
        pass
    return d < limit if strict else d <= limit

def wrap(name):
    real = getattr(tolerance, name)
    def spy(actual, expected, *a, **k):
        f, n = caller(); given = [k.get("rel_tol"), k.get("abs_tol")] if name == "custom" else None
        try:
            x, y = float(actual), float(expected); limit = None
            if name == "custom":
                limit = max(k["rel_tol"] * max(abs(x), abs(y)), k["abs_tol"])
            if name == "loose":
                limit = max(1e-8 * max(abs(x), abs(y)), 1e-8)
            if not (math.isnan(x) and math.isnan(y)):
                note(f"{f}:{n}", name, x, y, limit, given)
        except (TypeError, ValueError):
            pass
        return real(actual, expected, *a, **k)
    spy.__name__ = name
    setattr(tolerance, name, spy)

for n in ("exact", "tight", "loose", "custom"):
    wrap(n)

def isclose(a, b, *, rel_tol=1e-9, abs_tol=0.0):
    f, n = caller()
    if "/tests/" in f and not f.endswith("tolerance.py"):
        note(f"{f}:{n}", "isclose", a, b, max(rel_tol * max(abs(a), abs(b)), abs_tol), [rel_tol, abs_tol])
    return _isclose(a, b, rel_tol=rel_tol, abs_tol=abs_tol)

math.isclose = isclose

def pytest_sessionfinish(session):
    with open(os.environ["TOLSPY_OUT"], "w") as f:
        json.dump(rows, f, indent=0)
