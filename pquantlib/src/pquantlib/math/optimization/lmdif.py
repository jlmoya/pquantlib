"""MINPACK's Levenberg-Marquardt least-squares minimizer, as QuantLib carries it.

# C++ parity: ql/math/optimization/lmdif.{hpp,cpp} (v1.43), namespace
# ``QuantLib::MINPACK``.

The original Fortran version is Copyright (C) 1999 University of Chicago, all
rights reserved; the C translation is Copyright (C) Steve Moshier. "This product
includes software developed by the University of Chicago, as Operator of Argonne
National Laboratory." The full licence is reproduced at the top of lmdif.cpp.

Every floating-point operation is done in the order lmdif.cpp does it, so the
iterates and the number of evaluations are those of C++. For the same reason:

- sums are accumulated one term after the other. ``numpy.sum``, ``numpy.dot``,
  ``math.sumprod`` and, since Python 3.12, the built-in ``sum`` all add
  differently and give other last digits;
- ``_MACHEP`` is the 1.2e-16 of lmdif.cpp, not the machine epsilon, and
  ``a if a >= b else b`` stands for ``dmax1(a, b)``.

Vectors with one entry per residual are NumPy arrays. Vectors and triangular
matrices with one entry per variable are lists of floats, which are faster at
the handful of variables a calibration has. A triangular matrix is a list of
columns: ``r[j][i]`` is the element in row ``i`` and column ``j``.

Work arrays, array lengths and leading dimensions are not parameters here, and
what C++ returns through pointers is the return value.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Final, NamedTuple

import numpy as np

from pquantlib.math import ieee
from pquantlib.math.array import Array
from pquantlib.math.matrix import Matrix

type LmdifCostFunction = Callable[[Array, Array, int], int]
"""``f(x, out, iflag) -> iflag``, the user-supplied function or Jacobian.

It fills ``out`` with the residuals at ``x``, or with the Jacobian (one row per
residual). It must not change or keep ``x``. ``iflag`` is 1 for a residual
evaluation, 2 while the Jacobian is computed and 0 for a printing call. A negative
return value stops the minimization; otherwise ``iflag`` is returned as it came.

# C++ parity: ``LmdifCostFunction``, lmdif.hpp:32-36, where ``iflag`` is an
# in-out parameter.
"""

_MACHEP: Final[float] = 1.2e-16
_DWARF: Final[float] = 1.0e-38
_RDWARF: Final[float] = 3.834e-20
_RGIANT: Final[float] = 1.304e19

_LONG_COLUMN: Final[int] = 80
"""From about this length on, NumPy is faster than a loop in ``_column_norm``."""

_FEW_RESIDUALS: Final[int] = 20
"""Up to about this number of rows, loops are faster than NumPy in the QR factorization."""


class LmdifResult(NamedTuple):
    """What ``lmdif`` reports besides ``x``, ``fvec`` and ``diag``."""

    info: int
    """Why it stopped: 1 to 8 as listed at ``lmdif``, 0 for improper input
    parameters, or the negative flag the user-supplied function returned."""
    nfev: int
    """Number of evaluations, counting ``n`` for every Jacobian."""
    fjac: Matrix
    """Its upper triangle is R of the QR factorization of the last Jacobian."""
    ipvt: list[int]
    """The column permutation of that factorization."""
    qtf: list[float]
    """The first ``n`` elements of (Q transpose) * fvec."""


def enorm(x: Sequence[float]) -> float:
    """Euclidean norm that neither overflows nor underflows.

    # C++ parity: lmdif.cpp:79-209.
    """
    s1 = 0.0
    s2 = 0.0
    s3 = 0.0
    x1max = 0.0
    x3max = 0.0
    agiant = _RGIANT / len(x) if len(x) > 0 else math.inf
    for xi in x:
        xabs = abs(xi)
        if _RDWARF < xabs < agiant:
            s2 += xabs * xabs
        elif xabs > _RDWARF:
            # large components
            if xabs > x1max:
                temp = x1max / xabs
                s1 = 1.0 + s1 * temp * temp
                x1max = xabs
            else:
                temp = xabs / x1max
                s1 += temp * temp
        elif xabs > x3max:
            # small components
            temp = x3max / xabs
            s3 = 1.0 + s3 * temp * temp
            x3max = xabs
        elif xabs != 0.0:
            # only NaN gets here while x3max is zero, and stays NaN
            temp = xabs / x3max if x3max != 0.0 else xabs
            s3 += temp * temp
    if s1 != 0.0:
        return x1max * ieee.sqrt(s1 + (s2 / x1max) / x1max)
    if s2 != 0.0:
        if s2 >= x3max:
            return ieee.sqrt(s2 * (1.0 + (x3max / s2) * (x3max * s3)))
        return ieee.sqrt(x3max * ((s2 / x3max) + (x3max * s3)))
    return x3max * ieee.sqrt(s3)


def _last_sum(terms: Array) -> float:
    """Sum of ``terms``, added from the first to the last."""
    return float(np.add.accumulate(terms)[-1])


def _column_norm(x: Array) -> float:
    """``enorm`` of an array."""
    if x.size >= _LONG_COLUMN:
        xabs = np.abs(x)
        ordinary = (xabs > _RDWARF) & (xabs < _RGIANT / x.size)
        # zeros add nothing to any of the three sums of enorm
        if bool((ordinary | (xabs == 0.0)).all()):
            return ieee.sqrt(_last_sum(xabs * xabs))
    values: list[float] = x.tolist()
    return enorm(values)


def fdjac2(x: Array, fvec: Array, fjac: Matrix, iflag: int, epsfcn: float, fcn: LmdifCostFunction) -> int:
    """Forward-difference approximation of the Jacobian at ``x``, into ``fjac``.

    ``fvec`` holds the residuals at ``x`` and ``epsfcn`` is their relative error,
    so that the relative step is its square root. Returns ``iflag``; when it is
    negative, ``fcn`` asked to stop and ``x`` is left at the last point tried.

    # C++ parity: lmdif.cpp:255-368.
    """
    eps = ieee.sqrt(epsfcn if epsfcn >= _MACHEP else _MACHEP)
    wa = np.zeros(fvec.size)
    for j in range(x.size):
        temp = float(x[j])
        h = eps * abs(temp)
        if h == 0.0:
            h = eps
        x[j] = temp + h
        iflag = fcn(x, wa, iflag)
        if iflag < 0:
            return iflag
        x[j] = temp
        with np.errstate(over="ignore", invalid="ignore"):
            fjac[:, j] = (wa - fvec) / h
    return iflag


@np.errstate(over="ignore", invalid="ignore")
def qrfac(a: Matrix, pivot: bool) -> tuple[list[int], list[float], list[float]]:
    """QR factorization of ``a`` by Householder transformations.

    Returns ``(ipvt, rdiag, acnorm)``: column ``j`` of the permuted matrix is
    column ``ipvt[j]`` of ``a`` (without ``pivot`` they are in their order),
    ``rdiag`` is the diagonal of R and ``acnorm`` holds the norms of the columns
    of ``a``. ``a`` is overwritten: with the rest of R above the diagonal and
    with the vectors that make up Q on and below it.

    # C++ parity: lmdif.cpp:372-574.
    """
    m, n = a.shape
    if m <= _FEW_RESIDUALS and n > 0:
        columns: list[list[float]] = a.T.tolist()
        result = _factorize_columns(columns, m, pivot)
        a.T[:] = columns
        return result
    acnorm = [_column_norm(a[:, j]) for j in range(n)]
    rdiag = acnorm.copy()
    wa = acnorm.copy()
    ipvt = list(range(n))
    for j in range(min(m, n)):
        if pivot:
            # bring the column of largest norm into the pivot position
            kmax = j
            for k in range(j, n):
                if rdiag[k] > rdiag[kmax]:
                    kmax = k
            if kmax != j:
                a[:, [j, kmax]] = a[:, [kmax, j]]
                rdiag[kmax] = rdiag[j]
                wa[kmax] = wa[j]
                ipvt[j], ipvt[kmax] = ipvt[kmax], ipvt[j]

        # reduce the j-th column to a multiple of the j-th unit vector
        column = a[j:, j]
        ajnorm = _column_norm(column)
        if ajnorm != 0.0:
            if column[0] < 0.0:
                ajnorm = -ajnorm
            column /= ajnorm
            column[0] += 1.0
            if j + 1 < n:
                _apply_householder(column, a[j:, j + 1 :])
                if pivot:
                    _update_norms(a, j, rdiag, wa)
        rdiag[j] = -ajnorm
    return ipvt, rdiag, acnorm


def _factorize_columns(
    a: list[list[float]], m: int, pivot: bool
) -> tuple[list[int], list[float], list[float]]:
    """``qrfac`` for the columns of a small matrix, with the same operations in the same order."""
    n = len(a)
    acnorm = [enorm(column) for column in a]
    rdiag = acnorm.copy()
    wa = acnorm.copy()
    ipvt = list(range(n))
    for j in range(min(m, n)):
        if pivot:
            kmax = j
            for k in range(j, n):
                if rdiag[k] > rdiag[kmax]:
                    kmax = k
            if kmax != j:
                a[j], a[kmax] = a[kmax], a[j]
                rdiag[kmax] = rdiag[j]
                wa[kmax] = wa[j]
                ipvt[j], ipvt[kmax] = ipvt[kmax], ipvt[j]

        column = a[j]
        rows = range(j, m)
        ajnorm = enorm(column[j:])
        if ajnorm != 0.0:
            if column[j] < 0.0:
                ajnorm = -ajnorm
            for i in rows:
                column[i] /= ajnorm
            column[j] += 1.0
            head = column[j]
            for k in range(j + 1, n):
                other = a[k]
                total = 0.0
                for i in rows:
                    total += column[i] * other[i]
                temp = total / head
                for i in rows:
                    other[i] -= temp * column[i]
                if pivot and rdiag[k] != 0.0:
                    temp = other[j] / rdiag[k]
                    temp = 1.0 - temp * temp
                    rdiag[k] *= ieee.sqrt(0.0 if temp <= 0.0 else temp)
                    temp = rdiag[k] / wa[k]
                    if 0.05 * temp * temp <= _MACHEP:
                        rdiag[k] = enorm(other[j + 1 :])
                        wa[k] = rdiag[k]
        rdiag[j] = -ajnorm
    return ipvt, rdiag, acnorm


def _apply_householder(column: Array, rest: Matrix) -> None:
    """Apply the transformation stored in ``column`` to the columns of ``rest``.

    # C++ parity: lmdif.cpp:530-552.
    """
    v = column[:, np.newaxis]
    sums = np.add.accumulate(v * rest, axis=0)[-1]
    rest -= v * (sums / column[0])


def _update_norms(a: Matrix, j: int, rdiag: list[float], wa: list[float]) -> None:
    """Norms of the columns after ``j``, once row ``j`` no longer counts.

    # C++ parity: lmdif.cpp:553-564.
    """
    row: list[float] = a[j, j + 1 :].tolist()
    for k, ajk in enumerate(row, j + 1):
        if rdiag[k] != 0.0:
            temp = ajk / rdiag[k]
            temp = 1.0 - temp * temp
            rdiag[k] *= ieee.sqrt(0.0 if temp <= 0.0 else temp)
            temp = rdiag[k] / wa[k]
            if 0.05 * temp * temp <= _MACHEP:
                rdiag[k] = _column_norm(a[j + 1 :, k])
                wa[k] = rdiag[k]


def _q_transpose_times(fjac: Matrix, rdiag: list[float], fvec: Array) -> list[float]:
    """The first elements of (Q transpose) * fvec, for the output of ``qrfac``.

    ``fjac[j, j]``, once its part of Q has been used, is replaced by the diagonal
    element of R.

    # C++ parity: lmdif.cpp:1430-1460.
    """
    m = fvec.size
    if m <= _FEW_RESIDUALS:
        values: list[float] = fvec.tolist()
        for j, column in enumerate(fjac.T.tolist()):
            head = column[j]
            if head != 0.0:
                total = 0.0
                for i in range(j, m):
                    total += column[i] * values[i]
                temp = -total / head
                for i in range(j, m):
                    values[i] += column[i] * temp
            fjac[j, j] = rdiag[j]
        return values[: len(rdiag)]
    with np.errstate(over="ignore", invalid="ignore"):
        return _q_transpose_times_array(fjac, rdiag, fvec)


def _q_transpose_times_array(fjac: Matrix, rdiag: list[float], fvec: Array) -> list[float]:
    """``_q_transpose_times`` for many residuals."""
    qtf: list[float] = []
    wa4 = fvec.copy()
    for j, diagonal in enumerate(rdiag):
        column = fjac[j:, j]
        head = float(column[0])
        if head != 0.0:
            tail = wa4[j:]
            tail += column * (-_last_sum(column * tail) / head)
        column[0] = diagonal
        qtf.append(float(wa4[j]))
    return qtf


def qrsolv(
    r: list[list[float]], ipvt: Sequence[int], diag: Sequence[float], qtb: Sequence[float]
) -> tuple[list[float], list[float]]:
    """Solve ``a*x = b`` and ``diag*x = 0`` in the least-squares sense.

    ``a`` is given by its factorization ``a*p = q*r``: ``r``, the permutation
    ``ipvt`` and ``qtb``, the first elements of (Q transpose) * b. Returns
    ``(x, sdiag)``. ``sdiag`` is the diagonal of the upper triangular matrix S
    with (S transpose)*S = (P transpose)*((A transpose)*A + D*D)*P; the rest of S,
    transposed, overwrites the part of ``r`` below the diagonal.

    # C++ parity: lmdif.cpp:579-808.
    """
    n = len(r)
    wa = list(qtb)
    rdiag = [r[j][j] for j in range(n)]
    sdiag = [0.0] * n
    # copy r to initialize s
    for j in range(n):
        for i in range(j + 1, n):
            r[j][i] = r[i][j]

    # eliminate the diagonal matrix d with Givens rotations
    for j in range(n):
        dj = diag[ipvt[j]]
        if dj != 0.0:
            for k in range(j, n):
                sdiag[k] = 0.0
            sdiag[j] = dj
            # the rotations change one element of (q transpose)*b beyond the
            # first n; it starts as zero
            qtbpj = 0.0
            for k in range(j, n):
                sk = sdiag[k]
                if sk == 0.0:
                    continue
                column = r[k]
                rkk = column[k]
                if abs(rkk) < abs(sk):
                    cotan = rkk / sk
                    sin = 0.5 / ieee.sqrt(0.25 + 0.25 * cotan * cotan)
                    cos = sin * cotan
                else:
                    tan = sk / rkk
                    cos = 0.5 / ieee.sqrt(0.25 + 0.25 * tan * tan)
                    sin = cos * tan
                column[k] = cos * rkk + sin * sk
                temp = cos * wa[k] + sin * qtbpj
                qtbpj = -sin * wa[k] + cos * qtbpj
                wa[k] = temp
                for i in range(k + 1, n):
                    rik = column[i]
                    si = sdiag[i]
                    column[i] = cos * rik + sin * si
                    sdiag[i] = -sin * rik + cos * si
        sdiag[j] = r[j][j]
        r[j][j] = rdiag[j]

    # solve the triangular system; a singular one gets a least-squares solution
    nsing = n
    for j in range(n):
        if sdiag[j] == 0.0 and nsing == n:
            nsing = j
        if nsing < n:
            wa[j] = 0.0
    for j in range(nsing - 1, -1, -1):
        column = r[j]
        total = 0.0
        for i in range(j + 1, nsing):
            total += column[i] * wa[i]
        wa[j] = (wa[j] - total) / sdiag[j]

    x = [0.0] * n
    for j in range(n):
        x[ipvt[j]] = wa[j]
    return x, sdiag


def _quotient(a: float, b: float) -> float:
    """``a / b`` for a norm ``b``, which may have underflowed to zero."""
    if b != 0.0:
        return a / b
    return math.copysign(math.inf, a) if abs(a) > 0.0 else math.nan


def lmpar(  # noqa: PLR0915 - one routine in MINPACK too
    r: list[list[float]],
    ipvt: Sequence[int],
    diag: Sequence[float],
    qtb: Sequence[float],
    delta: float,
    par: float,
) -> tuple[float, list[float]]:
    """Find the Levenberg-Marquardt parameter for the step bound ``delta``.

    With ``x`` the least-squares solution of ``a*x = b, sqrt(par)*diag*x = 0``,
    either ``par`` is zero and the norm of ``diag*x`` is at most ``1.1*delta``, or
    that norm is within ``0.1*delta`` of ``delta``. ``a`` is given as for
    ``qrsolv``, and ``par`` is the first estimate. Returns ``(par, x)``. The part
    of ``r`` below the diagonal is overwritten.

    # C++ parity: lmdif.cpp:813-1123.
    """
    n = len(r)

    # the Gauss-Newton direction; a least-squares solution if r is singular
    nsing = n
    wa1 = list(qtb)
    for j in range(n):
        if r[j][j] == 0.0 and nsing == n:
            nsing = j
        if nsing < n:
            wa1[j] = 0.0
    for j in range(nsing - 1, -1, -1):
        column = r[j]
        temp = wa1[j] / column[j]
        wa1[j] = temp
        for i in range(j):
            wa1[i] -= column[i] * temp
    x = [0.0] * n
    for j in range(n):
        x[ipvt[j]] = wa1[j]

    wa2 = [diag[j] * x[j] for j in range(n)]
    dxnorm = enorm(wa2)
    fp = dxnorm - delta
    if fp <= 0.1 * delta:
        return 0.0, x

    # a lower bound for par: zero, or the Newton step if r is not singular
    parl = 0.0
    if nsing >= n:
        for j in range(n):
            k = ipvt[j]
            wa1[j] = diag[k] * _quotient(wa2[k], dxnorm)
        for j in range(n):
            column = r[j]
            total = 0.0
            for i in range(j):
                total += column[i] * wa1[i]
            wa1[j] = (wa1[j] - total) / column[j]
        temp = enorm(wa1)
        parl = _quotient(_quotient(fp / delta, temp), temp)

    # an upper bound
    for j in range(n):
        column = r[j]
        total = 0.0
        for i in range(j + 1):
            total += column[i] * qtb[i]
        wa1[j] = total / diag[ipvt[j]]
    gnorm = enorm(wa1)
    paru = gnorm / delta
    if paru == 0.0:
        paru = _DWARF / (delta if delta <= 0.1 else 0.1)

    par = par if par >= parl else parl
    par = par if par <= paru else paru
    if par == 0.0:
        par = _quotient(gnorm, dxnorm)

    iteration = 0
    while True:
        iteration += 1
        if par == 0.0:
            temp = 0.001 * paru
            par = _DWARF if temp <= _DWARF else temp
        temp = ieee.sqrt(par)
        x, sdiag = qrsolv(r, ipvt, [temp * d for d in diag], qtb)
        wa2 = [diag[j] * x[j] for j in range(n)]
        dxnorm = enorm(wa2)
        previous = fp
        fp = dxnorm - delta
        if abs(fp) <= 0.1 * delta or (parl == 0.0 and fp <= previous < 0.0) or iteration == 10:
            return par, x

        # the Newton correction
        for j in range(n):
            k = ipvt[j]
            wa1[j] = diag[k] * _quotient(wa2[k], dxnorm)
        for j in range(n):
            column = r[j]
            temp = wa1[j] / sdiag[j]
            wa1[j] = temp
            for i in range(j + 1, n):
                wa1[i] -= column[i] * temp
        temp = enorm(wa1)
        parc = _quotient(_quotient(fp / delta, temp), temp)
        if fp > 0.0:
            parl = parl if parl >= par else par
        if fp < 0.0:
            paru = paru if paru <= par else par
        par = par + parc
        par = parl if parl >= par else par


def lmdif(  # noqa: PLR0915 - one routine in MINPACK too
    x: Array,
    fvec: Array,
    ftol: float,
    xtol: float,
    gtol: float,
    maxfev: int,
    epsfcn: float,
    diag: Array,
    mode: int,
    factor: float,
    nprint: int,
    fcn: LmdifCostFunction,
    jac_fcn: LmdifCostFunction | None = None,
) -> LmdifResult:
    """Minimize the sum of the squares of ``fvec.size`` functions of ``x``.

    ``x`` is the starting point and becomes the solution; ``fvec`` receives the
    residuals there. ``diag`` holds the scale factors of the variables: they are
    given with ``mode`` 2 and computed otherwise. ``factor`` times the norm of
    ``diag*x`` bounds the first step. With a positive ``nprint``, ``fcn`` is also
    called with ``iflag`` 0 every ``nprint`` iterations and before returning. The
    Jacobian comes from ``jac_fcn`` or, without it, from ``fdjac2``.

    ``info`` of the result is

    - 1: the actual and predicted reductions of the sum of squares are at most ``ftol``
    - 2: the relative change between two iterates is at most ``xtol``
    - 3: both 1 and 2
    - 4: the cosine between ``fvec`` and any column of the Jacobian is at most ``gtol``
    - 5: ``maxfev`` evaluations were reached
    - 6, 7, 8: ``ftol``, ``xtol``, ``gtol`` is too small, no improvement is possible

    # C++ parity: lmdif.cpp:1130-1668.
    """
    n = x.size
    m = fvec.size
    fjac = np.zeros((m, n), order="F")
    ipvt = [0] * n
    qtf = [0.0] * n
    info = 0
    nfev = 0

    def finish(iflag: int) -> LmdifResult:
        # C++ parity: label L300.
        if nprint > 0:
            fcn(x, fvec, 0)
        return LmdifResult(iflag if iflag < 0 else info, nfev, fjac, ipvt, qtf)

    if (
        n <= 0
        or m < n
        or ftol < 0.0
        or xtol < 0.0
        or gtol < 0.0
        or maxfev <= 0
        or factor <= 0.0
        or (mode == 2 and bool((diag <= 0.0).any()))
    ):
        return finish(0)

    iflag = fcn(x, fvec, 1)
    nfev = 1
    if iflag < 0:
        return finish(iflag)
    fnorm = _column_norm(fvec)

    scale: list[float] = diag.tolist()
    par = 0.0
    iteration = 1
    delta = 0.0
    xnorm = 0.0
    while True:
        # outer loop: a new Jacobian
        iflag = fdjac2(x, fvec, fjac, 2, epsfcn, fcn) if jac_fcn is None else jac_fcn(x, fjac, 2)
        nfev += n
        if iflag < 0:
            return finish(iflag)
        if nprint > 0 and (iteration - 1) % nprint == 0:
            iflag = fcn(x, fvec, 0)
            if iflag < 0:
                return finish(iflag)

        ipvt, rdiag, acnorm = qrfac(fjac, True)
        if iteration == 1:
            if mode != 2:
                scale = [1.0 if norm == 0.0 else norm for norm in acnorm]
                diag[:] = scale
            xnorm = enorm([d * xj for d, xj in zip(scale, x.tolist(), strict=True)])
            delta = factor * xnorm
            if delta == 0.0:
                delta = factor

        qtf = _q_transpose_times(fjac, rdiag, fvec)
        r: list[list[float]] = fjac[:n].T.tolist()

        # the norm of the scaled gradient
        gnorm = 0.0
        if fnorm != 0.0:
            scaled = [q / fnorm for q in qtf]
            for j in range(n):
                norm = acnorm[ipvt[j]]
                if norm != 0.0:
                    column_r = r[j]
                    total = 0.0
                    for i in range(j + 1):
                        total += column_r[i] * scaled[i]
                    total = abs(total / norm)
                    gnorm = gnorm if gnorm >= total else total
        if gnorm <= gtol:
            info = 4
            return finish(iflag)

        if mode != 2:
            scale = [d if d >= norm else norm for d, norm in zip(scale, acnorm, strict=True)]
            diag[:] = scale

        while True:
            # inner loop: shorten the step until it reduces the residuals
            par, step = lmpar(r, ipvt, scale, qtf, delta, par)
            step = [-s for s in step]
            trial = [xj + s for xj, s in zip(x.tolist(), step, strict=True)]
            pnorm = enorm([d * s for d, s in zip(scale, step, strict=True)])
            if iteration == 1:
                delta = delta if delta <= pnorm else pnorm

            wa4 = np.zeros(m)
            iflag = fcn(np.array(trial), wa4, 1)
            nfev += 1
            if iflag < 0:
                return finish(iflag)
            fnorm1 = _column_norm(wa4)

            # the actual reduction, and the predicted one with its derivative
            actred = -1.0
            if 0.1 * fnorm1 < fnorm:
                temp = fnorm1 / fnorm
                actred = 1.0 - temp * temp
            wa3 = [0.0] * n
            for j in range(n):
                column_r = r[j]
                temp = step[ipvt[j]]
                for i in range(j + 1):
                    wa3[i] += column_r[i] * temp
            temp1 = enorm(wa3) / fnorm
            temp2 = (ieee.sqrt(par) * pnorm) / fnorm
            prered = temp1 * temp1 + (temp2 * temp2) / 0.5
            dirder = -(temp1 * temp1 + temp2 * temp2)
            ratio = actred / prered if prered != 0.0 else 0.0

            # update the step bound
            if ratio <= 0.25:
                temp = 0.5 if actred >= 0.0 else 0.5 * dirder / (dirder + 0.5 * actred)
                if 0.1 * fnorm1 >= fnorm or temp < 0.1:
                    temp = 0.1
                bound = pnorm / 0.1
                delta = temp * (delta if delta <= bound else bound)
                par = par / temp
            elif par == 0.0 or ratio >= 0.75:
                delta = pnorm / 0.5
                par = 0.5 * par

            if ratio >= 1.0e-4:
                # the step is accepted
                x[:] = trial
                fvec[:] = wa4
                xnorm = enorm([d * xj for d, xj in zip(scale, trial, strict=True)])
                fnorm = fnorm1
                iteration += 1

            if abs(actred) <= ftol and prered <= ftol and 0.5 * ratio <= 1.0:
                info = 1
            if delta <= xtol * xnorm:
                info = 3 if info == 1 else 2
            if info != 0:
                return finish(iflag)

            if nfev >= maxfev:
                info = 5
            if abs(actred) <= _MACHEP and prered <= _MACHEP and 0.5 * ratio <= 1.0:
                info = 6
            if delta <= _MACHEP * xnorm:
                info = 7
            if gnorm <= _MACHEP:
                info = 8
            if info != 0:
                return finish(iflag)

            # not ">=": a ratio that is not a number also leads to a new Jacobian
            if not ratio < 1.0e-4:
                break
