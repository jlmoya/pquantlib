"""General linear least squares by singular value decomposition.

# C++ parity: ql/math/generallinearleastsquares.hpp — header-only
#             template.

Fit ``y ~ sum_j a_j v_j(x)`` for an arbitrary set of basis functions ``v``.

Not ``numpy.linalg.lstsq`` and not a normal-equation solve. C++ builds the
design matrix, takes *its own* :class:`~pquantlib.math.matrixutilities.svd.SVD`
and then drops every direction whose singular value fails ``w[i] > n * eps *
w[0]`` — so a rank-deficient basis does not blow up, it silently loses that
direction, and the coefficients you get back are the minimum-norm ones for the
surviving subspace. ``numpy.linalg.lstsq`` uses a different (``rcond``-based)
cut-off and a different driver.

Two quantities that look interchangeable are not:

* :meth:`error` is the modelling uncertainty of Numerical Recipes,
  ``sqrt(sum_i V[j][i]^2 / w[i]^2)``;
* :meth:`standard_errors` is that multiplied by ``sqrt(chiSq / (n - 2))`` —
  note ``n - 2``, not ``n - m``, regardless of how many basis functions there
  are. That is what C++ does, and callers are calibrated against it.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from pquantlib import qassert
from pquantlib.math import ieee
from pquantlib.math.array import Array, dot_product
from pquantlib.math.constants import QL_EPSILON
from pquantlib.math.matrix import matrix_product
from pquantlib.math.matrixutilities.svd import SVD

type RegressionArgument = float | Sequence[float]
"""What the values in ``x`` usually are."""


class GeneralLinearLeastSquares:
    """Least-squares fit of ``y`` onto the span of ``v`` evaluated at ``x``.

    # C++ parity: ``class GeneralLinearLeastSquares`` —
    # generallinearleastsquares.hpp:37-77, ``calculate`` at :103-146.
    """

    __slots__ = ("_a", "_err", "_residuals", "_standard_errors")

    def __init__[X](
        self,
        x: Sequence[X],
        y: Sequence[float],
        v: Sequence[Callable[[X], float]],
    ) -> None:
        # C++ parity: generallinearleastsquares.hpp:103-146.
        n = len(y)
        m = len(v)

        qassert.require(n == len(y), "sample set need to be of the same size")
        qassert.require(n >= m, "sample set is too small")

        design = np.empty((n, m), dtype=np.float64)
        for i in range(m):
            for k, xk in enumerate(x):
                design[k, i] = v[i](xk)

        svd = SVD(design)
        v_matrix = svd.v()
        u_matrix = svd.u()
        w = svd.singular_values()
        threshold = n * QL_EPSILON * float(w[0])

        a = np.zeros(m, dtype=np.float64)
        err = np.zeros(m, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)
        for i in range(m):
            if float(w[i]) > threshold:
                u = dot_product(u_matrix[:, i], y_arr) / float(w[i])
                squared_weight = float(w[i]) * float(w[i])
                for j in range(m):
                    component = float(v_matrix[j, i])
                    a[j] += u * component
                    err[j] += ieee.divide(component * component, squared_weight)

        self._a: Array = a
        self._err: Array = np.sqrt(err)
        self._residuals: Array = matrix_product(design, a) - y_arr

        chi_sq = dot_product(self._residuals, self._residuals)
        multiplier = ieee.sqrt(ieee.divide(chi_sq, n - 2))
        # A perfect fit can multiply infinite uncertainty by zero.
        with np.errstate(invalid="ignore"):
            self._standard_errors: Array = self._err * multiplier

    @staticmethod
    def coefficients_for(design: Array, responses: Array) -> Array:
        """Fit each column of responses to the same basis, decomposing the design once.

        The rows are observations. Accumulate each projection in observation order
        and each coefficient in singular value order, just as for one response.
        """
        n, m = design.shape
        qassert.require(n == responses.shape[0], "sample set need to be of the same size")
        qassert.require(n >= m, "sample set is too small")
        svd = SVD(design)
        u, v, w = svd.u(), svd.v(), svd.singular_values()
        threshold = n * QL_EPSILON * float(w[0])
        a = np.zeros((m, responses.shape[1]))
        for i in range(m):
            if float(w[i]) > threshold:
                projection = np.cumsum(u[:, i, None] * responses, axis=0)[-1] / float(w[i])
                a += v[:, i, None] * projection
        return a

    def coefficients(self) -> Array:
        # C++ parity: generallinearleastsquares.hpp:59.
        return self._a

    def residuals(self) -> Array:
        # C++ parity: generallinearleastsquares.hpp:60.
        return self._residuals

    def standard_errors(self) -> Array:
        """Standard parameter errors as given by Excel, R etc.

        # C++ parity: generallinearleastsquares.hpp:63.
        """
        return self._standard_errors

    def error(self) -> Array:
        """Modelling uncertainty as defined in Numerical Recipes.

        # C++ parity: generallinearleastsquares.hpp:65.
        """
        return self._err

    def size(self) -> int:
        # C++ parity: generallinearleastsquares.hpp:67.
        return int(self._residuals.shape[0])

    def dim(self) -> int:
        # C++ parity: generallinearleastsquares.hpp:69.
        return int(self._a.shape[0])


__all__ = ["GeneralLinearLeastSquares", "RegressionArgument"]
