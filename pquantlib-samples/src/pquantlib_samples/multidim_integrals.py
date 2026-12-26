"""MultidimIntegrals sample: one integral over three dimensions, with a Gaussian quadrature and with a grid.

The quadrature is wrong for functions that do not behave like this one. In more than three dimensions the grid needs
fewer points.

# C++ parity: Examples/MultidimIntegral/MultidimIntegral.cpp (v1.44.1).
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from pquantlib.experimental.math.multidim_integrator import MultidimIntegral
from pquantlib.experimental.math.multidim_quadrature import GaussianQuadMultidimIntegrator
from pquantlib.math import ieee
from pquantlib.math.integrals.trapezoid import TrapezoidIntegral


def _integrand(x: Sequence[float]) -> float:
    product = 1.0
    for v in x:
        product *= ieee.exp(-v * v) * ieee.cos(v)
    return product


def run() -> None:
    print()
    dimension = 3
    exact = ieee.power(ieee.exp(-0.25) * ieee.sqrt(math.pi), float(dimension))
    quadrature = GaussianQuadMultidimIntegrator(dimension, 15).integrate(_integrand)
    integral = MultidimIntegral([TrapezoidIntegral(1.0e-4, 20) for _ in range(dimension)])
    grid = integral(_integrand, [-4.0] * dimension, [4.0] * dimension)
    print()
    print("-------------- ")
    print(f"Exact: {exact:.4f}")
    print(f"Quad: {quadrature:.4f}")
    print(f"Grid: {grid:.4f}")
    print()


if __name__ == "__main__":
    run()
