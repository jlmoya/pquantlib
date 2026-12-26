"""Fast Fourier transform.

# C++ parity: test-suite/fastfouriertransform.cpp (v1.44.1).
"""

from __future__ import annotations

from pquantlib.math.fast_fourier_transform import FastFourierTransform

from ._tools import Failures


def test_simple() -> None:
    a = [0j, 1 + 1j, 3 + 3j, 4 + 4j, 4 + 4j, 3 + 3j, 1 + 1j, 0j]
    expected = [
        16 + 16j,
        -4.8284 - 11.6569j,
        0j,
        -0.3431 + 0.8284j,
        0j,
        0.8284 - 0.3431j,
        0j,
        -11.6569 - 4.8284j,
    ]
    b = FastFourierTransform(3).transform(a)
    assert len(b) == 8
    failures = Failures()
    for i, z in enumerate(expected):
        failures.within(b[i].real, z.real, 1.0e-2, i, "real part")
        failures.within(b[i].imag, z.imag, 1.0e-2, i, "imaginary part")
    failures.check()


def test_inverse() -> None:
    x = [1.0, 2.0, 3.0]
    fft = FastFourierTransform(FastFourierTransform.min_order(len(x)) + 1)
    n = fft.output_size()
    squares = [z.real * z.real + z.imag * z.imag for z in fft.inverse_transform(x)]
    assert len(squares) == n
    ft = fft.inverse_transform(squares)
    failures = Failures()
    failures.within(ft[0].real / n, x[0] * x[0] + x[1] * x[1] + x[2] * x[2], 1.0e-10, "convolution 0")
    failures.within(ft[1].real / n, x[0] * x[1] + x[1] * x[2], 1.0e-10, "convolution 1")
    failures.within(ft[2].real / n, x[0] * x[2], 1.0e-10, "convolution 2")
    failures.check()


def test_trivial_order() -> None:
    # A size-1 transform reduces to a copy of the single input element.
    assert FastFourierTransform.min_order(1) == 0
    fft = FastFourierTransform(0)
    assert fft.output_size() == 1
    a = 2.5 - 1.5j
    (b,) = fft.transform([a])
    assert abs(b.real - a.real) <= 1.0e-12
    assert abs(b.imag - a.imag) <= 1.0e-12
