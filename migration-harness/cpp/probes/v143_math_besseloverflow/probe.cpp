// migration-harness/cpp/probes/v143_math_besseloverflow/probe.cpp
//
// The modified Bessel functions around and beyond the largest argument whose exponential is finite. An infinity becomes
// a string and NaN becomes null.
//
// Emits JSON on stdout; regenerate.py redirects it to references/v143/math/besseloverflow.json.

#include <cmath>
#include <complex>
#include <iomanip>
#include <iostream>

#include <ql/math/modifiedbessel.hpp>

using namespace QuantLib;

namespace {

void number(Real x) {
    if (std::isnan(x))
        std::cout << "null";
    else if (std::isinf(x))
        std::cout << (x > 0.0 ? "\"inf\"" : "\"-inf\"");
    else
        std::cout << x;
}

void number(const std::complex<Real>& z) {
    std::cout << "[";
    number(z.real());
    std::cout << ", ";
    number(z.imag());
    std::cout << "]";
}

template <class T>
void values(Real nu, const T& x) {
    std::cout << ", \"i\": ";
    number(modifiedBesselFunction_i(nu, x));
    std::cout << ", \"k\": ";
    number(modifiedBesselFunction_k(nu, x));
    std::cout << ", \"i_weighted\": ";
    number(modifiedBesselFunction_i_exponentiallyWeighted(nu, x));
    std::cout << ", \"k_weighted\": ";
    number(modifiedBesselFunction_k_exponentiallyWeighted(nu, x));
    std::cout << "}";
}

} // namespace

int main() {
    std::cout << std::setprecision(17) << "{\n  \"real\": [";
    bool first = true;
    for (const Real nu : {0.3, -0.4, 2.7})
        for (const Real x : {650.0, 709.5, 710.0, 750.0, 5000.0}) {
            std::cout << (first ? "\n" : ",\n") << "    {\"nu\": " << nu << ", \"x\": " << x;
            values(nu, x);
            first = false;
        }
    std::cout << "\n  ],\n  \"complex\": [";
    first = true;
    for (const Real nu : {0.3, 2.7})
        for (const std::complex<Real>& x :
             {std::complex<Real>(650.0, 2.0), std::complex<Real>(750.0, 2.0), std::complex<Real>(750.0, 0.0),
              std::complex<Real>(-750.0, 1.0)}) {
            std::cout << (first ? "\n" : ",\n") << "    {\"nu\": " << nu << ", \"x\": [" << x.real() << ", "
                      << x.imag() << "]";
            values(nu, x);
            first = false;
        }
    std::cout << "\n  ]\n}\n";
    return 0;
}
