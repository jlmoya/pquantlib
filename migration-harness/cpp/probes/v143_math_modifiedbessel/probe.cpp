// migration-harness/cpp/probes/v143_math_modifiedbessel/probe.cpp
//
// ql/math/modifiedbessel.{hpp,cpp}: the modified Bessel functions I and K,
// plain and exponentially weighted, for real and complex arguments. The series
// changes at |x| = 13; for orders that are large against x the expansion used
// above that point is far from the exact function, and models built on it
// inherit that.
//
// Emits JSON on stdout; redirect to references/v143/math/modifiedbessel.json.

#include <ql/math/modifiedbessel.hpp>

#include <complex>
#include <iomanip>
#include <iostream>
#include <string>

using namespace QuantLib;

namespace {
    void print(const std::complex<Real>& z) {
        std::cout << "[" << z.real() << ", " << z.imag() << "]";
    }
}

int main() {
    std::cout << std::setprecision(17) << "{\n  \"real\": [\n";
    bool first = true;
    for (Real nu : {-0.4, 0.3, 0.6, 1.1111, 2.5, 5.25, 25.0, 50.0}) {
        for (Real x : {0.0, 1e-3, 0.7, 5.0, 12.9999, 13.0, 14.0, 20.0, 60.0, 500.0}) {
            if (x == 0.0 && nu < 0.0)
                continue;
            std::cout << (first ? "" : ",\n") << "    {\"nu\": " << nu << ", \"x\": " << x
                      << ", \"i\": " << modifiedBesselFunction_i(nu, x)
                      << ", \"i_weighted\": "
                      << modifiedBesselFunction_i_exponentiallyWeighted(nu, x);
            // K is the difference of two values of I that agree in more and more
            // digits; past this point nothing but rounding is left of it
            if (x > 0.0 && x < 5.0 && nu < 6.0)
                std::cout << ", \"k\": " << modifiedBesselFunction_k(nu, x)
                          << ", \"k_weighted\": "
                          << modifiedBesselFunction_k_exponentiallyWeighted(nu, x);
            std::cout << "}";
            first = false;
        }
    }
    std::cout << "\n  ],\n  \"complex\": [\n";
    first = true;
    for (Real nu : {0.3, 1.1111, 2.5}) {
        for (std::complex<Real> z : {std::complex<Real>(0.7, 0.0), std::complex<Real>(0.5, 0.8),
                                     std::complex<Real>(-1.2, 0.4), std::complex<Real>(6.0, -7.0),
                                     std::complex<Real>(20.0, 0.0), std::complex<Real>(15.0, 9.0),
                                     std::complex<Real>(14.0, -30.0)}) {
            std::cout << (first ? "" : ",\n") << "    {\"nu\": " << nu << ", \"z\": ";
            print(z);
            std::cout << ", \"i\": ";
            print(modifiedBesselFunction_i(nu, z));
            std::cout << ", \"i_weighted\": ";
            print(modifiedBesselFunction_i_exponentiallyWeighted(nu, z));
            if (std::abs(z) < 5.0) {
                std::cout << ", \"k\": ";
                print(modifiedBesselFunction_k(nu, z));
                std::cout << ", \"k_weighted\": ";
                print(modifiedBesselFunction_k_exponentiallyWeighted(nu, z));
            }
            std::cout << "}";
            first = false;
        }
    }
    std::string error;
    try {
        modifiedBesselFunction_i(0.5, -1.0);
    } catch (std::exception& e) {
        error = e.what();
    }
    std::cout << "\n  ],\n  \"negative_error\": \"" << error << "\",\n  \"at_zero\": {\"nu\": -0.4, \"i\": \""
              << modifiedBesselFunction_i(-0.4, 0.0) << "\", \"i_weighted\": \""
              << modifiedBesselFunction_i_exponentiallyWeighted(-0.4, 0.0) << "\", \"k\": \""
              << modifiedBesselFunction_k(0.4, 0.0) << "\"}\n}\n";
    return 0;
}
