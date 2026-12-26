// migration-harness/cpp/probes/java/math/modified_bessel_probe.cpp
// The modified Bessel functions at and next to orders that are integers, and on both sides of 13, where they change to the
// expansion for large arguments. Infinities and NaN are written as text. "moved" is the largest change of the first kind, relative
// to its value, when a part of a large complex argument moves by its last bit: the expansion cancels for high orders.

#include <ql/version.hpp>
#include <ql/math/modifiedbessel.hpp>
#include <cmath>
#include <complex>
#include <functional>
#include "../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {
    json number(Real x) {
        if (std::isnan(x))
            return "nan";
        if (std::isinf(x))
            return x > 0.0 ? "inf" : "-inf";
        return x;
    }

    json number(const std::complex<Real>& z) { return {number(z.real()), number(z.imag())}; }

    template <class T>
    json value(const std::function<T()>& f) {
        try {
            return number(f());
        } catch (const std::exception& e) {
            return std::string("error: ") + e.what();
        }
    }

    template <class T>
    json row(Real nu, const T& x) {
        return {number(x), value<T>([&] { return modifiedBesselFunction_i(nu, x); }),
                value<T>([&] { return modifiedBesselFunction_k(nu, x); }),
                value<T>([&] { return modifiedBesselFunction_i_exponentiallyWeighted(nu, x); }),
                value<T>([&] { return modifiedBesselFunction_k_exponentiallyWeighted(nu, x); })};
    }

    Real moved(Real nu, const std::complex<Real>& x) {
        const std::complex<Real> value = modifiedBesselFunction_i(nu, x);
        Real largest = 0.0;
        for (const Real to : {-QL_MAX_REAL, QL_MAX_REAL}) {
            for (const std::complex<Real>& y : {std::complex<Real>(std::nextafter(x.real(), to), x.imag()),
                                                std::complex<Real>(x.real(), std::nextafter(x.imag(), to))}) {
                const Real change = std::abs(modifiedBesselFunction_i(nu, y) - value) / std::abs(value);
                if (std::isfinite(change))
                    largest = std::max(largest, change);
            }
        }
        return largest;
    }
}

int main() {
    ReferenceWriter out("java/math/modified_bessel", QL_VERSION, "modified_bessel_probe");
    const std::vector<Real> real = {0.0, 1.0e-300, 1.0e-10, 0.001, 0.1, 0.5, 1.0, 2.0, 3.7, 7.5, 12.0, 12.999999, 13.0, 13.5, 20.0, 30.0,
                                    100.0, 700.0, -1.0, -20.0};
    const std::vector<std::complex<Real>> complex = {{1.0, 1.0}, {-2.0, 0.5}, {0.0, 3.0}, {0.01, -0.02}, {8.0, -5.0}, {-3.0, 0.0}, {12.0, 5.1},
                                                     {15.0, -3.0}, {-20.0, 1.0}, {0.0, 25.0}, {4.0, 0.0}, {30.0, 0.0}};
    for (const Real nu : {0.0, 1.0, 2.0, 3.0, 5.0, 12.0, 30.0, -1.0, -2.0, -7.0, 1.0e-10, 1.0 + 5.0e-10, 1.0 - 5.0e-10, 1.0 + 2.0e-9,
                          2.0 - 1.1e-9, 1.0e-6, 0.3, 0.5, -0.5, 1.2, 2.3, -2.5, 4.5}) {
        json r = json::array(), c = json::array(), m = json::array();
        for (const Real x : real)
            r.push_back(row<Real>(nu, x));
        for (const std::complex<Real>& x : complex) {
            c.push_back(row<std::complex<Real>>(nu, x));
            m.push_back(std::abs(x) >= 13.0 && x.imag() != 0.0 ? moved(nu, x) : 0.0);
        }
        out.addCase("order " + json(nu).dump(), {{"nu", nu}}, {{"real", r}, {"complex", c}, {"moved", m}});
    }
    out.write();
    return 0;
}
