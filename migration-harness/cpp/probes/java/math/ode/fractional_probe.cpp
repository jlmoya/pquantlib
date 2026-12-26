// migration-harness/cpp/probes/java/math/ode/fractional_probe.cpp
// Fractional Adams scheme, Riemann-Liouville integral and the exponential approximation of the fractional kernel.

#include <ql/math/ode/fractionaladams.hpp>
#include <ql/math/ode/fractionalkernelapproximation.hpp>
#include <ql/version.hpp>
#include <complex>
#include <functional>
#include "../../common.hpp"

using namespace QuantLib;
using jqml_harness::ReferenceWriter;
using json = nlohmann::json;

namespace {
    typedef std::complex<Real> Complex;

    json number(Real x) { return x; }
    json number(const Complex& x) { return json::array({x.real(), x.imag()}); }

    template <class T>
    json numbers(const std::vector<T>& v) {
        json result = json::array();
        for (const T& x : v)
            result.push_back(number(x));
        return result;
    }

    json numbers(const Array& v) { return std::vector<Real>(v.begin(), v.end()); }
}

int main() {
    ReferenceWriter out("math/ode/fractional", QL_VERSION, "fractional_probe");

    json real = json::array(), complex = json::array();
    for (const Real alpha : {0.05, 0.6, 1.0}) {
        for (const Size steps : {1, 2, 40}) {
            // y' = 1.3 t - y (1 - 0.4 y), which is not linear, and the Riccati equation of a characteristic function
            real.push_back({{"alpha", alpha}, {"steps", steps},
                            {"y", numbers(FractionalAdams<>(alpha).solve(
                                [](Real t, const Real& y) -> Real { return 1.3 * t - y * (1.0 - 0.4 * y); }, 0.7, 1.7,
                                steps))}});
            const Complex c0(-0.45, 0.3), c1(-0.8, -0.35);
            complex.push_back({{"alpha", alpha}, {"steps", steps},
                               {"y", numbers(FractionalAdams<Complex>(alpha).solve(
                                   [=](Real, const Complex& y) -> Complex { return c0 + (c1 + 0.08 * y) * y; },
                                   Complex(0.1, -0.2), 1.7, steps))}});
        }
    }
    out.addCase("adams real", json::object(), real);
    out.addCase("adams complex", json::object(), complex);

    // testFractionalAdamsScheme
    const Real alpha = 0.6;
    const Real g = GammaFunction().value(5.0) / GammaFunction().value(5.0 - alpha);
    json ends = json::array();
    for (const Size steps : {100, 200})
        ends.push_back(FractionalAdams<>(alpha).solve(
            [=](Real t, const Real& x) -> Real { return g * std::pow(t, 4 - alpha) + t * t * t * t - x; }, 0.0, 1.0,
            steps).back());
    ends.push_back(FractionalAdams<>(alpha).solve([](Real, const Real& x) -> Real { return -x; }, 1.0, 1.0, 400).back());
    ends.push_back(number(FractionalAdams<Complex>(alpha).solve(
        [](Real, const Complex& x) { return Complex(0.0, 1.5) * x; }, Complex(1.0), 1.0, 400).back()));
    out.addCase("adams scheme", json::object(), ends);

    json integrals = json::array();
    for (const Size steps : {1, 2, 256}) {
        std::vector<Real> y(steps + 1);
        std::vector<Complex> z(steps + 1);
        for (Size i = 0; i <= steps; ++i) {
            const Real x = Real(i) / steps;
            y[i] = std::exp(-0.7 * x) * (1.0 + x * x);
            z[i] = Complex(y[i], std::sin(37.0 * x));
        }
        for (const Real a : {0.0, 0.25, 1.0, 2.5})
            for (const Real dt : {1e-3, 0.5})
                integrals.push_back({{"steps", steps}, {"alpha", a}, {"dt", dt},
                                     {"real", riemannLiouvilleIntegral(y, a, dt)},
                                     {"complex", number(riemannLiouvilleIntegral(z, a, dt))},
                                     {"order", RiemannLiouvilleWeights(a, steps).alpha()}});
    }
    out.addCase("riemann liouville", json::object(), integrals);

    // testRiemannLiouvilleIntegral
    json powers = json::array();
    for (const Real p : {1.0, 2.0, 3.0}) {
        std::vector<Real> y(501);
        for (Size i = 0; i <= 500; ++i)
            y[i] = std::pow(Real(i) * (2.0 / 500), p);
        for (const Real a : {0.0, 0.25, 0.6, 1.0})
            powers.push_back(riemannLiouvilleIntegral(y, a, 2.0 / 500));
    }
    out.addCase("integrals of powers", json::object(), powers);

    json kernels = json::array();
    for (const Real a : {0.5, 0.55, 0.62, 0.8, 1.0 - 1e-10, 1.0})
        for (const Size n : {1, 2, 20})
            for (const Time tMax : {0.25, 1.0, 3.0}) {
                const FractionalKernelApproximation kernel(a, n, tMax);
                json values = json::array();
                for (const Time t : {0.0, 1e-4, 0.1, 1.0, 3.0})
                    values.push_back(kernel(t));
                kernels.push_back({{"alpha", a}, {"n", n}, {"tMax", tMax}, {"size", kernel.size()},
                                   {"weights", numbers(kernel.weights())}, {"rates", numbers(kernel.rates())},
                                   {"values", values}});
            }
    out.addCase("kernel", json::object(), kernels);

    const auto refused = [&](const std::string& name, const std::function<void()>& f) {
        try {
            f();
            out.addCase(name, json::object(), "no error");
        } catch (const std::exception& e) {
            out.addCase(name, json::object(), e.what());
        }
    };
    const auto decay = [](Real, const Real& x) -> Real { return -x; };
    const std::vector<Real> five(5, 1.0);
    refused("adams order zero", [] { FractionalAdams<>(0.0); });
    refused("adams order above one", [] { FractionalAdams<>(1.0123456789); });
    refused("adams order nan", [] { FractionalAdams<>(std::nan("")); });
    refused("adams time", [&] { FractionalAdams<>(0.5).solve(decay, 1.0, 0.0, 10); });
    refused("adams steps", [&] { FractionalAdams<>(0.5).solve(decay, 1.0, 1.0, 0); });
    refused("weights order", [] { RiemannLiouvilleWeights(-1e-8, 64); });
    refused("weights steps", [] { RiemannLiouvilleWeights(0.6, 0); });
    refused("weights grid", [&] { RiemannLiouvilleWeights(0.6, 63).integrate(five, 0.01); });
    refused("weights spacing", [&] { RiemannLiouvilleWeights(0.6, 4).integrate(five, 0.0); });
    refused("integral order", [&] { riemannLiouvilleIntegral(five, -0.5, 0.0); });
    refused("integral values", [] { riemannLiouvilleIntegral(std::vector<Real>(1, 1.0), 0.5, 0.0); });
    refused("integral spacing", [&] { riemannLiouvilleIntegral(five, 0.5, -0.1); });
    refused("kernel time", [] { FractionalKernelApproximation(2.0, 0, 0.0); });
    refused("kernel factors", [] { FractionalKernelApproximation(2.0, 0, 1.0); });
    refused("kernel order", [] { FractionalKernelApproximation(1.0123456789, 2, 1.0); });
    refused("kernel infinite time", [] { FractionalKernelApproximation(0.6, 2, QL_MAX_REAL * 10); });

    out.write();
    return 0;
}
