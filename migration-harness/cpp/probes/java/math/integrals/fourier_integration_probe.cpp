// migration-harness/cpp/probes/java/math/integrals/fourier_integration_probe.cpp
// FourierIntegration with each of its algorithms: values with and without an upper bound, numbers of evaluations, and the
// integration limit of Andersen and Piterbarg.

#include <ql/math/integrals/fourierintegration.hpp>
#include <ql/utilities/null.hpp>
#include <ql/version.hpp>
#include <cmath>
#include <functional>
#include "common.hpp"

using namespace QuantLib;
using jqml_harness::ReferenceWriter;
using json = nlohmann::json;

namespace {
    json attempt(const std::function<Real()>& f) {
        try {
            const Real x = f();
            if (std::isnan(x))
                return "nan";
            if (std::isinf(x))
                return x > 0.0 ? "inf" : "-inf";
            return x;
        } catch (const std::exception& e) {
            return std::string("error: ") + e.what();
        }
    }
}

int main() {
    ReferenceWriter out("math/integrals/fourier_integration", QL_VERSION, "fourier_integration_probe");

    // Simpson and trapezoid double the number of points at each step, so the limit of the steps is low
    const std::vector<std::pair<std::string, FourierIntegration>> algorithms = {
        {"gauss_laguerre", FourierIntegration::gaussLaguerre()},
        {"gauss_laguerre_32", FourierIntegration::gaussLaguerre(32)},
        {"gauss_legendre", FourierIntegration::gaussLegendre()},
        {"gauss_legendre_40", FourierIntegration::gaussLegendre(40)},
        {"gauss_chebyshev", FourierIntegration::gaussChebyshev()},
        {"gauss_chebyshev_2nd", FourierIntegration::gaussChebyshev2nd()},
        {"gauss_lobatto", FourierIntegration::gaussLobatto(Null<Real>(), 1e-6)},
        {"gauss_lobatto_relative", FourierIntegration::gaussLobatto(1e-6, Null<Real>(), 5000, true)},
        {"gauss_kronrod", FourierIntegration::gaussKronrod(1e-8)},
        {"simpson", FourierIntegration::simpson(1e-6, 12)},
        {"trapezoid", FourierIntegration::trapezoid(1e-5, 12)},
        {"discrete_simpson", FourierIntegration::discreteSimpson()},
        {"discrete_trapezoid", FourierIntegration::discreteTrapezoid(300)},
        {"exp_sinh", FourierIntegration::expSinh()},
        {"exp_sinh_4", FourierIntegration::expSinh(1e-4)},
        {"tanh_sinh", FourierIntegration::tanhSinh()},
        {"tanh_sinh_4", FourierIntegration::tanhSinh(1e-4)}};
    const std::vector<std::pair<std::string, std::function<Real(Real)>>> functions = {
        {"decay", [](Real u) { return std::exp(-0.7 * u) * std::cos(u); }},
        {"gauss", [](Real u) { return std::exp(-0.5 * u * u) / (1.0 + u * u); }},
        {"rational", [](Real u) { return std::cos(0.2 * u) * std::exp(-0.05 * u) / (0.25 + u * u); }}};

    for (const auto& a : algorithms)
        for (const auto& f : functions) {
            json values = json::array();
            const auto add = [&](const std::string& how, const std::function<Real()>& value) {
                const json v = attempt(value);
                values.push_back({how, v, a.second.numberOfEvaluations()});
            };
            add("no bound", [&] { return a.second.calculate(0.7, f.second); });
            add("null bound", [&] { return a.second.calculate(0.7, f.second, Null<Real>()); });
            add("bound 30", [&] { return a.second.calculate(0.7, f.second, 30.0); });
            add("bound 30, scaling 2.5", [&] { return a.second.calculate(0.7, f.second, [] { return 30.0; }, 2.5); });
            add("c_inf 3", [&] { return a.second.calculate(3.0, f.second); });
            out.addCase(a.first + "/" + f.first, {{"algorithm", a.first}, {"function", f.first}},
                        {{"adaptive", a.second.isAdaptiveIntegration()}, {"values", values}});
        }

    out.addCase("too many nodes", json::object(), attempt([] { FourierIntegration::gaussLaguerre(193); return 0.0; }));
    json limits = json::array();
    for (const Real cInf : {0.05, 0.7, 12.0})
        for (const Real epsilon : {1e-40, 1e-25, 1e-8})
            for (const Real v0 : {0.0, 1e-8, 0.04, 2.0, -0.04})
                for (const Real t : {0.01, 1.0, 30.0})
                    limits.push_back({cInf, epsilon, v0, t, attempt([&] {
                                          return FourierIntegration::andersenPiterbargIntegrationLimit(cInf, epsilon, v0, t);
                                      })});
    limits.push_back({0.7, Real(Null<Real>()), 0.04, 1.0, attempt([&] {
                          return FourierIntegration::andersenPiterbargIntegrationLimit(0.7, Null<Real>(), 0.04, 1.0);
                      })});
    out.addCase("limits", json::object(), limits);
    out.write();
}
