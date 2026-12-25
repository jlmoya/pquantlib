// migration-harness/cpp/probes/v143_processes_hestondensity/probe.cpp
//
// The parts of HestonProcess::pdf: the characteristic function Phi of the integrated variance, the density
// of the integrated variance, and the upper bound of the outer integral.
//
// The bound comes from finite differences of Phi, the fourth one with a step of 0.01. That divides the
// rounding of Phi by 1e-8, so C++ itself moves when an input changes in its last bit. "bound_change" is the
// largest such move when one of v0, kappa, theta and sigma changes by up to three units. With the bound
// given, everything else is stable, so a port can be compared closely in two steps: the parts, and then the
// density for the bound of C++.
//
// hestonprocess.cpp is included, because these functions are in its anonymous namespace.
//
// Emits JSON on stdout; regenerate.py redirects it to references/v143/processes/hestondensity.json.

#include <ql/processes/hestonprocess.cpp>

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>

using namespace QuantLib;

namespace {

const Date kToday(15, May, 2026);

struct Parameters {
    std::string name;
    Real v0, kappa, theta, sigma, rho;
};

void number(Real x) {
    if (std::isfinite(x))
        std::cout << x;
    else
        std::cout << "null";
}

ext::shared_ptr<HestonProcess> process(const Parameters& p) {
    const Handle<YieldTermStructure> r(ext::make_shared<FlatForward>(kToday, 0.05, Actual365Fixed()));
    const Handle<YieldTermStructure> q(ext::make_shared<FlatForward>(kToday, 0.02, Actual365Fixed()));
    return ext::make_shared<HestonProcess>(r, q, Handle<Quote>(ext::make_shared<SimpleQuote>(100.0)), p.v0, p.kappa,
                                           p.theta, p.sigma, p.rho);
}

} // namespace

int main() {
    std::cout << std::setprecision(17);
    Settings::instance().evaluationDate() = kToday;

    const Parameters greens = {"greens", 0.09, 1.0, 0.09, 0.4, -0.75};
    const Parameters other = {"other", 0.04, 1.2, 0.05, 0.3, -0.6};

    // The first process and its variances are those of the probe v143_methods_greens.
    std::vector<std::pair<Parameters, std::vector<std::pair<Real, Time>>>> cases = {
        {greens,
         {{0.04, 1.0}, {0.09, 1.0}, {0.16, 1.0}, {0.04, 2.0}, {0.09, 2.0}, {0.16, 2.0}, {0.09, 0.1}, {0.09, 0.25}}},
        {other, {{0.04, 0.5}, {1e-9, 1.0}, {0.1, 3.0}}}};
    for (Size i = 0; i < 4; ++i) {
        cases[0].second.emplace_back(std::exp(-2.6 + Real(i) * (-1.4 + 2.6) / 3), 1.0);
        cases[0].second.emplace_back(0.02 + Real(i) * (0.30 - 0.02) / 3, 1.0);
    }

    std::cout << "{\n  \"cases\": [\n";
    bool first = true;
    for (const auto& entry : cases) {
        const Parameters& p = entry.first;
        const auto h = process(p);
        for (const auto& point : entry.second) {
            const Real v = point.first;
            const Time t = point.second;
            std::cout << (first ? "" : ",\n") << "    {\"process\": \"" << p.name << "\", \"parameters\": [" << p.v0
                      << ", " << p.kappa << ", " << p.theta << ", " << p.sigma << ", " << p.rho << "], \"v\": " << v
                      << ", \"t\": " << t << ",\n     \"phi\": [";
            first = false;

            const std::vector<std::complex<Real>> arguments = {{0.0, 0.0}, {0.5, 0.0}, {3.0, 0.0}, {25.0, 0.0},
                                                               {0.0, -0.02}, {0.0, 0.01}};
            for (Size i = 0; i < arguments.size(); ++i) {
                const std::complex<Real> f = Phi(*h, arguments[i], p.v0, v, t);
                std::cout << (i == 0 ? "" : ", ") << "[" << arguments[i].real() << ", " << arguments[i].imag() << ", "
                          << f.real() << ", " << f.imag() << "]";
            }

            std::cout << "],\n     \"density\": [";
            const GaussLaguerreIntegration laguerre(128);
            bool firstY = true;
            for (const Real y : {0.02, 0.07, 0.25}) {
                std::cout << (firstY ? "" : ", ") << "[" << y << ", "
                          << laguerre([&](Real u) { return ph(*h, y, u, p.v0, v, t); }) << "]";
                firstY = false;
            }

            const Real bound = cornishFisherEps(*h, p.v0, v, t, 1e-3);
            Real change = 0.0;
            for (Real Parameters::* parameter :
                 {&Parameters::v0, &Parameters::kappa, &Parameters::theta, &Parameters::sigma}) {
                for (const Integer units : {-3, -2, -1, 1, 2, 3}) {
                    Parameters q = p;
                    for (Integer i = 0; i < std::abs(units); ++i)
                        q.*parameter = std::nextafter(q.*parameter, units > 0 ? 10.0 : 0.0);
                    change = std::max(change, std::fabs(cornishFisherEps(*process(q), q.v0, v, t, 1e-3) - bound));
                }
            }
            std::cout << "],\n     \"bound\": " << bound << ", \"bound_change\": " << change << ", \"pdf\": [";
            bool firstX = true;
            for (const Real x : {4.3, 4.60517, 4.95}) {
                std::cout << (firstX ? "" : ", ") << "[" << x << ", ";
                number(h->pdf(x, v, t, 1e-4));
                std::cout << "]";
                firstX = false;
            }
            std::cout << "]}";
        }
    }
    std::cout << "\n  ]\n}\n";
    return 0;
}
