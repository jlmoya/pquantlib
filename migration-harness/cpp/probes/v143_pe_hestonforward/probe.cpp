// migration-harness/cpp/probes/v143_pe_hestonforward/probe.cpp
//
// AnalyticHestonForwardEuropeanEngine: prices and additional results, the propagator of the variance, and the
// characteristic function of the engine that forwardChF returns.
//
// "low_kappa" has a Bessel function of negative order. The reset on the first date takes the branch without the
// integral over the variance. With a reset after four days the propagator is zero times infinity for large variances,
// and the price is NaN, which becomes null here.
//
// Emits JSON on stdout; regenerate.py redirects it to references/v143/pe/hestonforward.json.

#include <cmath>
#include <complex>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include <ql/any.hpp>
#include <ql/exercise.hpp>
#include <ql/experimental/forward/analytichestonforwardeuropeanengine.hpp>
#include <ql/instruments/forwardvanillaoption.hpp>
#include <ql/processes/hestonprocess.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>

using namespace QuantLib;

namespace {

const Date kToday(15, January, 2026);

struct Parameters {
    std::string name;
    Real v0, kappa, theta, sigma, rho;
};

ext::shared_ptr<HestonProcess> process(const Parameters& p) {
    const Handle<YieldTermStructure> r(ext::make_shared<FlatForward>(kToday, 0.05, Actual365Fixed()));
    const Handle<YieldTermStructure> q(ext::make_shared<FlatForward>(kToday, 0.02, Actual365Fixed()));
    return ext::make_shared<HestonProcess>(r, q, Handle<Quote>(ext::make_shared<SimpleQuote>(100.0)), p.v0, p.kappa,
                                           p.theta, p.sigma, p.rho);
}

void number(Real x) {
    if (std::isnan(x))
        std::cout << "null";
    else
        std::cout << x;
}

template <class F>
void error(const std::string& name, const F& f) {
    std::string message;
    try {
        f();
    } catch (const std::exception& e) {
        message = e.what();
    }
    std::cout << ",\n    \"" << name << "\": \"" << message << "\"";
}

} // namespace

int main() {
    std::cout << std::setprecision(17);
    Settings::instance().evaluationDate() = kToday;

    const std::vector<Parameters> parameters = {
        {"calm", 0.04, 2.0, 0.05, 0.3, -0.7},
        {"low_kappa", 0.09, 0.3, 0.06, 0.6, -0.5},
        {"positive_rho", 0.04, 3.0, 0.09, 0.8, 0.6},
    };
    const char* const results[] = {"dcf",       "qf",         "expiryRatio", "resetRatio", "moneyness",
                                   "s0",        "fwd",        "resetTime",   "expiryTime", "P1Hat",
                                   "P2Hat",     "phiRightLimit", "nuRightLimit"};

    std::cout << "{\n  \"prices\": [\n";
    bool first = true;
    Option::Type type = Option::Put;
    for (const auto& p : parameters) {
        const auto engine = ext::make_shared<AnalyticHestonForwardEuropeanEngine>(process(p));
        for (const Integer reset : {0, 4, 30, 365})
            for (const Integer tenor : {90, 730})
                for (const Real moneyness : {0.8, 1.0, 1.25}) {
                    // calls and puts use the same probabilities, so they take turns
                    type = type == Option::Call ? Option::Put : Option::Call;
                    ForwardVanillaOption option(
                        moneyness, kToday + reset, ext::make_shared<PlainVanillaPayoff>(type, 0.0),
                        ext::make_shared<EuropeanExercise>(kToday + reset + tenor));
                    option.setPricingEngine(engine);
                    std::cout << (first ? "" : ",\n") << "    {\"parameters\": \"" << p.name << "\", \"reset\": "
                              << reset << ", \"tenor\": " << tenor << ", \"moneyness\": " << moneyness
                              << ", \"type\": \"" << type
                              << "\", \"npv\": ";
                    number(option.NPV());
                    std::cout << ",\n     \"results\": {";
                    first = false;
                    for (const char* r : results) {
                        std::cout << (r == results[0] ? "" : ", ") << "\"" << r << "\": ";
                        number(option.result<Real>(r));
                    }
                    std::cout << "}}";
                }
    }

    std::cout << "\n  ],\n  \"parameters\": {";
    for (const auto& p : parameters)
        std::cout << (&p == &parameters[0] ? "\n" : ",\n") << "    \"" << p.name << "\": [" << p.v0 << ", " << p.kappa
                  << ", " << p.theta << ", " << p.sigma << ", " << p.rho << "]";

    std::cout << "\n  },\n  \"propagator\": [";
    first = true;
    for (const auto& p : parameters) {
        const AnalyticHestonForwardEuropeanEngine engine(process(p));
        for (const Time t : {0.01, 0.5, 3.0})
            for (const Real v : {0.0001, 0.03, 0.2, 1.5}) {
                std::cout << (first ? "\n" : ",\n") << "    [\"" << p.name << "\", " << t << ", " << v << ", ";
                number(engine.propagator(t, v));
                std::cout << "]";
                first = false;
            }
    }

    std::cout << "\n  ],\n  \"forwardChF\": [";
    first = true;
    for (const auto& p : parameters) {
        const AnalyticHestonForwardEuropeanEngine engine(process(p));
        Handle<Quote> spot(ext::make_shared<SimpleQuote>(1.0));
        for (const Real v : {0.01, 0.3}) {
            const auto chf = engine.forwardChF(spot, v);
            for (const std::complex<Real>& z :
                 {std::complex<Real>(0.5, 0.0), std::complex<Real>(3.0, -1.0), std::complex<Real>(40.0, 0.0)}) {
                const auto value = chf->chF(z, 0.75);
                std::cout << (first ? "\n" : ",\n") << "    [\"" << p.name << "\", " << v << ", " << z.real() << ", "
                          << z.imag() << ", " << value.real() << ", " << value.imag() << "]";
                first = false;
            }
        }
    }

    std::cout << "\n  ],\n  \"errors\": {\n    \"none\": \"\"";
    error("low_sigma", [&] { AnalyticHestonForwardEuropeanEngine(process({"", 0.04, 2.0, 0.05, 0.1, -0.7})); });
    error("american", [&] {
        ForwardVanillaOption option(1.0, kToday + 30, ext::make_shared<PlainVanillaPayoff>(Option::Call, 0.0),
                                    ext::make_shared<AmericanExercise>(kToday + 90));
        option.setPricingEngine(ext::make_shared<AnalyticHestonForwardEuropeanEngine>(process(parameters[0])));
        option.NPV();
    });
    error("digital", [&] {
        ForwardVanillaOption option(1.0, kToday + 30,
                                    ext::make_shared<CashOrNothingPayoff>(Option::Call, 0.0, 1.0),
                                    ext::make_shared<EuropeanExercise>(kToday + 90));
        option.setPricingEngine(ext::make_shared<AnalyticHestonForwardEuropeanEngine>(process(parameters[0])));
        option.NPV();
    });
    std::cout << "\n  }\n}\n";
    return 0;
}
