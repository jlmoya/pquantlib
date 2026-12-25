// migration-harness/cpp/probes/v143_pe_hestonbranch/probe.cpp
//
// AnalyticHestonEngine with the BranchCorrection formula.
//
// It uses another form of the complex logarithm than Gatheral: a counter follows the imaginary part from
// one node of the integration to the next. With enough nodes both formulas give the same price. With few
// nodes and a long maturity the counter misses a branch, so the price depends on the order in which the
// nodes are visited. The cases go from one regime to the other. Gatheral stands next to each price.
//
// Emits JSON on stdout; regenerate.py redirects it to references/v143/pe/hestonbranch.json.

#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include <ql/exercise.hpp>
#include <ql/instruments/vanillaoption.hpp>
#include <ql/models/equity/batesmodel.hpp>
#include <ql/models/equity/hestonmodel.hpp>
#include <ql/pricingengines/vanilla/analytichestonengine.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>

using namespace QuantLib;

namespace {

const Date kToday(15, January, 2026);

using Engine = AnalyticHestonEngine;

struct Parameters {
    std::string name;
    Real v0, kappa, theta, sigma, rho;
};

struct Rule {
    std::string name;
    Engine::Integration integration;
};

void number(Real x) {
    if (std::isnan(x))
        std::cout << "null";
    else
        std::cout << x;
}

} // namespace

int main() {
    std::cout << std::setprecision(17);
    Settings::instance().evaluationDate() = kToday;

    const Handle<Quote> s0(ext::make_shared<SimpleQuote>(100.0));
    const Handle<YieldTermStructure> r(ext::make_shared<FlatForward>(kToday, 0.05, Actual365Fixed()));
    const Handle<YieldTermStructure> q(ext::make_shared<FlatForward>(kToday, 0.02, Actual365Fixed()));

    const std::vector<Parameters> parameters = {
        {"albrecher", 0.0175, 1.5768, 0.0398, 0.5751, -0.5711},
        {"feller_violated", 0.09, 0.5, 0.08, 1.0, -0.9},
        {"positive_rho", 0.04, 2.0, 0.09, 0.8, 0.7},
        {"low_sigma", 0.04, 1.0, 0.06, 0.1, -0.6},
    };
    const std::vector<Rule> rules = {
        {"laguerre_8", Engine::Integration::gaussLaguerre(8)},
        {"laguerre_32", Engine::Integration::gaussLaguerre(32)},
        {"laguerre_144", Engine::Integration::gaussLaguerre(144)},
        {"legendre_16", Engine::Integration::gaussLegendre(16)},
        {"chebyshev_24", Engine::Integration::gaussChebyshev(24)},
        {"discrete_trapezoid_12", Engine::Integration::discreteTrapezoid(12)},
        {"discrete_simpson_40", Engine::Integration::discreteSimpson(40)},
    };

    std::cout << "{\n  \"cases\": [\n";
    bool first = true;
    for (const auto& p : parameters) {
        const auto model = ext::make_shared<HestonModel>(
            ext::make_shared<HestonProcess>(r, q, s0, p.v0, p.kappa, p.theta, p.sigma, p.rho));
        for (const auto& rule : rules) {
            std::cout << (first ? "" : ",\n") << "    {\"name\": \"" << p.name << "/" << rule.name
                      << "\", \"parameters\": [" << p.v0 << ", " << p.kappa << ", " << p.theta << ", " << p.sigma
                      << ", " << p.rho << "],\n     \"options\": [";
            first = false;
            bool firstOption = true;
            for (const Natural years : {1U, 5U, 10U, 30U}) {
                for (const Real strike : {60.0, 100.0, 250.0}) {
                    std::cout << (firstOption ? "" : ", ") << "{\"years\": " << years << ", \"strike\": " << strike;
                    firstOption = false;
                    VanillaOption o(ext::make_shared<PlainVanillaPayoff>(Option::Call, strike),
                                    ext::make_shared<EuropeanExercise>(kToday + years * 365));
                    for (const auto formula : {Engine::BranchCorrection, Engine::Gatheral}) {
                        const auto engine = ext::make_shared<Engine>(model, formula, rule.integration);
                        o.setPricingEngine(engine);
                        std::cout << (formula == Engine::Gatheral ? ", \"gatheral\": " : ", \"branch\": ");
                        number(o.NPV());
                        std::cout << (formula == Engine::Gatheral ? ", \"gatheral_evaluations\": "
                                                                  : ", \"branch_evaluations\": ")
                                  << engine->numberOfEvaluations();
                    }
                    std::cout << "}";
                }
            }
            std::cout << "]}";
        }
    }
    std::cout << "\n  ]\n}\n";
    return 0;
}
