// migration-harness/cpp/probes/v143_pe_analyticpdfheston/probe.cpp
//
// AnalyticPDFHestonEngine: the density Pv of ln(S), the distribution cdf of S, and the prices of payoffs
// that only an engine with a density can price. Every integral is an adaptive Gauss-Lobatto integral that
// stops at the tolerance of the engine, so the values show the integrator as well as the integrand.
//
// The curves are not flat, because Pv and cdf move the log of the spot by both discount factors.
//
// Emits JSON on stdout; regenerate.py redirects it to references/v143/pe/analyticpdfheston.json.

#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include <ql/exercise.hpp>
#include <ql/instruments/vanillaoption.hpp>
#include <ql/models/equity/hestonmodel.hpp>
#include <ql/pricingengines/vanilla/analyticpdfhestonengine.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/termstructures/yield/zerocurve.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>

using namespace QuantLib;

namespace {

const Date kToday(15, January, 2026);

ext::shared_ptr<YieldTermStructure> curve(Rate r0, Rate r1, Rate r2) {
    const std::vector<Date> dates = {kToday, kToday + 365, kToday + 1095};
    const std::vector<Rate> rates = {r0, r1, r2};
    return ext::make_shared<ZeroCurve>(dates, rates, Actual365Fixed());
}

struct Parameters {
    std::string name;
    Real v0, kappa, theta, sigma, rho;
};

void option(const std::string& name, const ext::shared_ptr<StrikedTypePayoff>& payoff, Natural days,
            const ext::shared_ptr<PricingEngine>& engine, bool last) {
    VanillaOption o(payoff, ext::make_shared<EuropeanExercise>(kToday + days));
    o.setPricingEngine(engine);
    std::cout << "{\"payoff\": \"" << name << "\", \"days\": " << days << ", \"npv\": ";
    try {
        const Real npv = o.NPV();
        std::cout << npv;
    } catch (const std::exception& e) {
        std::cout << "null, \"error\": \"" << e.what() << "\"";
    }
    std::cout << "}" << (last ? "" : ", ");
}

} // namespace

int main() {
    std::cout << std::setprecision(17);
    Settings::instance().evaluationDate() = kToday;

    const Handle<Quote> s0(ext::make_shared<SimpleQuote>(100.0));
    const Handle<YieldTermStructure> r(curve(0.02, 0.04, 0.05));
    const Handle<YieldTermStructure> q(curve(0.01, 0.02, 0.01));

    const std::vector<Parameters> parameters = {
        {"standard", 0.04, 1.2, 0.05, 0.3, -0.6},
        {"feller_violated", 0.09, 0.5, 0.04, 0.9, 0.4},
    };

    std::cout << "{\n  \"cases\": [\n";
    bool first = true;
    for (const auto& p : parameters) {
        const auto model = ext::make_shared<HestonModel>(
            ext::make_shared<HestonProcess>(r, q, s0, p.v0, p.kappa, p.theta, p.sigma, p.rho));
        for (const Real eps : {1e-6, 1e-9}) {
            const auto engine = ext::make_shared<AnalyticPDFHestonEngine>(model, eps, 100000);
            std::cout << (first ? "" : ",\n") << "    {\"name\": \"" << p.name << (eps > 1e-8 ? "/coarse" : "/fine")
                      << "\", \"parameters\": [" << p.v0 << ", " << p.kappa << ", " << p.theta << ", " << p.sigma
                      << ", " << p.rho << "], \"eps\": " << eps << ",\n     \"points\": [";
            first = false;
            bool firstPoint = true;
            for (const Real s : {60.0, 95.0, 100.0, 130.0}) {
                for (const Time t : {0.25, 1.0, 2.5}) {
                    std::cout << (firstPoint ? "" : ", ") << "{\"s\": " << s << ", \"t\": " << t
                              << ", \"pv\": " << engine->Pv(std::log(s), t) << ", \"cdf\": " << engine->cdf(s, t)
                              << "}";
                    firstPoint = false;
                }
            }
            std::cout << "],\n     \"options\": [";
            // A fine price needs about a million evaluations, so only the coarse engine prices.
            for (const Natural days : eps > 1e-8 ? std::vector<Natural>{91, 730} : std::vector<Natural>{}) {
                option("call_105", ext::make_shared<PlainVanillaPayoff>(Option::Call, 105.0), days, engine, false);
                option("put_90", ext::make_shared<PlainVanillaPayoff>(Option::Put, 90.0), days, engine, false);
                option("cash_call_105", ext::make_shared<CashOrNothingPayoff>(Option::Call, 105.0, 10.0), days,
                       engine, days == 730U);
            }
            std::cout << "]}";
        }
    }
    std::cout << "\n  ],\n  \"few_iterations\": [";
    const auto model = ext::make_shared<HestonModel>(
        ext::make_shared<HestonProcess>(r, q, s0, 0.04, 1.2, 0.05, 0.3, -0.6));
    option("call_105", ext::make_shared<PlainVanillaPayoff>(Option::Call, 105.0), 365,
           ext::make_shared<AnalyticPDFHestonEngine>(model, 1e-9, 100), true);
    std::cout << "]\n}\n";
    return 0;
}
