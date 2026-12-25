// migration-harness/cpp/probes/v143_pe_variancegamma/probe.cpp
//
// VarianceGammaEngine for two accuracies, FFTVarianceGammaEngine for two spacings, and FFTVanillaEngine.
//
// The first two processes are those of the C++ test suite. "singular" is its case testSingularityAtZero, where the
// density of the integrator is infinite at zero, "long" has a singularity for the short maturity only. An empty price
// means that C++ throws; the message follows.
//
// Emits JSON on stdout; regenerate.py redirects it to references/v143/pe/variancegamma.json.

#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include <ql/exercise.hpp>
#include <ql/experimental/variancegamma/analyticvariancegammaengine.hpp>
#include <ql/experimental/variancegamma/fftvanillaengine.hpp>
#include <ql/experimental/variancegamma/fftvariancegammaengine.hpp>
#include <ql/instruments/vanillaoption.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/termstructures/volatility/equityfx/blackconstantvol.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/nullcalendar.hpp>
#include <ql/time/daycounters/actual360.hpp>

using namespace QuantLib;

namespace {

const Date kToday(15, January, 2026);

struct Parameters {
    std::string name;
    Real spot, q, r, sigma, nu, theta;
};

Handle<YieldTermStructure> flat(Rate r) {
    return Handle<YieldTermStructure>(ext::make_shared<FlatForward>(kToday, r, Actual360()));
}

template <class F>
void priceOrError(const F& f) {
    try {
        const Real npv = f();
        std::cout << "\"npv\": " << npv;
    } catch (const std::exception& e) {
        std::cout << "\"npv\": null, \"error\": \"" << e.what() << "\"";
    }
}

std::vector<ext::shared_ptr<VanillaOption> > options(Real spot) {
    std::vector<ext::shared_ptr<VanillaOption> > all;
    for (const Integer days : {30, 360})
        for (const Real moneyness : {0.7, 0.925, 1.0, 1.08, 1.5})
            for (const Option::Type type : {Option::Call, Option::Put})
                all.push_back(ext::make_shared<VanillaOption>(
                    ext::make_shared<PlainVanillaPayoff>(type, moneyness * spot),
                    ext::make_shared<EuropeanExercise>(kToday + days)));
    return all;
}

bool first = true;

void write(const std::string& engine, const std::string& process, Real parameter, const VanillaOption& option) {
    const auto payoff = ext::dynamic_pointer_cast<StrikedTypePayoff>(option.payoff());
    std::cout << (first ? "" : ",\n") << "    {\"engine\": \"" << engine << "\", \"process\": \"" << process
              << "\", \"parameter\": " << parameter << ", \"type\": \"" << payoff->optionType()
              << "\", \"strike\": " << payoff->strike() << ", \"days\": " << option.exercise()->lastDate() - kToday
              << ", ";
    priceOrError([&] { return option.NPV(); });
    std::cout << "}";
    first = false;
}

template <class Engine>
void writeFft(const std::string& name, const std::string& process, Real spot, Engine& engine, Real spacing) {
    const auto all = options(spot);
    engine->precalculate(std::vector<ext::shared_ptr<Instrument> >(all.begin(), all.end()));
    for (const auto& option : all) {
        option->setPricingEngine(engine);
        write(name, process, spacing, *option);
    }
}

} // namespace

int main() {
    std::cout << std::setprecision(17);
    Settings::instance().evaluationDate() = kToday;

    const std::vector<Parameters> parameters = {
        {"skewed", 6000.0, 0.00, 0.05, 0.20, 0.05, -0.50},
        {"dividends", 6000.0, 0.02, 0.05, 0.15, 0.01, -0.50},
        {"singular", 100.0, 0.0, 0.05, 0.12, 0.2, -0.14},
        {"long", 100.0, 0.03, 0.01, 0.30, 0.4, 0.1},
    };

    std::cout << "{\n  \"processes\": {";
    for (const auto& p : parameters)
        std::cout << (&p == &parameters[0] ? "\n" : ",\n") << "    \"" << p.name << "\": [" << p.spot << ", " << p.q
                  << ", " << p.r << ", " << p.sigma << ", " << p.nu << ", " << p.theta << "]";
    std::cout << "\n  },\n  \"prices\": [\n";
    for (const auto& p : parameters) {
        const auto process = ext::make_shared<VarianceGammaProcess>(
            Handle<Quote>(ext::make_shared<SimpleQuote>(p.spot)), flat(p.q), flat(p.r), p.sigma, p.nu, p.theta);
        for (const Real error : {1e-5, 1e-9, 1e-14})
            for (const auto& option : options(p.spot)) {
                option->setPricingEngine(ext::make_shared<VarianceGammaEngine>(process, error));
                write("analytic", p.name, error, *option);
            }
        for (const Real spacing : {0.001, 0.01}) {
            const auto engine = ext::make_shared<FFTVarianceGammaEngine>(process, spacing);
            writeFft("fft", p.name, p.spot, engine, spacing);
        }
    }
    const auto black = ext::make_shared<BlackScholesMertonProcess>(
        Handle<Quote>(ext::make_shared<SimpleQuote>(100.0)), flat(0.02), flat(0.05),
        Handle<BlackVolTermStructure>(ext::make_shared<BlackConstantVol>(kToday, NullCalendar(), 0.25, Actual360())));
    for (const Real spacing : {0.001, 0.01}) {
        const auto engine = ext::make_shared<FFTVanillaEngine>(black, spacing);
        writeFft("fft", "black", 100.0, engine, spacing);
    }

    // a strike below the first one of the transform
    const auto engine = ext::make_shared<FFTVanillaEngine>(black, 0.01);
    std::vector<ext::shared_ptr<Instrument> > far;
    for (const Real strike : {100.0, 0.0001})
        far.push_back(ext::make_shared<VanillaOption>(ext::make_shared<PlainVanillaPayoff>(Option::Call, strike),
                                                      ext::make_shared<EuropeanExercise>(kToday + 360)));
    std::cout << "\n  ],\n  \"strike_out_of_range\": {";
    priceOrError([&] {
        engine->precalculate(far);
        return 0.0;
    });
    std::cout << "},\n  \"no_accuracy\": {";
    priceOrError([&] {
        VarianceGammaEngine(ext::shared_ptr<VarianceGammaProcess>(), 0.0);
        return 0.0;
    });
    std::cout << "}\n}\n";
    return 0;
}
