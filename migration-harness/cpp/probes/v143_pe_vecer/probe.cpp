// migration-harness/cpp/probes/v143_pe_vecer/probe.cpp
//
// ContinuousArithmeticAsianVecerEngine: rates that are equal, almost equal and different, averages that start now,
// later and at maturity, and curves whose reference date lies before the evaluation date, from which the engine
// counts.
//
// Emits JSON on stdout; regenerate.py redirects it to references/v143/pe/vecer.json.

#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include <ql/exercise.hpp>
#include <ql/experimental/exoticoptions/continuousarithmeticasianvecerengine.hpp>
#include <ql/instruments/asianoption.hpp>
#include <ql/processes/blackscholesprocess.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/termstructures/volatility/equityfx/blackconstantvol.hpp>
#include <ql/termstructures/volatility/equityfx/blackvariancecurve.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/nullcalendar.hpp>
#include <ql/time/daycounters/actual360.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>

using namespace QuantLib;

namespace {

const Date kToday(15, January, 2026);

struct Market {
    std::string name;
    Rate r, q;
    Volatility vol;
    Integer age; // days between the reference date of the curves and the evaluation date
};

ext::shared_ptr<GeneralizedBlackScholesProcess> process(const Market& m) {
    const Date reference = kToday - m.age;
    return ext::make_shared<GeneralizedBlackScholesProcess>(
        Handle<Quote>(ext::make_shared<SimpleQuote>(100.0)),
        Handle<YieldTermStructure>(ext::make_shared<FlatForward>(reference, m.q, Actual365Fixed())),
        Handle<YieldTermStructure>(ext::make_shared<FlatForward>(reference, m.r, Actual360())),
        Handle<BlackVolTermStructure>(
            ext::make_shared<BlackConstantVol>(reference, NullCalendar(), m.vol, Actual365Fixed())));
}

Real price(const ext::shared_ptr<GeneralizedBlackScholesProcess>& process, Option::Type type, Real strike,
           Integer start, Integer length, Size timeSteps, Size assetSteps, Real zMin = -1.0, Real zMax = 1.0,
           Average::Type average = Average::Arithmetic, bool american = false) {
    const Date maturity = kToday + length;
    const ext::shared_ptr<Exercise> exercise =
        american ? ext::shared_ptr<Exercise>(ext::make_shared<AmericanExercise>(kToday, maturity))
                 : ext::shared_ptr<Exercise>(ext::make_shared<EuropeanExercise>(maturity));
    ContinuousAveragingAsianOption option(average, ext::make_shared<PlainVanillaPayoff>(type, strike), exercise);
    option.setPricingEngine(ext::make_shared<ContinuousArithmeticAsianVecerEngine>(
        process, Handle<Quote>(ext::make_shared<SimpleQuote>(0.0)), kToday + start, timeSteps, assetSteps, zMin,
        zMax));
    return option.NPV();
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

    const std::vector<Market> markets = {
        {"plain", 0.05, 0.02, 0.3, 0},
        {"no_carry", 0.0, 0.0, 0.2, 0},
        {"almost_no_carry", 0.03, 0.030005, 0.5, 0},
        {"negative_carry", 0.01, 0.08, 0.15, 0},
        {"old_curves", 0.05, 0.02, 0.3, 40},
    };

    std::cout << "{\n  \"markets\": {";
    for (const auto& m : markets)
        std::cout << (&m == &markets[0] ? "\n" : ",\n") << "    \"" << m.name << "\": [" << m.r << ", " << m.q << ", "
                  << m.vol << ", " << m.age << "]";
    std::cout << "\n  },\n  \"prices\": [";
    bool first = true;
    for (const auto& m : markets)
        for (const Integer start : {0, 100, 365})
            for (const Real strike : {80.0, 100.0, 125.0})
                for (const Option::Type type : {Option::Call, Option::Put}) {
                    std::cout << (first ? "\n" : ",\n") << "    {\"market\": \"" << m.name << "\", \"start\": " << start
                              << ", \"strike\": " << strike << ", \"type\": \"" << type
                              << "\", \"npv\": " << price(process(m), type, strike, start, 365, 25, 40) << "}";
                    first = false;
                }

    std::cout << "\n  ],\n  \"default_grid\": "
              << price(process(markets[0]), Option::Call, 100.0, 0, 365, 100, 100)
              << ",\n  \"other_bounds\": " << price(process(markets[0]), Option::Put, 95.0, 30, 365, 30, 55, -0.7, 1.3);

    const auto plain = process(markets[0]);
    std::cout << ",\n  \"errors\": {\n    \"none\": \"\"";
    error("geometric", [&] {
        price(plain, Option::Call, 100.0, 0, 365, 25, 40, -1.0, 1.0, Average::Geometric);
    });
    error("american", [&] {
        price(plain, Option::Call, 100.0, 0, 365, 25, 40, -1.0, 1.0, Average::Arithmetic, true);
    });
    error("seasoned", [&] { price(plain, Option::Call, 100.0, -1, 365, 25, 40); });
    error("strike_not_on_grid", [&] { price(plain, Option::Call, 100.0, 0, 365, 25, 40, 0.5, 1.0); });
    error("spot_not_on_grid", [&] { price(plain, Option::Call, 100.0, 0, 365, 25, 40, -0.01, 0.01); });
    error("short_volatility_curve", [&] {
        const auto curve = ext::make_shared<BlackVarianceCurve>(
            kToday, std::vector<Date>{kToday + 100, kToday + 200}, std::vector<Volatility>{0.2, 0.2},
            Actual365Fixed());
        price(ext::make_shared<GeneralizedBlackScholesProcess>(plain->stateVariable(), plain->dividendYield(),
                                                               plain->riskFreeRate(),
                                                               Handle<BlackVolTermStructure>(curve)),
              Option::Call, 100.0, 0, 365, 25, 40);
    });
    std::cout << "\n  }\n}\n";
    return 0;
}
