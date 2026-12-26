// migration-harness/cpp/probes/pricingengines/vanilla/american_edge_cases_probe.cpp
// American approximations where a formula degenerates: rates of zero and below, no volatility, deep in the money,
// and a perpetual exercise boundary at infinity.

#include <ql/version.hpp>
#include <ql/exercise.hpp>
#include <ql/instruments/vanillaoption.hpp>
#include <ql/pricingengines/vanilla/baroneadesiwhaleyengine.hpp>
#include <ql/pricingengines/vanilla/bjerksundstenslandengine.hpp>
#include <ql/pricingengines/vanilla/juquadraticengine.hpp>
#include <ql/pricingengines/vanilla/qdfpamericanengine.hpp>
#include <ql/pricingengines/vanilla/qdplusamericanengine.hpp>
#include <ql/processes/blackscholesprocess.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/volatility/equityfx/blackconstantvol.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/nullcalendar.hpp>
#include <ql/time/daycounters/actual360.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <any>
#include <functional>
#include <map>
#include <sstream>
#include "option_results.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {

const Date today(16, September, 2015);

using Process = ext::shared_ptr<GeneralizedBlackScholesProcess>;

const std::map<std::string, std::function<ext::shared_ptr<PricingEngine>(const Process&)>> engines = {
    {"baw", [](const Process& p) { return ext::make_shared<BaroneAdesiWhaleyApproximationEngine>(p); }},
    {"ju", [](const Process& p) { return ext::make_shared<JuQuadraticApproximationEngine>(p); }},
    {"bjerksund", [](const Process& p) { return ext::make_shared<BjerksundStenslandApproximationEngine>(p); }},
    {"qdplus", [](const Process& p) { return ext::make_shared<QdPlusAmericanEngine>(p); }},
    {"qdfp", [](const Process& p) { return ext::make_shared<QdFpAmericanEngine>(p); }},
};

void add(ReferenceWriter& out, const std::string& engine, Option::Type side, Real spot, Real strike, Rate q, Rate r,
         Volatility vol, Integer days, bool actual360 = false) {
    const DayCounter dc = actual360 ? DayCounter(Actual360()) : DayCounter(Actual365Fixed());
    const auto process = ext::make_shared<BlackScholesMertonProcess>(
        Handle<Quote>(ext::make_shared<SimpleQuote>(spot)),
        Handle<YieldTermStructure>(ext::make_shared<FlatForward>(today, q, dc)),
        Handle<YieldTermStructure>(ext::make_shared<FlatForward>(today, r, dc)),
        Handle<BlackVolTermStructure>(ext::make_shared<BlackConstantVol>(today, NullCalendar(), vol, dc)));
    VanillaOption option(ext::make_shared<PlainVanillaPayoff>(side, strike),
                         ext::make_shared<AmericanExercise>(today, today + days));
    option.setPricingEngine(engines.at(engine)(process));
    json expected;
    try {
        option.NPV();
        expected = optionResults(option);
        if (engine == "bjerksund") {
            // never written by the engine: what the accessors give is whatever was in memory
            for (const char* key : {"itm_cash_probability", "delta_forward", "elasticity"})
                expected.erase(key);
            expected["exercise_type"] = std::any_cast<std::string>(option.additionalResults().at("exerciseType"));
            expected["strike_gamma"] =
                optionResult([&] { return std::any_cast<Real>(option.additionalResults().at("strikeGamma")); });
        }
    } catch (const std::exception& e) {
        expected = {{"error", e.what()}};
    }
    std::ostringstream name;
    name << engine << "/" << side << "/s" << spot << "/k" << strike << "/q" << q << "/r" << r << "/v" << vol << "/d"
         << days << (actual360 ? "/360" : "");
    out.addCase(name.str(),
                {{"engine", engine}, {"side", int(side)}, {"spot", spot}, {"strike", strike}, {"q", q}, {"r", r},
                 {"vol", vol}, {"days", days}, {"actual360", actual360}},
                expected);
}

} // namespace

int main() {
    ReferenceWriter out("pricingengines/vanilla/american_edge_cases", QL_VERSION, "american_edge_cases_probe");
    Settings::instance().evaluationDate() = today;

    for (const std::string engine : {"baw", "ju"})
        for (Option::Type side : {Option::Call, Option::Put}) {
            for (Real spot : {70.0, 100.0, 130.0})
                for (Rate r : {0.0, 1e-10, -1e-10, -0.05})
                    for (Rate q : {0.0, 0.04, -0.02, -0.08})
                        add(out, engine, side, spot, 100.0, q, r, 0.30, 365);
            for (Real spot : {80.0, 100.0, 120.0})
                for (Volatility vol : {1e-2, 1e-3, 5e-4, 1e-5, 3e-8, 1e-8, 0.0})
                    for (const auto& [q, r] : std::vector<std::pair<Rate, Rate>>{{0.02, 0.05}, {0.05, 0.02}})
                        add(out, engine, side, spot, 100.0, q, r, vol, 180);
        }

    for (const std::string engine : {"ju", "qdplus", "qdfp"}) {
        add(out, engine, Option::Call, 100.0, 60.0, 0.02, 0.03, 0.10, 1096);
        add(out, engine, Option::Call, 100.0, 60.0, 0.04, 0.06, 0.10, 3653);
        add(out, engine, Option::Put, 100.0, 140.0, 0.04, 0.03, 0.03, 3653);
        add(out, engine, Option::Call, 100.0, 60.0, 0.06, -0.10, 0.40, 3653);
        add(out, engine, Option::Call, 100.0, 80.0, 0.06, -0.05, 0.20, 3653);
        add(out, engine, Option::Put, 100.0, 140.0, 0.0, 0.06, 0.20, 3653);
    }

    // beta is one without dividends and with -vol^2/2 <= r < 0; by symmetry for a put with rates and dividends swapped
    for (Real spot : {60.0, 80.0, 100.0, 120.0, 200.0}) {
        for (Rate small : {0.0, 1e-14, 1e-11, 1e-10, 1e-9, 1e-8, 1e-6, 1e-4})
            for (Rate negative : {-0.005, -0.015}) {
                add(out, "bjerksund", Option::Call, spot, 100.0, small, negative, 0.20, 1827);
                add(out, "bjerksund", Option::Put, spot, 100.0, negative, small, 0.20, 1827);
            }
        for (Integer days : {30, 365, 1827}) {
            add(out, "bjerksund", Option::Call, spot, 100.0, 0.0, -0.02, 0.20, days, true);
            add(out, "bjerksund", Option::Put, spot, 100.0, -0.02, 0.0, 0.20, days, true);
        }
    }
    out.write();
    return 0;
}
