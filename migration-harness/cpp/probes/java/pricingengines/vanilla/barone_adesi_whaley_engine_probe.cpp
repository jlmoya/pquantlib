// migration-harness/cpp/probes/pricingengines/vanilla/barone_adesi_whaley_engine_probe.cpp
// Every result of BaroneAdesiWhaleyApproximationEngine on a grid, with a risk-free rate of zero and close to zero.

#include <ql/version.hpp>
#include <ql/exercise.hpp>
#include <ql/pricingengines/vanilla/baroneadesiwhaleyengine.hpp>
#include <ql/processes/blackscholesprocess.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/volatility/equityfx/blackconstantvol.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/nullcalendar.hpp>
#include <ql/time/daycounters/actual360.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <ql/time/daycounters/actualactual.hpp>
#include <sstream>
#include <string>
#include "option_results.hpp"

using namespace QuantLib;
using namespace jqml_harness;

int main() {
    ReferenceWriter out("pricingengines/vanilla/barone_adesi_whaley_engine", QL_VERSION,
                        "barone_adesi_whaley_engine_probe");
    const Date today(15, June, 2026);
    Settings::instance().evaluationDate() = today;

    for (auto type : {Option::Call, Option::Put})
        for (int days : {36, 730})
            for (Real spot : {60.0, 90.0, 100.0, 115.0, 180.0})
                for (Rate q : {0.0, 0.05})
                    // within 1000 epsilons of a discount factor of one, then further away from it
                    for (Rate r : {-0.01, 0.0, 1.0e-14, 1.0e-6, 0.03, 0.10})
                        for (Volatility v : {0.0, 0.15, 0.40}) {
                            if (v == 0.0 && (days != 730 || spot != 115.0))
                                continue;
                            // three day counters, so that a mixed-up time shows
                            auto process = ext::make_shared<BlackScholesMertonProcess>(
                                Handle<Quote>(ext::make_shared<SimpleQuote>(spot)),
                                Handle<YieldTermStructure>(ext::make_shared<FlatForward>(
                                    today, q, ActualActual(ActualActual::ISDA))),
                                Handle<YieldTermStructure>(ext::make_shared<FlatForward>(today, r, Actual360())),
                                Handle<BlackVolTermStructure>(ext::make_shared<BlackConstantVol>(
                                    today, NullCalendar(), v, Actual365Fixed())));
                            VanillaOption option(ext::make_shared<PlainVanillaPayoff>(type, 100.0),
                                                 ext::make_shared<AmericanExercise>(today, today + days));
                            option.setPricingEngine(
                                ext::make_shared<BaroneAdesiWhaleyApproximationEngine>(process));
                            std::ostringstream name;
                            name << (type == Option::Call ? "call" : "put") << "/d" << days << "/s" << spot << "/q" << q
                                 << "/r" << r << "/v" << v;
                            out.addCase(name.str(),
                                        json{{"call", type == Option::Call},
                                             {"days", days},
                                             {"spot", spot},
                                             {"q", q},
                                             {"r", r},
                                             {"vol", v}},
                                        optionResults(option));
                        }
    out.write();
    return 0;
}
