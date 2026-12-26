// American exchange options with curves that do not start on the evaluation date: the engine measures its rates from
// the start of the curves and prices from the evaluation date.

#include <ql/exercise.hpp>
#include <ql/instruments/margrabeoption.hpp>
#include <ql/pricingengines/exotic/analyticamericanmargrabeengine.hpp>
#include <ql/processes/blackscholesprocess.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/volatility/equityfx/blackconstantvol.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/nullcalendar.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <ql/version.hpp>
#include "common.hpp"

using namespace QuantLib;
using json = nlohmann::json;

namespace {
    const Date start(15, May, 2024);

    ext::shared_ptr<GeneralizedBlackScholesProcess> process(Real spot, Rate dividend, Volatility volatility) {
        const DayCounter dc = Actual365Fixed();
        return ext::make_shared<BlackScholesMertonProcess>(
            Handle<Quote>(ext::make_shared<SimpleQuote>(spot)),
            Handle<YieldTermStructure>(ext::make_shared<FlatForward>(start, dividend, dc)),
            Handle<YieldTermStructure>(ext::make_shared<FlatForward>(start, 0.05, dc)),
            Handle<BlackVolTermStructure>(ext::make_shared<BlackConstantVol>(start, NullCalendar(), volatility, dc)));
    }
}

int main() {
    jqml_harness::ReferenceWriter out("pricingengines/exotic/american/margrabe", QL_VERSION, "american_margrabe_probe");
    const Date expiry = start + 200;
    int n = 0;
    for (const Integer days : {-45, 0, 45, 150}) {
        Settings::instance().evaluationDate() = start + days;
        for (const Real spot1 : {80.0, 100.0, 125.0}) {
            for (const auto& [dividend1, dividend2] : {std::pair(0.06, 0.02), std::pair(0.02, 0.06), std::pair(0.0, 0.04)}) {
                MargrabeOption option(2, 2, ext::make_shared<AmericanExercise>(start - 45, expiry));
                option.setPricingEngine(ext::make_shared<AnalyticAmericanMargrabeEngine>(
                    process(spot1, dividend1, 0.25), process(100.0, dividend2, 0.35), 0.3));
                out.addCase(std::to_string(days) + " days, " + std::to_string(n++ % 9),
                            json{{"days", days}, {"spot", spot1}, {"dividends", {dividend1, dividend2}}}, option.NPV());
            }
        }
    }
    out.write();
    return 0;
}
