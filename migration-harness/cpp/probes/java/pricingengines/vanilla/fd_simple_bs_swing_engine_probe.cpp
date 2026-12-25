// Reference values for FdSimpleBSSwingEngine: swing options with several numbers of exercise rights.

#include <ql/version.hpp>
#include <ql/instruments/vanillaswingoption.hpp>
#include <ql/pricingengines/vanilla/fdsimplebsswingengine.hpp>
#include <ql/processes/blackscholesprocess.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/volatility/equityfx/blackconstantvol.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/nullcalendar.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include "common.hpp"

using namespace QuantLib;
using jqml_harness::ReferenceWriter;
using json = nlohmann::json;

int main() {
    ReferenceWriter out("pricingengines/vanilla/fd_simple_bs_swing_engine", QL_VERSION, "fd_simple_bs_swing_engine_probe");

    const Date today(15, January, 2026);
    Settings::instance().evaluationDate() = today;
    const DayCounter dc = Actual365Fixed();

    const auto process = ext::make_shared<BlackScholesMertonProcess>(
        Handle<Quote>(ext::make_shared<SimpleQuote>(30.0)),
        Handle<YieldTermStructure>(ext::make_shared<FlatForward>(today, 0.02, dc)),
        Handle<YieldTermStructure>(ext::make_shared<FlatForward>(today, 0.14, dc)),
        Handle<BlackVolTermStructure>(ext::make_shared<BlackConstantVol>(today, NullCalendar(), 0.4, dc)));

    std::vector<Date> dates;
    for (Integer i = 1; i <= 6; ++i)
        dates.push_back(today + 30 * i);
    const auto exercise = ext::make_shared<SwingExercise>(dates);

    for (Option::Type type : {Option::Call, Option::Put}) {
        for (Real strike : {25.0, 30.0, 36.0}) {
            for (const auto& [minRights, maxRights] : std::vector<std::pair<Size, Size>>{{0, 1}, {0, 3}, {2, 4}, {6, 6}}) {
                VanillaSwingOption option(ext::make_shared<PlainVanillaPayoff>(type, strike), exercise, minRights, maxRights);
                option.setPricingEngine(ext::make_shared<FdSimpleBSSwingEngine>(process, 50, 60));
                out.addCase((type == Option::Call ? "call/" : "put/") + std::to_string((int)strike) + "/" + std::to_string(minRights) + "-" + std::to_string(maxRights),
                            json{{"call", type == Option::Call}, {"strike", strike}, {"min_rights", minRights}, {"max_rights", maxRights}},
                            json{{"npv", option.NPV()}, {"delta", option.delta()}, {"gamma", option.gamma()}, {"theta", option.theta()}});
            }
        }
    }

    out.write();
    return 0;
}
