// migration-harness/cpp/probes/pricingengines/barrier/barrier_levels_probe.cpp
// Barrier options whose barrier or rebate makes no sense: C++ takes them as they are.

#include <ql/version.hpp>
#include <ql/exercise.hpp>
#include <ql/instruments/barrieroption.hpp>
#include <ql/pricingengines/barrier/analyticbarrierengine.hpp>
#include <ql/processes/blackscholesprocess.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/volatility/equityfx/blackconstantvol.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

int main() {
    ReferenceWriter out("pricingengines/barrier/barrier_levels", QL_VERSION, "barrier_levels_probe");
    const Date today(16, September, 2015);
    Settings::instance().evaluationDate() = today;
    const DayCounter dc = Actual365Fixed();
    const auto process = ext::make_shared<BlackScholesMertonProcess>(
        Handle<Quote>(ext::make_shared<SimpleQuote>(100.0)),
        Handle<YieldTermStructure>(ext::make_shared<FlatForward>(today, 0.02, dc)),
        Handle<YieldTermStructure>(ext::make_shared<FlatForward>(today, 0.05, dc)),
        Handle<BlackVolTermStructure>(ext::make_shared<BlackConstantVol>(today, TARGET(), 0.25, dc)));
    const auto exercise = ext::make_shared<EuropeanExercise>(today + 365);
    for (Barrier::Type type : {Barrier::DownIn, Barrier::UpIn, Barrier::DownOut, Barrier::UpOut})
        for (Option::Type side : {Option::Call, Option::Put})
            for (Real barrier : {0.0, -90.0, 90.0, 110.0})
                for (Real rebate : {-3.0, 0.0, 3.0}) {
                    BarrierOption option(type, barrier, rebate,
                                         ext::make_shared<PlainVanillaPayoff>(side, 105.0), exercise);
                    option.setPricingEngine(ext::make_shared<AnalyticBarrierEngine>(process));
                    json result;
                    try {
                        result = option.NPV();
                    } catch (const std::exception& e) {
                        result = e.what();
                    }
                    std::ostringstream name;
                    name << type << " " << side << " " << barrier << " " << rebate;
                    out.addCase(name.str(),
                                {{"type", int(type)}, {"side", int(side)}, {"barrier", barrier}, {"rebate", rebate}},
                                result);
                }
    out.write();
    return 0;
}
