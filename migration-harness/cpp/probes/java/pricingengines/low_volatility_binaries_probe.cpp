// migration-harness/cpp/probes/pricingengines/low_volatility_binaries_probe.cpp
// American binaries at small volatilities, where a power overflows and the probability that it multiplies underflows.

#include <ql/version.hpp>
#include <ql/exercise.hpp>
#include <ql/instruments/barrieroption.hpp>
#include <ql/pricingengines/barrier/analyticbinarybarrierengine.hpp>
#include <ql/pricingengines/vanilla/analyticdigitalamericanengine.hpp>
#include <ql/processes/blackscholesprocess.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/volatility/equityfx/blackconstantvol.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/nullcalendar.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <sstream>
#include "vanilla/option_results.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {

const Date today(16, September, 2015);

ext::shared_ptr<GeneralizedBlackScholesProcess> market(Rate q, Rate r, Volatility v) {
    const DayCounter dc = Actual365Fixed();
    return ext::make_shared<BlackScholesMertonProcess>(
        Handle<Quote>(ext::make_shared<SimpleQuote>(100.0)),
        Handle<YieldTermStructure>(ext::make_shared<FlatForward>(today, q, dc)),
        Handle<YieldTermStructure>(ext::make_shared<FlatForward>(today, r, dc)),
        Handle<BlackVolTermStructure>(ext::make_shared<BlackConstantVol>(today, NullCalendar(), v, dc)));
}

ext::shared_ptr<StrikedTypePayoff> binary(Option::Type type, Real strike, bool cash) {
    if (cash)
        return ext::make_shared<CashOrNothingPayoff>(type, strike, 10.0);
    return ext::make_shared<AssetOrNothingPayoff>(type, strike);
}

} // namespace

int main() {
    ReferenceWriter out("pricingengines/low_volatility_binaries", QL_VERSION, "low_volatility_binaries_probe");
    Settings::instance().evaluationDate() = today;
    const std::vector<std::pair<Rate, Rate>> rates = {{0.03, -0.02}, {0.0, 0.03}, {0.0, -0.02}, {0.03, 0.08}};
    const std::vector<Volatility> vols = {0.0001, 0.001, 0.003, 0.01, 0.03};

    for (const auto& [q, r] : rates)
        for (Volatility v : vols)
            for (bool cash : {true, false})
                for (Option::Type side : {Option::Call, Option::Put})
                    for (Real level : {95.0, 99.0, 103.0, 105.0}) {
                        std::ostringstream name;
                        name << "digital/" << (cash ? "cash/" : "asset/") << side << "/" << level << "/q" << q << "/r"
                             << r << "/v" << v;
                        VanillaOption option(binary(side, level, cash),
                                             ext::make_shared<AmericanExercise>(today, today + 365));
                        option.setPricingEngine(ext::make_shared<AnalyticDigitalAmericanEngine>(market(q, r, v)));
                        out.addCase(name.str(),
                                    {{"q", q}, {"r", r}, {"vol", v}, {"cash", cash}, {"side", int(side)},
                                     {"strike", level}},
                                    optionResults(option));
                    }

    for (const auto& [q, r] : rates)
        for (Volatility v : vols)
            for (bool cash : {true, false})
                for (Barrier::Type type : {Barrier::DownIn, Barrier::UpIn, Barrier::DownOut, Barrier::UpOut})
                    for (Option::Type side : {Option::Call, Option::Put})
                        for (Real strike : {88.0, 95.0, 100.0, 105.0, 112.0}) {
                            const Real barrier = type == Barrier::DownIn || type == Barrier::DownOut ? 90.0 : 110.0;
                            std::ostringstream name;
                            name << "barrier/" << type << "/" << (cash ? "cash/" : "asset/") << side << "/" << strike
                                 << "/q" << q << "/r" << r << "/v" << v;
                            BarrierOption option(type, barrier, 0.0, binary(side, strike, cash),
                                                 ext::make_shared<AmericanExercise>(today, today + 365, true));
                            option.setPricingEngine(ext::make_shared<AnalyticBinaryBarrierEngine>(market(q, r, v)));
                            out.addCase(name.str(),
                                        {{"q", q}, {"r", r}, {"vol", v}, {"cash", cash}, {"side", int(side)},
                                         {"strike", strike}, {"type", int(type)}, {"barrier", barrier}},
                                        {{"npv", optionResult([&] { return option.NPV(); })}});
                        }
    out.write();
    return 0;
}
