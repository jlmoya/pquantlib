// migration-harness/cpp/probes/java/pricingengines/vanilla/fd_quanto_greeks_probe.cpp
// Value and greeks of quanto options by finite differences. testPDEOptionValues of the C++ suite compares delta
// where it means gamma and theta, so nothing checks these two there.

#include "../../common.hpp"
#include <ql/exercise.hpp>
#include <ql/instruments/vanillaoption.hpp>
#include <ql/methods/finitedifferences/utilities/fdmquantohelper.hpp>
#include <ql/pricingengines/vanilla/fdblackscholesvanillaengine.hpp>
#include <ql/processes/blackscholesprocess.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/termstructures/volatility/equityfx/blackconstantvol.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/nullcalendar.hpp>
#include <ql/time/daycounters/actual360.hpp>
#include <ql/version.hpp>

using namespace QuantLib;
using jqml_harness::json;

int main() {
    jqml_harness::ReferenceWriter out("pricingengines/vanilla/fd/quanto/greeks", QL_VERSION, "fd_quanto_greeks_probe");
    const Date today(21, April, 2019);
    Settings::instance().evaluationDate() = today;
    const DayCounter dc = Actual360();
    struct Case { Option::Type type; Real strike, s, q, r, t, v, fxr, fxv, corr; };
    const Case cases[] = {
        {Option::Call, 105.0, 100.0, 0.04, 0.08, 0.5, 0.2, 0.05, 0.10, 0.3},
        {Option::Call, 100.0, 100.0, 0.16, 0.08, 0.25, 0.15, 0.05, 0.20, -0.3},
        {Option::Put, 105.0, 100.0, 0.04, 0.08, 0.5, 0.2, 0.05, 0.10, 0.3},
        {Option::Call, 0.0, 100.0, 0.04, 0.08, 0.3, 0.3, 0.05, 0.10, 0.75},
    };
    const auto flat = [&](Rate r) { return Handle<YieldTermStructure>(ext::make_shared<FlatForward>(today, r, dc)); };
    const auto flatVol = [&](Volatility v) { return ext::make_shared<BlackConstantVol>(today, NullCalendar(), v, dc); };
    for (const auto& c : cases) {
        const auto rTS = flat(c.r);
        const auto process = ext::make_shared<BlackScholesMertonProcess>(
            Handle<Quote>(ext::make_shared<SimpleQuote>(c.s)), flat(c.q), rTS, Handle<BlackVolTermStructure>(flatVol(c.v)));
        const auto helper = ext::make_shared<FdmQuantoHelper>(rTS.currentLink(), flat(c.fxr).currentLink(), flatVol(c.fxv), c.corr, 1.0);
        VanillaOption option(ext::make_shared<PlainVanillaPayoff>(c.type, c.strike),
                             ext::make_shared<EuropeanExercise>(today + Integer(std::lround(c.t * 360))));
        option.setPricingEngine(ext::make_shared<FdBlackScholesVanillaEngine>(process, helper, Size(c.t * 200), 500, 1));
        out.addCase((c.type == Option::Call ? "call " : "put ") + std::to_string(c.strike),
                    {{"call", c.type == Option::Call}, {"strike", c.strike}, {"spot", c.s}, {"q", c.q}, {"r", c.r},
                     {"days", std::lround(c.t * 360)}, {"steps", Size(c.t * 200)}, {"vol", c.v}, {"fx_rate", c.fxr},
                     {"fx_vol", c.fxv}, {"correlation", c.corr}},
                    {{"npv", option.NPV()}, {"delta", option.delta()}, {"gamma", option.gamma()}, {"theta", option.theta()}});
    }
    out.write();
    return 0;
}
