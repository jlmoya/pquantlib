// migration-harness/cpp/probes/java/pricingengines/asian/turnbull_wakeman_probe.cpp
// TurnbullWakemanAsianEngine when the first fixing is at the reference date: its volatility is 0/0, the price is not.

#include "../../common.hpp"
#include <ql/exercise.hpp>
#include <ql/instruments/asianoption.hpp>
#include <ql/pricingengines/asian/turnbullwakemanasianengine.hpp>
#include <ql/processes/blackscholesprocess.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/volatility/equityfx/blackconstantvol.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/nullcalendar.hpp>
#include <ql/time/daycounters/actual360.hpp>
#include <ql/version.hpp>

using namespace QuantLib;
using jqml_harness::json;

int main() {
    jqml_harness::ReferenceWriter out("pricingengines/asian/turnbull/wakeman", QL_VERSION, "turnbull_wakeman_probe");
    const Date today(16, September, 2015);
    Settings::instance().evaluationDate() = today;
    const DayCounter dc = Actual360();
    const auto process = ext::make_shared<BlackScholesMertonProcess>(
        Handle<Quote>(ext::make_shared<SimpleQuote>(90.0)),
        Handle<YieldTermStructure>(ext::make_shared<FlatForward>(today, 0.06, dc)),
        Handle<YieldTermStructure>(ext::make_shared<FlatForward>(today, 0.025, dc)),
        Handle<BlackVolTermStructure>(ext::make_shared<BlackConstantVol>(today, NullCalendar(), 0.13, dc)));

    const std::vector<int> days{0, 30, 91, 330};
    std::vector<Date> dates;
    for (int d : days)
        dates.push_back(today + d);
    for (Size past : {Size(0), Size(2)}) {
        for (auto type : {Option::Call, Option::Put}) {
            const Real sum = 88.0 * Real(past);
            DiscreteAveragingAsianOption option(Average::Arithmetic, sum, past, dates,
                                                ext::make_shared<PlainVanillaPayoff>(type, 87.0),
                                                ext::make_shared<EuropeanExercise>(dates.back()));
            option.setPricingEngine(ext::make_shared<TurnbullWakemanAsianEngine>(process));
            const Real npv = option.NPV();
            const auto vols = option.result<std::vector<Real>>("spotVols");
            out.addCase(std::string(type == Option::Call ? "call" : "put") + "_" + std::to_string(past) + "_past",
                        {{"days", days}, {"past", past}, {"sum", sum}},
                        {{"npv", npv},
                         {"delta", option.delta()},
                         {"gamma", option.gamma()},
                         {"sigma", option.result<Real>("sigma")},
                         {"first_vol_is_nan", std::isnan(vols[0])},
                         {"other_vols", std::vector<Real>(vols.begin() + 1, vols.end())}});
        }
    }
    out.write();
    return 0;
}
