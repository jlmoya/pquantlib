// migration-harness/cpp/probes/pricingengines/vanilla/analytic_dividend_european_probe.cpp
// Reference values for AnalyticDividendEuropeanEngine: value and Greeks, with dividends before, on and after the
// settlement date and on the exercise date, and with a dividend yield.

#include <ql/version.hpp>
#include <ql/exercise.hpp>
#include <ql/instruments/dividendschedule.hpp>
#include <ql/instruments/vanillaoption.hpp>
#include <ql/pricingengines/vanilla/analyticdividendeuropeanengine.hpp>
#include <ql/processes/blackscholesprocess.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/volatility/equityfx/blackconstantvol.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/nullcalendar.hpp>
#include <ql/time/daycounters/actual360.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <string>
#include <utility>
#include <vector>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

int main() {
    ReferenceWriter out("pricingengines/vanilla/analytic_dividend_european", QL_VERSION,
                        "analytic_dividend_european_probe");
    const Date today(15, June, 2026);
    Settings::instance().evaluationDate() = today;
    const Date expiry(15, December, 2027);

    // days after today; the exercise date is 548 days after today
    const std::vector<std::pair<std::string, std::vector<int>>> schedules = {
        {"none", {}},
        {"inside", {90, 270, 450}},
        {"past", {-30, 90}},
        {"today", {0, 200}},
        {"expiry", {100, 548}},
    };

    for (const auto& schedule : schedules) {
        std::vector<Date> dates;
        std::vector<Real> amounts;
        for (int d : schedule.second) {
            dates.push_back(today + d);
            amounts.push_back(5.0);
        }
        for (auto type : {Option::Call, Option::Put})
            for (Real strike : {80.0, 100.0, 120.0})
                for (Rate q : {0.0, 0.03})
                    for (Rate r : {0.01, 0.06})
                        for (Volatility v : {0.10, 0.35}) {
                            // three day counters, so that a mixed-up time shows
                            auto process = ext::make_shared<BlackScholesMertonProcess>(
                                Handle<Quote>(ext::make_shared<SimpleQuote>(100.0)),
                                Handle<YieldTermStructure>(
                                    ext::make_shared<FlatForward>(today, q, Actual360())),
                                Handle<YieldTermStructure>(
                                    ext::make_shared<FlatForward>(today, r, Actual360())),
                                Handle<BlackVolTermStructure>(ext::make_shared<BlackConstantVol>(
                                    today, NullCalendar(), v, Actual365Fixed())));
                            VanillaOption option(ext::make_shared<PlainVanillaPayoff>(type, strike),
                                                 ext::make_shared<EuropeanExercise>(expiry));
                            option.setPricingEngine(ext::make_shared<AnalyticDividendEuropeanEngine>(
                                process, DividendVector(dates, amounts)));
                            const std::string name = schedule.first + (type == Option::Call ? "/call" : "/put") +
                                                     "/k" + std::to_string(int(strike)) + "/q" +
                                                     std::to_string(int(q * 100)) + "/r" +
                                                     std::to_string(int(r * 100)) + "/v" +
                                                     std::to_string(int(v * 100 + 0.5));
                            out.addCase(name,
                                        json{{"dividend_days", schedule.second},
                                             {"call", type == Option::Call},
                                             {"strike", strike},
                                             {"q", q},
                                             {"r", r},
                                             {"vol", v}},
                                        json{{"npv", option.NPV()},
                                             {"delta", option.delta()},
                                             {"gamma", option.gamma()},
                                             {"theta", option.theta()},
                                             {"rho", option.rho()},
                                             {"vega", option.vega()}});
                        }
    }
    out.write();
    return 0;
}
