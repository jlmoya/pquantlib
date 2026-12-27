// QuantLib v1.44.1 defaultprobabilitycurves.cpp:154-225. On the twentieth the test
// and the helper roll to different maturities (defaultprobabilityhelpers.cpp:92-93).
#include "../../common.hpp"
#include <ql/instruments/creditdefaultswap.hpp>
#include <ql/math/interpolations/backwardflatinterpolation.hpp>
#include <ql/math/interpolations/linearinterpolation.hpp>
#include <ql/math/interpolations/loginterpolation.hpp>
#include <ql/pricingengines/credit/midpointcdsengine.hpp>
#include <ql/termstructures/credit/defaultprobabilityhelpers.hpp>
#include <ql/termstructures/credit/piecewisedefaultcurve.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/daycounters/actual360.hpp>
#include <ql/time/daycounters/thirty360.hpp>
#include <ql/version.hpp>

using namespace QuantLib;
using namespace jqml_harness;

template <class T, class I>
json spreads(const Date& today) {
    const TARGET calendar;
    const Thirty360 dc(Thirty360::BondBasis);
    const auto rule = DateGeneration::TwentiethIMM;
    const Handle<YieldTermStructure> discount(ext::make_shared<FlatForward>(today, 0.06, Actual360()));
    const std::vector<Real> quotes = {0.005, 0.006, 0.007, 0.009};
    const std::vector<Integer> years = {1, 2, 3, 5};
    std::vector<ext::shared_ptr<DefaultProbabilityHelper>> helpers;
    for (Size i = 0; i < years.size(); ++i)
        helpers.push_back(ext::make_shared<SpreadCdsHelper>(quotes[i], years[i] * Years, 1, calendar,
                                                           Quarterly, Following, rule, dc, 0.4, discount));
    const Handle<DefaultProbabilityTermStructure> curve(
        ext::make_shared<PiecewiseDefaultCurve<T, I>>(today, helpers, dc));
    SavedSettings restore;
    Settings::instance().includeTodaysCashFlows() = true;
    const Date protection = today + 1;
    const Date start = calendar.adjust(protection, Following);
    json result = json::array();
    for (Size i = 0; i < years.size(); ++i) {
        const auto fair = [&](Date anchor) {
            Schedule schedule(start, anchor + years[i] * Years, Period(Quarterly), calendar, Following,
                              Unadjusted, rule, false);
            CreditDefaultSwap cds(Protection::Buyer, 1.0, quotes[i], schedule, Following, dc, true, true, protection);
            cds.setPricingEngine(ext::make_shared<MidPointCdsEngine>(curve, 0.4, discount));
            return cds.fairSpread();
        };
        result.push_back(fair(today));
        result.push_back(fair(protection));
    }
    return result;
}

int main() {
    ReferenceWriter out("termstructures/credit/cds_roll_dates", QL_VERSION, "cds_roll_dates_probe");
    for (Year y : {2026, 2027}) {
        for (Month m : {March, June, September, December}) {
            for (Day d : {19, 20, 21}) {
                const Date today(d, m, y);
                Settings::instance().evaluationDate() = today;
                json expected;
                expected["flatHazard"] = spreads<HazardRate, BackwardFlat>(today);
                expected["flatDensity"] = spreads<DefaultDensity, BackwardFlat>(today);
                expected["linearDensity"] = spreads<DefaultDensity, Linear>(today);
                expected["logLinearSurvival"] = spreads<SurvivalProbability, LogLinear>(today);
                out.addCase(std::to_string(today.serialNumber()),
                            json{{"evaluationDate", today.serialNumber()},
                                 {"anchors", {"evaluationDate", "protectionStart"}}, {"years", {1, 2, 3, 5}}},
                            expected);
            }
        }
    }
    out.write();
}
