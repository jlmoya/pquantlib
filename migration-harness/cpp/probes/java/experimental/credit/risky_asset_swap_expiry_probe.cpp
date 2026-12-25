// migration-harness/cpp/probes/java/experimental/credit/risky_asset_swap_expiry_probe.cpp
// The life of a risky asset swap ends on the reference date of its discount curve, not on the evaluation date.

#include <ql/version.hpp>
#include <ql/experimental/credit/riskyassetswap.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/credit/flathazardrate.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/daycounters/actual360.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <ql/time/daycounters/thirty360.hpp>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

int main() {
    ReferenceWriter out("experimental/credit", QL_VERSION, "risky_asset_swap_expiry_probe");
    const Date today(16, September, 2015), end(16, September, 2016);
    Settings::instance().evaluationDate() = today;
    const Schedule fixedLeg({today, end});
    for (Integer days : {-400, -1, 0, 1, 365, 366, 367, 400}) {
        const Date reference = today + days;
        const Handle<YieldTermStructure> discount(ext::make_shared<FlatForward>(reference, 0.03, Actual365Fixed()));
        const Handle<DefaultProbabilityTermStructure> probability(ext::make_shared<FlatHazardRate>(reference, 0.02, Actual360()));
        for (bool expiredToday : {false, true}) {
            Settings::instance().evaluationDate() = expiredToday ? end + 1 : today;
            const RiskyAssetSwap swap(true, 100.0, fixedLeg, fixedLeg, Thirty360(Thirty360::BondBasis), Actual360(), 0.01, 0.4, discount, probability, 0.05);
            const Instrument& instrument = swap;
            out.addCase("reference date after " + std::to_string(days) + " days, " + (expiredToday ? "evaluated late" : "evaluated today"), {{"days", days}, {"late", expiredToday}},
                        instrument.isExpired());
        }
    }
    out.write();
    return 0;
}
