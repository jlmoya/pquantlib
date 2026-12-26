// migration-harness/cpp/probes/experimental/credit/risky_asset_swap_probe.cpp
// RiskyAssetSwap over its whole life and when the fixed leg ends on the reference date, with and without events on
// the reference date.

#include "../../common.hpp"
#include <ql/experimental/credit/riskyassetswap.hpp>
#include <ql/pricingengines/swap/discountingswapengine.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/credit/flathazardrate.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/daycounters/actual360.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <ql/time/daycounters/thirty360.hpp>
#include <ql/version.hpp>

using namespace QuantLib;

int main() {
    jqml_harness::ReferenceWriter out("experimental/credit/risky_asset_swap", QL_VERSION, "risky_asset_swap_probe");
    const Date today(16, September, 2015);
    Settings::instance().evaluationDate() = today;
    const Handle<YieldTermStructure> discount(ext::make_shared<FlatForward>(today, 0.03, Actual365Fixed()));
    const Handle<DefaultProbabilityTermStructure> probability(
        ext::make_shared<FlatHazardRate>(today, 0.02, Actual360()));
    const Date end(18, September, 2017);
    const Schedule wholeLife(today, end, Period(Annual), TARGET(), Following, Following, DateGeneration::Forward, false);
    const Schedule lastDay(std::vector<Date>{today, today});
    const Schedule floatLeg(today, end, Period(Semiannual), TARGET(), Following, Following, DateGeneration::Forward,
                            false);
    for (const bool include : {false, true}) {
        Settings::instance().includeReferenceDateEvents() = include;
        for (const auto& fixedLeg : {wholeLife, lastDay}) {
            RiskyAssetSwap swap(true, 100.0, fixedLeg, floatLeg, Thirty360(Thirty360::BondBasis), Actual360(), 0.01,
                                0.4, discount, probability, 0.05);
            const Instrument& instrument = swap;
            jqml_harness::json expected = {{"expired", instrument.isExpired()}, {"npv", swap.NPV()}};
            // an expired swap has not calculated what the fair spread needs, C++ reads uninitialized memory
            if (!instrument.isExpired())
                expected["fairSpread"] = swap.fairSpread();
            swap.setPricingEngine(ext::make_shared<DiscountingSwapEngine>(discount));
            expected["withEngine"] = swap.NPV();
            out.addCase(std::string(fixedLeg.dates().back() == end ? "whole life" : "last day") +
                            (include ? ", with reference date events" : ""),
                        {{"end", fixedLeg.dates().back().serialNumber()}, {"include", include}},
                        expected);
        }
    }
    out.write();
    return 0;
}
