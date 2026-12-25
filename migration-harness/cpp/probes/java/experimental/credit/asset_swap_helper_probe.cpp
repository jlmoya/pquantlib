// migration-harness/cpp/probes/experimental/credit/asset_swap_helper_probe.cpp
//
// Dates and implied quotes of AssetSwapHelper, also after the evaluation date moved.

#include <ql/version.hpp>
#include "../../common.hpp"

#include <ql/experimental/credit/riskyassetswap.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/credit/flathazardrate.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/daycounters/actual360.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>

#include <string>

using namespace jqml_harness;
using namespace QuantLib;

int main() {
    ReferenceWriter out("experimental/credit/asset_swap_helper", QL_VERSION, "asset_swap_helper_probe");

    for (Integer years : {1, 2, 5}) {
        for (Real hazard : {0.0, 0.02, 0.3}) {
            for (Real recovery : {0.0, 0.4}) {
                Settings::instance().evaluationDate() = Date(15, January, 2026);
                RelinkableHandle<YieldTermStructure> discounts(
                    ext::make_shared<FlatForward>(0, TARGET(), 0.04, Actual365Fixed()));
                AssetSwapHelper helper(Handle<Quote>(ext::make_shared<SimpleQuote>(0.005)), years * Years, 2, TARGET(),
                                       6 * Months, ModifiedFollowing, Actual360(), 3 * Months, ModifiedFollowing,
                                       Actual360(), recovery, discounts);
                auto defaults = ext::make_shared<FlatHazardRate>(0, TARGET(), hazard, Actual365Fixed());
                helper.setTermStructure(defaults.get());
                json expected{{"earliest", helper.earliestDate().serialNumber()},
                              {"latest", helper.latestDate().serialNumber()},
                              {"quote", helper.impliedQuote()}};
                Settings::instance().evaluationDate() = Date(27, February, 2026);
                expected["laterEarliest"] = helper.earliestDate().serialNumber();
                expected["laterLatest"] = helper.latestDate().serialNumber();
                expected["laterQuote"] = helper.impliedQuote();
                out.addCase(std::to_string(years) + "Y_" + std::to_string(hazard) + "_" + std::to_string(recovery),
                            json{{"years", years}, {"hazard", hazard}, {"recovery", recovery}}, expected);
            }
        }
    }
    out.write();
    return 0;
}
