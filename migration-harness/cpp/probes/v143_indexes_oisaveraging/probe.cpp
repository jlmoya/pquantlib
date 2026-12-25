// migration-harness/cpp/probes/v143_indexes_oisaveraging/probe.cpp
//
// OvernightIndexedSwapIndex hands its averaging method and its telescopic flag
// to the underlying swap (swapindex.cpp:201-218). The fixing depends on neither:
// SwapIndex::forecastFixing calls its own, not virtual, underlyingSwap, which is
// a vanilla swap on the overnight index.
//
// Emits JSON on stdout; stored as references/v143/indexes/oisaveraging.json.

#include <iomanip>
#include <iostream>

#include <ql/currencies/america.hpp>
#include <ql/cashflows/overnightindexedcoupon.hpp>
#include <ql/indexes/ibor/sofr.hpp>
#include <ql/indexes/swapindex.hpp>
#include <ql/instruments/overnightindexedswap.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>

using namespace QuantLib;

int main() {
    const Date today(15, June, 2026);
    Settings::instance().evaluationDate() = today;
    auto sofr = ext::make_shared<Sofr>(Handle<YieldTermStructure>(
        ext::make_shared<FlatForward>(today, 0.0400, Actual365Fixed())));

    std::cout << std::setprecision(17) << "{\n  \"fixing_serial\": " << today.serialNumber()
              << ",\n  \"cases\": [";
    bool first = true;
    for (auto averaging : {RateAveraging::Compound, RateAveraging::Simple})
        for (bool telescopic : {false, true}) {
            OvernightIndexedSwapIndex index("probe", 2 * Years, 2, USDCurrency(), sofr, telescopic,
                                            averaging);
            auto swap = index.underlyingSwap(today);
            std::cout << (first ? "\n" : ",\n") << "    {\"simple\": "
                      << (averaging == RateAveraging::Simple ? "true" : "false")
                      << ", \"telescopic\": " << (telescopic ? "true" : "false")
                      << ", \"n_fixings\": "
                      << ext::dynamic_pointer_cast<OvernightIndexedCoupon>(swap->overnightLeg()[0])
                             ->fixingDates()
                             .size()
                      << ", \"overnight_leg_npv\": " << swap->overnightLegNPV()
                      << ", \"fixing\": " << index.fixing(today) << "}";
            first = false;
        }
    std::cout << "\n  ]\n}\n";
    return 0;
}
