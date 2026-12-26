// migration-harness/cpp/probes/java/methods/lattices/lattice_messages_probe.cpp
// What the discretized assets refuse and with which words.

#include <ql/pricingengines/swap/discretizedswap.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <ql/version.hpp>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {
    const Date today(16, September, 2015);

    struct AdjustedSwap : DiscretizedSwap {
        AdjustedSwap(const VanillaSwap::arguments& arguments, Size fixed, Size floating)
        : DiscretizedSwap(arguments, today, Actual365Fixed(),
                          std::vector<CouponAdjustment>(fixed, CouponAdjustment::pre),
                          std::vector<CouponAdjustment>(floating, CouponAdjustment::post)) {}
    };
}

int main() {
    ReferenceWriter out("methods/lattices/lattice_messages", QL_VERSION, "lattice_messages_probe");
    VanillaSwap::arguments arguments;
    for (Integer i = 0; i < 2; ++i) {
        arguments.fixedResetDates.push_back(today + i * Years);
        arguments.fixedPayDates.push_back(today + (i + 1) * Years);
    }
    for (Integer i = 0; i < 4; ++i) {
        arguments.floatingResetDates.push_back(today + 6 * i * Months);
        arguments.floatingPayDates.push_back(today + 6 * (i + 1) * Months);
    }
    for (const auto& sizes : std::vector<std::pair<Size, Size>>{{2, 4}, {1, 4}, {3, 4}, {2, 3}, {2, 5}, {1, 3}}) {
        std::string text = "none";
        try {
            AdjustedSwap(arguments, sizes.first, sizes.second);
        } catch (const std::exception& e) {
            text = e.what();
        }
        out.addCase("swap, " + std::to_string(sizes.first) + " and " + std::to_string(sizes.second) + " adjustments",
                    json{{"swap", true}, {"fixed", sizes.first}, {"floating", sizes.second}}, text);
    }
    out.write();
    return 0;
}
