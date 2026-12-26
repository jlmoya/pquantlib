// migration-harness/cpp/probes/java/experimental/finitedifferences/vpp_intrinsic_probe.cpp
// The intrinsic value of a power plant: price lists of different lengths, and the greeks that the engine does not give.

#include <ql/version.hpp>
#include <ql/experimental/finitedifferences/dynprogvppintrinsicvalueengine.hpp>
#include <ql/experimental/finitedifferences/vanillavppoption.hpp>
#include <ql/instruments/vanillaswingoption.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/daycounters/actualactual.hpp>
#include <functional>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {
    json attempt(const std::function<Real()>& f) {
        try {
            return f();
        } catch (std::exception& e) {
            return e.what();
        }
    }
}

int main() {
    ReferenceWriter out("experimental/finitedifferences/vpp_intrinsic", QL_VERSION, "vpp_intrinsic_probe");
    const Date today(16, September, 2015);
    Settings::instance().evaluationDate() = today;
    const auto rates = ext::make_shared<FlatForward>(today, 0.0, ActualActual(ActualActual::ISDA));

    const std::vector<std::pair<Size, Size>> lengths = {{24, 24}, {30, 24}, {24, 20}, {20, 24}, {0, 0}, {5, 0}};
    for (const auto& n : lengths) {
        // The engine keeps the capacity, so a look behind the end of the list stays in its memory.
        std::vector<Real> fuel, power;
        fuel.reserve(100);
        for (Size i = 0; i < n.first; ++i)
            fuel.push_back(20.0 + 0.25 * Real(i % 7));
        for (Size i = 0; i < n.second; ++i)
            power.push_back(30.0 + 5.0 * Real(i % 8));
        VanillaVPPOption option(2.0, 8.0, 40.0, 2, 2, 20.0, 100.0, ext::make_shared<SwingExercise>(today, today + 1, 3600));
        option.setPricingEngine(ext::make_shared<DynProgVPPIntrinsicValueEngine>(std::move(fuel), std::move(power), 3.0, rates));
        out.addCase(std::to_string(n.first) + " fuel prices, " + std::to_string(n.second) + " power prices",
                    json{{"fuel", n.first}, {"power", n.second}},
                    json{{"value", attempt([&] { return option.NPV(); })}, {"delta", attempt([&] { return option.delta(); })},
                         {"gamma", attempt([&] { return option.gamma(); })}, {"theta", attempt([&] { return option.theta(); })},
                         {"vega", attempt([&] { return option.vega(); })}, {"rho", attempt([&] { return option.rho(); })},
                         {"dividend rho", attempt([&] { return option.dividendRho(); })},
                         {"error estimate", attempt([&] { return option.errorEstimate(); })}});
    }
    out.write();
    return 0;
}
