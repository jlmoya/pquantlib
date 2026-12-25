// migration-harness/cpp/probes/v143_inst_swapengine/probe.cpp
//
// DiscountingSwapEngine: an empty leg, a leg that cannot be priced, and flows on the settlement date when the engine is
// not told what to do with them.
//
// Emits JSON on stdout; regenerate.py stores it as references/v143/inst/swapengine.json.

#include <functional>
#include <iomanip>
#include <iostream>
#include <sstream>

#include <ql/cashflows/couponpricer.hpp>
#include <ql/cashflows/iborcoupon.hpp>
#include <ql/cashflows/simplecashflow.hpp>
#include <ql/indexes/ibor/euribor.hpp>
#include <ql/instruments/swap.hpp>
#include <ql/pricingengines/swap/discountingswapengine.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>

using namespace QuantLib;

namespace {

    std::string value(const std::function<Real()>& f) {
        std::ostringstream out;
        out << std::setprecision(17);
        try {
            out << f();
        } catch (std::exception& e) {
            out << '"' << e.what() << '"';
        }
        return out.str();
    }

}

int main() {
    const Date today(17, January, 2024);
    Settings::instance().evaluationDate() = today;
    const Handle<YieldTermStructure> curve(ext::make_shared<FlatForward>(today, 0.04, Actual365Fixed()));
    const auto flow = [](Real amount, const Date& d) { return ext::make_shared<SimpleCashFlow>(amount, d); };

    std::cout << "{\n";
    {
        Swap swap(std::vector<Leg>{Leg(), Leg{flow(5.0, today + 1 * Years)}}, std::vector<bool>{true, false});
        swap.setPricingEngine(ext::make_shared<DiscountingSwapEngine>(curve));
        std::cout << "  \"empty_leg\": {\"npv\": " << value([&] { return swap.NPV(); });
        for (Size i = 0; i < 2; ++i)
            std::cout << ", \"leg_" << i << "\": [" << value([&] { return swap.legNPV(i); }) << ", "
                      << value([&] { return swap.legBPS(i); }) << ", " << value([&] { return swap.startDiscounts(i); })
                      << ", " << value([&] { return swap.endDiscounts(i); }) << "]";
        std::cout << "},\n";
    }
    {
        const auto index = ext::make_shared<Euribor6M>(curve);
        const auto coupon = ext::make_shared<IborCoupon>(today + 5 * Months, 100.0, today - 1 * Months,
                                                         today + 5 * Months, 2, index);
        coupon->setPricer(ext::make_shared<BlackIborCouponPricer>());
        Swap swap(Leg{flow(5.0, today + 1 * Years)}, Leg{coupon});
        swap.setPricingEngine(ext::make_shared<DiscountingSwapEngine>(curve));
        std::cout << "  \"failing_leg\": " << value([&] { return swap.NPV(); }) << ",\n";
    }
    std::cout << "  \"flow_today\": {";
    for (bool include : {false, true}) {
        Settings::instance().includeReferenceDateEvents() = include;
        Swap swap(Leg{flow(5.0, today)}, Leg{flow(7.0, today + 1 * Years)});
        swap.setPricingEngine(ext::make_shared<DiscountingSwapEngine>(curve));
        std::cout << (include ? ", " : "") << "\"" << (include ? "included" : "left_out")
                  << "\": " << value([&] { return swap.NPV(); });
    }
    std::cout << "}\n}\n";
    return 0;
}
