// migration-harness/cpp/probes/cashflows/fixing_days_probe.cpp
// Fixing days and fixing dates of floating-rate coupons that get none, zero or some: none means those of the index.

#include <ql/version.hpp>
#include <ql/cashflows/capflooredcoupon.hpp>
#include <ql/cashflows/cmscoupon.hpp>
#include <ql/cashflows/iborcoupon.hpp>
#include <ql/cashflows/multipleresetscoupon.hpp>
#include <ql/cashflows/rangeaccrual.hpp>
#include <ql/experimental/coupons/cmsspreadcoupon.hpp>
#include <ql/experimental/coupons/swapspreadindex.hpp>
#include <ql/indexes/ibor/euribor.hpp>
#include <ql/indexes/ibor/gbplibor.hpp>
#include <ql/indexes/swap/euriborswap.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <ql/time/schedule.hpp>
#include <functional>
#include <string>
#include "../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

int main() {
    ReferenceWriter out("cashflows/fixing_days", QL_VERSION, "fixing_days_probe");
    const Date today(16, September, 2015), start(21, September, 2015), end(21, March, 2016);
    Settings::instance().evaluationDate() = today;
    const Schedule schedule(std::vector<Date>{start, Date(21, December, 2015), end});
    Handle<YieldTermStructure> curve(ext::make_shared<FlatForward>(today, 0.02, Actual365Fixed()));
    auto euribor = ext::make_shared<Euribor6M>(curve);  // two fixing days
    auto libor = ext::make_shared<GBPLibor>(6 * Months, curve);  // no fixing days
    auto swap10 = ext::make_shared<EuriborSwapIsdaFixA>(10 * Years, curve);
    auto swap2 = ext::make_shared<EuriborSwapIsdaFixA>(2 * Years, curve);
    auto swapSpread = ext::make_shared<SwapSpreadIndex>("CMS10Y-2Y", swap10, swap2);

    auto add = [&](const std::string& name,
                   const std::function<ext::shared_ptr<FloatingRateCoupon>(Natural)>& make) {
        auto fixing = [&](Natural days) {
            auto coupon = make(days);
            return json{{"fixingDays", coupon->fixingDays()}, {"fixingDate", coupon->fixingDate().serialNumber()}};
        };
        out.addCase(name, json::object(),
                    json{{"none", fixing(Null<Natural>())}, {"zero", fixing(0)}, {"three", fixing(3)}});
    };

    add("Ibor coupon",
        [&](Natural n) { return ext::make_shared<IborCoupon>(end, 100.0, start, end, n, euribor); });
    add("Ibor coupon on an index without fixing days",
        [&](Natural n) { return ext::make_shared<IborCoupon>(end, 100.0, start, end, n, libor); });
    add("capped Ibor coupon", [&](Natural n) {
        return ext::make_shared<CappedFlooredIborCoupon>(end, 100.0, start, end, n, euribor, 1.0, 0.0, 0.03);
    });
    add("CMS coupon", [&](Natural n) { return ext::make_shared<CmsCoupon>(end, 100.0, start, end, n, swap10); });
    add("capped CMS coupon", [&](Natural n) {
        return ext::make_shared<CappedFlooredCmsCoupon>(end, 100.0, start, end, n, swap10, 1.0, 0.0, 0.03);
    });
    add("CMS spread coupon",
        [&](Natural n) { return ext::make_shared<CmsSpreadCoupon>(end, 100.0, start, end, n, swapSpread); });
    add("capped CMS spread coupon", [&](Natural n) {
        return ext::make_shared<CappedFlooredCmsSpreadCoupon>(end, 100.0, start, end, n, swapSpread, 1.0, 0.0, 0.03);
    });
    add("multiple resets coupon",
        [&](Natural n) { return ext::make_shared<MultipleResetsCoupon>(end, 100.0, schedule, n, euribor); });
    add("range accrual coupon", [&](Natural n) {
        return ext::make_shared<RangeAccrualFloatersCoupon>(end, 100.0, euribor, start, end, n, Actual365Fixed(), 1.0,
                                                            0.0, start, end, schedule, 0.01, 0.05);
    });

    out.write();
    return 0;
}
