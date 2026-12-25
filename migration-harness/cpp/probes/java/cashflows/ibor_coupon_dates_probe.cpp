// migration-harness/cpp/probes/cashflows/ibor_coupon_dates_probe.cpp
// Reference values for the dates and times behind an IborCoupon fixing, and for the forecast fixing, for par and
// indexed coupons, in advance and in arrears. One coupon starts every nine days over two years. Dates are serial
// numbers, one coupon per string.

#include <ql/version.hpp>
#include <ql/cashflows/couponpricer.hpp>
#include <ql/cashflows/iborcoupon.hpp>
#include <ql/indexes/ibor/euribor.hpp>
#include <ql/indexes/ibor/gbplibor.hpp>
#include <ql/indexes/ibor/usdlibor.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <sstream>
#include <string>
#include <utility>
#include <vector>
#include "../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

int main() {
    ReferenceWriter out("cashflows/ibor_coupon_dates", QL_VERSION, "ibor_coupon_dates_probe");
    const Date today(15, January, 2026);
    Settings::instance().evaluationDate() = today;
    const Handle<YieldTermStructure> curve(ext::make_shared<FlatForward>(today, 0.03, Actual365Fixed()));

    const std::vector<std::pair<std::string, ext::shared_ptr<IborIndex>>> indexes = {
        {"Euribor6M", ext::make_shared<Euribor>(6 * Months, curve)},
        {"Euribor1W", ext::make_shared<Euribor>(1 * Weeks, curve)},
        {"USDLibor3M", ext::make_shared<USDLibor>(3 * Months, curve)},
        {"GBPLibor6M", ext::make_shared<GBPLibor>(6 * Months, curve)},
    };

    for (bool par : {true, false}) {
        if (par)
            IborCoupon::Settings::instance().createAtParCoupons();
        else
            IborCoupon::Settings::instance().createIndexedCoupons();
        for (const auto& entry : indexes)
            for (bool arrears : {false, true})
                for (Natural fixingDays : {0, 2}) {
                    json dates = json::array(), times = json::array(), indexTimes = json::array(),
                         fixings = json::array();
                    for (Integer i = 1; i <= 81; ++i) {
                        // accrual dates are not adjusted, so some fall on holidays
                        const Date start = today + 20 + 9 * i;
                        const Date end = start + entry.second->tenor();
                        IborCoupon coupon(end, 100.0, start, end, fixingDays, entry.second, 1.0, 0.0, Date(), Date(),
                                          entry.second->dayCounter(), arrears);
                        coupon.setPricer(ext::make_shared<BlackIborCouponPricer>());
                        std::ostringstream row;
                        row << start.serialNumber() << ' ' << end.serialNumber() << ' '
                            << coupon.fixingDate().serialNumber() << ' ' << coupon.fixingValueDate().serialNumber()
                            << ' ' << coupon.fixingMaturityDate().serialNumber() << ' '
                            << coupon.fixingEndDate().serialNumber();
                        dates.push_back(row.str());
                        times.push_back(coupon.spanningTime());
                        indexTimes.push_back(coupon.spanningTimeIndexMaturity());
                        fixings.push_back(coupon.indexFixing());
                    }
                    out.addCase(entry.first + (par ? "/par" : "/indexed") + (arrears ? "/arrears" : "/advance") +
                                    "/fixing" + std::to_string(fixingDays),
                                json{{"index", entry.first},
                                     {"par", par},
                                     {"arrears", arrears},
                                     {"fixing_days", fixingDays},
                                     {"columns",
                                      "start end fixingDate fixingValueDate fixingMaturityDate fixingEndDate"}},
                                json{{"dates", dates},
                                     {"spanningTime", times},
                                     {"spanningTimeIndexMaturity", indexTimes},
                                     {"indexFixing", fixings}});
                }
    }
    out.write();
    return 0;
}
