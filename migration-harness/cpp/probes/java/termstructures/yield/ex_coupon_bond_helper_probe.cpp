// migration-harness/cpp/probes/termstructures/yield/ex_coupon_bond_helper_probe.cpp
// Fixed-rate bond helpers with an ex-coupon period: the ex-coupon dates of the bond and the implied quote. The first
// bond pays a coupon five days after the evaluation date, so that a period of a week makes it trade ex-coupon.

#include <ql/version.hpp>
#include <ql/cashflow.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/yield/bondhelpers.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/nullcalendar.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <ql/time/schedule.hpp>
#include <functional>
#include <string>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

int main() {
    ReferenceWriter out("termstructures/yield/ex_coupon_bond_helper", QL_VERSION, "ex_coupon_bond_helper_probe");
    const Date today(16, September, 2015);
    Settings::instance().evaluationDate() = today;
    const DayCounter act365 = Actual365Fixed();
    auto curve = ext::make_shared<FlatForward>(today, 0.02, act365);
    Handle<Quote> price(ext::make_shared<SimpleQuote>(100.0));
    const Schedule soon(Date(21, September, 2014), Date(21, September, 2017), 6 * Months, TARGET(), Unadjusted,
                        Unadjusted, DateGeneration::Backward, false);
    const Schedule monthEnd(Date(30, November, 2014), Date(30, November, 2017), 6 * Months, TARGET(), Unadjusted,
                            Unadjusted, DateGeneration::Backward, true);

    typedef ext::shared_ptr<FixedRateBondHelper> Helper;
    auto add = [&](const std::string& name, const std::function<Helper()>& make) {
        json result;
        try {
            const Helper helper = make();
            helper->setTermStructure(curve.get());
            result["exCouponDates"] = json::array();
            for (const auto& c : helper->bond()->cashflows())
                result["exCouponDates"].push_back(c->exCouponDate().serialNumber());
            result["impliedQuote"] = helper->impliedQuote();
        } catch (std::exception& e) {
            result["throws"] = e.what();
        }
        out.addCase(name, json::object(), result);
    };
    auto addWith = [&](const std::string& name, const Schedule& s, const Period& period, const Calendar& calendar,
                       BusinessDayConvention c, bool endOfMonth, Bond::Price::Type type) {
        add(name, [=] {
            return ext::make_shared<FixedRateBondHelper>(price, 0, 100.0, s, std::vector<Rate>{0.03}, act365,
                                                         Following, 100.0, Date(), Calendar(), period, calendar, c,
                                                         endOfMonth, type);
        });
    };
    const auto clean = Bond::Price::Clean, dirty = Bond::Price::Dirty;
    add("defaults", [&] {
        return ext::make_shared<FixedRateBondHelper>(price, 0, 100.0, soon, std::vector<Rate>{0.03}, act365);
    });
    add("default convention", [&] {
        return ext::make_shared<FixedRateBondHelper>(price, 0, 100.0, soon, std::vector<Rate>{0.03}, act365, Following,
                                                     100.0, Date(), Calendar(), 2 * Weeks, TARGET());
    });
    addWith("no calendar", soon, 7 * Days, Calendar(), Unadjusted, false, clean);
    addWith("no days", soon, 0 * Days, TARGET(), Unadjusted, false, clean);
    addWith("no days, no calendar", soon, 0 * Days, Calendar(), Unadjusted, false, clean);
    addWith("no months", soon, 0 * Months, TARGET(), Unadjusted, false, clean);
    addWith("days", soon, 7 * Days, NullCalendar(), Unadjusted, false, clean);
    addWith("days, dirty", soon, 7 * Days, NullCalendar(), Unadjusted, false, dirty);
    addWith("business days", soon, 7 * Days, TARGET(), Unadjusted, false, clean);
    addWith("weeks", soon, 2 * Weeks, TARGET(), Unadjusted, false, clean);
    addWith("weeks, preceding", soon, 2 * Weeks, TARGET(), Preceding, false, clean);
    addWith("month", monthEnd, 1 * Months, TARGET(), Unadjusted, false, clean);
    addWith("month, end of month", monthEnd, 1 * Months, TARGET(), Unadjusted, true, clean);
    addWith("month, preceding, end of month", monthEnd, 1 * Months, TARGET(), Preceding, true, dirty);

    out.write();
    return 0;
}
