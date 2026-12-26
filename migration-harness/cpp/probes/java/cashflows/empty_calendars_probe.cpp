// migration-harness/cpp/probes/cashflows/empty_calendars_probe.cpp
// Legs with a payment calendar or an ex-coupon calendar that has no implementation: some take the calendar of the
// schedule instead, others fail. Also ex-coupon periods of no length, which are the same as none.

#include <ql/version.hpp>
#include <ql/cashflows/cmscoupon.hpp>
#include <ql/cashflows/cpicoupon.hpp>
#include <ql/cashflows/fixedratecoupon.hpp>
#include <ql/cashflows/iborcoupon.hpp>
#include <ql/cashflows/multipleresetscoupon.hpp>
#include <ql/cashflows/overnightindexedcoupon.hpp>
#include <ql/indexes/ibor/euribor.hpp>
#include <ql/indexes/ibor/sofr.hpp>
#include <ql/indexes/inflation/ukrpi.hpp>
#include <ql/indexes/swap/euriborswap.hpp>
#include <ql/settings.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <ql/time/schedule.hpp>
#include <functional>
#include <string>
#include "../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

int main() {
    ReferenceWriter out("cashflows/empty_calendars", QL_VERSION, "empty_calendars_probe");
    Settings::instance().evaluationDate() = Date(16, September, 2015);
    const DayCounter act365 = Actual365Fixed();
    const Calendar none, target = TARGET();
    // the last date is a Saturday
    const Schedule schedule(Date(19, March, 2015), Date(19, March, 2016), 3 * Months, target, Unadjusted, Unadjusted,
                            DateGeneration::Backward, false);

    auto add = [&](const std::string& name, const std::function<Leg()>& make) {
        json result;
        try {
            json payment = json::array(), exCoupon = json::array();
            for (const auto& c : make()) {
                payment.push_back(c->date().serialNumber());
                exCoupon.push_back(c->exCouponDate().serialNumber());
            }
            result["paymentDates"] = payment;
            result["exCouponDates"] = exCoupon;
        } catch (std::exception& e) {
            result["throws"] = e.what();
        }
        out.addCase(name, json::object(), result);
    };

    // each leg with a payment calendar, or with an ex-coupon period and calendar, when it has them
    auto addAll = [&](const std::string& name, const std::function<Leg(const Calendar&)>& withPayment,
                      const std::function<Leg(const Period&, const Calendar&)>& withExCoupon) {
        if (withPayment)
            add(name + ": no payment calendar", [&] { return withPayment(none); });
        if (withExCoupon) {
            add(name + ": ex-coupon calendar", [&] { return withExCoupon(5 * Days, target); });
            add(name + ": no ex-coupon calendar", [&] { return withExCoupon(5 * Days, none); });
            add(name + ": ex-coupon period of no days", [&] { return withExCoupon(0 * Days, none); });
            add(name + ": ex-coupon period of no months", [&] { return withExCoupon(0 * Months, none); });
        }
    };

    auto euribor = ext::make_shared<Euribor3M>();
    addAll("Ibor leg",
           [&](const Calendar& c) -> Leg {
               return IborLeg(schedule, euribor).withNotionals(1.0).withPaymentDayCounter(act365)
                   .withPaymentCalendar(c).withPaymentLag(2);
           },
           [&](const Period& p, const Calendar& c) -> Leg {
               return IborLeg(schedule, euribor).withNotionals(1.0).withPaymentDayCounter(act365)
                   .withExCouponPeriod(p, c, Unadjusted);
           });
    addAll("CMS leg", nullptr, [&](const Period& p, const Calendar& c) -> Leg {
        return CmsLeg(schedule, ext::make_shared<EuriborSwapIsdaFixA>(10 * Years)).withNotionals(1.0)
            .withPaymentDayCounter(act365).withExCouponPeriod(p, c, Unadjusted, false);
    });
    addAll("overnight leg",
           [&](const Calendar& c) -> Leg {
               return OvernightLeg(schedule, ext::make_shared<Sofr>()).withNotionals(1.0)
                   .withPaymentDayCounter(act365).withPaymentCalendar(c).withPaymentLag(2);
           },
           nullptr);
    // only the overnight leg goes without a calendar in the schedule: it takes the payment calendar or, without one,
    // counts the days of the week
    const Schedule dates({Date(19, March, 2015), Date(19, June, 2015), Date(2, October, 2015)}, none);
    auto overnight = [&](const Calendar& c) -> Leg {
        return OvernightLeg(dates, ext::make_shared<Sofr>()).withNotionals(1.0).withPaymentDayCounter(act365)
            .withPaymentCalendar(c).withPaymentLag(200);
    };
    add("overnight leg without a calendar in the schedule", [&] { return overnight(target); });
    add("overnight leg without any calendar", [&] { return overnight(none); });
    add("Ibor leg without a calendar in the schedule", [&]() -> Leg {
        return IborLeg(dates, euribor).withNotionals(1.0).withPaymentDayCounter(act365).withPaymentCalendar(target);
    });
    add("Ibor leg without any calendar", [&]() -> Leg {
        return IborLeg(dates, euribor).withNotionals(1.0).withPaymentDayCounter(act365);
    });
    addAll("multiple resets leg",
           [&](const Calendar& c) -> Leg {
               return MultipleResetsLeg(schedule, euribor, 2).withNotionals(1.0).withPaymentDayCounter(act365)
                   .withPaymentCalendar(c).withPaymentLag(2);
           },
           [&](const Period& p, const Calendar& c) -> Leg {
               return MultipleResetsLeg(schedule, euribor, 2).withNotionals(1.0).withPaymentDayCounter(act365)
                   .withExCouponPeriod(p, c, Unadjusted);
           });
    addAll("fixed-rate leg",
           [&](const Calendar& c) -> Leg {
               return FixedRateLeg(schedule).withNotionals(1.0).withCouponRates(0.03, act365).withPaymentCalendar(c)
                   .withPaymentLag(2);
           },
           [&](const Period& p, const Calendar& c) -> Leg {
               return FixedRateLeg(schedule).withNotionals(1.0).withCouponRates(0.03, act365)
                   .withExCouponPeriod(p, c, Unadjusted);
           });
    auto cpi = [&] {
        return CPILeg(schedule, ext::make_shared<UKRPI>(), 250.0, 3 * Months).withNotionals(1.0).withFixedRates(0.03)
            .withPaymentDayCounter(act365);
    };
    addAll("CPI leg", [&](const Calendar& c) -> Leg { return cpi().withPaymentCalendar(c); },
           [&](const Period& p, const Calendar& c) -> Leg { return cpi().withExCouponPeriod(p, c, Unadjusted); });

    out.write();
    return 0;
}
