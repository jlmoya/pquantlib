// migration-harness/cpp/probes/cashflows/some_caps_probe.cpp
// Legs with caps and floors for some of their coupons only: which coupons are capped or floored, and at which rate.

#include <ql/version.hpp>
#include <ql/cashflows/capflooredcoupon.hpp>
#include <ql/cashflows/cmscoupon.hpp>
#include <ql/cashflows/cpicoupon.hpp>
#include <ql/cashflows/fixedratecoupon.hpp>
#include <ql/cashflows/iborcoupon.hpp>
#include <ql/cashflows/overnightindexedcoupon.hpp>
#include <ql/indexes/ibor/euribor.hpp>
#include <ql/indexes/ibor/sofr.hpp>
#include <ql/indexes/inflation/ukrpi.hpp>
#include <ql/indexes/swap/euriborswap.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <ql/time/schedule.hpp>
#include <functional>
#include <string>
#include <vector>
#include "../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {

    json number(Real x) { return x == Null<Real>() ? json(nullptr) : json(x); }

    json describe(const Leg& leg) {
        json rows = json::array();
        for (const auto& flow : leg) {
            if (const auto c = ext::dynamic_pointer_cast<CappedFlooredCoupon>(flow))
                rows.push_back({{"kind", "capped"}, {"cap", number(c->cap())}, {"floor", number(c->floor())}});
            else if (const auto o = ext::dynamic_pointer_cast<CappedFlooredOvernightIndexedCoupon>(flow))
                rows.push_back({{"kind", "capped"}, {"cap", number(o->cap())}, {"floor", number(o->floor())}});
            else if (const auto f = ext::dynamic_pointer_cast<FixedRateCoupon>(flow))
                rows.push_back({{"kind", "fixed"}, {"rate", f->rate()}});
            else
                rows.push_back({{"kind", "plain"}});
        }
        return rows;
    }

}

int main() {
    ReferenceWriter out("cashflows/some_caps", QL_VERSION, "some_caps_probe");
    const Date today(16, September, 2015);
    Settings::instance().evaluationDate() = today;
    const Schedule schedule(std::vector<Date>{Date(21, September, 2015), Date(21, March, 2016), Date(21, September, 2016),
                                              Date(21, March, 2017), Date(21, September, 2017)});
    const Handle<YieldTermStructure> curve(ext::make_shared<FlatForward>(today, 0.02, Actual365Fixed()));
    const auto euribor = ext::make_shared<Euribor6M>(curve);
    const auto swap10 = ext::make_shared<EuriborSwapIsdaFixA>(10 * Years, curve);
    const auto sofr = ext::make_shared<Sofr>(curve);
    const auto ukrpi = ext::make_shared<UKRPI>();
    const Rate none = Null<Rate>();
    const std::vector<Rate> caps = {none, 0.03, none, 0.04}, floors = {0.01, none, none, 0.02};
    // the third coupon and, in the second set, the ones with a gearing of zero are fixed
    const std::vector<Real> gearings = {0.0, 0.0, 1.0, 0.0}, spreads = {0.005, 0.05, 0.0, 0.03};

    const auto add = [&](const std::string& name, const std::function<Leg()>& make) {
        try {
            out.addCase(name, json::object(), describe(make()));
        } catch (const std::exception& e) {
            out.addCase(name, json::object(), e.what());
        }
    };
    const auto both = [&](const std::string& name, auto make) {
        add(name, [&] { return Leg(make().withCaps(caps).withFloors(floors)); });
        add(name + ", gearings of zero",
            [&] { return Leg(make().withGearings(gearings).withSpreads(spreads).withCaps(caps).withFloors(floors)); });
        add(name + ", no cap for any", [&] { return Leg(make().withCaps(none).withFloors(none)); });
    };
    both("Ibor leg",
         [&] { return IborLeg(schedule, euribor).withNotionals(100.0).withPaymentDayCounter(Actual365Fixed()); });
    both("CMS leg",
         [&] { return CmsLeg(schedule, swap10).withNotionals(100.0).withPaymentDayCounter(Actual365Fixed()); });
    both("overnight leg",
         [&] { return OvernightLeg(schedule, sofr).withNotionals(100.0).withPaymentDayCounter(Actual365Fixed()); });

    const auto cpi = [&](const std::vector<Rate>& rates) {
        return CPILeg(schedule, ukrpi, 200.0, 3 * Months)
            .withNotionals(100.0)
            .withPaymentDayCounter(Actual365Fixed())
            .withPaymentCalendar(NullCalendar())
            .withFixedRates(rates);
    };
    add("CPI leg", [&] { return Leg(cpi({0.0, 0.0, 0.01, 0.0}).withCaps(std::vector<Rate>{none, -0.03, none, -0.01})
                                        .withFloors(std::vector<Rate>{0.01, none, none, -0.02})); });
    add("CPI leg, a cap for a rate that is not zero",
        [&] { return Leg(cpi({0.0, 0.01, 0.0, 0.0}).withCaps(std::vector<Rate>{none, 0.03, none, none})); });

    out.write();
    return 0;
}
