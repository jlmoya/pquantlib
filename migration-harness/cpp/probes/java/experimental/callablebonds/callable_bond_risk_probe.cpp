// migration-harness/cpp/probes/experimental/callablebonds/callable_bond_risk_probe.cpp
// Duration and convexity of a callable bond with accrued interest, and prices where a right a few days before a
// coupon stands next to another on the day of the coupon.

#include <ql/version.hpp>
#include <ql/experimental/callablebonds/callablebond.hpp>
#include <ql/experimental/callablebonds/treecallablebondengine.hpp>
#include <ql/models/shortrate/onefactormodels/hullwhite.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/nullcalendar.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <ql/time/daycounters/thirty360.hpp>
#include <ql/time/schedule.hpp>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {

    ext::shared_ptr<Callability> right(Real price, Bond::Price::Type quote, Callability::Type type, const Date& date) {
        return ext::make_shared<Callability>(Bond::Price(price, quote), type, date);
    }

}

int main() {
    ReferenceWriter out("experimental/callablebonds/callable_bond_risk", QL_VERSION, "callable_bond_risk_probe");
    const Date today(3, June, 2004);
    Settings::instance().evaluationDate() = today;
    const Calendar calendar = TARGET();
    const DayCounter act365 = Actual365Fixed(), bondBasis = Thirty360(Thirty360::BondBasis);
    const Handle<YieldTermStructure> curve(ext::make_shared<FlatForward>(today, 0.04, act365));
    const auto engine = ext::make_shared<TreeCallableFixedRateBondEngine>(
        ext::make_shared<HullWhite>(curve, 0.05, 0.01), 60, curve);
    const Date issue(24, February, 2004), maturity(24, February, 2009);
    const Schedule schedule(issue, maturity, 6 * Months, calendar, ModifiedFollowing, ModifiedFollowing,
                            DateGeneration::Backward, false);
    const Date coupon = schedule.date(4);

    // ---- duration and convexity

    const auto risk = [&](const std::string& name, CallableBond& bond) {
        bond.setPricingEngine(engine);
        json values;
        for (const Real oas : {-0.01, 0.0, 0.02})
            for (const Real bump : {2.0e-4, 1.0e-3})
                values.push_back({bond.cleanPriceOAS(oas, curve, act365, Compounded, Semiannual),
                                  bond.effectiveDuration(oas, curve, act365, Compounded, Semiannual, bump),
                                  bond.effectiveConvexity(oas, curve, act365, Compounded, Semiannual, bump)});
        out.addCase("risk/" + name, json::object(), {{"accrued", bond.accruedAmount()}, {"values", values}});
    };
    for (const Real face : {100.0, 25.0})
        for (const auto type : {Callability::Call, Callability::Put}) {
            CallableFixedRateBond bond(3, face, schedule, {0.05}, bondBasis, ModifiedFollowing, 100.0, issue,
                                       {right(100.0, Bond::Price::Clean, type, coupon)});
            risk(std::string(type == Callability::Call ? "callable" : "puttable") + "/face " +
                     std::to_string(int(face)),
                 bond);
        }
    {
        CallableFixedRateBond bond(3, 100.0, schedule, {0.05}, bondBasis, ModifiedFollowing, 100.0, issue,
                                   {right(100.0, Bond::Price::Clean, Callability::Call, coupon)}, 14 * Days,
                                   NullCalendar());
        risk("ex-coupon period", bond);
        CallableZeroCouponBond zero(3, 100.0, calendar, maturity, bondBasis, ModifiedFollowing, 100.0, issue,
                                    {right(90.0, Bond::Price::Clean, Callability::Call, coupon)});
        risk("zero coupon", zero);
        CallableFixedRateBond worthless(3, 100.0, schedule, {0.0}, bondBasis, ModifiedFollowing, 0.0, issue, {});
        risk("worthless", worthless);
    }

    // ---- two rights around a coupon

    const auto price = [&](Real face, const CallabilitySchedule& rights) {
        CallableFixedRateBond bond(3, face, schedule, {0.05}, bondBasis, ModifiedFollowing, 100.0, issue, rights);
        bond.setPricingEngine(engine);
        return bond.cleanPrice();
    };
    for (const auto type : {Callability::Call, Callability::Put}) {
        const bool call = type == Callability::Call;
        const std::string kind = call ? "call" : "put";
        for (const auto quote : {Bond::Price::Clean, Bond::Price::Dirty}) {
            const std::string name = kind + (quote == Bond::Price::Clean ? "/clean" : "/dirty");
            json alone, unreachable, both, reversed, twice;
            const auto onTheDay = right(100.5, quote, type, coupon);
            for (const Integer days : {0, 1, 2, 5, 7, 8, 30}) {
                const auto early = right(call ? 101.0 : 100.0, quote, type, coupon - days);
                alone.push_back(price(100.0, {early}));
                unreachable.push_back(price(100.0, {right(call ? 200.0 : 0.0, quote, type, coupon - days), onTheDay}));
                both.push_back(price(1000.0, {early, onTheDay}));
                reversed.push_back(price(1000.0, {onTheDay, early}));
                twice.push_back(price(100.0, {early, right(call ? 100.75 : 100.25, quote, type, coupon - 3), onTheDay}));
            }
            out.addCase("rights/" + name, json::object(),
                        {{"on the day", price(100.0, {onTheDay})},
                         {"early", alone},
                         {"unreachable", unreachable},
                         {"both", both},
                         {"reversed", reversed},
                         {"two before", twice}});
        }
    }
    // the rights before other coupons do not touch the one on this day
    {
        CallabilitySchedule rights;
        for (Size i = 2; i < 9; ++i) {
            rights.push_back(right(101.0, Bond::Price::Clean, Callability::Call, schedule.date(i) - 2 * (i % 3)));
            rights.push_back(right(99.0, Bond::Price::Clean, Callability::Put, schedule.date(i)));
        }
        out.addCase("rights/around each coupon", json::object(), price(100.0, rights));
    }
    out.write();
    return 0;
}
