// migration-harness/cpp/probes/java/experimental/callablebonds/callable_bond_cases_probe.cpp
//
// The numbers that the cases of test-suite/callablebonds.cpp compute, on 16 September 2015 where a case takes the date of
// the day on which it runs.

#include <ql/version.hpp>
#include "../../common.hpp"

#include <ql/experimental/callablebonds/blackcallablebondengine.hpp>
#include <ql/experimental/callablebonds/callablebond.hpp>
#include <ql/experimental/callablebonds/treecallablebondengine.hpp>
#include <ql/instruments/bonds/fixedratebond.hpp>
#include <ql/instruments/bonds/zerocouponbond.hpp>
#include <ql/models/shortrate/onefactormodels/hullwhite.hpp>
#include <ql/pricingengines/bond/discountingbondengine.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/nullcalendar.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/calendars/unitedstates.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <ql/time/daycounters/thirty360.hpp>
#include <ql/time/schedule.hpp>
#include <string>
#include <vector>

using namespace jqml_harness;
using namespace QuantLib;

namespace {

    const DayCounter bondBasis = Thirty360(Thirty360::BondBasis);

    ext::shared_ptr<Callability> right(Real price, Callability::Type type, const Date& date) {
        return ext::make_shared<Callability>(Bond::Price(price, Bond::Price::Clean), type, date);
    }

    // the fixture of the test suite
    struct Globals {
        Calendar calendar = TARGET();
        Date today, settlement;
        Handle<YieldTermStructure> curve;

        Globals(const Date& today, Integer settlementDays, Handle<Quote> rate) : today(today) {
            Settings::instance().evaluationDate() = today;
            settlement = calendar.advance(today, settlementDays, Days);
            curve = Handle<YieldTermStructure>(ext::make_shared<FlatForward>(settlement, rate, Actual365Fixed()));
        }
        Globals(const Date& today, Integer settlementDays, Rate rate)
        : Globals(today, settlementDays, Handle<Quote>(ext::make_shared<SimpleQuote>(rate))) {}

        Date issueDate() const { return calendar.adjust(today - 100 * Days); }
        Date maturityDate() const { return calendar.advance(issueDate(), 10, Years); }
        Date year(Integer n) const { return calendar.advance(issueDate(), n, Years); }
        Schedule schedule() const {
            return MakeSchedule()
                .from(issueDate())
                .to(maturityDate())
                .withCalendar(calendar)
                .withFrequency(Semiannual)
                .withConvention(ModifiedFollowing)
                .withRule(DateGeneration::Backward);
        }
        CallabilitySchedule rights(Integer firstYear, Real price, Callability::Type type) const {
            CallabilitySchedule result;
            for (Integer i = firstYear; i < 10; i += 2)
                result.push_back(right(price, type, year(i)));
            return result;
        }
        ext::shared_ptr<PricingEngine> tree() const {
            return ext::make_shared<TreeCallableFixedRateBondEngine>(ext::make_shared<HullWhite>(curve), 240, curve);
        }
        ext::shared_ptr<CallableBond> zero(Real face, const CallabilitySchedule& rights) const {
            return ext::make_shared<CallableZeroCouponBond>(3, face, calendar, maturityDate(), bondBasis,
                                                            ModifiedFollowing, 100.0, issueDate(), rights);
        }
        ext::shared_ptr<CallableBond> fixed(Real face, Rate coupon, const CallabilitySchedule& rights) const {
            return ext::make_shared<CallableFixedRateBond>(3, face, schedule(), std::vector<Rate>{coupon}, bondBasis,
                                                           ModifiedFollowing, 100.0, issueDate(), rights);
        }
    };

    Real cleanPrice(const ext::shared_ptr<Bond>& bond, const ext::shared_ptr<PricingEngine>& engine) {
        bond->setPricingEngine(engine);
        return bond->cleanPrice();
    }

    CallabilitySchedule both(CallabilitySchedule a, const CallabilitySchedule& b) {
        a.insert(a.end(), b.begin(), b.end());
        return a;
    }

    ext::shared_ptr<PricingEngine> discounting(const Handle<YieldTermStructure>& curve) {
        return ext::make_shared<DiscountingBondEngine>(curve);
    }

}

int main() {
    ReferenceWriter out("java/experimental/callablebonds/callable_bond_cases", QL_VERSION, "callable_bond_cases_probe");
    const auto call = Callability::Call, put = Callability::Put;
    const Date today(16, September, 2015);

    {
        const Globals vars(today, 2, 0.03);
        const auto engine =
            ext::make_shared<TreeCallableZeroCouponBondEngine>(ext::make_shared<HullWhite>(vars.curve), 240, vars.curve);
        json values = json::array();
        for (auto rights : {CallabilitySchedule{right(100.0, call, vars.year(4)), right(1000.0, put, vars.year(6))},
                            CallabilitySchedule{right(100.0, call, vars.year(4)), right(1000.0, put, vars.year(6)),
                                                right(100.0, call, vars.year(8))},
                            CallabilitySchedule{right(100.0, put, vars.year(4)), right(10.0, call, vars.year(6))},
                            CallabilitySchedule{right(100.0, put, vars.year(4)), right(10.0, call, vars.year(6)),
                                                right(100.0, put, vars.year(8))}}) {
            const auto bond = vars.zero(100.0, rights);
            bond->setPricingEngine(engine);
            values.push_back(bond->settlementValue());
        }
        out.addCase("interplay", json::object(), values);
    }
    {
        const Globals vars(today, 2, 0.032);
        out.addCase(
            "consistency", json::object(),
            json{{"plain", cleanPrice(ext::make_shared<FixedRateBond>(3, 100.0, vars.schedule(), std::vector<Rate>{0.05},
                                                                      bondBasis),
                                      discounting(vars.curve))},
                 {"callable", cleanPrice(vars.fixed(100.0, 0.05, vars.rights(2, 110.0, call)), vars.tree())},
                 {"puttable", cleanPrice(vars.fixed(100.0, 0.05, vars.rights(1, 90.0, put)), vars.tree())}});
    }
    {
        const auto rate = ext::make_shared<SimpleQuote>(0.03);
        const Globals vars(today, 2, Handle<Quote>(rate));
        const auto bond = vars.zero(100.0, both(vars.rights(2, 110.0, call), vars.rights(1, 90.0, put)));
        bond->setPricingEngine(vars.tree());
        const Real before = bond->NPV();
        rate->setValue(0.04);
        out.addCase("observability", json::object(), json{{"before", before}, {"after", bond->NPV()}});
    }
    {
        const Globals vars(today, 2, 0.034);
        const auto outOfTheMoney = both(vars.rights(2, 10000.0, call), vars.rights(1, 0.0, put));
        out.addCase(
            "degenerate", json::object(),
            json{{"zero", cleanPrice(ext::make_shared<ZeroCouponBond>(3, vars.calendar, 100.0, vars.maturityDate(),
                                                                      ModifiedFollowing),
                                     discounting(vars.curve))},
                 {"fixed", cleanPrice(ext::make_shared<FixedRateBond>(3, 100.0, vars.schedule(), std::vector<Rate>{0.05},
                                                                      bondBasis),
                                      discounting(vars.curve))},
                 {"zero without rights", cleanPrice(vars.zero(100.0, {}), vars.tree())},
                 {"fixed without rights", cleanPrice(vars.fixed(100.0, 0.05, {}), vars.tree())},
                 {"zero out of the money", cleanPrice(vars.zero(100.0, outOfTheMoney), vars.tree())},
                 {"fixed out of the money", cleanPrice(vars.fixed(100.0, 0.05, outOfTheMoney), vars.tree())}});
    }
    {
        const Globals vars(Date(3, June, 2004), 3, 0.032);
        const auto calls = vars.rights(2, 110.0, call), puts = vars.rights(1, 100.0, put);
        out.addCase("cached", json::object(),
                    json{{"callable", cleanPrice(vars.fixed(10000.0, 0.05, calls), vars.tree())},
                         {"puttable", cleanPrice(vars.fixed(10000.0, 0.05, puts), vars.tree())},
                         {"both", cleanPrice(vars.fixed(10000.0, 0.05, both(calls, puts)), vars.tree())}});
    }
    {
        const Date may(18, May, 2021), issue = Date(20, May, 2021) - 2 * 366 * Days;
        Settings::instance().evaluationDate() = may;
        const Calendar calendar = UnitedStates(UnitedStates::FederalReserve);
        const DayCounter usa = Thirty360(Thirty360::USA);
        const Handle<YieldTermStructure> curve(ext::make_shared<FlatForward>(may, 0.02, Actual365Fixed()));
        const Schedule schedule = MakeSchedule()
                                      .from(issue)
                                      .to(Date(14, February, 2026))
                                      .withFrequency(Semiannual)
                                      .withCalendar(calendar)
                                      .withConvention(Unadjusted)
                                      .withTerminationDateConvention(Unadjusted)
                                      .backwards()
                                      .endOfMonth(false);
        const std::vector<Rate> coupons(schedule.size() - 1, 0.05);
        json rows = json::array();
        for (Integer i = -10; i < 11; ++i) {
            const Date callDate = Date(14, February, 2022) + i;
            if (!calendar.isBusinessDay(callDate))
                continue;
            CallableFixedRateBond callable(2, 100.0, schedule, coupons, usa, Following, 100.0, issue,
                                           {right(100.0, call, callDate)});
            callable.setPricingEngine(ext::make_shared<TreeCallableFixedRateBondEngine>(
                ext::make_shared<HullWhite>(curve, 1e-12, 0.003), 40));
            FixedRateBond plain(2, 100.0, schedule.until(callDate), coupons, usa, Following, 100.0, issue);
            plain.setPricingEngine(discounting(curve));
            const Real clean = callable.cleanPrice() - 2.0;
            rows.push_back(json{{"date", callDate.serialNumber()},
                                {"plain", plain.NPV()},
                                {"callable", callable.NPV()},
                                {"oas", callable.OAS(clean, curve, usa, Continuous, Semiannual)}});
        }
        out.addCase("snapping", json::object(), rows);
    }
    {
        const Globals vars(Date(20, September, 2022), 3, 0.03);
        const auto black = ext::make_shared<BlackCallableZeroCouponBondEngine>(
            Handle<Quote>(ext::make_shared<SimpleQuote>(0.3)), vars.curve);
        out.addCase("black engine", json::object(),
                    cleanPrice(vars.zero(10000.0, {right(100.0, call, vars.year(4))}), black));
    }
    {
        const Globals vars(today, 2, 0.03);
        const auto bond = vars.fixed(10000.0, 0.01, {right(100.0, call, vars.schedule().at(8))});
        json values;
        for (const auto type : {Bond::Price::Dirty, Bond::Price::Clean}) {
            const Volatility vol = bond->impliedVolatility(Bond::Price(78.50, type), vars.curve, 1e-8, 200, 1e-4, 1.0);
            bond->setPricingEngine(ext::make_shared<BlackCallableFixedRateBondEngine>(
                Handle<Quote>(ext::make_shared<SimpleQuote>(vol)), vars.curve));
            const bool dirty = type == Bond::Price::Dirty;
            values[dirty ? "dirty" : "clean"] =
                json{{"volatility", vol}, {"price", dirty ? bond->dirtyPrice() : bond->cleanPrice()}};
        }
        out.addCase("implied volatility", json::object(), values);
    }
    {
        const Globals vars(Date(20, September, 2022), 3, 0.05);
        const auto black = ext::make_shared<BlackCallableFixedRateBondEngine>(
            Handle<Quote>(ext::make_shared<SimpleQuote>(1e-10)), vars.curve);
        out.addCase("black engine, deep in the money", json::object(),
                    cleanPrice(vars.fixed(10000.0, 0.0, {right(50.0, call, vars.schedule().at(6))}), black));
    }
    {
        const Globals vars(Date(10, January, 2020), 2, 0.03);
        const std::vector<Date> dates = {Date(20, February, 2020), Date(15, August, 2020), Date(25, September, 2021),
                                         Date(27, January, 2022)};
        const auto bond = ext::make_shared<CallableFixedRateBond>(
            2, 100.0, Schedule(dates, vars.calendar, Unadjusted), std::vector<Rate>{0.06}, Actual365Fixed(),
            ModifiedFollowing, 100.0, vars.issueDate(), CallabilitySchedule{right(100.0, call, dates[2])});
        out.addCase("arbitrary schedule", json::object(), cleanPrice(bond, vars.tree()));

        const Schedule schedule = vars.schedule();
        CallabilitySchedule calls;
        for (const Date& d : schedule.after(schedule.at(schedule.size() - 5)).until(schedule.at(schedule.size() - 2)))
            calls.push_back(right(100.0, call, d));
        json values = json::array();
        for (Real face : {100.0, 25.0}) {
            CallableFixedRateBond callable(2, face, schedule, {0.055}, Actual365Fixed(), ModifiedFollowing, 100.0,
                                           vars.issueDate(), calls);
            callable.setPricingEngine(vars.tree());
            values.push_back(
                json{{"oas", callable.OAS(96.0, vars.curve, Actual365Fixed(), Compounded, Semiannual)},
                     {"clean price", callable.cleanPriceOAS(0.03, vars.curve, Actual365Fixed(), Compounded, Semiannual)}});
        }
        out.addCase("different notionals", json::object(), values);
    }
    {
        const Date january(31, January, 2024), maturity(31, January, 2029);
        Settings::instance().evaluationDate() = january;
        const Handle<YieldTermStructure> curve(ext::make_shared<FlatForward>(january, 0.04, bondBasis));
        const auto model = ext::make_shared<HullWhite>(curve);
        const Schedule schedule = MakeSchedule()
                                      .from(january)
                                      .to(maturity)
                                      .withFrequency(Quarterly)
                                      .withCalendar(UnitedStates(UnitedStates::NYSE))
                                      .withConvention(Unadjusted)
                                      .withTerminationDateConvention(Unadjusted)
                                      .backwards()
                                      .endOfMonth(true);
        json rows = json::array();
        for (Date d = schedule[1] - 21; d <= schedule[1] + 7; ++d) {
            CallableFixedRateBond bond(0, 100.0, schedule, {0.06}, bondBasis, Unadjusted, 100.0, january,
                                       {right(100.0, call, d)}, 14 * Days, NullCalendar());
            bond.setPricingEngine(ext::make_shared<TreeCallableFixedRateBondEngine>(model, 100, curve));
            rows.push_back(json{{"date", d.serialNumber()},
                                {"oas", bond.OAS(100.0, curve, bondBasis, Compounded, Quarterly)}});
        }
        out.addCase("ex-coupon window", json::object(), rows);
    }
    out.write();
    return 0;
}
