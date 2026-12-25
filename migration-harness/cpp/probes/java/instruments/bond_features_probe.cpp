// migration-harness/cpp/probes/instruments/bond_features_probe.cpp
// Bonds of every kind with an ex-coupon period, caps, floors, a payment lag or another day
// counter in the first period; the flows they listen to; the schedules and notionals of
// French amortization.

#include <ql/version.hpp>
#include <ql/cashflows/couponpricer.hpp>
#include <ql/cashflows/coupon.hpp>
#include <ql/exercise.hpp>
#include <ql/experimental/callablebonds/callablebond.hpp>
#include <ql/experimental/catbonds/catbond.hpp>
#include <ql/experimental/catbonds/riskynotional.hpp>
#include <ql/indexes/ibor/euribor.hpp>
#include <ql/indexes/inflation/ukrpi.hpp>
#include <ql/indexes/swap/euriborswap.hpp>
#include <ql/instruments/bonds/amortizingfixedratebond.hpp>
#include <ql/instruments/bonds/amortizingfloatingratebond.hpp>
#include <ql/instruments/bonds/cmsratebond.hpp>
#include <ql/instruments/bonds/convertiblebonds.hpp>
#include <ql/instruments/bonds/cpibond.hpp>
#include <ql/instruments/bonds/fixedratebond.hpp>
#include <ql/instruments/bonds/floatingratebond.hpp>
#include <ql/pricingengines/bond/discountingbondengine.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/volatility/optionlet/constantoptionletvol.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/nullcalendar.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/daycounters/actual360.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <ql/time/daycounters/thirty360.hpp>
#include <functional>
#include "../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {
    class Flag : public Observer {
      public:
        bool isUp() const { return up_; }
        void update() override { up_ = true; }

      private:
        bool up_ = false;
    };
}

int main() {
    ReferenceWriter out("instruments/bond_features", QL_VERSION, "bond_features_probe");
    const Date today(16, September, 2015);
    Settings::instance().evaluationDate() = today;
    const auto tried = [&](const std::string& name, const std::function<json()>& f) {
        try {
            out.addCase(name, json::object(), f());
        } catch (const std::exception& e) {
            out.addCase(name, json::object(), e.what());
        }
    };

    const DayCounter dc = Actual365Fixed();
    const DayCounter thirty = Thirty360(Thirty360::BondBasis);
    const Calendar target = TARGET();
    const auto quote = ext::make_shared<SimpleQuote>(0.03);
    const Handle<YieldTermStructure> curve(
        ext::make_shared<FlatForward>(today, Handle<Quote>(quote), dc));
    const auto index = ext::make_shared<Euribor6M>(curve);
    const auto pricer = [&](Volatility v) {
        return ext::make_shared<BlackIborCouponPricer>(
            Handle<OptionletVolatilityStructure>(ext::make_shared<ConstantOptionletVolatility>(
                0, NullCalendar(), Following, v, dc)));
    };

    // a short first period, and an end on a Sunday
    const Schedule schedule(Date(20, November, 2015), Date(7, October, 2018), 6 * Months, target,
                            Unadjusted, Unadjusted, DateGeneration::Backward, false);
    const Schedule monthEnds(Date(30, November, 2015), Date(30, November, 2017), 6 * Months,
                             target, Unadjusted, Unadjusted, DateGeneration::Backward, true);

    // date, amount and date without the coupon of every flow
    const auto flows = [&](const Bond& bond) {
        json all = json::array();
        for (const auto& flow : bond.cashflows()) {
            const Date ex = flow->exCouponDate();
            all.push_back({flow->date().serialNumber(), flow->amount(),
                           ex == Date() ? 0 : ex.serialNumber()});
        }
        return all;
    };
    const auto exDates = [&](const Bond& bond) {
        json all = json::array();
        for (const auto& flow : bond.cashflows()) {
            const Date ex = flow->exCouponDate();
            all.push_back({flow->date().serialNumber(),
                           ex == Date() ? 0 : ex.serialNumber()});
        }
        return all;
    };
    // values around the first date without the coupon, 7 days before 7 April 2016
    const auto around = [&](Bond& bond) {
        bond.setPricingEngine(ext::make_shared<DiscountingBondEngine>(curve));
        json all = json::array({bond.NPV(), bond.settlementValue()});
        for (Integer day = 28; day < 38; ++day)
            all.push_back(bond.accruedAmount(Date(1, March, 2016) + day));
        return all;
    };

    // fixed rate
    {
        const auto bond = [&](const Schedule& s, const Period& ex, const Calendar& exCalendar,
                              BusinessDayConvention exConvention, bool exEnd,
                              const DayCounter& first) {
            return FixedRateBond(2, 100.0, s, {0.03, 0.04}, thirty, Following, 101.0, Date(),
                                 Calendar(), ex, exCalendar, exConvention, exEnd, first);
        };
        const Calendar noCalendar;
        const DayCounter noCounter;
        tried("fixed: plain", [&] {
            return flows(bond(schedule, Period(), noCalendar, Unadjusted, false, noCounter));
        });
        tried("fixed: first day counter", [&] {
            return flows(bond(schedule, Period(), noCalendar, Unadjusted, false, Actual360()));
        });
        tried("fixed: ex-coupon", [&] {
            return flows(bond(schedule, 7 * Days, target, Unadjusted, false, noCounter));
        });
        tried("fixed: ex-coupon, values", [&] {
            auto b = bond(schedule, 7 * Days, NullCalendar(), Unadjusted, false, noCounter);
            return around(b);
        });
        tried("fixed: ex-coupon, a month and its end", [&] {
            return flows(bond(monthEnds, 1 * Months, target, Preceding, true, noCounter));
        });
        tried("fixed: ex-coupon, a month and its end, unadjusted", [&] {
            return flows(bond(monthEnds, 1 * Months, target, Unadjusted, true, noCounter));
        });
        tried("fixed: ex-coupon without a calendar", [&] {
            return flows(bond(schedule, 7 * Days, noCalendar, Unadjusted, false, noCounter));
        });
        tried("fixed: ex-coupon in weeks without a calendar", [&] {
            return flows(bond(schedule, 1 * Weeks, noCalendar, Unadjusted, false, noCounter));
        });
        tried("fixed: ex-coupon of no days", [&] {
            return flows(bond(schedule, 0 * Days, noCalendar, Unadjusted, false, noCounter));
        });
    }

    // fixed rate, amortizing
    const std::vector<Real> notionals = {100.0, 100.0, 70.0, 70.0, 30.0};
    const std::vector<Real> redemptions = {100.0, 101.0, 102.0};
    tried("amortizing fixed: plain", [&] {
        return flows(AmortizingFixedRateBond(2, notionals, schedule, {0.03, 0.04}, thirty));
    });
    tried("amortizing fixed: all", [&] {
        return flows(AmortizingFixedRateBond(2, notionals, schedule, {0.03, 0.04}, thirty,
                                             ModifiedFollowing, Date(), 5 * Days, target,
                                             Unadjusted, false, redemptions, 3));
    });
    tried("amortizing fixed: ex-coupon without a calendar", [&] {
        return flows(AmortizingFixedRateBond(2, notionals, schedule, {0.03}, thirty, Following,
                                             Date(), 5 * Days));
    });

    // floating rate
    {
        const auto bond = [&](const std::vector<Rate>& caps, const std::vector<Rate>& floors,
                              const Period& ex, const Calendar& exCalendar) {
            return FloatingRateBond(2, 100.0, schedule, index, Actual360(), ModifiedFollowing, 2,
                                    {1.0, 0.9}, {0.0, 0.001}, caps, floors, false, 100.0, Date(),
                                    ex, exCalendar);
        };
        tried("floating: plain", [&] { return flows(bond({}, {}, Period(), Calendar())); });
        const auto priced = [&](FloatingRateBond b) {
            setCouponPricer(b.cashflows(), pricer(0.20));
            return flows(b);
        };
        tried("floating: caps", [&] { return priced(bond({0.031}, {}, Period(), Calendar())); });
        tried("floating: floors",
              [&] { return priced(bond({}, {0.029, 0.03}, Period(), Calendar())); });
        tried("floating: collars",
              [&] { return priced(bond({0.033, 0.034}, {0.025}, Period(), Calendar())); });
        tried("floating: caps without a pricer",
              [&] { return flows(bond({0.031}, {}, Period(), Calendar())); });
        tried("floating: ex-coupon", [&] { return flows(bond({}, {}, 7 * Days, NullCalendar())); });
        tried("floating: ex-coupon without a calendar",
              [&] { return flows(bond({}, {}, 7 * Days, Calendar())); });
        tried("floating: ex-coupon, values", [&] {
            auto b = bond({}, {}, 7 * Days, NullCalendar());
            return around(b);
        });
        tried("amortizing floating: ex-coupon without a calendar", [&] {
            return flows(AmortizingFloatingRateBond(
                2, notionals, schedule, index, Actual360(), ModifiedFollowing, 2, {1.0}, {0.0}, {},
                {}, false, Date(), 5 * Days, Calendar(), Unadjusted, false, redemptions, 3));
        });
    }

    // inflation
    {
        const auto rpi = ext::make_shared<UKRPI>();
        const auto bond = [&](const Period& ex, const Calendar& exCalendar) {
            return CPIBond(2, 100.0, 250.0, 3 * Months, rpi, CPI::Flat, schedule, {0.01}, dc,
                           ModifiedFollowing, Date(), Calendar(), ex, exCalendar);
        };
        tried("inflation: plain", [&] { return exDates(bond(Period(), Calendar())); });
        tried("inflation: ex-coupon", [&] { return exDates(bond(7 * Days, NullCalendar())); });
        tried("inflation: ex-coupon without a calendar",
              [&] { return exDates(bond(7 * Days, Calendar())); });
    }

    // convertible
    {
        const auto exercise = ext::make_shared<EuropeanExercise>(Date(7, October, 2018));
        const auto fixed = [&](const Period& ex, const Calendar& exCalendar) {
            return ConvertibleFixedCouponBond(exercise, 1.2, CallabilitySchedule(), Date(), 2,
                                              {0.03, 0.04}, thirty, schedule, 105.0, ex,
                                              exCalendar);
        };
        const Schedule adjusted(Date(7, October, 2015), Date(7, October, 2018), 6 * Months, target,
                                Following, Unadjusted, DateGeneration::Backward, false);
        tried("convertible fixed: plain",
              [&] { return flows(fixed(Period(), Calendar())); });
        tried("convertible fixed: payment on a Monday", [&] {
            return flows(ConvertibleFixedCouponBond(exercise, 1.2, CallabilitySchedule(), Date(),
                                                    2, {0.03, 0.04}, thirty, adjusted, 105.0));
        });
        tried("convertible fixed: ex-coupon",
              [&] { return flows(fixed(7 * Days, NullCalendar())); });
        tried("convertible fixed: ex-coupon without a calendar",
              [&] { return flows(fixed(7 * Days, Calendar())); });
        tried("convertible floating: ex-coupon without a calendar", [&] {
            return flows(ConvertibleFloatingRateBond(
                exercise, 1.2, CallabilitySchedule(), Date(), 2, index, 2, {0.001}, Actual360(),
                schedule, 105.0, 7 * Days, Calendar()));
        });
        tried("convertible zero: payment on a Sunday", [&] {
            return flows(ConvertibleZeroCouponBond(exercise, 1.2, CallabilitySchedule(), Date(), 2,
                                                   thirty, adjusted, 105.0));
        });
    }

    // callable
    {
        const auto bond = [&](const Period& ex, const Calendar& exCalendar) {
            return CallableFixedRateBond(2, 100.0, schedule, {0.03, 0.04}, thirty, Following, 101.0,
                                         Date(), CallabilitySchedule(), ex, exCalendar);
        };
        tried("callable: plain", [&] { return flows(bond(Period(), Calendar())); });
        tried("callable: ex-coupon", [&] { return flows(bond(7 * Days, NullCalendar())); });
        tried("callable: ex-coupon without a calendar",
              [&] { return flows(bond(7 * Days, Calendar())); });
    }

    // catastrophe
    {
        const auto risk = ext::make_shared<DigitalNotionalRisk>(
            ext::make_shared<NoOffset>(), 1.0e9);
        const auto bond = [&](const std::vector<Rate>& caps, const std::vector<Rate>& floors) {
            return FloatingCatBond(2, 100.0, schedule, index, Actual360(), risk,
                                   ModifiedFollowing, 2, {1.0}, {0.05}, caps, floors);
        };
        const auto fromDates = [&](const std::vector<Rate>& caps, const std::vector<Rate>& floors,
                                   const Date& stub, DateGeneration::Rule rule) {
            return FloatingCatBond(2, 100.0, Date(20, November, 2015), Date(7, October, 2018),
                                   Semiannual, target, index, Actual360(), risk, Following,
                                   ModifiedFollowing, 2, {1.0}, {0.05}, caps, floors, false, 100.0,
                                   Date(), stub, rule, false);
        };
        const auto priced = [&](FloatingCatBond b) {
            setCouponPricer(b.cashflows(), pricer(0.20));
            return flows(b);
        };
        tried("cat: plain", [&] { return flows(bond({}, {})); });
        tried("cat: caps", [&] { return priced(bond({0.081}, {})); });
        tried("cat: caps without a pricer", [&] { return flows(bond({0.081}, {})); });
        tried("cat: collars from dates", [&] {
            return priced(fromDates({0.083}, {0.075}, Date(), DateGeneration::Backward));
        });
        for (const auto rule :
             {DateGeneration::Backward, DateGeneration::Forward, DateGeneration::Zero,
              DateGeneration::ThirdWednesday, DateGeneration::ThirdWednesdayInclusive,
              DateGeneration::Twentieth, DateGeneration::TwentiethIMM, DateGeneration::OldCDS,
              DateGeneration::CDS, DateGeneration::CDS2015}) {
            const Date stub = rule == DateGeneration::Backward ? Date(9, March, 2018)
                              : rule == DateGeneration::Twentieth ? Date()
                                                                  : Date(9, March, 2016);
            tried("cat: rule " + std::to_string(Integer(rule)),
                  [&] { return flows(fromDates({}, {}, stub, rule)); });
        }
    }

    // which changes a bond hears of
    {
        const auto heard = [&](Bond& bond) {
            bond.setPricingEngine(ext::make_shared<DiscountingBondEngine>(curve));
            setCouponPricer(bond.cashflows(), pricer(0.20));
            json all = json::array({bond.NPV()});
            Flag flag;
            flag.registerWith(ext::shared_ptr<Bond>(&bond, [](Bond*) {}));
            setCouponPricer(bond.cashflows(), pricer(0.40));
            all.push_back(flag.isUp());
            all.push_back(bond.NPV());
            quote->setValue(0.031);
            all.push_back(flag.isUp());
            all.push_back(bond.NPV());
            quote->setValue(0.03);
            return all;
        };
        FloatingRateBond floating(2, 100.0, schedule, index, Actual360(), ModifiedFollowing, 2,
                                  {1.0}, {0.0}, {0.031});
        tried("heard: floating", [&] { return heard(floating); });
        AmortizingFloatingRateBond amortizing(2, notionals, schedule, index, Actual360(),
                                              ModifiedFollowing, 2, {1.0}, {0.0}, {0.031});
        tried("heard: amortizing floating", [&] { return heard(amortizing); });
        const auto leg = Leg(floating.cashflows().begin(), floating.cashflows().end() - 1);
        Bond base(2, target, Date(), leg);
        tried("heard: a bond of flows", [&] { return heard(base); });
    }

    // French amortization
    const std::vector<std::pair<std::string, Period>> lengths = {
        {"30Y", 30 * Years}, {"5Y", 5 * Years},     {"18M", 18 * Months}, {"13M", 13 * Months},
        {"52W", 52 * Weeks}, {"10W", 10 * Weeks},   {"364D", 364 * Days}, {"90D", 90 * Days}};
    for (const auto& length : lengths) {
        for (const auto frequency :
             {Annual, Semiannual, EveryFourthMonth, Quarterly, Bimonthly, Monthly, EveryFourthWeek,
              Biweekly, Weekly, Daily, OtherFrequency}) {
            const std::string name = length.first + " " + std::to_string(Integer(frequency));
            tried("notionals: " + name, [&] {
                const auto n = sinkingNotionals(length.second, frequency, 0.05, 100.0);
                return json::array({n.size(), n[0], n[1], n[n.size() / 2], n[n.size() - 2]});
            });
            tried("schedule: " + name, [&] {
                const auto s = sinkingSchedule(today, length.second, frequency, NullCalendar());
                return json::array({s.size(), s.date(0).serialNumber(), s.date(1).serialNumber(),
                                    s.endDate().serialNumber()});
            });
        }
    }
    tried("notionals: no interest", [&] {
        return json(sinkingNotionals(1 * Years, Quarterly, 0.0, 100.0));
    });

    // what the arguments of a callable bond refuse, one after the other
    {
        CallableBond::arguments a;
        a.redemption = Null<Real>();
        const auto checked = [&] { a.validate(); return json("no error"); };
        tried("callable arguments: no settlement date", checked);
        a.settlementDate = today;
        tried("callable arguments: no redemption", checked);
        a.redemption = -0.5;
        tried("callable arguments: negative redemption", checked);
        a.redemption = 100.0;
        a.callabilityDates = {today};
        tried("callable arguments: callability", checked);
        a.callabilityPrices = {100.0};
        a.couponDates = {today};
        tried("callable arguments: coupons", checked);
        a.couponAmounts = {1.0};
        tried("callable arguments: complete", checked);
    }

    out.write();
    return 0;
}
