// migration-harness/cpp/probes/cashflows/yoy_inflation_leg_probe.cpp
// Every argument of yoyInflationLeg: the coupons that it builds, their rates with the pricer that the leg gives them
// or, for caps and floors, with one that is set afterwards, and the arguments that it refuses. All fixings are known.

#include <ql/version.hpp>
#include <ql/cashflows/capflooredinflationcoupon.hpp>
#include <ql/cashflows/fixedratecoupon.hpp>
#include <ql/cashflows/inflationcouponpricer.hpp>
#include <ql/cashflows/yoyinflationcoupon.hpp>
#include <ql/indexes/inflation/ukrpi.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/volatility/inflation/yoyinflationoptionletvolatilitystructure.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <ql/time/schedule.hpp>
#include <functional>
#include <string>
#include "../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {
    json optional(Rate r) { return r == Null<Rate>() ? json() : json(r); }
}

int main() {
    ReferenceWriter out("cashflows/yoy_inflation_leg", QL_VERSION, "yoy_inflation_leg_probe");
    Settings::instance().evaluationDate() = Date(16, September, 2015);
    const DayCounter act365 = Actual365Fixed();
    const Calendar target = TARGET();
    const Period lag = 3 * Months;

    auto rpi = ext::make_shared<UKRPI>();
    Real fixing = 230.0;
    for (Date d(1, January, 2010); d < Date(1, August, 2015); d += 1 * Months) {
        rpi->addFixing(d, fixing);
        fixing += d.month() % 3 == 0 ? 1.7 : 0.4;
    }
    auto index = ext::make_shared<YoYInflationIndex>(rpi);

    // three years, the first of which is short and the last long
    const Schedule regular(Date(16, March, 2012), Date(16, March, 2015), 1 * Years, target, Unadjusted, Unadjusted,
                           DateGeneration::Forward, false);
    const Schedule irregular({Date(20, June, 2011), Date(16, March, 2012), Date(16, March, 2013), Date(15, May, 2014)},
                             target, ModifiedFollowing, Unadjusted, 1 * Years, DateGeneration::Forward, false,
                             {false, true, false});
    typedef std::vector<Real> Reals;

    auto volatility = ext::make_shared<ConstantYoYOptionletVolatility>(0.1, 0, target, ModifiedFollowing, act365, lag,
                                                                       Monthly, false);
    auto capPricer = ext::make_shared<BlackYoYInflationCouponPricer>(
        Handle<YoYOptionletVolatilitySurface>(volatility), Handle<YieldTermStructure>());

    auto add = [&](const std::string& name, const std::function<Leg()>& make) {
        json result;
        try {
            json coupons = json::array();
            for (const auto& flow : make()) {
                auto c = ext::dynamic_pointer_cast<Coupon>(flow);
                json j{{"date", c->date().serialNumber()}, {"nominal", c->nominal()},
                       {"start", c->accrualStartDate().serialNumber()}, {"end", c->accrualEndDate().serialNumber()},
                       {"referenceStart", c->referencePeriodStart().serialNumber()},
                       {"referenceEnd", c->referencePeriodEnd().serialNumber()}};
                auto rate = [&] {
                    try {
                        return json(c->rate());
                    } catch (std::exception& e) {
                        return json(e.what());
                    }
                };
                if (auto yoy = ext::dynamic_pointer_cast<YoYInflationCoupon>(flow)) {
                    j["fixingDays"] = yoy->fixingDays();
                    j["gearing"] = yoy->gearing();
                    j["spread"] = yoy->spread();
                    j["interpolation"] = static_cast<int>(yoy->interpolation());
                }
                j["rate"] = rate();
                if (auto capped = ext::dynamic_pointer_cast<CappedFlooredYoYInflationCoupon>(flow)) {
                    j["type"] = "capped";
                    j["cap"] = optional(capped->cap());
                    j["floor"] = optional(capped->floor());
                    capped->setPricer(capPricer);
                    j["rate with a pricer"] = rate();
                } else {
                    j["type"] = ext::dynamic_pointer_cast<FixedRateCoupon>(flow) != nullptr ? "fixed" : "plain";
                }
                coupons.push_back(j);
            }
            result["coupons"] = coupons;
        } catch (std::exception& e) {
            result["throws"] = e.what();
        }
        out.addCase(name, json::object(), result);
    };
    auto leg = [&](const Schedule& s, CPI::InterpolationType i = CPI::Flat) {
        return yoyInflationLeg(s, target, index, lag, i).withNotionals(100.0).withPaymentDayCounter(act365);
    };

    add("plain", [&]() -> Leg { return leg(regular); });
    add("irregular periods", [&]() -> Leg { return leg(irregular); });
    add("linear interpolation", [&]() -> Leg { return leg(regular, CPI::Linear); });
    add("payment adjustment", [&]() -> Leg { return leg(regular).withPaymentAdjustment(Preceding); });
    add("one of each", [&]() -> Leg {
        return leg(regular).withGearings(0.5).withSpreads(0.01).withFixingDays(2).withCaps(0.03).withFloors(0.01);
    });
    add("several notionals", [&]() -> Leg { return leg(regular).withNotionals(Reals{100.0, 80.0}); });
    add("several gearings, spreads and fixing days", [&]() -> Leg {
        return leg(regular).withGearings(Reals{1.0, 0.0, 2.0}).withSpreads(Reals{0.001, 0.002})
            .withFixingDays(std::vector<Natural>{1, 2, 3});
    });
    add("cap", [&]() -> Leg { return leg(regular).withCaps(0.03); });
    add("floor", [&]() -> Leg { return leg(regular).withFloors(0.035); });
    add("caps of some coupons", [&]() -> Leg {
        return leg(regular).withCaps(Reals{0.03, Null<Rate>()}).withFloors(Reals{Null<Rate>(), Null<Rate>(), 0.01});
    });
    add("negative gearing", [&]() -> Leg {
        return leg(regular).withGearings(-1.0).withSpreads(0.05).withCaps(0.03).withFloors(0.01);
    });
    add("no gearing", [&]() -> Leg {
        return leg(irregular).withGearings(0.0).withSpreads(Reals{0.005, 0.02, 0.05}).withCaps(0.03).withFloors(0.01);
    });
    add("no gearing, no spread", [&]() -> Leg { return leg(regular).withGearings(0.0); });

    auto bare = [&] { return yoyInflationLeg(regular, target, index, lag, CPI::Flat); };
    const Reals four(4, 0.02);
    add("no arguments", [&]() -> Leg { return bare(); });
    add("no day counter", [&]() -> Leg { return bare().withNotionals(100.0); });
    add("no notional", [&]() -> Leg { return bare().withPaymentDayCounter(act365); });
    add("too many notionals", [&]() -> Leg { return leg(regular).withNotionals(four); });
    add("too many gearings", [&]() -> Leg { return leg(regular).withGearings(four); });
    add("too many spreads", [&]() -> Leg { return leg(regular).withSpreads(four); });
    add("too many caps", [&]() -> Leg { return leg(regular).withCaps(four); });
    add("too many floors", [&]() -> Leg { return leg(regular).withFloors(four); });
    add("too many fixing days", [&]() -> Leg {
        return leg(regular).withFixingDays(std::vector<Natural>{0, 1, 2, 3});
    });
    add("cap below the floor", [&]() -> Leg { return leg(regular).withCaps(0.01).withFloors(0.0234567); });
    add("no payment calendar", [&]() -> Leg {
        return yoyInflationLeg(regular, Calendar(), index, lag, CPI::Flat).withNotionals(100.0)
            .withPaymentDayCounter(act365);
    });

    out.write();
    return 0;
}
