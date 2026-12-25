// migration-harness/cpp/probes/instruments/overnight_indexed_swap_legs_probe.cpp
// Payment dates, amounts and results of both legs of OvernightIndexedSwap, for each of its four constructors, with and
// without a payment lag, a payment calendar and a payment convention that differ from those of the schedules.

#include <ql/version.hpp>
#include <ql/indexes/ibor/sofr.hpp>
#include <ql/instruments/overnightindexedswap.hpp>
#include <ql/pricingengines/swap/discountingswapengine.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/calendars/unitedkingdom.hpp>
#include <ql/time/calendars/unitedstates.hpp>
#include <ql/time/daycounters/actual360.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <string>
#include "../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {

    std::string name(BusinessDayConvention c) {
        switch (c) {
          case Following: return "Following";
          case ModifiedFollowing: return "ModifiedFollowing";
          case Preceding: return "Preceding";
          case ModifiedPreceding: return "ModifiedPreceding";
          case Unadjusted: return "Unadjusted";
          default: QL_FAIL("no name");
        }
    }

    json leg(const Leg& l) {
        json out = json::array();
        for (const auto& cf : l)
            out.push_back(json{{"date", cf->date().serialNumber()}, {"amount", cf->amount()}});
        return out;
    }

    template <class... Args>
    json results(const Handle<YieldTermStructure>& discount, Args&&... args) {
        ext::shared_ptr<OvernightIndexedSwap> built;
        try {
            built = ext::make_shared<OvernightIndexedSwap>(std::forward<Args>(args)...);
        } catch (const Error& e) {
            return json{{"error", e.what()}};
        }
        OvernightIndexedSwap& swap = *built;
        swap.setPricingEngine(ext::make_shared<DiscountingSwapEngine>(discount));
        return json{{"payment_convention", name(swap.paymentConvention())},
                    {"payment_calendar", swap.paymentCalendar().empty() ? "" : swap.paymentCalendar().name()},
                    {"payment_lag", swap.paymentLag()},
                    {"fixed", leg(swap.fixedLeg())},
                    {"overnight", leg(swap.overnightLeg())},
                    {"npv", swap.NPV()},
                    {"fixed_npv", swap.fixedLegNPV()},
                    {"overnight_npv", swap.overnightLegNPV()},
                    {"fixed_bps", swap.fixedLegBPS()},
                    {"overnight_bps", swap.overnightLegBPS()},
                    {"fair_rate", swap.fairRate()},
                    {"fair_spread", swap.fairSpread()}};
    }

}

int main() {
    ReferenceWriter out("instruments/overnight_indexed_swap_legs", QL_VERSION, "overnight_indexed_swap_legs_probe");
    const Date today(5, February, 2025);
    Settings::instance().evaluationDate() = today;
    const Handle<YieldTermStructure> forward(ext::make_shared<FlatForward>(today, 0.035, Actual365Fixed()));
    const Handle<YieldTermStructure> discount(ext::make_shared<FlatForward>(today, 0.030, Actual365Fixed()));
    const auto index = ext::make_shared<Sofr>(forward);
    const DayCounter dc = Actual360();
    const Rate rate = 0.0325;
    const Spread spread = 0.0010;

    // 18 April 2025 is Good Friday; 31 May 2025 and 31 May 2026 are weekend days at the end of a month
    const auto schedule = [&](const Date& start, const Period& tenor, const Calendar& calendar,
                              BusinessDayConvention convention) {
        return Schedule(start, start + 2 * Years, tenor, calendar, convention, convention, DateGeneration::Backward,
                        false);
    };
    const std::vector<Real> steps{100.0, 80.0, 60.0, 40.0};

    struct Payment { std::string name; Integer lag; BusinessDayConvention adjustment; Calendar calendar; };
    const std::vector<Payment> payments{
        {"lag 0", 0, Following, Calendar()},
        {"lag 2", 2, Following, Calendar()},
        {"lag 2 TARGET", 2, ModifiedFollowing, TARGET()},
        {"lag 0 TARGET", 0, Following, TARGET()},
        {"lag 0 UK preceding", 0, Preceding, UnitedKingdom()},
        {"lag 5 UK", 5, Preceding, UnitedKingdom()}};

    for (const Date& start : {Date(18, April, 2025), Date(31, May, 2025)})
        for (auto convention : {ModifiedFollowing, Unadjusted})
            for (const auto& p : payments) {
                const Schedule fixed = schedule(start, 1 * Years, UnitedStates(UnitedStates::SOFR), convention);
                const Schedule overnight = schedule(start, 6 * Months, UnitedKingdom(),
                                                    convention == ModifiedFollowing ? Following : convention);
                const json in{{"start", start.serialNumber()},
                              {"convention", name(convention)},
                              {"lag", p.lag},
                              {"adjustment", name(p.adjustment)},
                              {"calendar", p.calendar.empty() ? "" : p.calendar.name()}};
                const auto add = [&](const std::string& ctor, const json& expected) {
                    json inputs = in;
                    inputs["constructor"] = ctor;
                    out.addCase(ctor + "/" + std::to_string(start.serialNumber()) + "/" + name(convention) + "/" +
                                    p.name, inputs, expected);
                };
                add("nominal", results(discount, Swap::Payer, 100.0, overnight, rate, dc, index, spread, p.lag,
                                       p.adjustment, p.calendar));
                add("nominals", results(discount, Swap::Receiver, steps, overnight, rate, dc, index, spread, p.lag,
                                        p.adjustment, p.calendar));
                add("nominal, two schedules", results(discount, Swap::Payer, 100.0, fixed, rate, dc, overnight, index,
                                                      spread, p.lag, p.adjustment, p.calendar));
                add("nominals, two schedules",
                    results(discount, Swap::Receiver, std::vector<Real>{100.0, 60.0}, fixed, rate, dc, steps,
                            overnight, index, spread, p.lag, p.adjustment, p.calendar));
            }

    // every argument given
    struct Rates {
        std::string name;
        bool telescopic;
        RateAveraging::Type averaging;
        Natural lookback, lockout;
        bool shift;
    };
    for (const Rates& r : {Rates{"lookback", false, RateAveraging::Compound, 2, 1, true},
                           Rates{"simple", false, RateAveraging::Simple, Null<Natural>(), 0, false},
                           Rates{"telescopic", true, RateAveraging::Compound, Null<Natural>(), 0, false}}) {
        const Date start(18, April, 2025);
        const Schedule fixed = schedule(start, 1 * Years, UnitedStates(UnitedStates::SOFR), Unadjusted);
        const Schedule overnight = schedule(start, 6 * Months, UnitedKingdom(), Unadjusted);
        const auto add = [&](const std::string& ctor, const json& expected) {
            out.addCase("all arguments/" + r.name + "/" + ctor, json{{"constructor", ctor}, {"rates", r.name}},
                        expected);
        };
        add("nominal", results(discount, Swap::Payer, 100.0, overnight, rate, dc, index, spread, 3, Preceding,
                               TARGET(), r.telescopic, r.averaging, r.lookback, r.lockout, r.shift));
        add("nominals", results(discount, Swap::Payer, steps, overnight, rate, dc, index, spread, 3, Preceding,
                                TARGET(), r.telescopic, r.averaging, r.lookback, r.lockout, r.shift));
        add("nominal, two schedules",
            results(discount, Swap::Payer, 100.0, fixed, rate, dc, overnight, index, spread, 3, Preceding, TARGET(),
                    r.telescopic, r.averaging, r.lookback, r.lockout, r.shift));
        add("nominals, two schedules",
            results(discount, Swap::Payer, std::vector<Real>{100.0, 60.0}, fixed, rate, dc, steps, overnight, index,
                    spread, 3, Preceding, TARGET(), r.telescopic, r.averaging, r.lookback, r.lockout, r.shift));
    }
    out.write();
    return 0;
}
