// migration-harness/cpp/probes/instruments/make_ois_probe.cpp
// Swaps built by MakeOIS: dates, fixed rate and results for the defaults and for every with...() method, once from an
// ordinary start date and once from the last business day of a month.

#include <ql/version.hpp>
#include <ql/indexes/ibor/corra.hpp>
#include <ql/indexes/ibor/eonia.hpp>
#include <ql/indexes/ibor/estr.hpp>
#include <ql/indexes/ibor/sofr.hpp>
#include <ql/indexes/ibor/sonia.hpp>
#include <ql/instruments/makeois.hpp>
#include <ql/pricingengines/swap/discountingswapengine.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/unitedkingdom.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <ql/time/daycounters/thirty360.hpp>
#include <functional>
#include <string>
#include "../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {

    json serials(const std::vector<Date>& dates) {
        json out = json::array();
        for (const Date& d : dates)
            out.push_back(d.serialNumber());
        return out;
    }

    json payments(const Leg& leg) {
        json out = json::array();
        for (const auto& cf : leg)
            out.push_back(cf->date().serialNumber());
        return out;
    }

    json value(const std::function<Real()>& f) {
        try {
            return f();
        } catch (const Error&) {
            return "not available";
        }
    }

    json describe(const MakeOIS& make) {
        try {
            const ext::shared_ptr<OvernightIndexedSwap> swap = make;
            return json{{"type", swap->type() == Swap::Payer ? "Payer" : "Receiver"},
                        {"nominal", swap->nominal()},
                        {"fixed_rate", swap->fixedRate()},
                        {"spread", swap->spread()},
                        {"start", swap->startDate().serialNumber()},
                        {"maturity", swap->maturityDate().serialNumber()},
                        {"fixed_dates", serials(swap->fixedSchedule().dates())},
                        {"overnight_dates", serials(swap->overnightSchedule().dates())},
                        {"fixed_payments", payments(swap->fixedLeg())},
                        {"overnight_payments", payments(swap->overnightLeg())},
                        {"npv", value([&] { return swap->NPV(); })},
                        {"fixed_npv", value([&] { return swap->fixedLegNPV(); })},
                        {"overnight_npv", value([&] { return swap->overnightLegNPV(); })},
                        {"fixed_bps", value([&] { return swap->fixedLegBPS(); })},
                        {"overnight_bps", value([&] { return swap->overnightLegBPS(); })},
                        {"fair_rate", value([&] { return swap->fairRate(); })}};
        } catch (const Error& e) {
            return json{{"error", e.what()}};
        }
    }

}

int main() {
    ReferenceWriter out("instruments/make_ois", QL_VERSION, "make_ois_probe");
    Handle<YieldTermStructure> forward, discount;

    const auto index = [&](const std::string& name) -> ext::shared_ptr<OvernightIndex> {
        if (name == "Sofr") return ext::make_shared<Sofr>(forward);
        if (name == "Sonia") return ext::make_shared<Sonia>(forward);
        if (name == "Corra") return ext::make_shared<Corra>(forward);
        if (name == "Eonia") return ext::make_shared<Eonia>(forward);
        return ext::make_shared<Estr>(forward);
    };
    const auto run = [&](const std::string& indexName, const Date& today, const Period& tenor,
                         const std::string& method, const std::function<void(MakeOIS&)>& apply,
                         Rate rate = Null<Rate>(), const Period& forwardStart = 0 * Days) {
        Settings::instance().evaluationDate() = today;
        forward = Handle<YieldTermStructure>(ext::make_shared<FlatForward>(today, 0.035, Actual365Fixed()));
        discount = Handle<YieldTermStructure>(ext::make_shared<FlatForward>(today, 0.020, Actual365Fixed()));
        MakeOIS make(tenor, index(indexName), rate, forwardStart);
        apply(make);
        json in{{"index", indexName},
                {"evaluation", today.serialNumber()},
                {"tenor_months", tenor.length()},
                {"method", method},
                {"forward_days", forwardStart.length()}};
        if (rate != Null<Rate>())
            in["rate"] = rate;
        out.addCase(indexName + "/" + std::to_string(today.serialNumber()) + "/" + method, in, describe(make));
    };
    const auto nothing = [](MakeOIS&) {};

    // the settlement days each index gives by default, also from days that are not business days
    for (const std::string name : {"Sofr", "Sonia", "Corra", "Eonia", "Estr"})
        for (const Date& today : {Date(18, February, 2025), Date(10, May, 2025), Date(31, August, 2025)})
            run(name, today, 12 * Months, "defaults", nothing);

    // the Thursday before Easter, and two days before 29 August 2025, the last business day of its month
    struct Start { Date today, effective, termination, weekend; };
    for (const Start& s :
         {Start{Date(17, April, 2025), Date(5, May, 2025), Date(18, November, 2026), Date(19, September, 2026)},
          Start{Date(27, August, 2025), Date(31, October, 2025), Date(30, April, 2027), Date(31, January, 2027)}}) {
        const std::vector<std::pair<std::string, std::function<void(MakeOIS&)>>> methods{
            {"withTenor", nothing},
            {"receiveFixed", [](MakeOIS& m) { m.receiveFixed(); }},
            {"receiveFixed false", [](MakeOIS& m) { m.withType(Swap::Receiver).receiveFixed(false); }},
            {"withType", [](MakeOIS& m) { m.withType(Swap::Receiver); }},
            {"withNominal", [](MakeOIS& m) { m.withNominal(250.0); }},
            {"withSettlementDays 0", [](MakeOIS& m) { m.withSettlementDays(0); }},
            {"withSettlementDays 5", [](MakeOIS& m) { m.withSettlementDays(5); }},
            {"withEffectiveDate", [&](MakeOIS& m) { m.withEffectiveDate(s.effective); }},
            {"withTerminationDate", [&](MakeOIS& m) { m.withTerminationDate(s.termination); }},
            {"withTerminationDate taken back",
             [&](MakeOIS& m) { m.withTerminationDate(s.termination).withTerminationDate(Date()); }},
            {"both dates",
             [&](MakeOIS& m) { m.withEffectiveDate(s.effective).withTerminationDate(s.termination); }},
            {"settlement days and effective date",
             [&](MakeOIS& m) { m.withSettlementDays(2).withEffectiveDate(s.effective); }},
            {"effective date taken back",
             [&](MakeOIS& m) { m.withEffectiveDate(s.effective).withSettlementDays(3).withEffectiveDate(Date()); }},
            {"withRule", [&](MakeOIS& m) { m.withRule(DateGeneration::Forward); }},
            {"withRule Zero", [&](MakeOIS& m) { m.withRule(DateGeneration::Zero); }},
            {"withFixedLegRule", [&](MakeOIS& m) { m.withFixedLegRule(DateGeneration::Forward); }},
            {"withFixedLegRule Zero", [&](MakeOIS& m) { m.withFixedLegRule(DateGeneration::Zero); }},
            {"withOvernightLegRule", [&](MakeOIS& m) { m.withOvernightLegRule(DateGeneration::Forward); }},
            {"withOvernightLegRule Zero", [&](MakeOIS& m) { m.withOvernightLegRule(DateGeneration::Zero); }},
            {"withPaymentFrequency", [](MakeOIS& m) { m.withPaymentFrequency(Quarterly); }},
            {"withPaymentFrequency EveryFourthWeek",
             [](MakeOIS& m) { m.withPaymentFrequency(EveryFourthWeek); }},
            {"withPaymentFrequency Once", [](MakeOIS& m) { m.withPaymentFrequency(Once); }},
            {"withFixedLegPaymentFrequency", [](MakeOIS& m) { m.withFixedLegPaymentFrequency(Semiannual); }},
            {"withFixedLegPaymentFrequency Once", [](MakeOIS& m) { m.withFixedLegPaymentFrequency(Once); }},
            {"withOvernightLegPaymentFrequency", [](MakeOIS& m) { m.withOvernightLegPaymentFrequency(Quarterly); }},
            {"withPaymentAdjustment",
             [&](MakeOIS& m) {
                 m.withTerminationDate(s.weekend).withTerminationDateConvention(Unadjusted).withPaymentAdjustment(
                     Unadjusted);
             }},
            {"withPaymentLag", [](MakeOIS& m) { m.withPaymentLag(2); }},
            {"withPaymentCalendar",
             [](MakeOIS& m) {
                 m.withPaymentFrequency(Bimonthly).withPaymentLag(3).withPaymentCalendar(UnitedKingdom());
             }},
            {"withCalendar",
             [](MakeOIS& m) { m.withPaymentFrequency(Bimonthly).withPaymentLag(3).withCalendar(UnitedKingdom()); }},
            {"withFixedLegCalendar",
             [](MakeOIS& m) {
                 m.withPaymentFrequency(Bimonthly).withPaymentLag(3).withFixedLegCalendar(UnitedKingdom());
             }},
            {"withOvernightLegCalendar",
             [](MakeOIS& m) {
                 m.withPaymentFrequency(Bimonthly).withPaymentLag(3).withOvernightLegCalendar(UnitedKingdom());
             }},
            {"withConvention", [](MakeOIS& m) { m.withPaymentFrequency(Bimonthly).withConvention(Preceding); }},
            {"withFixedLegConvention",
             [](MakeOIS& m) { m.withPaymentFrequency(Bimonthly).withFixedLegConvention(Preceding); }},
            {"withOvernightLegConvention",
             [](MakeOIS& m) { m.withPaymentFrequency(Bimonthly).withOvernightLegConvention(Preceding); }},
            {"withTerminationDateConvention",
             [&](MakeOIS& m) { m.withTerminationDate(s.weekend).withTerminationDateConvention(Preceding); }},
            {"withFixedLegTerminationDateConvention",
             [&](MakeOIS& m) { m.withTerminationDate(s.weekend).withFixedLegTerminationDateConvention(Unadjusted); }},
            {"withOvernightLegTerminationDateConvention",
             [&](MakeOIS& m) {
                 m.withTerminationDate(s.weekend).withOvernightLegTerminationDateConvention(Unadjusted);
             }},
            {"withEndOfMonth", [](MakeOIS& m) { m.withPaymentFrequency(Bimonthly).withEndOfMonth(); }},
            {"withEndOfMonth false", [](MakeOIS& m) { m.withPaymentFrequency(Bimonthly).withEndOfMonth(false); }},
            {"withFixedLegEndOfMonth",
             [](MakeOIS& m) { m.withPaymentFrequency(Bimonthly).withFixedLegEndOfMonth(); }},
            {"withOvernightLegEndOfMonth",
             [](MakeOIS& m) { m.withPaymentFrequency(Bimonthly).withOvernightLegEndOfMonth(); }},
            {"withMaturityEndOfMonth", [](MakeOIS& m) { m.withMaturityEndOfMonth(); }},
            {"withMaturityEndOfMonth false",
             [](MakeOIS& m) { m.withEndOfMonth(true).withMaturityEndOfMonth(false); }},
            {"withFixedLegDayCount",
             [](MakeOIS& m) { m.withFixedLegDayCount(Thirty360(Thirty360::BondBasis)); }},
            {"withOvernightLegSpread", [](MakeOIS& m) { m.withOvernightLegSpread(0.0015); }},
            {"withDiscountingTermStructure", [&](MakeOIS& m) { m.withDiscountingTermStructure(discount); }},
            {"withPricingEngine",
             [&](MakeOIS& m) { m.withPricingEngine(ext::make_shared<DiscountingSwapEngine>(discount)); }},
            {"engine after curve",
             [&](MakeOIS& m) {
                 m.withDiscountingTermStructure(forward).withPricingEngine(
                     ext::make_shared<DiscountingSwapEngine>(discount));
             }},
            {"curve after engine",
             [&](MakeOIS& m) {
                 m.withPricingEngine(ext::make_shared<DiscountingSwapEngine>(discount))
                     .withDiscountingTermStructure(forward);
             }},
            {"withTelescopicValueDates", [](MakeOIS& m) { m.withTelescopicValueDates(true); }},
            {"withAveragingMethod", [](MakeOIS& m) { m.withAveragingMethod(RateAveraging::Simple); }},
            {"withLookbackDays", [](MakeOIS& m) { m.withLookbackDays(2); }},
            {"withLockoutDays", [](MakeOIS& m) { m.withLookbackDays(2).withLockoutDays(2); }},
            {"withObservationShift", [](MakeOIS& m) { m.withLookbackDays(2).withObservationShift(); }},
            {"withFixedRate", [](MakeOIS& m) { m.withFixedRate(0.025); }},
            {"withForwardStart", [](MakeOIS& m) { m.withForwardStart(121 * Days); }},
            {"withForwardStart, backward", [](MakeOIS& m) { m.withFixedRate(0.03).withForwardStart(-33 * Days); }},
            {"withSettlementCalendar",
             [](MakeOIS& m) { m.withSettlementDays(3).withSettlementCalendar(UnitedKingdom()); }},
            {"withRoundingPrecision", [](MakeOIS& m) { m.withRoundingPrecision(4); }},
            {"withRoundingPrecision 0", [](MakeOIS& m) { m.withRoundingPrecision(0); }},
            {"withRoundingPrecision 16", [](MakeOIS& m) { m.withRoundingPrecision(16); }},
            {"withRoundingPrecision 17", [](MakeOIS& m) { m.withRoundingPrecision(17); }},
            {"withRoundingPrecision negative", [](MakeOIS& m) { m.withRoundingPrecision(-1); }},
            {"withRoundingPrecision taken back",
             [](MakeOIS& m) { m.withRoundingPrecision(4).withRoundingPrecision(std::nullopt); }}};
        for (const auto& [method, apply] : methods)
            run("Sofr", s.today, 18 * Months, method, apply);
        run("Sofr", s.today, 18 * Months, "fixed rate", nothing, 0.03);
        run("Sofr", s.today, 18 * Months, "fixed rate, forward start", nothing, 0.03, 60 * Days);
        run("Sofr", s.today, 18 * Months, "forward start", nothing, Null<Rate>(), 121 * Days);
        // starts before the evaluation date, without the fixings to price it
        run("Sofr", s.today, 18 * Months, "backward start", nothing, 0.03, -33 * Days);
    }

    // From the Saturday before the Monday that is a holiday in London and not in New York, and from that Monday: the
    // calendar of the settlement days gives the spot date, that of the overnight leg adjusts a forward start.
    for (const Date& today : {Date(3, May, 2025), Date(5, May, 2025)})
        for (Natural days : {0, 1, 2})
            for (const Period& forwardStart : {0 * Days, 9 * Days, -2 * Days}) {
                const std::string name = "withSettlementDays " + std::to_string(days) + ", forward start " +
                                         std::to_string(forwardStart.length());
                run("Sofr", today, 12 * Months, name, [=](MakeOIS& m) { m.withSettlementDays(days); }, 0.03,
                    forwardStart);
                run("Sofr", today, 12 * Months, name + ", withSettlementCalendar",
                    [=](MakeOIS& m) { m.withSettlementDays(days).withSettlementCalendar(UnitedKingdom()); }, 0.03,
                    forwardStart);
            }

    // a coupon paid today: the engines MakeOIS makes leave it out whatever the settings say
    {
        const Date today(20, May, 2025);
        const Sofr sofr;
        for (Date d(20, March, 2025); d < today; ++d)
            if (sofr.isValidFixingDate(d))
                ext::make_shared<Sofr>()->addFixing(d, 0.04);
        Settings::instance().includeReferenceDateEvents() = true;
        const auto dates = [](MakeOIS& m) {
            m.withEffectiveDate(Date(20, March, 2025)).withTerminationDate(Date(20, November, 2025))
                .withPaymentFrequency(Monthly);
        };
        run("Sofr", today, 12 * Months, "coupon today", dates, 0.03);
        run("Sofr", today, 12 * Months, "coupon today, withDiscountingTermStructure",
            [&](MakeOIS& m) { dates(m); m.withDiscountingTermStructure(discount); }, 0.03);
        run("Sofr", today, 12 * Months, "coupon today, withPricingEngine",
            [&](MakeOIS& m) {
                dates(m);
                m.withPricingEngine(ext::make_shared<DiscountingSwapEngine>(discount));
            }, 0.03);
        Settings::instance().includeReferenceDateEvents() = false;
    }

    // an index without a curve
    {
        Settings::instance().evaluationDate() = Date(17, April, 2025);
        out.addCase("no curve/fixed rate", json::object(),
                    describe(MakeOIS(1 * Years, ext::make_shared<Sofr>(), 0.03)));
        out.addCase("no curve/fair rate", json::object(), describe(MakeOIS(1 * Years, ext::make_shared<Sofr>())));
    }
    out.write();
    return 0;
}
