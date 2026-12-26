// migration-harness/cpp/probes/instruments/exotic_swaps_probe.cpp
// Float-float and nonstandard swaps, and the swaptions on them: the legs and arguments they build,
// and what they refuse.

#include <ql/version.hpp>
#include <ql/cashflows/overnightindexedcoupon.hpp>
#include <ql/exercise.hpp>
#include <ql/experimental/coupons/swapspreadindex.hpp>
#include <ql/indexes/bmaindex.hpp>
#include <ql/indexes/ibor/euribor.hpp>
#include <ql/indexes/ibor/sofr.hpp>
#include <ql/indexes/swap/euriborswap.hpp>
#include <ql/instruments/floatfloatswaption.hpp>
#include <ql/instruments/multipleresetsswap.hpp>
#include <ql/instruments/nonstandardswaption.hpp>
#include <ql/instruments/overnightindexedswap.hpp>
#include <ql/instruments/swaption.hpp>
#include <ql/instruments/vanillaswap.hpp>
#include <ql/pricingengines/swap/discountingswapengine.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/volatility/swaption/swaptionconstantvol.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/calendars/unitedkingdom.hpp>
#include <ql/time/calendars/unitedstates.hpp>
#include <ql/time/daycounters/actual360.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <ql/time/daycounters/thirty360.hpp>
#include <functional>
#include "../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {

    using Reals = std::vector<Real>;
    const Real null = Null<Real>();

    struct BareArguments : PricingEngine::arguments {
        void validate() const override {}
    };

    json number(Real x) { return x == Null<Real>() ? json("null") : json(x); }

    json numbers(const Reals& xs) {
        json result = json::array();
        for (Real x : xs)
            result.push_back(number(x));
        return result;
    }

    json serials(const std::vector<Date>& dates) {
        json result = json::array();
        for (const auto& d : dates)
            result.push_back(d.serialNumber());
        return result;
    }

    json flags(const std::vector<bool>& bs) {
        json result = json::array();
        for (bool b : bs)
            result.push_back(b);
        return result;
    }

    json arguments(const FloatFloatSwap& swap) {
        FloatFloatSwap::arguments a;
        swap.setupArguments(&a);
        a.validate();
        return {{"type", int(a.type)},
                {"nominal1", numbers(a.nominal1)},
                {"nominal2", numbers(a.nominal2)},
                {"leg1_reset_dates", serials(a.leg1ResetDates)},
                {"leg1_fixing_dates", serials(a.leg1FixingDates)},
                {"leg1_pay_dates", serials(a.leg1PayDates)},
                {"leg2_reset_dates", serials(a.leg2ResetDates)},
                {"leg2_fixing_dates", serials(a.leg2FixingDates)},
                {"leg2_pay_dates", serials(a.leg2PayDates)},
                {"leg1_spreads", numbers(a.leg1Spreads)},
                {"leg2_spreads", numbers(a.leg2Spreads)},
                {"leg1_gearings", numbers(a.leg1Gearings)},
                {"leg2_gearings", numbers(a.leg2Gearings)},
                {"leg1_capped_rates", numbers(a.leg1CappedRates)},
                {"leg1_floored_rates", numbers(a.leg1FlooredRates)},
                {"leg2_capped_rates", numbers(a.leg2CappedRates)},
                {"leg2_floored_rates", numbers(a.leg2FlooredRates)},
                {"leg1_coupons", numbers(a.leg1Coupons)},
                {"leg2_coupons", numbers(a.leg2Coupons)},
                {"leg1_accrual_times", numbers(a.leg1AccrualTimes)},
                {"leg2_accrual_times", numbers(a.leg2AccrualTimes)},
                {"leg1_is_redemption_flow", flags(a.leg1IsRedemptionFlow)},
                {"leg2_is_redemption_flow", flags(a.leg2IsRedemptionFlow)}};
    }

    json arguments(const NonstandardSwap& swap) {
        NonstandardSwap::arguments a;
        swap.setupArguments(&a);
        a.validate();
        return {{"type", int(a.type)},
                {"fixed_nominal", numbers(a.fixedNominal)},
                {"floating_nominal", numbers(a.floatingNominal)},
                {"fixed_reset_dates", serials(a.fixedResetDates)},
                {"fixed_pay_dates", serials(a.fixedPayDates)},
                {"floating_accrual_times", numbers(a.floatingAccrualTimes)},
                {"floating_reset_dates", serials(a.floatingResetDates)},
                {"floating_fixing_dates", serials(a.floatingFixingDates)},
                {"floating_pay_dates", serials(a.floatingPayDates)},
                {"fixed_coupons", numbers(a.fixedCoupons)},
                {"fixed_rate", numbers(a.fixedRate)},
                {"floating_spreads", numbers(a.floatingSpreads)},
                {"floating_gearings", numbers(a.floatingGearings)},
                {"floating_coupons", numbers(a.floatingCoupons)},
                {"fixed_is_redemption_flow", flags(a.fixedIsRedemptionFlow)},
                {"floating_is_redemption_flow", flags(a.floatingIsRedemptionFlow)}};
    }

    json overnightCoupon(const ext::shared_ptr<CashFlow>& flow) {
        const auto c = ext::dynamic_pointer_cast<OvernightIndexedCoupon>(flow);
        return {{"fixing days", c->fixingDays()},
                {"lockout days", c->lockoutDays()},
                {"observation shift", c->applyObservationShift()},
                {"averaging", int(c->averagingMethod())},
                {"value dates", serials(c->valueDates())},
                {"fixing dates", serials(c->fixingDates())},
                {"rate", c->rate()}};
    }

    json floatFloatInspectors(const FloatFloatSwap& s) {
        return {{"nominal1", numbers(s.nominal1())},          {"nominal2", numbers(s.nominal2())},
                {"spread1", numbers(s.spread1())},            {"spread2", numbers(s.spread2())},
                {"gearing1", numbers(s.gearing1())},          {"gearing2", numbers(s.gearing2())},
                {"capped_rate1", numbers(s.cappedRate1())},   {"capped_rate2", numbers(s.cappedRate2())},
                {"floored_rate1", numbers(s.flooredRate1())}, {"floored_rate2", numbers(s.flooredRate2())}};
    }

}

int main() {
    ReferenceWriter out("instruments/exotic_swaps", QL_VERSION, "exotic_swaps_probe");
    const Date today(16, September, 2015);
    Settings::instance().evaluationDate() = today;
    const auto given = [&](const std::string& name, const std::function<json()>& f) {
        try {
            out.addCase(name, json::object(), f());
        } catch (const std::exception& e) {
            out.addCase(name, json::object(), json{{"error", e.what()}});
        }
    };
    const auto refused = [&](const std::string& name, const std::function<void()>& f) {
        given(name, [&]() -> json { f(); return "no error"; });
    };
    const Handle<YieldTermStructure> curve(ext::make_shared<FlatForward>(today, 0.03, Actual365Fixed()));
    const auto euribor3 = ext::make_shared<Euribor3M>(curve);
    const auto euribor6 = ext::make_shared<Euribor6M>(curve);
    const auto cms10 = ext::make_shared<EuriborSwapIsdaFixA>(10 * Years, curve);
    const auto cms2 = ext::make_shared<EuriborSwapIsdaFixA>(2 * Years, curve);
    const auto cmsSpread = ext::make_shared<SwapSpreadIndex>("spread", cms10, cms2);
    const auto bma = ext::make_shared<BMAIndex>(curve);
    const Date start(18, September, 2015), end(18, September, 2017);
    const auto schedule = [&](const Period& tenor, BusinessDayConvention c) {
        return Schedule(start, end, tenor, TARGET(), c, c, DateGeneration::Forward, false);
    };
    const Schedule half = schedule(6 * Months, ModifiedFollowing), year = schedule(1 * Years, Following);
    const DayCounter thirty = Thirty360(Thirty360::BondBasis);

    // ---- float against float

    const auto swap = [&](const Reals& nominal1, const Reals& nominal2, const Reals& gearing1, const Reals& spread1,
                          const Reals& cap1, const Reals& floor1, const Reals& gearing2, const Reals& spread2,
                          const Reals& cap2, const Reals& floor2) {
        return FloatFloatSwap(Swap::Payer, nominal1, nominal2, half, euribor6, Actual360(), year, euribor3,
                              Actual365Fixed(), true, true, gearing1, spread1, cap1, floor1, gearing2, spread2, cap2,
                              floor2);
    };
    const Reals n4(4, 1.0), n2(2, 1.0), one(1, 0.01), none;
    refused("float/size/nominal1", [&] { swap(n2, n2, none, none, none, none, none, none, none, none); });
    refused("float/size/nominal2", [&] { swap(n4, n4, none, none, none, none, none, none, none, none); });
    refused("float/size/gearing1", [&] { swap(n4, n2, one, none, none, none, none, none, none, none); });
    refused("float/size/gearing2", [&] { swap(n4, n2, none, none, none, none, one, none, none, none); });
    refused("float/size/capped rate1", [&] { swap(n4, n2, none, none, one, none, none, none, none, none); });
    refused("float/size/capped rate2", [&] { swap(n4, n2, none, none, none, none, none, none, one, none); });
    refused("float/size/floored rate1", [&] { swap(n4, n2, none, none, none, one, none, none, none, none); });
    refused("float/size/floored rate2", [&] { swap(n4, n2, none, none, none, none, none, none, none, one); });
    refused("float/size/too many spreads", [&] { swap(n4, n2, none, n4, none, none, none, n4, none, none); });
    const Reals first4{0.05, null, 0.05, 0.05}, later4{null, null, 0.05, null}, first2{0.04, null},
        later2{null, 0.0425};
    refused("float/null/capped rate1/first", [&] { swap(n4, n2, none, none, first4, none, none, none, none, none); });
    refused("float/null/capped rate1/later", [&] { swap(n4, n2, none, none, later4, none, none, none, none, none); });
    refused("float/null/capped rate2/first", [&] { swap(n4, n2, none, none, none, none, none, none, first2, none); });
    refused("float/null/capped rate2/later", [&] { swap(n4, n2, none, none, none, none, none, none, later2, none); });
    refused("float/null/floored rate1/first", [&] { swap(n4, n2, none, none, none, first4, none, none, none, none); });
    refused("float/null/floored rate1/later", [&] { swap(n4, n2, none, none, none, later4, none, none, none, none); });
    refused("float/null/floored rate2/first", [&] { swap(n4, n2, none, none, none, none, none, none, none, first2); });
    refused("float/null/floored rate2/later", [&] { swap(n4, n2, none, none, none, none, none, none, none, later2); });

    const auto single = [&](const ext::shared_ptr<InterestRateIndex>& i1,
                            const ext::shared_ptr<InterestRateIndex>& i2, Real cap1, Real floor1, Real cap2,
                            Real floor2, bool exchange) {
        return ext::make_shared<FloatFloatSwap>(Swap::Receiver, 100.0, 80.0, half, i1, Actual360(), year, i2,
                                                Actual365Fixed(), exchange, exchange, 0.0, 0.001, cap1, floor1, 2.0,
                                                -0.002, cap2, floor2);
    };
    refused("float/index1", [&] { single(bma, euribor3, null, null, null, null, false); });
    refused("float/index2", [&] { single(euribor3, bma, null, null, null, null, false); });
    refused("float/no index1", [&] { single(nullptr, euribor3, null, null, null, null, false); });

    const std::vector<std::pair<std::string, ext::shared_ptr<InterestRateIndex>>> indexes = {
        {"ibor", euribor6}, {"cms", cms10}, {"cms spread", cmsSpread}};
    for (const auto& i : indexes) {
        given("float/filled/" + i.first + "/plain",
              [&] { return arguments(*single(i.second, i.second, null, null, null, null, false)); });
        given("float/filled/" + i.first + "/capped and exchanged",
              [&] { return arguments(*single(i.second, i.second, 0.05, null, 0.06, 0.01, true)); });
        given("float/filled/" + i.first + "/floored",
              [&] { return arguments(*single(i.second, i.second, null, 0.01, null, 0.02, false)); });
    }
    given("float/inspectors", [&] {
        return floatFloatInspectors(*single(euribor6, euribor3, null, 0.01, 0.06, null, true));
    });
    const Reals steps1{100.0, 100.0, 80.0, 50.0}, steps2{120.0, 60.0};
    given("float/steps/arguments", [&] {
        return arguments(swap(steps1, steps2, {1.0, 0.0, 0.9, 0.8}, {0.001, 0.002, 0.003, 0.004}, none, none,
                              {1.1, 1.2}, {0.01}, none, none));
    });
    given("float/steps/inspectors", [&] {
        return floatFloatInspectors(swap(steps1, steps2, {1.0, 0.0, 0.9, 0.8}, {0.001, 0.002, 0.003, 0.004}, none,
                                         none, {1.1, 1.2}, {0.01}, none, none));
    });
    given("float/steps/values", [&]() -> json {
        FloatFloatSwap s = swap(steps1, steps2, none, {0.001, 0.002, 0.003, 0.004}, none, none, none, {0.01}, none,
                                none);
        s.setPricingEngine(ext::make_shared<DiscountingSwapEngine>(curve));
        return {s.NPV(), s.legNPV(0), s.legNPV(1), s.fairSpread1(), s.fairSpread2()};
    });
    given("float/payment conventions", [&]() -> json {
        const FloatFloatSwap given(Swap::Payer, 1.0, 1.0, half, euribor6, Actual360(), year, euribor3, Actual360(),
                                   false, false, 1.0, 0.0, null, null, 1.0, 0.0, null, null, Preceding, Unadjusted);
        const auto taken = single(euribor6, euribor3, null, null, null, null, false);
        return {int(given.paymentConvention1()), int(given.paymentConvention2()), int(taken->paymentConvention1()),
                int(taken->paymentConvention2())};
    });
    {
        using A = FloatFloatSwap::arguments;
        const auto check = [&](const std::string& name, const std::function<void(A&)>& f) {
            refused("float/arguments/" + name, [&] {
                A a;
                single(euribor6, euribor3, null, null, null, null, false)->setupArguments(&a);
                f(a);
                a.validate();
            });
        };
        check("nothing wrong", [](A&) {});
        check("leg1 reset dates", [](A& a) { a.leg1ResetDates.pop_back(); });
        check("leg1 fixing dates", [](A& a) { a.leg1FixingDates.pop_back(); });
        check("leg1 pay dates", [](A& a) { a.leg1PayDates.pop_back(); });
        check("leg1 spreads", [](A& a) { a.leg1Spreads.pop_back(); });
        check("leg1 gearings", [](A& a) { a.leg1Gearings.pop_back(); });
        check("leg1 capped rates", [](A& a) { a.leg1CappedRates.pop_back(); });
        check("leg1 floored rates", [](A& a) { a.leg1FlooredRates.pop_back(); });
        check("leg1 coupons", [](A& a) { a.leg1Coupons.pop_back(); });
        check("leg1 accrual times", [](A& a) { a.leg1AccrualTimes.pop_back(); });
        check("leg1 is redemption flow", [](A& a) { a.leg1IsRedemptionFlow.pop_back(); });
        check("leg2 reset dates", [](A& a) { a.leg2ResetDates.pop_back(); });
        check("leg2 fixing dates", [](A& a) { a.leg2FixingDates.pop_back(); });
        check("leg2 pay dates", [](A& a) { a.leg2PayDates.pop_back(); });
        check("leg2 spreads", [](A& a) { a.leg2Spreads.pop_back(); });
        check("leg2 gearings", [](A& a) { a.leg2Gearings.pop_back(); });
        check("leg2 capped rates", [](A& a) { a.leg2CappedRates.pop_back(); });
        check("leg2 floored rates", [](A& a) { a.leg2FlooredRates.pop_back(); });
        check("leg2 coupons", [](A& a) { a.leg2Coupons.pop_back(); });
        check("leg2 accrual times", [](A& a) { a.leg2AccrualTimes.pop_back(); });
        check("leg2 is redemption flow", [](A& a) { a.leg2IsRedemptionFlow.pop_back(); });
        check("index1", [](A& a) { a.index1 = nullptr; });
        check("index2", [](A& a) { a.index2 = nullptr; });
    }

    // ---- fixed against float, with terms for each period

    const auto nonstandard = [&](const Reals& nominal1, const Reals& nominal2, const Reals& rates,
                                 const Reals& gearings, const Reals& spreads, bool exchange) {
        return ext::make_shared<NonstandardSwap>(Swap::Payer, nominal1, nominal2, year, rates, thirty, half, euribor6,
                                                 gearings, spreads, Actual360(), exchange, exchange);
    };
    const Reals g4(4, 1.0), r2(2, 0.02), one1(1, 1.0);
    refused("nonstandard/size/fixed rate", [&] { nonstandard(n2, n4, r2, g4, g4, false); });
    refused("nonstandard/size/rates", [&] { nonstandard(n2, n4, one, g4, g4, false); });
    refused("nonstandard/size/fixed nominal", [&] { nonstandard(one1, n4, one, g4, g4, false); });
    refused("nonstandard/size/floating nominal", [&] { nonstandard(n2, n2, r2, n2, n2, false); });
    refused("nonstandard/size/spread", [&] { nonstandard(n2, n4, r2, g4, none, false); });
    refused("nonstandard/size/gearing", [&] { nonstandard(n2, n4, r2, one, g4, false); });
    given("nonstandard/filled/plain", [&] {
        return arguments(*nonstandard({100.0, 90.0}, {100.0, 95.0, 90.0, 85.0}, {0.02, 0.03}, {1.0, 0.0, 0.9, 0.8},
                                      {0.0, 0.001, 0.002, 0.003}, false));
    });
    given("nonstandard/filled/exchanged", [&] {
        return arguments(*nonstandard({100.0, 90.0}, {100.0, 100.0, 90.0, 85.0}, {0.02, 0.03}, {1.0, 0.0, 0.9, 0.8},
                                      {0.0, 0.001, 0.002, 0.003}, true));
    });
    given("nonstandard/values", [&]() -> json {
        const auto s = nonstandard({100.0, 90.0}, {100.0, 100.0, 90.0, 85.0}, {0.02, 0.03}, {1.0, 0.5, 0.9, 0.8},
                                   {0.0, 0.001, 0.002, 0.003}, true);
        s->setPricingEngine(ext::make_shared<DiscountingSwapEngine>(curve));
        return {s->NPV(), s->legNPV(0), s->legNPV(1), s->legBPS(0), s->legBPS(1)};
    });
    refused("nonstandard/spread of many", [&] { nonstandard(n2, n4, r2, g4, g4, false)->spread(); });
    refused("nonstandard/gearing of many", [&] { nonstandard(n2, n4, r2, g4, g4, false)->gearing(); });
    given("nonstandard/one spread", [&]() -> json {
        const NonstandardSwap s(Swap::Receiver, n2, n4, year, r2, thirty, half, euribor6, 0.0, 0.003, Actual360());
        return {{"spread", s.spread()},
                {"gearing", s.gearing()},
                {"spreads", s.spreads()},
                {"gearings", s.gearings()},
                {"payment convention", int(s.paymentConvention())}};
    });
    {
        using A = NonstandardSwap::arguments;
        const auto check = [&](const std::string& name, const std::function<void(A&)>& f) {
            refused("nonstandard/arguments/" + name, [&] {
                A a;
                nonstandard(n2, n4, r2, g4, g4, false)->setupArguments(&a);
                f(a);
                a.validate();
            });
        };
        check("nothing wrong", [](A&) {});
        check("fixed nominal", [](A& a) { a.fixedNominal.pop_back(); });
        check("fixed rate", [](A& a) { a.fixedRate.pop_back(); });
        check("floating nominal", [](A& a) { a.floatingNominal.pop_back(); });
        check("fixed reset dates", [](A& a) { a.fixedResetDates.pop_back(); });
        check("fixed coupons", [](A& a) { a.fixedCoupons.pop_back(); });
        check("floating reset dates", [](A& a) { a.floatingResetDates.pop_back(); });
        check("floating fixing dates", [](A& a) { a.floatingFixingDates.pop_back(); });
        check("floating accrual times", [](A& a) { a.floatingAccrualTimes.pop_back(); });
        check("floating spreads", [](A& a) { a.floatingSpreads.pop_back(); });
        check("floating coupons", [](A& a) { a.floatingCoupons.pop_back(); });
        check("floating gearings", [](A& a) { a.floatingGearings.pop_back(); });
        check("ibor index", [](A& a) { a.iborIndex = nullptr; });
    }
    const auto vanilla = ext::make_shared<VanillaSwap>(Swap::Receiver, 50.0, year, 0.025, thirty, half, euribor6,
                                                       0.004, Actual360(), Preceding);
    given("nonstandard/from a vanilla swap", [&]() -> json {
        const NonstandardSwap s(*vanilla);
        return {{"arguments", arguments(s)},
                {"spread", s.spread()},
                {"gearing", s.gearing()},
                {"payment convention", int(s.paymentConvention())}};
    });

    // a payment lag, a payment calendar, and overnight coupons

    const auto sofr = ext::make_shared<Sofr>(curve);
    const auto priced = [&](NonstandardSwap s) -> json {
        s.setPricingEngine(ext::make_shared<DiscountingSwapEngine>(curve));
        return {{"arguments", arguments(s)},
                {"payment convention", int(s.paymentConvention())},
                {"payment lag", s.paymentLag()},
                {"payment calendar", s.paymentCalendar().empty() ? "" : s.paymentCalendar().name()},
                {"values", {s.NPV(), s.legNPV(0), s.legNPV(1), s.legBPS(0), s.legBPS(1)}}};
    };
    const std::vector<std::pair<std::string, ext::shared_ptr<IborIndex>>> floats = {{"ibor", euribor6},
                                                                                    {"overnight", sofr}};
    const std::vector<std::pair<std::string, Calendar>> calendars = {{"no calendar", Calendar()},
                                                                     {"UK", UnitedKingdom()}};
    for (const auto& i : floats)
        for (const Integer lag : {0, 3})
            for (const auto& c : calendars) {
                const std::string name = i.first + "/lag " + std::to_string(lag) + "/" + c.first;
                given("nonstandard/payments/" + name + "/one spread", [&] {
                    return priced(NonstandardSwap(Swap::Payer, {100.0, 90.0}, {100.0, 100.0, 90.0, 85.0}, year,
                                                  {0.02, 0.03}, thirty, half, i.second, 0.9, 0.003, Actual360(), true,
                                                  true, Preceding, lag, c.second));
                });
                given("nonstandard/payments/" + name + "/spreads", [&] {
                    return priced(NonstandardSwap(Swap::Receiver, {100.0, 90.0}, {100.0, 100.0, 90.0, 85.0}, year,
                                                  {0.02, 0.03}, thirty, half, i.second, {1.0, 0.0, 0.9, 0.8},
                                                  {0.0, 0.001, 0.002, 0.003}, Actual365Fixed(), false, false,
                                                  std::nullopt, lag, c.second));
                });
            }
    const auto converted = [&](const std::string& name, const FixedVsFloatingSwap& s, bool overnight) {
        given("nonstandard/from " + name, [&] {
            const NonstandardSwap n(s);
            json result = priced(n);
            if (overnight)
                result["first coupon"] = overnightCoupon(n.floatingLeg().front());
            return result;
        });
    };
    const Calendar us = sofr->fixingCalendar();
    converted("a plain OIS", OvernightIndexedSwap(Swap::Payer, 50.0, half, 0.03, Actual360(), sofr, 0.001), true);
    converted("an averaged OIS",
              OvernightIndexedSwap(Swap::Receiver, 50.0, half, 0.03, Actual360(), sofr, 0.001, 2, Following, us, false,
                                   RateAveraging::Simple),
              true);
    // the rounding of the rate is not kept
    converted("an OIS with a lookback",
              OvernightIndexedSwap(Swap::Payer, 50.0, half, 0.03, Actual360(), sofr, 0.0, 2, ModifiedFollowing, us,
                                   false, RateAveraging::Compound, 1, 2, true, 3),
              true);
    converted("a telescopic OIS",
              OvernightIndexedSwap(Swap::Payer, 50.0, half, 0.03, Actual360(), sofr, 0.0, 0, Following, Calendar(),
                                   true),
              true);
    given("nonstandard/from an OIS without fixings", [&] {
        const OvernightIndexedSwap s(Swap::Payer, 50.0, half, 0.03, Actual360(), sofr, 0.0, 0, Following, Calendar(),
                                     false, RateAveraging::Compound, 5);
        return arguments(NonstandardSwap(s));
    });
    converted("a swap with multiple resets",
              MultipleResetsSwap(Swap::Payer, 50.0, half, 0.03, thirty,
                                 schedule(3 * Months, ModifiedFollowing), euribor3, 2, 0.001,
                                 RateAveraging::Compound, std::nullopt, 3, UnitedKingdom()),
              false);

    // ---- the swaptions

    const auto exercise = ext::make_shared<EuropeanExercise>(start);
    const auto floatFloat = single(euribor6, euribor3, null, null, null, null, false);
    const auto stepped = nonstandard(n2, n4, r2, g4, g4, false);
    const auto volatility = ext::make_shared<ConstantSwaptionVolatility>(today, TARGET(), Following, 0.2,
                                                                         Actual365Fixed());
    refused("swaption/float/argument type", [&] {
        BareArguments a;
        FloatFloatSwaption(floatFloat, exercise).setupArguments(&a);
    });
    refused("swaption/float/engine", [&] { FloatFloatSwaption(floatFloat, exercise).calibrationBasket(cms10, volatility); });
    refused("swaption/float/arguments of the swap", [&] {
        FloatFloatSwap::arguments a;
        FloatFloatSwaption(floatFloat, exercise).setupArguments(&a);
    });
    refused("swaption/float/no exercise", [&] {
        FloatFloatSwaption::arguments a;
        FloatFloatSwaption(floatFloat, exercise).setupArguments(&a);
        a.exercise = nullptr;
        a.validate();
    });
    refused("swaption/float/no swap", [&] {
        FloatFloatSwaption::arguments a;
        FloatFloatSwaption(floatFloat, exercise).setupArguments(&a);
        a.swap = nullptr;
        a.validate();
    });
    refused("swaption/float/method", [&] {
        FloatFloatSwaption::arguments a;
        FloatFloatSwaption(floatFloat, exercise, Settlement::Physical, Settlement::ParYieldCurve).setupArguments(&a);
        a.validate();
    });
    refused("swaption/nonstandard/argument type", [&] {
        BareArguments a;
        NonstandardSwaption(stepped, exercise).setupArguments(&a);
    });
    refused("swaption/nonstandard/engine", [&] { NonstandardSwaption(stepped, exercise).calibrationBasket(cms10, volatility); });
    refused("swaption/nonstandard/arguments of the swap", [&] {
        NonstandardSwap::arguments a;
        NonstandardSwaption(stepped, exercise).setupArguments(&a);
    });
    refused("swaption/nonstandard/no exercise", [&] {
        NonstandardSwaption::arguments a;
        NonstandardSwaption(stepped, exercise).setupArguments(&a);
        a.exercise = nullptr;
        a.validate();
    });
    refused("swaption/nonstandard/no swap", [&] {
        NonstandardSwaption::arguments a;
        NonstandardSwaption(stepped, exercise).setupArguments(&a);
        a.swap = nullptr;
        a.validate();
    });
    refused("swaption/nonstandard/method", [&] {
        NonstandardSwaption::arguments a;
        NonstandardSwaption(stepped, exercise, Settlement::Cash, Settlement::PhysicalOTC).setupArguments(&a);
        a.validate();
    });
    given("swaption/nonstandard/from a swaption", [&]() -> json {
        const Swaption standard(vanilla, exercise, Settlement::Cash, Settlement::CollateralizedCashPrice);
        const NonstandardSwaption s(standard);
        return {{"arguments", arguments(*s.underlyingSwap())},
                {"exercise", serials(s.exercise()->dates())},
                {"settlement type", int(s.settlementType())},
                {"settlement method", int(s.settlementMethod())}};
    });
    refused("swaption/standard/argument type", [&] {
        BareArguments a;
        Swaption(vanilla, exercise).setupArguments(&a);
    });
    refused("swaption/standard/arguments of the swap", [&] {
        VanillaSwap::arguments a;
        Swaption(vanilla, exercise).setupArguments(&a);
    });
    refused("swaption/standard/method", [&] {
        Swaption::arguments a;
        Swaption(vanilla, exercise, Settlement::Physical, Settlement::ParYieldCurve).setupArguments(&a);
        a.validate();
    });
    given("swaption/settlement", [&]() -> json {
        std::ostringstream s;
        s << Settlement::Physical << ", " << Settlement::Cash << ", " << Settlement::PhysicalOTC << ", "
          << Settlement::PhysicalCleared << ", " << Settlement::CollateralizedCashPrice << ", "
          << Settlement::ParYieldCurve;
        return s.str();
    });
    out.write();
    return 0;
}
