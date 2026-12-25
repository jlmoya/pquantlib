// migration-harness/cpp/probes/instruments/swap_result_availability_probe.cpp
// What every result accessor of a swap gives while the swap is alive, after it has expired, when it is alive again,
// when its engine does not provide leg results, when one leg is over, and after another swap used the same engine.

#include <ql/version.hpp>
#include <ql/cashflows/fixedratecoupon.hpp>
#include <ql/cashflows/iborcoupon.hpp>
#include <ql/experimental/swaptions/irregularswap.hpp>
#include <ql/indexes/bmaindex.hpp>
#include <ql/indexes/ibor/euribor.hpp>
#include <ql/indexes/ibor/sofr.hpp>
#include <ql/indexes/ibor/usdlibor.hpp>
#include <ql/indexes/inflation/ukrpi.hpp>
#include <ql/instruments/assetswap.hpp>
#include <ql/instruments/bmaswap.hpp>
#include <ql/instruments/bonds/fixedratebond.hpp>
#include <ql/instruments/cpiswap.hpp>
#include <ql/instruments/floatfloatswap.hpp>
#include <ql/instruments/multipleresetsswap.hpp>
#include <ql/instruments/overnightindexedswap.hpp>
#include <ql/instruments/vanillaswap.hpp>
#include <ql/instruments/varianceswap.hpp>
#include <ql/instruments/yearonyearinflationswap.hpp>
#include <ql/instruments/zerocouponinflationswap.hpp>
#include <ql/instruments/zerocouponswap.hpp>
#include <ql/models/shortrate/onefactormodels/hullwhite.hpp>
#include <ql/pricingengines/swap/discountingswapengine.hpp>
#include <ql/pricingengines/swap/treeswapengine.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/calendars/unitedkingdom.hpp>
#include <ql/time/daycounters/actual360.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <ql/time/daycounters/thirty360.hpp>
#include <cmath>
#include <functional>
#include <map>
#include <string>
#include "../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {

    typedef std::map<std::string, std::function<Real()>> Accessors;

    json read(const Accessors& accessors) {
        json out = json::object();
        for (const auto& [name, f] : accessors) {
            try {
                const Real x = f();
                if (std::isnan(x))
                    out[name] = "nan";
                else if (std::isinf(x))
                    out[name] = x > 0.0 ? "inf" : "-inf";
                else
                    out[name] = x;
            } catch (const Error&) {
                out[name] = "not available";
            }
        }
        return out;
    }

    // the results every swap has, and those of its own class
    Accessors with(const ext::shared_ptr<Swap>& s, Accessors own) {
        own["NPV"] = [=] { return s->NPV(); };
        own["errorEstimate"] = [=] { return s->errorEstimate(); };
        own["npvDateDiscount"] = [=] { return s->npvDateDiscount(); };
        for (Size i = 0; i < 2; ++i) {
            const std::string leg = std::to_string(i);
            own["legNPV " + leg] = [=] { return s->legNPV(i); };
            own["legBPS " + leg] = [=] { return s->legBPS(i); };
            own["startDiscounts " + leg] = [=] { return s->startDiscounts(i); };
            own["endDiscounts " + leg] = [=] { return s->endDiscounts(i); };
        }
        return own;
    }

    Accessors fixedVsFloating(const ext::shared_ptr<FixedVsFloatingSwap>& s) {
        return with(s, {{"fairRate", [=] { return s->fairRate(); }},
                        {"fairSpread", [=] { return s->fairSpread(); }},
                        {"fixedLegBPS", [=] { return s->fixedLegBPS(); }},
                        {"fixedLegNPV", [=] { return s->fixedLegNPV(); }},
                        {"floatingLegBPS", [=] { return s->floatingLegBPS(); }},
                        {"floatingLegNPV", [=] { return s->floatingLegNPV(); }}});
    }

    Accessors assetSwap(const ext::shared_ptr<AssetSwap>& s) {
        return with(s, {{"fairSpread", [=] { return s->fairSpread(); }},
                        {"floatingLegBPS", [=] { return s->floatingLegBPS(); }},
                        {"floatingLegNPV", [=] { return s->floatingLegNPV(); }},
                        {"fairCleanPrice", [=] { return s->fairCleanPrice(); }},
                        {"fairNonParRepayment", [=] { return s->fairNonParRepayment(); }}});
    }

}

int main() {
    ReferenceWriter out("instruments/swap_result_availability", QL_VERSION, "swap_result_availability_probe");

    const Date today(3, March, 2025), start(17, March, 2025), end(17, March, 2027), later(17, September, 2027);
    Settings::instance().evaluationDate() = today;
    const Handle<YieldTermStructure> forward(ext::make_shared<FlatForward>(today, 0.03, Actual365Fixed()));
    const Handle<YieldTermStructure> discount(ext::make_shared<FlatForward>(today, 0.02, Actual365Fixed()));
    const auto engine = ext::make_shared<DiscountingSwapEngine>(discount);
    // the npv refers to a later date than the start of the curve
    const auto laterEngine =
        ext::make_shared<DiscountingSwapEngine>(discount, ext::nullopt, Date(), Date(10, March, 2025));

    const auto schedule = [&](const Date& from, const Date& to, const Period& tenor) {
        return Schedule(from, to, tenor, TARGET(), ModifiedFollowing, ModifiedFollowing, DateGeneration::Backward,
                        false);
    };
    const auto add = [&](const std::string& name, const Accessors& accessors) {
        out.addCase(name, json::object(), read(accessors));
    };
    // alive, expired, and alive again: an instrument must not keep results of the other state
    const auto lifeCycle = [&](const std::string& name, Instrument& instrument, const Accessors& accessors) {
        add(name + "/alive", accessors);
        Settings::instance().evaluationDate() = later;
        instrument.update();
        add(name + "/expired", accessors);
        Settings::instance().evaluationDate() = today;
        instrument.update();
        add(name + "/alive again", accessors);
    };
    const auto expired = [&](const std::string& name, Instrument& instrument, const Accessors& accessors) {
        Settings::instance().evaluationDate() = later;
        instrument.update();
        add(name + "/expired", accessors);
        Settings::instance().evaluationDate() = today;
    };

    const Schedule annual = schedule(start, end, 1 * Years), semiannual = schedule(start, end, 6 * Months);
    const Schedule quarterly = schedule(start, end, 3 * Months), monthly = schedule(start, end, 1 * Months);
    const Schedule earlier = schedule(Date(18, December, 2023), Date(18, December, 2024), 6 * Months);
    const auto euribor6m = ext::make_shared<Euribor>(6 * Months, forward);
    const auto euribor3m = ext::make_shared<Euribor>(3 * Months, forward);
    const auto euribor1m = ext::make_shared<Euribor>(1 * Months, forward);
    const auto sofr = ext::make_shared<Sofr>(forward);
    const Thirty360 thirty360(Thirty360::BondBasis);

    const auto vanilla = [&](Swap::Type type, Real nominal, const Schedule& fixed) {
        return ext::make_shared<VanillaSwap>(type, nominal, fixed, 0.025, thirty360, semiannual, euribor6m, 0.001,
                                             Actual360());
    };
    {
        const auto swap = vanilla(Swap::Payer, 100.0, annual);
        swap->setPricingEngine(engine);
        lifeCycle("VanillaSwap", *swap, fixedVsFloating(swap));

        // the second swap must not change what the first one has read
        const auto other = vanilla(Swap::Receiver, 700.0, annual);
        other->setPricingEngine(engine);
        swap->NPV();
        other->NPV();
        add("VanillaSwap/first of two with one engine", fixedVsFloating(swap));
        add("VanillaSwap/second of two with one engine", fixedVsFloating(other));

        const auto over = vanilla(Swap::Payer, 100.0, earlier);
        over->setPricingEngine(engine);
        add("VanillaSwap/fixed leg over", fixedVsFloating(over));

        swap->setPricingEngine(
            ext::make_shared<TreeVanillaSwapEngine>(ext::make_shared<HullWhite>(discount, 0.1, 0.01), 20));
        Accessors tree = fixedVsFloating(swap);
        tree.erase("NPV");
        add("VanillaSwap/engine without leg results", tree);
    }
    {
        const auto ois = [&](const Schedule& fixed) {
            return ext::make_shared<OvernightIndexedSwap>(Swap::Payer, 100.0, fixed, 0.025, Actual360(), annual, sofr);
        };
        const auto swap = ois(annual);
        swap->setPricingEngine(engine);
        lifeCycle("OvernightIndexedSwap", *swap, fixedVsFloating(swap));
        const auto over = ois(earlier);
        over->setPricingEngine(engine);
        add("OvernightIndexedSwap/fixed leg over", fixedVsFloating(over));
    }
    {
        const auto swap = ext::make_shared<MultipleResetsSwap>(Swap::Payer, 100.0, annual, 0.025, thirty360, monthly,
                                                               euribor1m, 3);
        swap->setPricingEngine(engine);
        lifeCycle("MultipleResetsSwap", *swap, fixedVsFloating(swap));
    }
    {
        const auto swap = ext::make_shared<BMASwap>(
            Swap::Payer, 100.0, quarterly, 0.75, 0.001, ext::make_shared<USDLibor>(3 * Months, forward), Actual360(),
            quarterly, ext::make_shared<BMAIndex>(forward), Actual360());
        swap->setPricingEngine(engine);
        expired("BMASwap", *swap, with(swap, {{"liborLegBPS", [=] { return swap->liborLegBPS(); }},
                                              {"liborLegNPV", [=] { return swap->liborLegNPV(); }},
                                              {"fairLiborFraction", [=] { return swap->fairLiborFraction(); }},
                                              {"fairLiborSpread", [=] { return swap->fairLiborSpread(); }},
                                              {"bmaLegBPS", [=] { return swap->bmaLegBPS(); }},
                                              {"bmaLegNPV", [=] { return swap->bmaLegNPV(); }}}));
    }
    {
        const Leg fixed = FixedRateLeg(annual).withNotionals(100.0).withCouponRates(0.025, thirty360);
        const Leg floating = IborLeg(semiannual, euribor6m).withNotionals(100.0).withPaymentDayCounter(Actual360());
        const auto swap = ext::make_shared<IrregularSwap>(Swap::Payer, fixed, floating);
        swap->setPricingEngine(engine);
        lifeCycle("IrregularSwap", *swap, with(swap, {{"fairRate", [=] { return swap->fairRate(); }},
                                                      {"fairSpread", [=] { return swap->fairSpread(); }},
                                                      {"fixedLegBPS", [=] { return swap->fixedLegBPS(); }},
                                                      {"fixedLegNPV", [=] { return swap->fixedLegNPV(); }},
                                                      {"floatingLegBPS", [=] { return swap->floatingLegBPS(); }},
                                                      {"floatingLegNPV", [=] { return swap->floatingLegNPV(); }}}));
    }
    {
        const auto swap = ext::make_shared<FloatFloatSwap>(Swap::Payer, 100.0, 100.0, semiannual, euribor6m,
                                                           Actual360(), quarterly, euribor3m, Actual360());
        swap->setPricingEngine(engine);
        lifeCycle("FloatFloatSwap", *swap, with(swap, {{"fairSpread1", [=] { return swap->fairSpread1(); }},
                                                       {"fairSpread2", [=] { return swap->fairSpread2(); }}}));
    }
    {
        const auto swap = ext::make_shared<ZeroCouponSwap>(Swap::Payer, 100.0, start, end, 5.0, euribor6m, TARGET());
        swap->setPricingEngine(engine);
        lifeCycle("ZeroCouponSwap", *swap,
                  with(swap, {{"fixedLegNPV", [=] { return swap->fixedLegNPV(); }},
                              {"floatingLegNPV", [=] { return swap->floatingLegNPV(); }},
                              {"fairFixedPayment", [=] { return swap->fairFixedPayment(); }}}));
    }
    for (const bool par : {true, false}) {
        const std::string name = par ? "AssetSwap par" : "AssetSwap market";
        const auto bond = ext::make_shared<FixedRateBond>(
            2, 100.0, schedule(Date(18, March, 2024), end, 1 * Years), std::vector<Rate>(1, 0.04), thirty360,
            ModifiedFollowing, 100.0, Date(18, March, 2024));
        const auto swap = ext::make_shared<AssetSwap>(true, bond, 98.5, euribor6m, 0.001, Schedule(), Actual360(), par);
        swap->setPricingEngine(engine);
        lifeCycle(name, *swap, assetSwap(swap));
        swap->setPricingEngine(laterEngine);
        add(name + "/later npv date", assetSwap(swap));
    }

    const auto ukrpi = ext::make_shared<UKRPI>();
    {
        const auto swap = ext::make_shared<CPISwap>(CPISwap::Payer, 100.0, true, 0.001, Actual360(), semiannual,
                                                    ModifiedFollowing, 2, euribor6m, 0.01, 290.0, Actual365Fixed(),
                                                    annual, ModifiedFollowing, 3 * Months, ukrpi);
        swap->setPricingEngine(engine);
        expired("CPISwap", *swap, with(swap, {{"fairRate", [=] { return swap->fairRate(); }},
                                              {"fairSpread", [=] { return swap->fairSpread(); }},
                                              {"fixedLegNPV", [=] { return swap->fixedLegNPV(); }},
                                              {"floatLegNPV", [=] { return swap->floatLegNPV(); }}}));
    }
    {
        const auto swap = ext::make_shared<YearOnYearInflationSwap>(
            Swap::Payer, 100.0, annual, 0.025, Actual365Fixed(), annual, ext::make_shared<YoYInflationIndex>(ukrpi),
            3 * Months, CPI::Flat, 0.001, Actual365Fixed(), UnitedKingdom());
        swap->setPricingEngine(engine);
        expired("YearOnYearInflationSwap", *swap,
                with(swap, {{"fairRate", [=] { return swap->fairRate(); }},
                            {"fairSpread", [=] { return swap->fairSpread(); }},
                            {"fixedLegNPV", [=] { return swap->fixedLegNPV(); }},
                            {"yoyLegNPV", [=] { return swap->yoyLegNPV(); }}}));
    }
    ukrpi->addFixing(Date(1, March, 2020), 292.6);
    ukrpi->addFixing(Date(1, February, 2025), 394.0);
    for (const Rate rate : {0.03, 0.0}) {
        const std::string name = rate == 0.0 ? "ZeroCouponInflationSwap without rate" : "ZeroCouponInflationSwap";
        const auto swap = ext::make_shared<ZeroCouponInflationSwap>(
            Swap::Payer, 100.0, Date(16, June, 2020), Date(16, May, 2025), UnitedKingdom(), ModifiedFollowing,
            Actual365Fixed(), rate, ukrpi, 3 * Months, CPI::Flat);
        swap->setPricingEngine(engine);
        const Accessors accessors = with(swap, {{"fairRate", [=] { return swap->fairRate(); }},
                                                {"fixedLegBPS", [=] { return swap->fixedLegBPS(); }},
                                                {"fixedLegNPV", [=] { return swap->fixedLegNPV(); }},
                                                {"inflationLegNPV", [=] { return swap->inflationLegNPV(); }}});
        lifeCycle(name, *swap, accessors);
        swap->setPricingEngine(laterEngine);
        add(name + "/later npv date", accessors);
    }
    {
        const auto swap = ext::make_shared<VarianceSwap>(Position::Long, 0.04, 50000.0, start, end);
        expired("VarianceSwap", *swap, {{"NPV", [=] { return swap->NPV(); }},
                                        {"variance", [=] { return swap->variance(); }}});
    }
    out.write();
    return 0;
}
