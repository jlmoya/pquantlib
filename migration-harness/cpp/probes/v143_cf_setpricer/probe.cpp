// migration-harness/cpp/probes/v143_cf_setpricer/probe.cpp
//
// setCouponPricer and setCouponPricers (ql/cashflows/couponpricer.cpp): which pricer each kind of coupon accepts, what
// is said of the others, and which pricer a coupon has afterwards.
//
// Emits JSON on stdout; regenerate.py stores it as references/v143/cf/setpricer.json.

#include <functional>
#include <iostream>
#include <map>

#include <ql/cashflows/averagebmacoupon.hpp>
#include <ql/cashflows/blackovernightindexedcouponpricer.hpp>
#include <ql/cashflows/capflooredcoupon.hpp>
#include <ql/cashflows/cmscoupon.hpp>
#include <ql/cashflows/couponpricer.hpp>
#include <ql/cashflows/digitalcmscoupon.hpp>
#include <ql/cashflows/digitaliborcoupon.hpp>
#include <ql/cashflows/fixedratecoupon.hpp>
#include <ql/cashflows/lineartsrpricer.hpp>
#include <ql/cashflows/multipleresetscoupon.hpp>
#include <ql/cashflows/overnightindexedcoupon.hpp>
#include <ql/cashflows/overnightindexedcouponpricer.hpp>
#include <ql/cashflows/rangeaccrual.hpp>
#include <ql/cashflows/simplecashflow.hpp>
#include <ql/experimental/coupons/cmsspreadcoupon.hpp>
#include <ql/experimental/coupons/digitalcmsspreadcoupon.hpp>
#include <ql/experimental/coupons/lognormalcmsspreadpricer.hpp>
#include <ql/experimental/coupons/quantocouponpricer.hpp>
#include <ql/experimental/coupons/strippedcapflooredcoupon.hpp>
#include <ql/experimental/coupons/swapspreadindex.hpp>
#include <ql/indexes/bmaindex.hpp>
#include <ql/indexes/ibor/estr.hpp>
#include <ql/indexes/ibor/euribor.hpp>
#include <ql/indexes/swap/euriborswap.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/volatility/swaption/swaptionconstantvol.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>

using namespace QuantLib;

namespace {

    using PricerPtr = ext::shared_ptr<FloatingRateCouponPricer>;
    using CashFlowPtr = ext::shared_ptr<CashFlow>;

    const Date start(16, March, 2026), end(16, September, 2026);

    std::vector<std::pair<std::string, std::function<CashFlowPtr()>>> coupons(const Handle<YieldTermStructure>& c) {
        const auto euribor = ext::make_shared<Euribor6M>(c);
        const auto estr = ext::make_shared<Estr>(c);
        const auto swap10 = ext::make_shared<EuriborSwapIsdaFixA>(10 * Years, c);
        const auto swap2 = ext::make_shared<EuriborSwapIsdaFixA>(2 * Years, c);
        const auto spread = ext::make_shared<SwapSpreadIndex>("CMS10Y-2Y", swap10, swap2);
        const auto bma = ext::make_shared<BMAIndex>(c);
        const auto ibor = [=] { return ext::make_shared<IborCoupon>(end, 1.0, start, end, 2, euribor); };
        const auto cms = [=] { return ext::make_shared<CmsCoupon>(end, 1.0, start, end, 2, swap10); };
        const auto cmsSpread = [=] { return ext::make_shared<CmsSpreadCoupon>(end, 1.0, start, end, 2, spread); };
        const auto overnight = [=](RateAveraging::Type averaging) {
            return ext::make_shared<OvernightIndexedCoupon>(end, 1.0, start, end, estr, 1.0, 0.0, Date(), Date(),
                                                            DayCounter(), false, averaging);
        };
        const auto cappedIbor = [=] {
            return ext::make_shared<CappedFlooredIborCoupon>(end, 1.0, start, end, 2, euribor, 1.0, 0.0, 0.04);
        };
        return {
            {"simple_cash_flow", [=] { return ext::make_shared<SimpleCashFlow>(1.0, end); }},
            {"fixed", [=] { return ext::make_shared<FixedRateCoupon>(end, 1.0, 0.03, Actual365Fixed(), start, end); }},
            {"ibor", ibor},
            {"capped_ibor", cappedIbor},
            {"digital_ibor", [=] { return ext::make_shared<DigitalIborCoupon>(ibor(), 0.04); }},
            {"cms", cms},
            {"capped_cms",
             [=] { return ext::make_shared<CappedFlooredCmsCoupon>(end, 1.0, start, end, 2, swap10, 1.0, 0.0, 0.04); }},
            {"digital_cms", [=] { return ext::make_shared<DigitalCmsCoupon>(cms(), 0.04); }},
            {"cms_spread", cmsSpread},
            {"capped_cms_spread",
             [=] {
                 return ext::make_shared<CappedFlooredCmsSpreadCoupon>(end, 1.0, start, end, 2, spread, 1.0, 0.0,
                                                                       0.04);
             }},
            {"digital_cms_spread", [=] { return ext::make_shared<DigitalCmsSpreadCoupon>(cmsSpread(), 0.04); }},
            {"overnight", [=] { return overnight(RateAveraging::Compound); }},
            {"overnight_simple", [=] { return overnight(RateAveraging::Simple); }},
            {"capped_overnight",
             [=] {
                 return ext::make_shared<CappedFlooredOvernightIndexedCoupon>(overnight(RateAveraging::Compound), 0.04);
             }},
            {"capped_overnight_simple",
             [=] {
                 return ext::make_shared<CappedFlooredOvernightIndexedCoupon>(overnight(RateAveraging::Simple), 0.04);
             }},
            {"range_accrual",
             [=] {
                 return ext::make_shared<RangeAccrualFloatersCoupon>(
                     end, 1.0, euribor, start, end, 2, Actual365Fixed(), 1.0, 0.0, start, end,
                     Schedule(start, end, Period(1, Days), TARGET(), ModifiedFollowing, ModifiedFollowing,
                              DateGeneration::Forward, false),
                     0.01, 0.05);
             }},
            {"multiple_resets",
             [=] {
                 return ext::make_shared<MultipleResetsCoupon>(
                     end, 1.0,
                     Schedule(start, end, Period(3, Months), TARGET(), ModifiedFollowing, ModifiedFollowing,
                              DateGeneration::Forward, false),
                     2, ext::make_shared<Euribor3M>(c));
             }},
            {"average_bma", [=] { return ext::make_shared<AverageBMACoupon>(end, 1.0, start, end, bma); }},
            // built from their underlying coupon
            {"capped/ibor", [=] { return ext::make_shared<CappedFlooredCoupon>(ibor(), 0.04); }},
            {"capped/cms", [=] { return ext::make_shared<CappedFlooredCoupon>(cms(), 0.04); }},
            {"capped/cms_spread", [=] { return ext::make_shared<CappedFlooredCoupon>(cmsSpread(), 0.04); }},
            {"capped/overnight",
             [=] { return ext::make_shared<CappedFlooredCoupon>(overnight(RateAveraging::Compound), 0.04); }},
            {"digital/ibor", [=] { return ext::make_shared<DigitalCoupon>(ibor(), 0.04); }},
            {"stripped/capped_ibor", [=] { return ext::make_shared<StrippedCappedFlooredCoupon>(cappedIbor()); }},
            {"stripped/capped/cms",
             [=] {
                 return ext::make_shared<StrippedCappedFlooredCoupon>(
                     ext::make_shared<CappedFlooredCoupon>(cms(), 0.04));
             }},
        };
    }

    // the pricer of the coupon and, inside the brackets, the one of its underlying coupon
    std::string attached(const CashFlowPtr& cf, const std::vector<std::pair<std::string, PricerPtr>>& pricers) {
        const auto name = [&](const PricerPtr& pricer) -> std::string {
            for (const auto& p : pricers)
                if (pricer != nullptr && p.second == pricer)
                    return "\"" + p.first + "\"";
            return "null"; // none, or the one the coupon made for itself
        };
        const auto coupon = ext::dynamic_pointer_cast<FloatingRateCoupon>(cf);
        std::string result = "[" + (coupon != nullptr ? name(coupon->pricer()) : "null");
        ext::shared_ptr<FloatingRateCoupon> underlying;
        if (const auto c = ext::dynamic_pointer_cast<CappedFlooredCoupon>(cf))
            underlying = c->underlying();
        else if (const auto o = ext::dynamic_pointer_cast<CappedFlooredOvernightIndexedCoupon>(cf))
            underlying = o->underlying();
        else if (const auto d = ext::dynamic_pointer_cast<DigitalCoupon>(cf))
            underlying = d->underlying();
        else if (const auto s = ext::dynamic_pointer_cast<StrippedCappedFlooredCoupon>(cf))
            underlying = s->underlying();
        return result + ", " + (underlying != nullptr ? name(underlying->pricer()) : "null") + "]";
    }

    std::string run(const std::function<void()>& action) {
        try {
            action();
            return "null";
        } catch (std::exception& e) {
            return std::string("\"") + e.what() + "\"";
        }
    }

}

int main() {
    const Date today(15, January, 2026);
    Settings::instance().evaluationDate() = today;
    const Handle<YieldTermStructure> curve(ext::make_shared<FlatForward>(today, 0.03, Actual365Fixed()));
    const Handle<SwaptionVolatilityStructure> vol(
        ext::make_shared<ConstantSwaptionVolatility>(today, TARGET(), ModifiedFollowing, 0.2, Actual365Fixed()));
    const Handle<Quote> quote(ext::make_shared<SimpleQuote>(0.01));
    const auto tsr = ext::make_shared<LinearTsrPricer>(vol, quote);

    const std::vector<std::pair<std::string, PricerPtr>> pricers = {
        {"black_ibor", ext::make_shared<BlackIborCouponPricer>()},
        {"quanto_ibor", ext::make_shared<BlackIborQuantoCouponPricer>(Handle<BlackVolTermStructure>(), quote,
                                                                      Handle<OptionletVolatilityStructure>())},
        {"linear_tsr", tsr},
        {"cms_spread", ext::make_shared<LognormalCmsSpreadPricer>(tsr, quote)},
        {"compounding", ext::make_shared<CompoundingOvernightIndexedCouponPricer>()},
        {"averaging", ext::make_shared<ArithmeticAveragedOvernightIndexedCouponPricer>()},
        {"black_compounding", ext::make_shared<BlackCompoundingOvernightIndexedCouponPricer>()},
        {"black_averaging", ext::make_shared<BlackAveragingOvernightIndexedCouponPricer>()},
        {"range_accrual", ext::make_shared<RangeAccrualPricerByBgm>(0.5, nullptr, nullptr, true, true)},
        {"compounding_resets", ext::make_shared<CompoundingMultipleResetsPricer>()},
        {"averaging_resets", ext::make_shared<AveragingMultipleResetsPricer>()},
    };
    const auto find = [&](const std::string& name) {
        for (const auto& p : pricers)
            if (p.first == name)
                return p.second;
        QL_FAIL("no pricer " << name);
    };

    std::cout << "{\n  \"one\": [";
    bool first = true;
    for (const auto& coupon : coupons(curve)) {
        for (const auto& pricer : pricers) {
            const CashFlowPtr cf = coupon.second();
            const std::string error = run([&] { setCouponPricer({cf}, pricer.second); });
            std::cout << (first ? "" : ",") << "\n    {\"coupon\": \"" << coupon.first << "\", \"pricer\": \""
                      << pricer.first << "\", \"error\": " << error << ", \"attached\": " << attached(cf, pricers)
                      << "}";
            first = false;
        }
    }

    // several pricers: one for each coupon, or for each coupon the first that it accepts
    struct Several {
        std::vector<std::string> coupons, pricers;
        bool firstMatching;
    };
    const std::vector<Several> several = {
        {{"ibor", "cms", "cms", "simple_cash_flow"}, {"black_ibor", "linear_tsr"}, false},
        {{"ibor", "cms", "capped_ibor"}, {"black_ibor", "linear_tsr", "quanto_ibor"}, false},
        {{"ibor", "cms", "ibor"}, {"black_ibor", "linear_tsr"}, false},
        {{"ibor"}, {"black_ibor", "linear_tsr"}, false},
        {{}, {"black_ibor"}, false},
        {{"cms", "ibor", "fixed", "capped_cms", "overnight"}, {"black_ibor", "linear_tsr"}, true},
        {{"cms", "ibor", "digital_cms_spread"}, {"quanto_ibor", "black_ibor", "cms_spread"}, true},
        {{"overnight", "overnight_simple", "ibor", "average_bma"},
         {"averaging", "compounding", "black_ibor", "linear_tsr"},
         true},
        {{}, {"black_ibor", "linear_tsr"}, true},
    };
    std::cout << "\n  ],\n  \"several\": [";
    first = true;
    for (const Several& s : several) {
        Leg leg;
        for (const auto& name : s.coupons)
            for (const auto& coupon : coupons(curve))
                if (coupon.first == name)
                    leg.push_back(coupon.second());
        std::vector<PricerPtr> p;
        p.reserve(s.pricers.size());
        for (const auto& name : s.pricers)
            p.push_back(find(name));
        const std::string error = run([&] {
            if (!s.firstMatching)
                setCouponPricers(leg, p);
            else if (p.size() == 2)
                setCouponPricers(leg, p[0], p[1]);
            else if (p.size() == 3)
                setCouponPricers(leg, p[0], p[1], p[2]);
            else
                setCouponPricers(leg, p[0], p[1], p[2], p[3]);
        });
        std::cout << (first ? "" : ",") << "\n    {\"coupons\": [";
        for (Size i = 0; i < s.coupons.size(); ++i)
            std::cout << (i == 0 ? "\"" : ", \"") << s.coupons[i] << "\"";
        std::cout << "], \"pricers\": [";
        for (Size i = 0; i < s.pricers.size(); ++i)
            std::cout << (i == 0 ? "\"" : ", \"") << s.pricers[i] << "\"";
        std::cout << "], \"first_matching\": " << (s.firstMatching ? "true" : "false") << ", \"error\": " << error
                  << ", \"attached\": [";
        for (Size i = 0; i < leg.size(); ++i)
            std::cout << (i == 0 ? "" : ", ") << attached(leg[i], pricers);
        std::cout << "]}";
        first = false;
    }
    std::cout << "\n  ]\n}\n";
    return 0;
}
