// migration-harness/cpp/probes/v143_cf_pricerobservers/probe.cpp
//
// Which inputs the coupon pricers for interest rates observe: each input is changed in turn, then the volatility (or
// the correlation, or the mean reversion) is replaced and the old and the new one are changed. After every step the
// rate of a capped coupon is read again.
//
// Emits JSON on stdout; regenerate.py stores it as references/v143/cf/pricerobservers.json.

#include <functional>
#include <iomanip>
#include <iostream>

#include <ql/cashflows/blackovernightindexedcouponpricer.hpp>
#include <ql/cashflows/capflooredcoupon.hpp>
#include <ql/cashflows/conundrumpricer.hpp>
#include <ql/cashflows/lineartsrpricer.hpp>
#include <ql/cashflows/overnightindexedcoupon.hpp>
#include <ql/experimental/coupons/cmsspreadcoupon.hpp>
#include <ql/experimental/coupons/lognormalcmsspreadpricer.hpp>
#include <ql/experimental/coupons/quantocouponpricer.hpp>
#include <ql/experimental/coupons/swapspreadindex.hpp>
#include <ql/indexes/ibor/estr.hpp>
#include <ql/indexes/ibor/euribor.hpp>
#include <ql/indexes/swap/euriborswap.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/volatility/equityfx/blackconstantvol.hpp>
#include <ql/termstructures/volatility/optionlet/constantoptionletvol.hpp>
#include <ql/termstructures/volatility/swaption/swaptionconstantvol.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>

using namespace QuantLib;

namespace {

    using QuotePtr = ext::shared_ptr<SimpleQuote>;
    using Action = std::function<void()>;

    const Date today(15, January, 2026), start(16, March, 2026), end(16, September, 2026);

    class Counter : public Observer {
      public:
        void update() override { ++count; }
        int count = 0;
    };

    QuotePtr quote(Real value) { return ext::make_shared<SimpleQuote>(value); }

    Handle<OptionletVolatilityStructure> capletVol(const QuotePtr& q) {
        return Handle<OptionletVolatilityStructure>(ext::make_shared<ConstantOptionletVolatility>(
            today, TARGET(), ModifiedFollowing, Handle<Quote>(q), Actual365Fixed()));
    }

    Handle<SwaptionVolatilityStructure> swaptionVol(const QuotePtr& q) {
        return Handle<SwaptionVolatilityStructure>(ext::make_shared<ConstantSwaptionVolatility>(
            today, TARGET(), ModifiedFollowing, Handle<Quote>(q), Actual365Fixed()));
    }

    void print(const std::string& name, const ext::shared_ptr<FloatingRateCoupon>& coupon,
               const ext::shared_ptr<FloatingRateCouponPricer>& pricer,
               const std::vector<std::pair<std::string, Action>>& steps) {
        static bool first = true;
        coupon->setPricer(pricer);
        std::cout << (first ? "" : ",") << "\n    {\"pricer\": \"" << name << "\", \"rate\": " << coupon->rate()
                  << ", \"steps\": [";
        first = false;
        for (Size i = 0; i < steps.size(); ++i) {
            Counter counter;
            counter.registerWith(pricer);
            steps[i].second();
            std::cout << (i == 0 ? "\n" : ",\n") << "      {\"step\": \"" << steps[i].first
                      << "\", \"notified\": " << counter.count << ", \"rate\": " << coupon->rate() << "}";
        }
        std::cout << "]}";
    }

}

int main() {
    Settings::instance().evaluationDate() = today;
    const Handle<YieldTermStructure> curve(ext::make_shared<FlatForward>(today, 0.03, Actual365Fixed()));
    const auto euribor = ext::make_shared<Euribor6M>(curve);
    const auto swap10 = ext::make_shared<EuriborSwapIsdaFixA>(10 * Years, curve);
    const auto swap2 = ext::make_shared<EuriborSwapIsdaFixA>(2 * Years, curve);
    const auto bump = [](const QuotePtr& q) { return [=] { q->setValue(1.5 * q->value()); }; };

    std::cout << std::setprecision(17) << "{\n  \"cases\": [";

    // Ibor coupons
    const auto cappedIbor = [&] {
        return ext::make_shared<CappedFlooredIborCoupon>(end, 1.0, start, end, 2, euribor, 1.0, 0.0, 0.03);
    };
    {
        const QuotePtr vol = quote(0.2), other = quote(0.4);
        const auto pricer = ext::make_shared<BlackIborCouponPricer>(capletVol(vol));
        print("black_ibor", cappedIbor(), pricer,
              {{"vol", bump(vol)},
               {"set_vol", [&] { pricer->setCapletVolatility(capletVol(other)); }},
               {"old_vol", bump(vol)},
               {"new_vol", bump(other)}});
    }
    {
        const QuotePtr vol = quote(0.2), other = quote(0.4), fx = quote(0.1), correlation = quote(0.5);
        const auto pricer = ext::make_shared<BlackIborQuantoCouponPricer>(
            Handle<BlackVolTermStructure>(
                ext::make_shared<BlackConstantVol>(today, TARGET(), Handle<Quote>(fx), Actual365Fixed())),
            Handle<Quote>(correlation), capletVol(vol));
        print("quanto_ibor", cappedIbor(), pricer,
              {{"vol", bump(vol)},
               {"fx_vol", bump(fx)},
               {"correlation", bump(correlation)},
               {"set_vol", [&] { pricer->setCapletVolatility(capletVol(other)); }},
               {"old_vol", bump(vol)},
               {"new_vol", bump(other)}});
    }

    // overnight coupons
    for (const auto averaging : {RateAveraging::Compound, RateAveraging::Simple}) {
        const QuotePtr vol = quote(0.2), other = quote(0.4);
        const auto coupon = ext::make_shared<CappedFlooredOvernightIndexedCoupon>(
            ext::make_shared<OvernightIndexedCoupon>(end, 1.0, start, end, ext::make_shared<Estr>(curve), 1.0, 0.0,
                                                     Date(), Date(), DayCounter(), false, averaging),
            0.03);
        ext::shared_ptr<OvernightIndexedCouponPricer> pricer;
        if (averaging == RateAveraging::Compound)
            pricer = ext::make_shared<BlackCompoundingOvernightIndexedCouponPricer>(capletVol(vol));
        else
            pricer = ext::make_shared<BlackAveragingOvernightIndexedCouponPricer>(capletVol(vol));
        print(averaging == RateAveraging::Compound ? "black_compounding" : "black_averaging", coupon, pricer,
              {{"vol", bump(vol)},
               {"set_vol", [&] { pricer->setCapletVolatility(capletVol(other)); }},
               {"old_vol", bump(vol)},
               {"new_vol", bump(other)}});
    }

    // CMS coupons
    const auto cappedCms = [&] {
        return ext::make_shared<CappedFlooredCmsCoupon>(end, 1.0, start, end, 2, swap10, 1.0, 0.0, 0.03);
    };
    for (const std::string name : {"linear_tsr", "analytic_hagan"}) {
        const QuotePtr vol = quote(0.2), other = quote(0.4), reversion = quote(0.02), otherReversion = quote(0.05);
        const QuotePtr rate = quote(0.03);
        const Handle<YieldTermStructure> discount(
            ext::make_shared<FlatForward>(today, Handle<Quote>(rate), Actual365Fixed()));
        ext::shared_ptr<CmsCouponPricer> pricer;
        if (name == "linear_tsr")
            pricer = ext::make_shared<LinearTsrPricer>(swaptionVol(vol), Handle<Quote>(reversion), discount);
        else
            pricer = ext::make_shared<AnalyticHaganPricer>(swaptionVol(vol), GFunctionFactory::ParallelShifts,
                                                           Handle<Quote>(reversion));
        std::vector<std::pair<std::string, Action>> steps = {
            {"vol", bump(vol)},
            {"mean_reversion", bump(reversion)},
            {"set_vol", [&] { pricer->setSwaptionVolatility(swaptionVol(other)); }},
            {"old_vol", bump(vol)},
            {"new_vol", bump(other)},
            {"set_mean_reversion",
             [&] {
                 ext::dynamic_pointer_cast<MeanRevertingPricer>(pricer)->setMeanReversion(
                     Handle<Quote>(otherReversion));
             }},
            {"old_mean_reversion", bump(reversion)},
            {"new_mean_reversion", bump(otherReversion)},
        };
        if (name == "linear_tsr")
            steps.emplace_back("discount", bump(rate));
        print(name, cappedCms(), pricer, steps);
    }
    {
        const QuotePtr vol = quote(0.2), correlation = quote(0.5), other = quote(0.3), rate = quote(0.03);
        const Handle<YieldTermStructure> discount(
            ext::make_shared<FlatForward>(today, Handle<Quote>(rate), Actual365Fixed()));
        const auto cmsPricer =
            ext::make_shared<LinearTsrPricer>(swaptionVol(vol), Handle<Quote>(quote(0.02)), discount);
        const auto pricer =
            ext::make_shared<LognormalCmsSpreadPricer>(cmsPricer, Handle<Quote>(correlation), discount, 32);
        const auto index = ext::make_shared<SwapSpreadIndex>("CMS10Y-2Y", swap10, swap2);
        print("cms_spread",
              ext::make_shared<CappedFlooredCmsSpreadCoupon>(end, 1.0, start, end, 2, index, 1.0, 0.0, 0.0001),
              pricer,
              {{"vol", bump(vol)},
               {"correlation", bump(correlation)},
               {"set_correlation", [&] { pricer->setCorrelation(Handle<Quote>(other)); }},
               {"old_correlation", bump(correlation)},
               {"new_correlation", bump(other)}});
    }
    std::cout << "\n  ]\n}\n";
    return 0;
}
