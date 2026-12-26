// migration-harness/cpp/probes/indexes/past_fixings_probe.cpp
// Past fixings that are stored, missing or asked for a holiday, and what the index and its coupons make of them. An
// index may also have its own source of past fixings.

#include <ql/version.hpp>
#include <ql/cashflows/blackovernightindexedcouponpricer.hpp>
#include <ql/cashflows/couponpricer.hpp>
#include <ql/cashflows/iborcoupon.hpp>
#include <ql/cashflows/overnightindexedcoupon.hpp>
#include <ql/currencies/europe.hpp>
#include <ql/experimental/coupons/swapspreadindex.hpp>
#include <ql/indexes/equityindex.hpp>
#include <ql/indexes/ibor/euribor.hpp>
#include <ql/indexes/ibor/sofr.hpp>
#include <ql/indexes/inflation/ukrpi.hpp>
#include <ql/indexes/swap/euriborswap.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/volatility/optionlet/constantoptionletvol.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <functional>
#include <string>
#include "../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {

    json attempt(const std::function<Real()>& f) {
        try {
            const Real x = f();
            return x == Null<Real>() ? json("null") : json(x);
        } catch (const std::exception& e) {
            return json{{"error", e.what()}};
        }
    }

    //! an index with its own source of past fixings, which can be out of order
    template <class I>
    struct Own : I {
        Real value;
        template <class... Args>
        explicit Own(Real v, Args&&... args) : I(std::forward<Args>(args)...), value(v) {}
        Real pastFixing(const Date&) const override {
            QL_REQUIRE(value != Null<Real>(), "out of order");
            return value;
        }
    };

}

int main() {
    ReferenceWriter out("indexes/past_fixings", QL_VERSION, "past_fixings_probe");
    const Date today(16, September, 2015);
    const Date stored = today - 2, missing = today - 1, saturday = today - 4, later = today + 2;
    Settings::instance().evaluationDate() = today;
    const Handle<YieldTermStructure> curve(ext::make_shared<FlatForward>(today, 0.03, Actual365Fixed()));

    const auto read = [&](const std::string& name, const Index& index) {
        for (const auto& [day, d] : std::vector<std::pair<std::string, Date>>{
                 {"stored", stored}, {"missing", missing}, {"saturday", saturday}, {"today", today}, {"later", later}}) {
            json result = {{"past", attempt([&] { return index.pastFixing(d); })},
                           {"fixing", attempt([&] { return index.fixing(d); })},
                           {"forecast", attempt([&] { return index.fixing(d, true); })}};
            Settings::instance().enforcesTodaysHistoricFixings() = true;
            result["enforced"] = attempt([&] { return index.fixing(d); });
            Settings::instance().enforcesTodaysHistoricFixings() = false;
            out.addCase(name + "/" + day, json::object(), result);
        }
    };

    Euribor6M euribor(curve);
    euribor.addFixing(stored, 0.011);
    read("ibor", euribor);
    read("ibor with its own source", Own<Euribor6M>(0.07, curve));
    read("ibor with its own source out of order", Own<Euribor6M>(Null<Real>(), curve));

    const auto ten = ext::make_shared<EuriborSwapIsdaFixA>(10 * Years, curve);
    const auto two = ext::make_shared<EuriborSwapIsdaFixA>(2 * Years, curve);
    ten->addFixing(stored, 0.02);
    ten->addFixing(missing, 0.021);
    two->addFixing(stored, 0.012);
    read("swap spread", SwapSpreadIndex("spread", ten, two, 1.5, -0.5));

    const Handle<Quote> spot(ext::make_shared<SimpleQuote>(105.0));
    EquityIndex equity("equity", TARGET(), EURCurrency(), curve);
    equity.addFixing(stored, 100.0);
    read("equity", equity);
    read("equity with spot", EquityIndex("equity", TARGET(), EURCurrency(), curve, Handle<YieldTermStructure>(), spot));
    read("equity with its own source", Own<EquityIndex>(50.0, "equity", TARGET(), EURCurrency(), curve));
    read("equity with its own source out of order",
         Own<EquityIndex>(Null<Real>(), "equity", TARGET(), EURCurrency(), curve, Handle<YieldTermStructure>(), spot));

    const auto rpi = ext::make_shared<UKRPI>();
    rpi->addFixing(Date(1, May, 2015), 258.5);
    for (const auto& [day, d] : std::vector<std::pair<std::string, Date>>{
             {"stored", Date(15, May, 2015)}, {"missing", Date(15, June, 2015)}, {"later", Date(15, September, 2015)}})
        out.addCase("inflation/" + day, json::object(),
                    json{{"past", attempt([&] { return rpi->pastFixing(d); })},
                         {"fixing", attempt([&] { return rpi->fixing(d); })},
                         {"past of the yearly rate", attempt([&] { return YoYInflationIndex(rpi).pastFixing(d); })}});

    // coupons
    const auto rate = [&](FloatingRateCoupon& coupon, const ext::shared_ptr<FloatingRateCouponPricer>& pricer) {
        coupon.setPricer(pricer);
        return attempt([&] { return coupon.rate(); });
    };
    for (const auto& [name, index] : std::vector<std::pair<std::string, ext::shared_ptr<IborIndex>>>{
             {"missing", ext::make_shared<Euribor6M>(curve)},
             {"own source", ext::make_shared<Own<Euribor6M>>(0.07, curve)},
             {"own source out of order", ext::make_shared<Own<Euribor6M>>(Null<Real>(), curve)}}) {
        json result = json::object();
        for (int fixingDays : {1, 0}) {
            IborCoupon coupon(Date(16, March, 2016), 100.0, today, Date(16, March, 2016), fixingDays, index);
            result[fixingDays == 1 ? "before today" : "today"] = rate(coupon, ext::make_shared<BlackIborCouponPricer>());
        }
        out.addCase("ibor coupon/" + name, json::object(), result);
    }

    const Date start(1, September, 2015), end(8, September, 2015);
    const Handle<OptionletVolatilityStructure> vol(ext::make_shared<ConstantOptionletVolatility>(
        today, TARGET(), Following, 0.2, Actual365Fixed()));
    const auto overnight = [&](const std::string& name) {
        for (const auto& [source, index] : std::vector<std::pair<std::string, ext::shared_ptr<OvernightIndex>>>{
                 {"stored", ext::make_shared<Sofr>(curve)},
                 {"own source", ext::make_shared<Own<Sofr>>(0.07, curve)},
                 {"own source out of order", ext::make_shared<Own<Sofr>>(Null<Real>(), curve)}}) {
            json result = json::object();
            for (const RateAveraging::Type averaging : {RateAveraging::Compound, RateAveraging::Simple}) {
                const bool compound = averaging == RateAveraging::Compound;
                for (const Date& to : {end, today + 7}) {
                    const std::string key = std::string(compound ? "compounded" : "averaged") +
                                            (to == end ? " in the past" : " over today");
                    const auto coupon = ext::make_shared<OvernightIndexedCoupon>(
                        to, 100.0, start, to, index, 1.0, 0.0, Date(), Date(), DayCounter(), false, averaging);
                    ext::shared_ptr<FloatingRateCouponPricer> pricer;
                    if (compound)
                        pricer = ext::make_shared<BlackCompoundingOvernightIndexedCouponPricer>(vol);
                    else
                        pricer = ext::make_shared<BlackAveragingOvernightIndexedCouponPricer>(vol);
                    result[key] = rate(*coupon, pricer);
                    CappedFlooredOvernightIndexedCoupon capped(coupon, 0.008, Null<Real>(), false, true);
                    result[key + ", capped each day"] = rate(capped, pricer);
                }
            }
            out.addCase("overnight coupon/" + name + "/" + source, json::object(), result);
        }
    };
    overnight("no fixings");
    Sofr sofr(curve);
    for (Date d = start - 7; d < today; ++d)
        if (sofr.isValidFixingDate(d))
            sofr.addFixing(d, 0.01);
    overnight("fixings before today");
    sofr.addFixing(today, 0.012);
    overnight("fixings until today");
    out.write();
    return 0;
}
