// migration-harness/cpp/probes/cashflows/black_ibor_timing_adjustment_probe.cpp
// Rates and prices of BlackIborCouponPricer for coupons that are paid in arrears, before the index period starts,
// within it, at its end and after it, with both timing adjustments, lognormal and normal volatilities and a
// correlation. Also what the pricer refuses.

#include <ql/version.hpp>
#include <ql/cashflows/couponpricer.hpp>
#include <ql/cashflows/iborcoupon.hpp>
#include <ql/indexes/ibor/euribor.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/volatility/optionlet/constantoptionletvol.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/daycounters/actual360.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <functional>
#include <string>
#include "../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

int main() {
    ReferenceWriter out("cashflows/black_ibor_timing_adjustment", QL_VERSION, "black_ibor_timing_adjustment_probe");
    const Date today(16, September, 2015), start(18, September, 2017), end(19, March, 2018);
    Settings::instance().evaluationDate() = today;
    Handle<YieldTermStructure> curve(ext::make_shared<FlatForward>(today, 0.03, Actual365Fixed()));
    const auto e6 = ext::make_shared<Euribor6M>(curve), noCurve = ext::make_shared<Euribor6M>();
    auto volatility = [&](Volatility v, VolatilityType type, Real shift) {
        return Handle<OptionletVolatilityStructure>(ext::make_shared<ConstantOptionletVolatility>(
            today, TARGET(), Following, v, Actual365Fixed(), type, shift));
    };
    const auto lognormal = volatility(0.3, ShiftedLognormal, 0.0), shifted = volatility(0.2, ShiftedLognormal, 0.01),
               normal = volatility(0.008, Normal, 0.0);
    const Handle<OptionletVolatilityStructure> none;
    const Handle<Quote> one(ext::make_shared<SimpleQuote>(1.0)), some(ext::make_shared<SimpleQuote>(0.6)), missing;

    auto add = [&](const std::string& name, const Date& payment, bool inArrears, const Date& from, const Date& to,
                   const ext::shared_ptr<IborIndex>& index, const Handle<OptionletVolatilityStructure>& v,
                   BlackIborCouponPricer::TimingAdjustment adjustment, const Handle<Quote>& correlation) {
        IborCoupon coupon(payment, 1000.0, from, to, 2, index, 1.5, 0.002, Date(), Date(), Actual360(), inArrears);
        auto pricer = ext::make_shared<BlackIborCouponPricer>(v, adjustment, correlation);
        coupon.setPricer(pricer);
        json result;
        auto value = [&](const std::string& what, const std::function<Real()>& f) {
            try {
                result[what] = f();
            } catch (std::exception& e) {
                result[what] = e.what();
            }
        };
        pricer->initialize(coupon);
        value("swapletRate", [&] { return pricer->swapletRate(); });
        value("swapletPrice", [&] { return pricer->swapletPrice(); });
        value("capletRate", [&] { return pricer->capletRate(0.035); });
        value("capletPrice", [&] { return pricer->capletPrice(0.035); });
        value("floorletRate", [&] { return pricer->floorletRate(0.028); });
        value("floorletPrice", [&] { return pricer->floorletPrice(0.028); });
        out.addCase(name, json::object(), result);
    };

    const auto black = BlackIborCouponPricer::Black76, bivariate = BlackIborCouponPricer::BivariateLognormal;
    struct Payment { std::string name; Date date; bool inArrears; };
    // the index of the coupon in advance runs from 18 September 2017 to 19 March 2018
    const Payment payments[] = {
        {"on_time", end, false},
        {"late", Date(18, June, 2018), false},
        {"within", Date(18, December, 2017), false},
        {"at_start", start, false},
        {"early", Date(18, July, 2017), false},
        {"arrears", end, true},
        {"arrears_late", Date(18, June, 2018), true},
        {"arrears_very_late", Date(19, December, 2018), true}};
    for (const auto& p : payments) {
        add(p.name + "_black", p.date, p.inArrears, start, end, e6, lognormal, black, one);
        add(p.name + "_bivariate", p.date, p.inArrears, start, end, e6, lognormal, bivariate, one);
        add(p.name + "_correlation", p.date, p.inArrears, start, end, e6, shifted, bivariate, some);
        add(p.name + "_normal", p.date, p.inArrears, start, end, e6, normal, bivariate, some);
    }
    add("no_volatility_in_advance", end, false, start, end, e6, none, black, one);
    add("no_volatility_in_arrears", end, true, start, end, e6, none, black, one);
    add("no_correlation", Date(18, June, 2018), false, start, end, e6, lognormal, bivariate, missing);
    add("no_correlation_black", end, true, start, end, e6, lognormal, black, missing);
    add("no_curve", end, true, start, end, noCurve, lognormal, black, one);

    // fixed two business days before the 14th of September, so that only the past fixing counts
    noCurve->addFixing(Date(10, September, 2015), 0.031);
    add("fixed_in_arrears", Date(14, September, 2015), true, Date(16, March, 2015), Date(14, September, 2015), e6,
        lognormal, black, one);
    out.write();
    return 0;
}
