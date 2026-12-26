// migration-harness/cpp/probes/java/cashflows/quanto_coupon_probe.cpp
// Rates and prices of BlackIborQuantoCouponPricer for coupons, caplets and floorlets, in advance and in arrears, with
// lognormal, shifted and normal volatilities; also of a fixing that is known, and of capped and floored coupons.

#include <ql/version.hpp>
#include <ql/cashflows/capflooredcoupon.hpp>
#include <ql/cashflows/iborcoupon.hpp>
#include <ql/experimental/coupons/quantocouponpricer.hpp>
#include <ql/indexes/ibor/euribor.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/volatility/equityfx/blackconstantvol.hpp>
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
    ReferenceWriter out("cashflows/quanto/coupon", QL_VERSION, "quanto_coupon_probe");
    const Date today(16, September, 2015);
    Settings::instance().evaluationDate() = today;
    Handle<YieldTermStructure> curve(ext::make_shared<FlatForward>(today, 0.03, Actual365Fixed()));
    const auto index = ext::make_shared<Euribor6M>(curve);
    index->addFixing(Date(10, September, 2015), 0.031);
    Handle<BlackVolTermStructure> fx(ext::make_shared<BlackConstantVol>(today, TARGET(), 0.15, Actual365Fixed()));

    struct Volatility_ { std::string name; Volatility value; VolatilityType type; Real shift; };
    struct Coupon_ { std::string name; Date payment, start, end; bool inArrears; };
    for (const Volatility_& v : {Volatility_{"lognormal", 0.3, ShiftedLognormal, 0.0},
                                 Volatility_{"shifted", 0.2, ShiftedLognormal, 0.01},
                                 Volatility_{"normal", 0.008, Normal, 0.0}})
        for (const Coupon_& c :
             {Coupon_{"in advance", Date(19, March, 2018), Date(18, September, 2017), Date(19, March, 2018), false},
              Coupon_{"in arrears", Date(19, March, 2018), Date(18, September, 2017), Date(19, March, 2018), true},
              Coupon_{"fixed", Date(14, March, 2016), Date(14, September, 2015), Date(14, March, 2016), false}})
            for (Real rho : {0.4, -0.6}) {
                Handle<OptionletVolatilityStructure> caplets(ext::make_shared<ConstantOptionletVolatility>(
                    today, TARGET(), Following, v.value, Actual365Fixed(), v.type, v.shift));
                auto coupon = ext::make_shared<IborCoupon>(c.payment, 1000.0, c.start, c.end, 2, index, 1.5, 0.002,
                                                           Date(), Date(), Actual360(), c.inArrears);
                auto pricer = ext::make_shared<BlackIborQuantoCouponPricer>(
                    fx, Handle<Quote>(ext::make_shared<SimpleQuote>(rho)), caplets);
                CappedFlooredCoupon both(coupon, 0.05, 0.04);
                both.setPricer(pricer);
                json result{{"both", both.rate()}};
                pricer->initialize(*coupon);
                auto value = [&](const std::string& what, const std::function<Real()>& f) {
                    try {
                        result[what] = f();
                    } catch (std::exception& e) {
                        result[what] = e.what();
                    }
                };
                value("rate", [&] { return coupon->rate(); });
                value("adjusted", [&] { return coupon->adjustedFixing(); });
                value("swapletRate", [&] { return pricer->swapletRate(); });
                value("swapletPrice", [&] { return pricer->swapletPrice(); });
                value("capletRate", [&] { return pricer->capletRate(0.035); });
                value("capletPrice", [&] { return pricer->capletPrice(0.035); });
                value("floorletRate", [&] { return pricer->floorletRate(0.028); });
                value("floorletPrice", [&] { return pricer->floorletPrice(0.028); });
                out.addCase(v.name + ", " + c.name + ", " + (rho > 0 ? "positive" : "negative"),
                            {{"volatility", v.value}, {"normal", v.type == Normal}, {"shift", v.shift},
                             {"start", c.start.serialNumber()}, {"end", c.end.serialNumber()},
                             {"payment", c.payment.serialNumber()}, {"inArrears", c.inArrears}, {"rho", rho}},
                            result);
            }
    out.write();
    return 0;
}
