// migration-harness/cpp/probes/java/cashflows/pricer_corners_probe.cpp
// Range accruals and options on a spread of swap rates without volatility, and with gearings of the same sign.

#include <ql/version.hpp>
#include <ql/cashflows/lineartsrpricer.hpp>
#include <ql/cashflows/rangeaccrual.hpp>
#include <ql/currencies/europe.hpp>
#include <ql/experimental/coupons/cmsspreadcoupon.hpp>
#include <ql/experimental/coupons/lognormalcmsspreadpricer.hpp>
#include <ql/indexes/ibor/euribor.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/volatility/flatsmilesection.hpp>
#include <ql/termstructures/volatility/swaption/swaptionconstantvol.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/daycounters/actual360.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <functional>
#include "../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {
    json attempt(const std::function<Real()>& f) {
        try {
            return f();
        } catch (const std::exception& e) {
            return e.what();
        }
    }
}

int main() {
    ReferenceWriter out("cashflows/pricer_corners", QL_VERSION, "pricer_corners_probe");
    const Date today(16, September, 2015);
    Settings::instance().evaluationDate() = today;
    const Actual365Fixed dc;
    const Handle<YieldTermStructure> curve(ext::make_shared<FlatForward>(today, 0.03, dc));
    const auto euribor = ext::make_shared<Euribor6M>(curve);

    const Date start(16, September, 2016), end(16, March, 2017);
    const Schedule observations(start, end, 1 * Months, TARGET(), ModifiedFollowing, ModifiedFollowing,
                                DateGeneration::Forward, false);
    for (const Volatility vol : {0.2, 0.0})
        for (const bool smile : {false, true})
            for (const bool spread : {false, true}) {
                if (spread && !smile)
                    continue;
                RangeAccrualFloatersCoupon coupon(end, 100.0, euribor, start, end, 2, Actual360(), 1.0, 0.0, start, end,
                                                  observations, 0.02, 0.04);
                const auto pricer = ext::make_shared<RangeAccrualPricerByBgm>(
                    0.7, ext::make_shared<FlatSmileSection>(1.0, vol, dc, 0.03),
                    ext::make_shared<FlatSmileSection>(1.5, vol, dc, 0.03), smile, spread);
                coupon.setPricer(pricer);
                out.addCase(std::string("range ") + (vol == 0.0 ? "without volatility" : "with volatility") +
                                (smile ? " smile" : "") + (spread ? " spread" : ""),
                            {{"volatility", vol}, {"smile", smile}, {"spread", spread}},
                            attempt([&] { return coupon.rate(); }));
            }

    const auto swap = [&](Integer years) {
        return ext::make_shared<SwapIndex>("Test", years * Years, 2, EURCurrency(), TARGET(), 1 * Years, Unadjusted,
                                           Actual360(), euribor);
    };
    const Date from(16, September, 2020), to(16, September, 2021);
    for (const Real second : {-1.0, 1.0})
        for (const Volatility vol : {0.2, 0.0})
            for (const VolatilityType type : {ShiftedLognormal, Normal}) {
                const auto index = ext::make_shared<SwapSpreadIndex>("Spread", swap(10), swap(2), 1.0, second);
                const Real v = type == Normal ? vol * 0.03 : vol;
                const Handle<SwaptionVolatilityStructure> surface(ext::make_shared<ConstantSwaptionVolatility>(
                    today, TARGET(), Following, v, dc, type));
                const auto cms = ext::make_shared<LinearTsrPricer>(surface, Handle<Quote>(ext::make_shared<SimpleQuote>(0.01)));
                for (const Rate strike : {-0.01, 0.0, 0.01})
                    for (const bool cap : {true, false})
                        out.addCase(std::string("spread ") + (second < 0.0 ? "difference " : "sum ") +
                                        (vol == 0.0 ? "without volatility " : "with volatility ") +
                                        (type == Normal ? "normal " : "lognormal ") + (cap ? "cap " : "floor ") +
                                        std::to_string(int(strike * 1000.0)),
                                    {{"gearing", second}, {"volatility", v}, {"normal", type == Normal},
                                     {"strike", strike}, {"cap", cap}},
                                    attempt([&] {
                                        const auto pricer = ext::make_shared<LognormalCmsSpreadPricer>(
                                            cms, Handle<Quote>(ext::make_shared<SimpleQuote>(0.5)), curve, 16);
                                        CmsSpreadCoupon coupon(to, 1.0, from, to, 2, index);
                                        coupon.setPricer(pricer);
                                        coupon.rate();
                                        return cap ? pricer->capletRate(strike) : pricer->floorletRate(strike);
                                    }));
            }
    out.write();
    return 0;
}
