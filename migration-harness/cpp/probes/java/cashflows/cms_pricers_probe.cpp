// migration-harness/cpp/probes/cashflows/cms_pricers_probe.cpp
// AnalyticHaganPricer, NumericHaganPricer and LinearTsrPricer on single CMS coupons: every yield curve model, every
// strategy for the integration bounds, lognormal, shifted lognormal and normal volatilities.

#include <ql/version.hpp>
#include <ql/cashflows/cmscoupon.hpp>
#include <ql/cashflows/conundrumpricer.hpp>
#include <ql/cashflows/lineartsrpricer.hpp>
#include <ql/indexes/swap/euriborswap.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/volatility/swaption/swaptionconstantvol.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/daycounters/actual360.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include "../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

int main() {
    ReferenceWriter out("cashflows/cms_pricers", QL_VERSION, "cms_pricers_probe");

    const Calendar calendar = TARGET();
    const Date today(28, January, 2010);
    Settings::instance().evaluationDate() = today;
    const Handle<YieldTermStructure> curve(ext::make_shared<FlatForward>(today, 0.04, Actual360()));

    const auto volatility = [&](VolatilityType type, Real vol, Real shift) {
        return Handle<SwaptionVolatilityStructure>(ext::make_shared<ConstantSwaptionVolatility>(
            today, calendar, ModifiedFollowing, vol, Actual365Fixed(), type, shift));
    };
    const std::vector<std::pair<std::string, Handle<SwaptionVolatilityStructure>>> vols = {
        {"lognormal", volatility(ShiftedLognormal, 0.20, 0.0)},
        {"normal", volatility(Normal, 0.008, 0.0)},
        {"shifted", volatility(ShiftedLognormal, 0.12, 0.03)}};

    // the last coupon was fixed before the evaluation date
    struct CouponData { Integer startMonths, months, tenorYears; Real gearing; Spread spread; };
    const std::vector<CouponData> coupons = {
        {24, 6, 10, 1.0, 0.0}, {120, 12, 5, 1.3, 0.002}, {36, 3, 2, 0.7, -0.001}, {-3, 6, 10, 1.3, 0.002}};
    const std::vector<Rate> strikes = {-0.01, 0.005, 0.02, 0.042, 0.06, 0.15};

    for (Size c = 0; c < coupons.size(); ++c) {
        const CouponData& d = coupons[c];
        const auto index = ext::make_shared<EuriborSwapIsdaFixA>(d.tenorYears * Years, curve);
        const Date start = calendar.advance(today, d.startMonths, Months);
        const Date end = calendar.advance(start, d.months, Months);
        CmsCoupon coupon(end, 100000.0, start, end, 2, index, d.gearing, d.spread, Date(), Date(), Actual360());
        if (coupon.fixingDate() < today)
            index->addFixing(coupon.fixingDate(), 0.043);

        const auto addCase = [&](const std::string& name, const std::string& vol, Real reversion,
                                 FloatingRateCouponPricer& pricer) {
            pricer.initialize(coupon);
            json caplets = json::array(), floorlets = json::array();
            for (Rate strike : strikes) {
                const bool allowed = strike > 0.0 || vol != "lognormal";
                caplets.push_back(allowed ? json(pricer.capletPrice(strike)) : json(nullptr));
                floorlets.push_back(allowed ? json(pricer.floorletPrice(strike)) : json(nullptr));
            }
            out.addCase(name + "/" + vol + "/coupon " + std::to_string(c) + "/reversion " +
                            (reversion == 0.0 ? "0" : reversion == 0.01 ? "0.01" : "-0.05"),
                        json{{"pricer", name}, {"volatility", vol}, {"reversion", reversion},
                             {"start_months", d.startMonths}, {"months", d.months}, {"tenor_years", d.tenorYears},
                             {"gearing", d.gearing}, {"spread", d.spread}, {"strikes", strikes}},
                        json{{"swaplet_price", pricer.swapletPrice()},
                             {"swaplet_rate", pricer.swapletRate()},
                             {"caplet_rate", pricer.capletRate(0.042)},
                             {"floorlet_rate", pricer.floorletRate(0.042)},
                             {"caplets", caplets},
                             {"floorlets", floorlets}});
        };

        for (const auto& [volName, vol] : vols) {
            for (Real reversion : {0.0, 0.01, -0.05}) {
                const Handle<Quote> quote(ext::make_shared<SimpleQuote>(reversion));
                if (volName != "shifted") {
                    for (auto model : {GFunctionFactory::Standard, GFunctionFactory::ExactYield,
                                       GFunctionFactory::ParallelShifts, GFunctionFactory::NonParallelShifts}) {
                        if (reversion != 0.01 && model != GFunctionFactory::NonParallelShifts)
                            continue;
                        std::ostringstream modelName;
                        modelName << model;
                        AnalyticHaganPricer analytic(vol, model, quote);
                        addCase("Analytic " + modelName.str(), volName, reversion, analytic);
                        NumericHaganPricer numeric(vol, model, quote);
                        addCase("Numeric " + modelName.str(), volName, reversion, numeric);
                        NumericHaganPricer precise(vol, model, quote, 0.0, 1.0, 1.0e-10, 0.3);
                        addCase("Precise " + modelName.str(), volName, reversion, precise);
                    }
                }
                using S = LinearTsrPricer::Settings;
                std::vector<std::pair<std::string, S>> settings = {
                    {"default", S()},
                    {"rate bound", S().withRateBound(0.001, 0.2)},
                    {"stddevs", S().withBSStdDevs()},
                    {"stddevs bounded", S().withBSStdDevs(4.0, 0.01, 0.08)},
                    {"price", S().withPriceThreshold()},
                    {"price bounded", S().withPriceThreshold(1.0e-4, 0.01, 0.08)}};
                if (volName != "normal") {
                    settings.emplace_back("vega", S().withVegaRatio());
                    settings.emplace_back("vega bounded", S().withVegaRatio(0.05, 0.01, 0.08));
                }
                for (const auto& [settingsName, s] : settings) {
                    LinearTsrPricer linear(vol, quote, Handle<YieldTermStructure>(), s);
                    addCase("Linear " + settingsName, volName, reversion, linear);
                }
            }
        }
    }
    out.write();
    return 0;
}
