// migration-harness/cpp/probes/java/cashflows/cms_spread_cube_probe.cpp
// LognormalCmsSpreadPricer on a volatility cube: the smile sections give the volatilities of the two swap rates, also
// as volatilities of another type or shift.

#include <ql/version.hpp>
#include <ql/cashflows/lineartsrpricer.hpp>
#include <ql/experimental/coupons/cmsspreadcoupon.hpp>
#include <ql/experimental/coupons/lognormalcmsspreadpricer.hpp>
#include <ql/indexes/swap/euriborswap.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/volatility/swaption/interpolatedswaptionvolatilitycube.hpp>
#include <ql/termstructures/volatility/swaption/swaptionvolmatrix.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/daycounters/actual360.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <ql/utilities/null.hpp>
#include "../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

int main() {
    ReferenceWriter out("cashflows/cms_spread_cube", QL_VERSION, "cms_spread_cube_probe");

    const Date today(23, February, 2018);
    Settings::instance().evaluationDate() = today;
    const Handle<YieldTermStructure> curve(ext::make_shared<FlatForward>(today, 0.02, Actual365Fixed()));
    const auto cms10y = ext::make_shared<EuriborSwapIsdaFixA>(10 * Years, curve, curve);
    const auto cms2y = ext::make_shared<EuriborSwapIsdaFixA>(2 * Years, curve, curve);
    const auto spreadIndex = ext::make_shared<SwapSpreadIndex>("cms10y2y", cms10y, cms2y);

    const std::vector<Period> optionTenors = {1 * Years, 10 * Years, 30 * Years};
    const std::vector<Period> swapTenors = {2 * Years, 10 * Years, 30 * Years};
    const std::vector<Spread> strikeSpreads = {-0.015, -0.005, 0.0, 0.005, 0.02};

    const auto cube = [&](VolatilityType type, Real level, const std::vector<Real>& smile) {
        Matrix atm(3, 3);
        std::vector<std::vector<Handle<Quote>>> spreads(9);
        for (Size i = 0; i < 3; ++i)
            for (Size j = 0; j < 3; ++j) {
                atm[i][j] = level * (1.0 - 0.05 * Real(i) - 0.03 * Real(j));
                for (Real s : smile)
                    spreads[3 * i + j].push_back(
                        Handle<Quote>(ext::make_shared<SimpleQuote>(s * (1.0 - 0.2 * Real(j)))));
            }
        const Handle<SwaptionVolatilityStructure> matrix(ext::make_shared<SwaptionVolatilityMatrix>(
            today, TARGET(), Following, optionTenors, swapTenors, atm, Actual365Fixed(), false, type));
        const auto result = ext::make_shared<InterpolatedSwaptionVolatilityCube>(
            matrix, optionTenors, swapTenors, strikeSpreads, spreads, cms10y, cms2y, false);
        result->enableExtrapolation();
        return Handle<SwaptionVolatilityStructure>(result);
    };
    const Handle<SwaptionVolatilityStructure> lognormal = cube(ShiftedLognormal, 0.25, {0.04, 0.01, 0.0, -0.005, -0.005});
    const Handle<SwaptionVolatilityStructure> normal = cube(Normal, 0.0060, {0.001, 0.0002, 0.0, 0.0001, 0.0001});

    // C++ leaves the shifts without a value if a normal volatility is inherited, so that case is not here
    struct PricerData { std::string cube, type; Real shift1, shift2; };
    const std::vector<PricerData> pricers = {
        {"lognormal", "inherited", 0.0, 0.0},   {"lognormal", "normal", 0.0, 0.0},
        {"lognormal", "lognormal", 0.02, 0.01}, {"normal", "normal", 0.0, 0.0},
        {"normal", "lognormal", 0.02, 0.02},    {"normal", "lognormal", 0.03, 0.015}};
    const Date start(23, February, 2028), end(23, February, 2029);
    const Handle<Quote> reversion(ext::make_shared<SimpleQuote>(0.01));
    const Handle<Quote> correlation(ext::make_shared<SimpleQuote>(0.6));

    for (const PricerData& d : pricers) {
        const auto cms = ext::make_shared<LinearTsrPricer>(d.cube == "normal" ? normal : lognormal, reversion, curve);
        const auto pricer =
            d.type == "inherited"
                ? ext::make_shared<LognormalCmsSpreadPricer>(cms, correlation, curve, 32)
                : ext::make_shared<LognormalCmsSpreadPricer>(cms, correlation, curve, 32,
                                                             d.type == "normal" ? Normal : ShiftedLognormal,
                                                             d.shift1, d.shift2);
        json rates = json::array();
        const std::vector<std::pair<Rate, Rate>> limits = {{Null<Rate>(), Null<Rate>()}, {0.01, Null<Rate>()},
                                                           {Null<Rate>(), 0.002},        {0.01, 0.002},
                                                           {Null<Rate>(), -0.004}};
        for (const auto& [cap, floor] : limits) {
            CappedFlooredCmsSpreadCoupon coupon(end, 10000.0, start, end, 2, spreadIndex, 1.0, 0.0, cap, floor,
                                                Date(), Date(), Actual360(), false);
            coupon.setPricer(pricer);
            rates.push_back(coupon.rate());
        }
        out.addCase(d.cube + " cube, " + d.type + " " + std::to_string(int(1000 * d.shift1 + 0.5)) + " " +
                        std::to_string(int(1000 * d.shift2 + 0.5)),
                    json{{"cube", d.cube}, {"type", d.type}, {"shift1", d.shift1}, {"shift2", d.shift2}},
                    json{{"rates", rates}});
    }
    out.write();
    return 0;
}
