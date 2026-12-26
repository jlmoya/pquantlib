// migration-harness/cpp/probes/pricingengines/sequential_sums_probe.cpp
// Prices of engines that add many numbers one after the other: another order of the additions changes the last digits.

#include <ql/version.hpp>
#include <ql/exercise.hpp>
#include <ql/instruments/asianoption.hpp>
#include <ql/instruments/basketoption.hpp>
#include <ql/instruments/floatfloatswap.hpp>
#include <ql/instruments/floatfloatswaption.hpp>
#include <ql/indexes/ibor/euribor.hpp>
#include <ql/models/shortrate/onefactormodels/gsr.hpp>
#include <ql/pricingengines/asian/analytic_discr_geom_av_price.hpp>
#include <ql/pricingengines/asian/analytic_discr_geom_av_strike.hpp>
#include <ql/pricingengines/basket/choibasketengine.hpp>
#include <ql/pricingengines/basket/denglizhoubasketengine.hpp>
#include <ql/pricingengines/basket/singlefactorbsmbasketengine.hpp>
#include <ql/pricingengines/swaption/gaussian1dfloatfloatswaptionengine.hpp>
#include <ql/processes/blackscholesprocess.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/volatility/equityfx/blackconstantvol.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/daycounters/actual360.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <string>
#include <vector>
#include "../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {

    typedef std::vector<ext::shared_ptr<GeneralizedBlackScholesProcess>> Processes;

    struct FloatEngine : Gaussian1dFloatFloatSwaptionEngine {
        using Gaussian1dFloatFloatSwaptionEngine::Gaussian1dFloatFloatSwaptionEngine;
        Array guess(const Date& expiry) const { return initialGuess(expiry); }
    };

}

int main() {
    ReferenceWriter out("pricingengines/sequential_sums", QL_VERSION, "sequential_sums_probe");
    const Date today(16, September, 2015);
    Settings::instance().evaluationDate() = today;
    const DayCounter act365 = Actual365Fixed();
    const auto flat = [&](Rate r) {
        return Handle<YieldTermStructure>(ext::make_shared<FlatForward>(today, r, act365));
    };
    const Handle<YieldTermStructure> rate = flat(0.031);
    const auto process = [&](Real spot, Rate dividend, Volatility vol) {
        return ext::make_shared<BlackScholesMertonProcess>(
            Handle<Quote>(ext::make_shared<SimpleQuote>(spot)), flat(dividend), rate,
            Handle<BlackVolTermStructure>(ext::make_shared<BlackConstantVol>(today, TARGET(), vol, act365)));
    };

    // averages of many fixings
    const auto stock = process(100.0, 0.012, 0.23);
    for (int fixings : {1, 7, 12, 52, 101, 250}) {
        std::vector<Date> dates;
        for (int i = 1; i <= fixings; ++i)
            dates.push_back(today + i * 3);
        const auto exercise = ext::make_shared<EuropeanExercise>(dates.back());
        json prices = json::array();
        for (Real strike : {90.0, 101.3, 110.0}) {
            DiscreteAveragingAsianOption option(Average::Geometric, 1.0, 0, dates,
                                                ext::make_shared<PlainVanillaPayoff>(Option::Call, strike), exercise);
            option.setPricingEngine(ext::make_shared<AnalyticDiscreteGeometricAveragePriceAsianEngine>(stock));
            prices.push_back(option.NPV());
            option.setPricingEngine(ext::make_shared<AnalyticDiscreteGeometricAverageStrikeAsianEngine>(stock));
            prices.push_back(option.NPV());
        }
        out.addCase("geometric average/" + std::to_string(fixings), json::object(), prices);
    }

    // baskets
    const auto maturity = ext::make_shared<EuropeanExercise>(Date(16, March, 2017));
    const auto assets = [&](Size n, bool constant) {
        Processes result;
        for (Size i = 0; i < n; ++i)
            result.push_back(process(50.0 + 7.3 * i, 0.01 + 0.0017 * i, constant ? 0.0 : 0.15 + 0.013 * i));
        return result;
    };
    const auto correlation = [](Size n) {
        Matrix rho(n, n);
        for (Size i = 0; i < n; ++i)
            for (Size j = 0; j < n; ++j)
                rho[i][j] = i == j ? 1.0 : 0.2 + 0.03 * ((i + j) % 5);
        return rho;
    };
    const auto weights = [](Size n, Size positive) {
        Array w(n);
        for (Size i = 0; i < n; ++i)
            w[i] = i < positive ? 0.31 + 0.07 * i : -(0.05 + 0.013 * i);
        return w;
    };
    const auto basket = [&](Option::Type type, Real strike, const Array& w, const ext::shared_ptr<PricingEngine>& e) {
        BasketOption option(ext::make_shared<AverageBasketPayoff>(ext::make_shared<PlainVanillaPayoff>(type, strike), w),
                            maturity);
        option.setPricingEngine(e);
        json result = {{"NPV", option.NPV()}};
        for (Size i = 0; i < w.size(); ++i) {
            const std::string name = "forwardDelta " + std::to_string(i);
            if (option.additionalResults().count(name) != 0)
                result[name] = option.result<Real>(name);
        }
        return result;
    };
    for (Option::Type type : {Option::Call, Option::Put}) {
        const std::string name = type == Option::Call ? "/call" : "/put";
        for (Size n : {3, 10, 14}) {
            const std::string size = "/" + std::to_string(n) + name;
            const Array w = weights(n, n == 3 ? 1 : 4);
            out.addCase("Deng Li Zhou" + size, json::object(),
                        basket(type, 7.0, w, ext::make_shared<DengLiZhouBasketEngine>(assets(n, false), correlation(n))));
            const Array all = weights(n, n);
            out.addCase("one factor" + size, json::object(),
                        basket(type, 60.0 * n / 3, all, ext::make_shared<SingleFactorBsmBasketEngine>(assets(n, false))));
            out.addCase("one factor, no volatility" + size, json::object(),
                        basket(type, type == Option::Call ? 50.0 : 1000.0, all,
                               ext::make_shared<SingleFactorBsmBasketEngine>(assets(n, true))));
        }
        for (Size n : {2, 4})
            for (bool control : {false, true})
                out.addCase("Choi/" + std::to_string(n) + (control ? "/control variate" : "/plain") + name,
                            json::object(),
                            basket(type, 20.0, weights(n, n / 2),
                                   ext::make_shared<ChoiBasketEngine>(assets(n, false), correlation(n), 4.0, 2000, true,
                                                                      control)));
    }

    // the start of a calibration basket
    {
        const Schedule quarterly(today, Date(16, September, 2025), 3 * Months, TARGET(), ModifiedFollowing,
                                 ModifiedFollowing, DateGeneration::Forward, false);
        std::vector<Real> nominals;
        for (Size i = 0; i + 1 < quarterly.size(); ++i)
            nominals.push_back(100.1 - 1.37 * i);
        const auto euribor = ext::make_shared<Euribor3M>(rate);
        const auto swap = ext::make_shared<FloatFloatSwap>(Swap::Payer, nominals, nominals, quarterly, euribor,
                                                           Actual360(), quarterly, euribor, Actual360());
        const auto model = ext::make_shared<Gsr>(rate, std::vector<Date>(), std::vector<Real>{0.01}, 0.01);
        const auto engine = ext::make_shared<FloatEngine>(model);
        const Date first(16, September, 2016);
        FloatFloatSwaption option(swap, ext::make_shared<EuropeanExercise>(first));
        option.setupArguments(engine->getArguments());
        json result = json::array();
        for (int years : {0, 1, 2, 5}) {
            const Array guess = engine->guess(first + years * Years);
            for (Real x : guess)
                result.push_back(x);
        }
        out.addCase("initial guess", json::object(), result);
    }
    out.write();
    return 0;
}
