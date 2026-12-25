// migration-harness/cpp/probes/v143_pe_volrange/probe.cpp
//
// Vanilla options that expire after the last date of the volatility curve. The engines ask for the variance without
// extrapolation, so they fail unless the curve itself allows it.
//
// Emits JSON on stdout; regenerate.py redirects it to references/v143/pe/volrange.json.

#include <ql/exercise.hpp>
#include <ql/instruments/vanillaoption.hpp>
#include <ql/methods/lattices/binomialtree.hpp>
#include <ql/models/shortrate/onefactormodels/hullwhite.hpp>
#include <ql/pricingengines/vanilla/analyticbsmhullwhiteengine.hpp>
#include <ql/pricingengines/vanilla/analyticdigitalamericanengine.hpp>
#include <ql/pricingengines/vanilla/analyticdividendeuropeanengine.hpp>
#include <ql/pricingengines/vanilla/analyticeuropeanengine.hpp>
#include <ql/pricingengines/vanilla/baroneadesiwhaleyengine.hpp>
#include <ql/pricingengines/vanilla/binomialengine.hpp>
#include <ql/pricingengines/vanilla/bjerksundstenslandengine.hpp>
#include <ql/pricingengines/vanilla/integralengine.hpp>
#include <ql/pricingengines/vanilla/jumpdiffusionengine.hpp>
#include <ql/pricingengines/vanilla/juquadraticengine.hpp>
#include <ql/processes/blackscholesprocess.hpp>
#include <ql/processes/merton76process.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/volatility/equityfx/blackvariancecurve.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <iostream>
#include <map>
#include <nlohmann/json.hpp>
#include <string>

using namespace QuantLib;
using json = nlohmann::json;

int main() {
    const Date today(15, June, 2026);
    Settings::instance().evaluationDate() = today;
    const DayCounter dc = Actual365Fixed();
    const auto flat = [&](Rate r) { return Handle<YieldTermStructure>(ext::make_shared<FlatForward>(today, r, dc)); };
    const auto quote = [](Real x) { return Handle<Quote>(ext::make_shared<SimpleQuote>(x)); };
    const Date expiry = today + 730;

    json cases = json::array();
    for (bool extrapolate : {false, true}) {
        const auto curve = ext::make_shared<BlackVarianceCurve>(today, std::vector<Date>{today + 180, today + 365},
                                                                std::vector<Volatility>{0.20, 0.25}, dc);
        curve->enableExtrapolation(extrapolate);
        const Handle<BlackVolTermStructure> vol(curve);
        const auto process = ext::make_shared<BlackScholesMertonProcess>(quote(95.0), flat(0.02), flat(0.05), vol);
        const auto merton = ext::make_shared<Merton76Process>(quote(95.0), flat(0.02), flat(0.05), vol, quote(0.3),
                                                              quote(-0.1), quote(0.15));
        const std::map<std::string, ext::shared_ptr<PricingEngine>> engines{
            {"analytic_european", ext::make_shared<AnalyticEuropeanEngine>(process)},
            {"analytic_dividend_european", ext::make_shared<AnalyticDividendEuropeanEngine>(process, DividendSchedule())},
            {"analytic_bsm_hull_white",
             ext::make_shared<AnalyticBSMHullWhiteEngine>(-0.3, process, ext::make_shared<HullWhite>(flat(0.05)))},
            {"integral", ext::make_shared<IntegralEngine>(process)},
            {"jump_diffusion", ext::make_shared<JumpDiffusionEngine>(merton)},
            {"binomial", ext::make_shared<BinomialVanillaEngine<CoxRossRubinstein>>(process, 20)},
            {"barone_adesi_whaley", ext::make_shared<BaroneAdesiWhaleyApproximationEngine>(process)},
            {"ju_quadratic", ext::make_shared<JuQuadraticApproximationEngine>(process)},
            {"bjerksund_stensland", ext::make_shared<BjerksundStenslandApproximationEngine>(process)},
            {"analytic_digital_american", ext::make_shared<AnalyticDigitalAmericanEngine>(process)}};
        for (const auto& e : engines) {
            const bool digital = e.first == "analytic_digital_american";
            const bool american = digital || e.first == "barone_adesi_whaley" || e.first == "ju_quadratic" ||
                                  e.first == "bjerksund_stensland";
            ext::shared_ptr<StrikedTypePayoff> payoff = ext::make_shared<PlainVanillaPayoff>(Option::Put, 100.0);
            if (digital)
                payoff = ext::make_shared<CashOrNothingPayoff>(Option::Call, 100.0, 10.0);
            ext::shared_ptr<Exercise> exercise = ext::make_shared<EuropeanExercise>(expiry);
            if (american)
                exercise = ext::make_shared<AmericanExercise>(today, expiry);
            VanillaOption option(payoff, exercise);
            option.setPricingEngine(e.second);
            json npv;
            try {
                npv = option.NPV();
            } catch (const std::exception&) {
                npv = "throws";
            }
            cases.push_back({{"engine", e.first}, {"extrapolate", extrapolate}, {"npv", npv}});
        }
    }
    std::cout << json{{"cases", cases}}.dump(1) << '\n';
    return 0;
}
