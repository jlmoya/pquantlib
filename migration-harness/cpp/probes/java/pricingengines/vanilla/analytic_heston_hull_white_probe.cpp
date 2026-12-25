// Reference values for AnalyticHestonHullWhiteEngine. The engine has two formulas for the variance of the interest rate:
// the mean reversions 0.05 and 0.01 use the general one, 1e-6 the limit for a small product of mean reversion and time.

#include <ql/version.hpp>
#include <ql/exercise.hpp>
#include <ql/instruments/vanillaoption.hpp>
#include <ql/models/equity/hestonmodel.hpp>
#include <ql/models/shortrate/onefactormodels/hullwhite.hpp>
#include <ql/pricingengines/vanilla/analytichestonhullwhiteengine.hpp>
#include <ql/processes/hestonprocess.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <vector>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

int main() {
    ReferenceWriter out("pricingengines/vanilla/analytic_heston_hull_white", QL_VERSION,
                        "analytic_heston_hull_white_probe");
    const Date today(15, July, 2026);
    const DayCounter dc = Actual365Fixed();
    Settings::instance().evaluationDate() = today;

    const Handle<Quote> s0(ext::make_shared<SimpleQuote>(100.0));
    const Handle<YieldTermStructure> r(ext::make_shared<FlatForward>(today, 0.0525, dc));
    const Handle<YieldTermStructure> q(ext::make_shared<FlatForward>(today, 0.04, dc));
    const auto heston =
        ext::make_shared<HestonModel>(ext::make_shared<HestonProcess>(r, q, s0, 0.04, 1.0, 0.04, 0.4, -0.7));

    const std::vector<Integer> years = {1, 5, 10};
    const std::vector<Real> moneyness = {0.7, 1.0, 1.4};
    const auto prices = [&](const ext::shared_ptr<PricingEngine>& engine) {
        json values = json::array();
        for (Integer y : years) {
            const Date maturity = today + y * 365;
            const Real fwd = s0->value() * q->discount(maturity) / r->discount(maturity);
            for (Real m : moneyness)
                for (Option::Type type : {Option::Call, Option::Put}) {
                    VanillaOption option(ext::make_shared<PlainVanillaPayoff>(type, m * fwd),
                                         ext::make_shared<EuropeanExercise>(maturity));
                    option.setPricingEngine(engine);
                    values.push_back(option.NPV());
                }
        }
        return values;
    };

    for (Real a : {0.05, 0.01, 1e-6}) {
        const auto hullWhite = ext::make_shared<HullWhite>(r, a, 0.01);
        out.addCase("a_" + std::to_string(a),
                    json{{"a", a}, {"sigma", 0.01}, {"years", years}, {"moneyness", moneyness}},
                    json{{"default", prices(ext::make_shared<AnalyticHestonHullWhiteEngine>(heston, hullWhite))},
                         {"adaptive", prices(ext::make_shared<AnalyticHestonHullWhiteEngine>(heston, hullWhite, 1e-10,
                                                                                              1000000))}});
    }
    out.write();
    return 0;
}
