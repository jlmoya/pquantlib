// Reference values for AnalyticHestonEngine::OptimalAlpha, for parameters with kappa - sigma*rho above, at and below
// zero. The number of evaluations shows that both sides search the minimum in the same way.

#include <ql/models/equity/hestonmodel.hpp>
#include <ql/pricingengines/vanilla/analytichestonengine.hpp>
#include <ql/processes/hestonprocess.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <ql/version.hpp>
#include "common.hpp"

using namespace QuantLib;
using jqml_harness::ReferenceWriter;
using json = nlohmann::json;

int main() {
    ReferenceWriter out("pricingengines/vanilla/heston_optimal_alpha", QL_VERSION, "heston_optimal_alpha_probe");
    const Date today(15, January, 2026);
    const DayCounter dc = Actual365Fixed();
    Settings::instance().evaluationDate() = today;

    const Handle<Quote> s0(ext::make_shared<SimpleQuote>(100.0));
    const Handle<YieldTermStructure> r(ext::make_shared<FlatForward>(today, 0.05, dc));
    const Handle<YieldTermStructure> q(ext::make_shared<FlatForward>(today, 0.02, dc));

    // v0, kappa, theta, sigma, rho
    const std::vector<std::vector<Real>> parameters = {
        {0.04, 1.0, 0.05, 0.4, -0.6}, {0.1, 0.5, 0.2, 0.8, 0.8}, {0.09, 0.4, 0.08, 0.8, 0.5}, {0.07, 2.0, 0.04, 0.55, -0.8}};
    int n = 0;
    for (const auto& p : parameters) {
        const auto engine = ext::make_shared<AnalyticHestonEngine>(ext::make_shared<HestonModel>(
            ext::make_shared<HestonProcess>(r, q, s0, p[0], p[1], p[2], p[3], p[4])));
        for (const Time t : {0.1, 1.0, 4.0})
            for (const Real strike : {40.0, 100.0, 180.0}) {
                json expected;
                const auto record = [&](const std::string& name, const std::function<json()>& f) {
                    try {
                        expected[name] = f();
                    } catch (const std::exception&) {
                        expected[name] = "error";
                    }
                };
                const AnalyticHestonEngine::OptimalAlpha alpha(t, engine.get());
                record("alphaMax", [&]() -> json { return alpha.alphaMax(strike); });
                record("alphaMin", [&]() -> json { return alpha.alphaMin(strike); });
                record("greaterZero", [&]() -> json {
                    const auto a = alpha.alphaGreaterZero(strike);
                    return json{a.first, a.second};
                });
                record("smallerMinusOne", [&]() -> json {
                    const auto a = alpha.alphaSmallerMinusOne(strike);
                    return json{a.first, a.second};
                });
                record("alpha", [&]() -> json { return alpha(strike); });
                record("evaluations", [&]() -> json { return alpha.numberOfEvaluations(); });
                out.addCase(std::to_string(n++), json{{"parameters", p}, {"t", t}, {"strike", strike}}, expected);
            }
    }
    out.write();
}
