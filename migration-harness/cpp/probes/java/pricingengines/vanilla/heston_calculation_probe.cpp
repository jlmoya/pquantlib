#include <ql/version.hpp>
#include <ql/pricingengines/vanilla/analytichestonengine.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

int main() {
    using Engine = AnalyticHestonEngine;
    ReferenceWriter out("java/pricingengines/vanilla/heston/calculation", QL_VERSION, "heston_calculation_probe");
    const Date today(15, June, 2026);
    Settings::instance().evaluationDate() = today;
    auto flat = [&](Rate r) {
        return Handle<YieldTermStructure>(ext::make_shared<FlatForward>(today, r, Actual365Fixed()));
    };
    auto process = ext::make_shared<HestonProcess>(flat(0.05), flat(0.0),
        Handle<Quote>(ext::make_shared<SimpleQuote>(100.0)), 0.04, 2.0, 0.04, 0.3, -0.7);
    Engine engine(ext::make_shared<HestonModel>(process));
    const auto integration = Engine::Integration::gaussLaguerre(144);
    for (auto formula : {Engine::Gatheral, Engine::BranchCorrection, Engine::AndersenPiterbarg,
                         Engine::AndersenPiterbargOptCV, Engine::AsymptoticChF, Engine::OptimalCV,
                         Engine::AngledContour, Engine::AngledContourNoCV}) {
        for (auto type : {Option::Call, Option::Put}) {
            json inputs{{"formula", int(formula)}, {"call", type == Option::Call}};
            const auto name = std::to_string(int(formula)) + (type == Option::Call ? " call" : " put");
            Real value;
            Size evaluations;
            try {
                Engine::doCalculation(0.96, 0.99, 102.0, 105.0, 1.25, 1.8, 0.05, 0.32, 0.043, -0.6,
                    PlainVanillaPayoff(type, 105.0), integration, formula,
                    formula == Engine::Gatheral ? nullptr : &engine, value, evaluations);
                out.addCase(name, inputs, json{{"value", value}, {"evaluations", evaluations}});
            } catch (const std::exception& e) {
                out.addCase(name, inputs, e.what());
            }
        }
    }
    out.write();
}
