// migration-harness/cpp/probes/termstructures/volatility/equityfx/heston_black_vol_surface_probe.cpp
// The implied volatility and the price of a Heston model at time zero, with every formula. Most of them divide zero by
// zero there, which ends in an error of the Black formula and not in a value.

#include <ql/version.hpp>
#include <ql/models/equity/hestonmodel.hpp>
#include <ql/pricingengines/vanilla/analytichestonengine.hpp>
#include <ql/processes/hestonprocess.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/volatility/equityfx/hestonblackvolsurface.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <functional>
#include "../../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {

    json outcome(const std::function<Real()>& f) {
        try {
            return f();
        } catch (const std::exception& e) {
            return e.what();
        }
    }

}

int main() {
    ReferenceWriter out("termstructures/volatility/equityfx/heston_black_vol_surface", QL_VERSION,
                        "heston_black_vol_surface_probe");
    typedef AnalyticHestonEngine E;
    const Date today(3, October, 2016);
    Settings::instance().evaluationDate() = today;
    const DayCounter dc = Actual365Fixed();
    const Handle<YieldTermStructure> r(ext::make_shared<FlatForward>(today, 0.08, dc));
    const Handle<YieldTermStructure> q(ext::make_shared<FlatForward>(today, 0.03, dc));
    const Handle<Quote> spot(ext::make_shared<SimpleQuote>(100.0));
    const std::vector<std::pair<std::string, E::ComplexLogFormula>> formulas = {
        {"Gatheral", E::Gatheral},           {"BranchCorrection", E::BranchCorrection},
        {"AndersenPiterbarg", E::AndersenPiterbarg}, {"AndersenPiterbargOptCV", E::AndersenPiterbargOptCV},
        {"AsymptoticChF", E::AsymptoticChF}, {"AngledContour", E::AngledContour},
        {"AngledContourNoCV", E::AngledContourNoCV}, {"OptimalCV", E::OptimalCV}};

    for (Real theta : {0.06, 0.09}) {
        const auto model = ext::make_shared<HestonModel>(
            ext::make_shared<HestonProcess>(r, q, spot, 0.06, 1.0, theta, 0.4, -0.75));
        for (const auto& [name, formula] : formulas) {
            json expected = json::array();
            for (Real strike : {90.0, 100.0, 110.0}) {
                const HestonBlackVolSurface surface(Handle<HestonModel>(model), formula,
                                                    E::Integration::gaussLaguerre(128));
                const E engine(model, formula, E::Integration::gaussLaguerre(128));
                const auto payoff = ext::make_shared<PlainVanillaPayoff>(Option::Call, strike);
                expected.push_back({strike, outcome([&] { return surface.blackVol(0.0, strike); }),
                                    outcome([&] { return engine.priceVanillaPayoff(payoff, 0.0); })});
            }
            out.addCase(name + ", " + std::to_string(theta), {{"formula", name}, {"theta", theta}}, expected);
        }
    }
    out.write();
    return 0;
}
