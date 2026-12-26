// Reference values for the semi-analytic engines around the Heston model, one case per constructor: the formula and the
// integration that each constructor chooses decide the last digits and the number of evaluations.

#include <ql/exercise.hpp>
#include <ql/instruments/vanillaoption.hpp>
#include <ql/models/equity/batesmodel.hpp>
#include <ql/models/equity/hestonmodel.hpp>
#include <ql/models/shortrate/onefactormodels/hullwhite.hpp>
#include <ql/pricingengines/vanilla/analytich1hwengine.hpp>
#include <ql/pricingengines/vanilla/analytichestonengine.hpp>
#include <ql/pricingengines/vanilla/analytichestonhullwhiteengine.hpp>
#include <ql/pricingengines/vanilla/analyticpdfhestonengine.hpp>
#include <ql/pricingengines/vanilla/batesengine.hpp>
#include <ql/pricingengines/vanilla/coshestonengine.hpp>
#include <ql/pricingengines/vanilla/hestonexpansionengine.hpp>
#include <ql/processes/batesprocess.hpp>
#include <ql/processes/hestonprocess.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <ql/version.hpp>
#include <functional>
#include "common.hpp"

using namespace QuantLib;
using jqml_harness::ReferenceWriter;
using json = nlohmann::json;
typedef AnalyticHestonEngine::Integration Integration;

int main() {
    ReferenceWriter out("pricingengines/vanilla/analytic_heston_family", QL_VERSION, "analytic_heston_family_probe");
    const Date today(15, January, 2026);
    const DayCounter dc = Actual365Fixed();
    Settings::instance().evaluationDate() = today;

    const Handle<Quote> s0(ext::make_shared<SimpleQuote>(100.0));
    const Handle<YieldTermStructure> r(ext::make_shared<FlatForward>(today, 0.05, dc));
    const Handle<YieldTermStructure> q(ext::make_shared<FlatForward>(today, 0.02, dc));

    for (const bool changed : {false, true}) {
        // a calibration sets the parameters theta, kappa, sigma, rho and v0 of the model, not those of the process
        const auto calibrated = [&](const auto& model) {
            if (changed) {
                Array p = model->params();
                p[0] = 0.06; p[1] = 1.5; p[2] = 0.3; p[3] = -0.4; p[4] = 0.05;
                model->setParams(p);
            }
            return model;
        };
        const auto hestonProcess = ext::make_shared<HestonProcess>(r, q, s0, 0.04, 1.0, 0.05, 0.4, -0.6);
        const auto batesProcess = ext::make_shared<BatesProcess>(r, q, s0, 0.04, 1.0, 0.05, 0.4, -0.6, 0.3, -0.1, 0.15);
        const auto heston = calibrated(ext::make_shared<HestonModel>(hestonProcess));
        const auto bates = calibrated(ext::make_shared<BatesModel>(batesProcess));
        const auto detJump = calibrated(ext::make_shared<BatesDetJumpModel>(batesProcess, 0.8, 0.2));
        const auto doubleExp = calibrated(ext::make_shared<BatesDoubleExpModel>(hestonProcess, 0.3, 0.1, 0.12, 0.4));
        const auto doubleExpDetJump =
            calibrated(ext::make_shared<BatesDoubleExpDetJumpModel>(hestonProcess, 0.3, 0.1, 0.12, 0.4, 0.8, 0.2));
        const auto hullWhite = ext::make_shared<HullWhite>(r, 0.1, 0.01);

        typedef std::pair<std::string, ext::shared_ptr<PricingEngine>> Named;
        std::vector<Named> engines = {
            {"heston/default", ext::make_shared<AnalyticHestonEngine>(heston)},
            {"heston/order", ext::make_shared<AnalyticHestonEngine>(heston, 64)},
            {"heston/order_1", ext::make_shared<AnalyticHestonEngine>(heston, 1)},
            {"heston/order_4", ext::make_shared<AnalyticHestonEngine>(heston, 4)},
            {"heston/order_16", ext::make_shared<AnalyticHestonEngine>(heston, 16)},
            {"heston/tolerance", ext::make_shared<AnalyticHestonEngine>(heston, 1e-8, 100000)},
            {"bates/default", ext::make_shared<BatesEngine>(bates)},
            {"bates/tolerance", ext::make_shared<BatesEngine>(bates, 1e-8, 100000)},
            {"bates_det_jump/default", ext::make_shared<BatesDetJumpEngine>(detJump)},
            {"bates_det_jump/tolerance", ext::make_shared<BatesDetJumpEngine>(detJump, 1e-8, 100000)},
            {"bates_double_exp/default", ext::make_shared<BatesDoubleExpEngine>(doubleExp)},
            {"bates_double_exp/tolerance", ext::make_shared<BatesDoubleExpEngine>(doubleExp, 1e-8, 100000)},
            {"bates_double_exp_det_jump/default", ext::make_shared<BatesDoubleExpDetJumpEngine>(doubleExpDetJump)},
            {"bates_double_exp_det_jump/tolerance",
             ext::make_shared<BatesDoubleExpDetJumpEngine>(doubleExpDetJump, 1e-8, 100000)},
            {"hull_white/default", ext::make_shared<AnalyticHestonHullWhiteEngine>(heston, hullWhite)},
            {"hull_white/tolerance", ext::make_shared<AnalyticHestonHullWhiteEngine>(heston, hullWhite, 1e-8, 100000)},
            {"h1hw/default", ext::make_shared<AnalyticH1HWEngine>(heston, hullWhite, 0.3)},
            {"h1hw/tolerance", ext::make_shared<AnalyticH1HWEngine>(heston, hullWhite, 0.3, 1e-8, 100000)},
            {"cos/default", ext::make_shared<COSHestonEngine>(heston)},
            {"cos/terms", ext::make_shared<COSHestonEngine>(heston, 12.0, 100)},
            {"expansion/LPP2", ext::make_shared<HestonExpansionEngine>(heston, HestonExpansionEngine::LPP2)},
            {"expansion/LPP3", ext::make_shared<HestonExpansionEngine>(heston, HestonExpansionEngine::LPP3)},
            {"expansion/Forde", ext::make_shared<HestonExpansionEngine>(heston, HestonExpansionEngine::Forde)},
            {"pdf/default", ext::make_shared<AnalyticPDFHestonEngine>(heston)},
        };
        const std::vector<std::pair<std::string, AnalyticHestonEngine::ComplexLogFormula>> formulas = {
            {"Gatheral", AnalyticHestonEngine::Gatheral},
            {"BranchCorrection", AnalyticHestonEngine::BranchCorrection},
            {"AndersenPiterbarg", AnalyticHestonEngine::AndersenPiterbarg},
            {"AndersenPiterbargOptCV", AnalyticHestonEngine::AndersenPiterbargOptCV},
            {"AsymptoticChF", AnalyticHestonEngine::AsymptoticChF},
            {"AngledContour", AnalyticHestonEngine::AngledContour},
            {"AngledContourNoCV", AnalyticHestonEngine::AngledContourNoCV},
            {"OptimalCV", AnalyticHestonEngine::OptimalCV}};
        for (const auto& f : formulas) {
            engines.emplace_back("laguerre/" + f.first, ext::make_shared<AnalyticHestonEngine>(
                                                            heston, f.second, Integration::gaussLaguerre(144)));
            if (f.first != "BranchCorrection") {
                engines.emplace_back("trapezoid/" + f.first, ext::make_shared<AnalyticHestonEngine>(
                                                                 heston, f.second, Integration::discreteTrapezoid(200)));
                engines.emplace_back("lobatto/" + f.first,
                                     ext::make_shared<AnalyticHestonEngine>(
                                         heston, f.second, Integration::gaussLobatto(Null<Real>(), 1e-10), 1e-12, -0.3));
                engines.emplace_back("exp_sinh/" + f.first, ext::make_shared<AnalyticHestonEngine>(
                                                                heston, f.second, Integration::expSinh()));
            }
        }

        const std::vector<std::pair<std::string, std::function<Integration()>>> integrations = {
            {"discrete_simpson", [] { return Integration::discreteSimpson(200); }},
            {"discrete_simpson_odd", [] { return Integration::discreteSimpson(201); }},
            {"kronrod", [] { return Integration::gaussKronrod(1e-8, 10000); }},
            {"simpson", [] { return Integration::simpson(1e-8, 100000); }},
            {"adaptive_trapezoid", [] { return Integration::trapezoid(1e-7, 100000); }},
            {"legendre", [] { return Integration::gaussLegendre(128); }},
            {"chebyshev", [] { return Integration::gaussChebyshev(128); }},
            {"chebyshev2nd", [] { return Integration::gaussChebyshev2nd(128); }}};
        for (const auto& i : integrations)
            for (const auto& f : {formulas.front(), formulas.back()})
                engines.emplace_back("integration_" + i.first + "/" + f.first,
                                     ext::make_shared<AnalyticHestonEngine>(heston, f.second, i.second()));

        for (const auto& e : engines) {
            json values = json::array();
            for (const auto& option : std::vector<std::pair<Option::Type, Real>>{{Option::Call, 110.0}, {Option::Put, 85.0}}) {
                VanillaOption o(ext::make_shared<PlainVanillaPayoff>(option.first, option.second),
                                ext::make_shared<EuropeanExercise>(today + 365));
                o.setPricingEngine(e.second);
                json v;
                try {
                    v["npv"] = o.NPV();
                    if (const auto a = ext::dynamic_pointer_cast<AnalyticHestonEngine>(e.second))
                        v["evaluations"] = a->numberOfEvaluations();
                } catch (const std::exception& error) {
                    v["error"] = error.what();
                }
                values.push_back(v);
            }
            out.addCase(e.first + (changed ? "/changed" : "/plain"), json{{"engine", e.first}, {"changed", changed}}, values);
        }
    }
    out.write();
}
