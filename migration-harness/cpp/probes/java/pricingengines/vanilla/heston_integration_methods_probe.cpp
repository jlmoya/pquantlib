// migration-harness/cpp/probes/java/pricingengines/vanilla/heston_integration_methods_probe.cpp
// The digits behind testAllIntegrationMethods and testKahlJaeckelCase of test-suite/hestonmodel.cpp.

#include <ql/exercise.hpp>
#include <ql/instruments/vanillaoption.hpp>
#include <ql/math/randomnumbers/rngtraits.hpp>
#include <ql/models/equity/hestonmodel.hpp>
#include <ql/pricingengines/vanilla/analytichestonengine.hpp>
#include <ql/pricingengines/vanilla/coshestonengine.hpp>
#include <ql/pricingengines/vanilla/exponentialfittinghestonengine.hpp>
#include <ql/pricingengines/vanilla/fdhestonvanillaengine.hpp>
#include <ql/pricingengines/vanilla/mceuropeanhestonengine.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <ql/time/daycounters/actualactual.hpp>
#include <ql/version.hpp>
#include "common.hpp"

using namespace QuantLib;
using jqml_harness::ReferenceWriter;
using json = nlohmann::json;

namespace {
    Handle<YieldTermStructure> flat(Rate r, const DayCounter& dc) {
        return Handle<YieldTermStructure>(
            ext::make_shared<FlatForward>(Settings::instance().evaluationDate(), r, dc));
    }
}

int main() {
    ReferenceWriter out("pricingengines/vanilla/heston_integration_methods", QL_VERSION,
                        "heston_integration_methods_probe");
    {
        const Date today(7, February, 2017);
        Settings::instance().evaluationDate() = today;
        const DayCounter dc = Actual365Fixed();
        const auto model = ext::make_shared<HestonModel>(ext::make_shared<HestonProcess>(
            flat(0.05, dc), flat(0.075, dc), Handle<Quote>(ext::make_shared<SimpleQuote>(100.0)), 0.1, 4.0, 0.05, 0.4,
            -0.75));
        VanillaOption option(ext::make_shared<PlainVanillaPayoff>(Option::Put, 100.0),
                             ext::make_shared<EuropeanExercise>(today + Period(1, Years)));
        typedef AnalyticHestonEngine E;
        typedef E::Integration I;
        const Real tol = 1e-8;
        struct Method { std::string name; I integration; E::ComplexLogFormula formula; };
        const std::vector<Method> methods = {
            {"gauss_laguerre", I::gaussLaguerre(), E::Gatheral},
            {"gauss_laguerre", I::gaussLaguerre(), E::BranchCorrection},
            {"gauss_laguerre", I::gaussLaguerre(), E::AndersenPiterbarg},
            {"gauss_legendre", I::gaussLegendre(), E::Gatheral},
            {"gauss_legendre", I::gaussLegendre(), E::BranchCorrection},
            {"gauss_legendre_256", I::gaussLegendre(256), E::AndersenPiterbarg},
            {"gauss_chebyshev_512", I::gaussChebyshev(512), E::Gatheral},
            {"gauss_chebyshev_512", I::gaussChebyshev(512), E::BranchCorrection},
            {"gauss_chebyshev_512", I::gaussChebyshev(512), E::AndersenPiterbarg},
            {"gauss_chebyshev_2nd_512", I::gaussChebyshev2nd(512), E::Gatheral},
            {"gauss_chebyshev_2nd_512", I::gaussChebyshev2nd(512), E::BranchCorrection},
            {"gauss_chebyshev_2nd_512", I::gaussChebyshev2nd(512), E::AndersenPiterbarg},
            {"discrete_simpson_512", I::discreteSimpson(512), E::Gatheral},
            {"discrete_simpson_64", I::discreteSimpson(64), E::AndersenPiterbarg},
            {"discrete_trapezoid_512", I::discreteTrapezoid(512), E::Gatheral},
            {"discrete_trapezoid_64", I::discreteTrapezoid(64), E::AndersenPiterbarg},
            {"gauss_lobatto", I::gaussLobatto(tol, Null<Real>()), E::Gatheral},
            {"gauss_lobatto", I::gaussLobatto(tol, Null<Real>()), E::AndersenPiterbarg},
            {"gauss_kronrod", I::gaussKronrod(tol), E::Gatheral},
            {"gauss_kronrod", I::gaussKronrod(tol), E::AndersenPiterbarg},
            {"simpson", I::simpson(tol), E::Gatheral},
            {"simpson", I::simpson(tol), E::AndersenPiterbarg},
            {"trapezoid", I::trapezoid(tol), E::Gatheral},
            {"trapezoid", I::trapezoid(tol), E::AndersenPiterbarg},
            {"gauss_laguerre", I::gaussLaguerre(), E::AngledContour},
            {"gauss_laguerre_192", I::gaussLaguerre(192), E::AngledContourNoCV},
            {"exp_sinh", I::expSinh(), E::AngledContour},
            {"tanh_sinh", I::tanhSinh(), E::AngledContour}};
        json rows = json::array();
        for (const auto& m : methods) {
            const auto engine = ext::make_shared<E>(model, m.formula, m.integration, 1e-9);
            option.setPricingEngine(engine);
            const Real npv = option.NPV();
            rows.push_back({m.name, int(m.formula), npv, engine->numberOfEvaluations()});
        }
        out.addCase("all integration methods", json::object(), rows);
    }
    {
        const Date today(30, March, 2007);
        Settings::instance().evaluationDate() = today;
        const DayCounter dc = ActualActual(ActualActual::ISDA);
        const Handle<YieldTermStructure> zero = flat(0.0, dc);
        const Handle<Quote> s0(ext::make_shared<SimpleQuote>(100));
        VanillaOption option(ext::make_shared<PlainVanillaPayoff>(Option::Call, 200),
                             ext::make_shared<EuropeanExercise>(Date(30, March, 2017)));
        const auto process = [&](HestonProcess::Discretization d) {
            return ext::make_shared<HestonProcess>(zero, zero, s0, 0.16, 1.0, 0.16, 2.0, -0.8, d);
        };
        json values = json::object();
        const std::vector<std::tuple<std::string, HestonProcess::Discretization, Size>> pseudo = {
            {"NonCentralChiSquareVariance", HestonProcess::NonCentralChiSquareVariance, 10},
            {"QuadraticExponentialMartingale", HestonProcess::QuadraticExponentialMartingale, 100}};
        for (const auto& d : pseudo) {
            option.setPricingEngine(MakeMCEuropeanHestonEngine<PseudoRandom>(process(std::get<1>(d)))
                                        .withSteps(std::get<2>(d))
                                        .withAntitheticVariate()
                                        .withAbsoluteTolerance(0.2)
                                        .withSeed(1234));
            const Real npv = option.NPV();
            values[std::get<0>(d)] = {npv, option.errorEstimate()};
        }
        const std::vector<std::pair<std::string, HestonProcess::Discretization>> quasi = {
            {"BroadieKayaExactSchemeLaguerre", HestonProcess::BroadieKayaExactSchemeLaguerre},
            {"BroadieKayaExactSchemeTrapezoidal", HestonProcess::BroadieKayaExactSchemeTrapezoidal},
            {"BroadieKayaExactSchemeLobatto", HestonProcess::BroadieKayaExactSchemeLobatto}};
        for (const auto& d : quasi) {
            option.setPricingEngine(
                MakeMCEuropeanHestonEngine<LowDiscrepancy>(process(d.second)).withSteps(1).withSamples(1023));
            values[d.first] = option.NPV();
        }
        const auto model = ext::make_shared<HestonModel>(
            ext::make_shared<HestonProcess>(zero, zero, s0, 0.16, 1.0, 0.16, 2.0, -0.8));
        option.setPricingEngine(ext::make_shared<FdHestonVanillaEngine>(model, 200, 401, 101));
        values["finite differences"] = option.NPV();
        option.setPricingEngine(ext::make_shared<AnalyticHestonEngine>(model, 1e-6, 1000));
        values["analytic"] = option.NPV();
        option.setPricingEngine(ext::make_shared<COSHestonEngine>(model, 16, 400));
        values["cosine"] = option.NPV();
        option.setPricingEngine(ext::make_shared<ExponentialFittingHestonEngine>(model));
        values["exponential fitting"] = option.NPV();
        out.addCase("Kahl-Jaeckel", json::object(), values);
    }
    out.write();
}
