// migration-harness/cpp/probes/java/pricingengines/vanilla/rough_heston_probe.cpp
// The rough Heston model and its engine, and the digits behind the cases of test-suite/roughhestonmodel.cpp.

#include <ql/exercise.hpp>
#include <ql/instruments/vanillaoption.hpp>
#include <ql/math/optimization/levenbergmarquardt.hpp>
#include <ql/models/equity/hestonmodelhelper.hpp>
#include <ql/models/equity/roughhestonmodel.hpp>
#include <ql/pricingengines/blackformula.hpp>
#include <ql/pricingengines/vanilla/analyticroughhestonengine.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/nullcalendar.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <ql/version.hpp>
#include <complex>
#include <functional>
#include "../../common.hpp"

using namespace QuantLib;
using jqml_harness::ReferenceWriter;
using json = nlohmann::json;

namespace {
    typedef std::complex<Real> Complex;
    typedef AnalyticRoughHestonEngine Engine;

    const Date today(2, July, 2026);

    Handle<YieldTermStructure> flat(Rate r) {
        return Handle<YieldTermStructure>(ext::make_shared<FlatForward>(today, r, Actual365Fixed()));
    }

    struct Setup {
        Real v0, kappa, theta, sigma, rho, hurst;
        Rate r, q;
        Real spot = 100.0;
    };

    ext::shared_ptr<RoughHestonModel> model(const Setup& p) {
        return ext::make_shared<RoughHestonModel>(
            ext::make_shared<HestonProcess>(flat(p.r), flat(p.q), Handle<Quote>(ext::make_shared<SimpleQuote>(p.spot)),
                                            p.v0, p.kappa, p.theta, p.sigma, p.rho),
            p.hurst);
    }

    Setup usual(Real hurst, Rate q = 0.01, Real rho = -0.7) { return {0.04, 0.3, 0.04, 0.4, rho, hurst, 0.03, q}; }

    ext::shared_ptr<PlainVanillaPayoff> payoff(Option::Type type, Real strike) {
        return ext::make_shared<PlainVanillaPayoff>(type, strike);
    }

    json number(const Complex& z) { return json::array({z.real(), z.imag()}); }

    json prices(const Engine& engine, const std::vector<Real>& strikes, const std::vector<Time>& times) {
        json result = json::array();
        for (const Real strike : strikes)
            for (const Time t : times)
                result.push_back(engine.priceVanillaPayoff(payoff(Option::Call, strike), t));
        return result;
    }

    const std::vector<Engine::Approximation> routes = {Engine::AdamsPredictorCorrector, Engine::Pade, Engine::Lifted};
}

int main() {
    ReferenceWriter out("pricingengines/vanilla/rough_heston", QL_VERSION, "rough_heston_probe");
    Settings::instance().evaluationDate() = today;

    json rows = json::array();
    for (const auto route : routes)
        for (const Real hurst : {0.05, 0.12, 0.3, 0.5})
            for (const Real rho : {-0.7, 0.3}) {
                const auto m = model(usual(hurst, 0.01, rho));
                Engine engine(m, 128, 128, route, 20);
                json chf = json::array();
                for (const Complex z : {Complex(0.0), Complex(0.0, -1.0), Complex(0.5, -0.5), Complex(3.0, -0.5),
                                        Complex(3.0, -0.2), Complex(-3.0, -0.7), Complex(0.0, -0.5), Complex(20.0, -0.5),
                                        Complex(7.0, 0.0)})
                    for (const Time t : {0.01, 0.25, 2.0})
                        chf.push_back({number(engine.riccatiSolution(z, t)), number(engine.lnChF(z, t)),
                                       number(engine.chF(z, t))});
                rows.push_back({{"route", int(route)}, {"hurst", hurst}, {"rho", rho}, {"chf", chf},
                                {"prices", prices(engine, {75.0, 100.0, 130.0}, {0.02, 0.25, 1.0, 2.0})},
                                {"put", engine.priceVanillaPayoff(payoff(Option::Put, 90.0), 1.0)},
                                {"evaluations", engine.numberOfEvaluations()}});
            }
    out.addCase("routes", json::object(), rows);

    // the time grid is too coarse for large frequencies, where the Adams scheme grows without bound
    {
        Engine engine(model(usual(0.1)), 128, 32);
        json chf = json::array();
        for (const Real u : {10.0, 30.0, 60.0, 100.0, 200.0, 1000.0})
            chf.push_back(number(engine.chF(Complex(u, -0.5), 2.0)));
        out.addCase("coarse grid", json::object(), {{"chf", chf}, {"prices", prices(engine, {75.0, 100.0, 130.0}, {2.0})}});
    }

    // integration algorithms, with other values of alpha and epsilon
    {
        typedef Engine::Integration I;
        const auto m = model(usual(0.1, 0.0));
        struct Method { std::string name; I integration; Real epsilon, alpha; };
        const std::vector<Method> methods = {
            {"gauss_laguerre", I::gaussLaguerre(64), 1e-25, -0.5}, {"gauss_laguerre", I::gaussLaguerre(64), 1e-25, -0.3},
            {"gauss_legendre", I::gaussLegendre(64), 1e-25, -0.5}, {"gauss_chebyshev", I::gaussChebyshev(64), 1e-25, -0.5},
            {"gauss_chebyshev_2nd", I::gaussChebyshev2nd(64), 1e-25, -0.5},
            {"discrete_simpson", I::discreteSimpson(200), 1e-10, -0.5},
            {"discrete_trapezoid", I::discreteTrapezoid(200), 1e-10, -0.6},
            {"gauss_lobatto", I::gaussLobatto(1e-6, 1e-6, 10000), 1e-10, -0.5},
            {"gauss_kronrod", I::gaussKronrod(1e-6), 1e-10, -0.5}, {"simpson", I::simpson(1e-5), 1e-10, -0.5},
            {"trapezoid", I::trapezoid(1e-4), 1e-10, -0.5}, {"exp_sinh", I::expSinh(1e-6), 1e-25, -0.5},
            {"tanh_sinh", I::tanhSinh(1e-6), 1e-25, -0.5}};
        json values = json::array();
        for (const auto route : routes)
            for (const auto& method : methods) {
                Engine engine(m, method.integration, 64, method.epsilon, method.alpha, route, 10);
                const Real price = engine.priceVanillaPayoff(payoff(Option::Call, 110.0), 0.5);
                values.push_back({int(route), method.name, method.epsilon, method.alpha, price, engine.numberOfEvaluations()});
            }
        out.addCase("integrations", json::object(), values);
    }

    // testIntegrationAlgorithmConsistency
    {
        const auto m = model(usual(0.1, 0.0));
        const auto laguerre = ext::make_shared<Engine>(m, 128, 256);
        const auto lobatto = ext::make_shared<Engine>(m, Engine::Integration::gaussLobatto(1e-10, 1e-10, 100000), 256);
        json values = json::array();
        for (const Real strike : {75.0, 100.0, 130.0})
            for (const Size months : {3, 12}) {
                VanillaOption option(payoff(Option::Call, strike),
                                     ext::make_shared<EuropeanExercise>(today + Period(months, Months)));
                option.setPricingEngine(laguerre);
                const Real first = option.NPV();
                option.setPricingEngine(lobatto);
                const Real second = option.NPV();
                values.push_back({first, second, lobatto->numberOfEvaluations()});
            }
        out.addCase("integration consistency", json::object(), values);
    }

    // testKnownReferenceValues
    out.addCase("known values", json::object(),
                prices(Engine(model(usual(0.1, 0.0)), 128, 512), {75.0, 100.0, 130.0}, {0.25, 1.0, 2.0}));

    // testEquivalenceWithHestonModel, testPadeHestonLimit, testLiftedHestonLimit
    {
        json values = json::array();
        for (const Setup& p : {Setup{0.05, 1.5, 0.04, 0.5, -0.75, 0.5, 0.05, 0.02},
                               Setup{0.05, 1.5, 0.04, 0.5, 0.02, 0.5, 0.05, 0.02},
                               Setup{0.05, 1.5, 0.04, 0.1, -0.75, 0.5, 0.05, 0.02}})
            for (const auto route : routes) {
                const auto engine = ext::make_shared<Engine>(model(p), 128, route == Engine::AdamsPredictorCorrector ? 512 : 256,
                                                             route);
                json npvs = json::array();
                for (const Real strike : {80.0, 90.0, 100.0, 110.0, 125.0})
                    for (const Size months : {6, 12, 24}) {
                        VanillaOption option(payoff(Option::Put, strike),
                                             ext::make_shared<EuropeanExercise>(today + Period(months, Months)));
                        option.setPricingEngine(engine);
                        npvs.push_back(option.NPV());
                    }
                values.push_back(npvs);
            }
        out.addCase("heston limit", json::object(), values);
    }

    // testWeightCacheInvalidation, for all routes, then with another spot
    {
        json values = json::array();
        for (const auto route : routes) {
            const auto spot = ext::make_shared<SimpleQuote>(100.0);
            const auto m = ext::make_shared<RoughHestonModel>(
                ext::make_shared<HestonProcess>(flat(0.03), flat(0.01), Handle<Quote>(spot), 0.04, 1.5, 0.04, 0.3, -0.7), 0.1);
            const auto engine = ext::make_shared<Engine>(m, 128, 64, route);
            json row = json::array();
            row.push_back(engine->priceVanillaPayoff(payoff(Option::Call, 100.0), 1.0));
            Array params(m->params());
            params[5] = 0.3;
            m->setParams(params);
            row.push_back(engine->priceVanillaPayoff(payoff(Option::Call, 100.0), 1.0));
            spot->setValue(107.0);
            row.push_back(engine->priceVanillaPayoff(payoff(Option::Call, 100.0), 1.0));
            values.push_back(row);
        }
        out.addCase("changes of the model", json::object(), values);
    }

    // testCalibration, testPadeCalibration, testLiftedCalibration
    for (const auto route : routes) {
        const Setup truth{0.0225, 0.6, 0.04, 0.35, -0.65, 0.12, 0.02, 0.0};
        const auto trueModel = model(truth);
        const auto trueEngine = ext::make_shared<Engine>(trueModel, 64, 256, route, 20);
        const auto rTS = trueModel->process()->riskFreeRate();
        const auto qTS = trueModel->process()->dividendYield();
        const auto s0 = trueModel->process()->s0();
        const auto m = ext::make_shared<RoughHestonModel>(
            ext::make_shared<HestonProcess>(rTS, qTS, s0, 0.04, 1.0, 0.02, 0.25, -0.4), 0.2);
        const auto engine = ext::make_shared<Engine>(m, 64, 256, route, 20);
        std::vector<ext::shared_ptr<CalibrationHelper>> helpers;
        json vols = json::array();
        for (const Size months : {3, 6, 12, 24}) {
            const Date maturity = today + Period(months, Months);
            const Time t = Actual365Fixed().yearFraction(today, maturity);
            const Real fwd = s0->value() * qTS->discount(maturity) / rTS->discount(maturity);
            for (const Real strike : {80.0, 90.0, 100.0, 110.0, 120.0}) {
                const Real price = trueEngine->priceVanillaPayoff(payoff(Option::Call, strike), maturity);
                const Volatility vol =
                    blackFormulaImpliedStdDev(Option::Call, strike, fwd, price, rTS->discount(maturity)) / std::sqrt(t);
                vols.push_back(vol);
                const auto helper = ext::make_shared<HestonModelHelper>(
                    Period(months, Months), NullCalendar(), s0, strike, Handle<Quote>(ext::make_shared<SimpleQuote>(vol)), rTS,
                    qTS, BlackCalibrationHelper::ImpliedVolError);
                helper->setPricingEngine(engine);
                helpers.push_back(helper);
            }
        }
        LevenbergMarquardt om(1e-8, 1e-8, 1e-8);
        m->calibrate(helpers, om, EndCriteria(400, 40, 1.0e-8, 1.0e-8, 1.0e-8));
        Real sse = 0.0;
        for (const auto& helper : helpers) {
            const Real error = ext::static_pointer_cast<BlackCalibrationHelper>(helper)->calibrationError();
            sse += error * error;
        }
        const Array params = m->params();
        out.addCase("calibration " + std::to_string(int(route)), json::object(),
                    {{"vols", vols}, {"params", std::vector<Real>(params.begin(), params.end())}, {"sse", sse},
                     {"evaluations", m->functionEvaluation()}, {"end", int(m->endCriteria())}});
    }

    const auto refused = [&](const std::string& name, const std::function<void()>& f) {
        try {
            f();
            out.addCase(name, json::object(), "no error");
        } catch (const std::exception& e) {
            out.addCase(name, json::object(), e.what());
        }
    };
    const auto m = model(usual(0.15, 0.0));
    const auto integration = Engine::Integration::gaussLaguerre(16);
    const auto call = payoff(Option::Call, 100.0);
    refused("integration order", [&] { Engine(m, 193, 0); });
    refused("time steps", [&] { Engine(m, 128, 0, Engine::Pade, 0); });
    refused("factors", [&] { Engine(m, 128, 8, Engine::Pade, 0); });
    refused("time steps with integration", [&] { Engine(m, integration, 0, 1e-25, 0.0, Engine::Pade, 0); });
    refused("alpha zero", [&] { Engine(m, integration, 256, 1e-25, 0.0, Engine::Pade, 0); });
    refused("alpha minus one", [&] { Engine(m, integration, 256, 1e-25, -1.0); });
    refused("alpha", [&] { Engine(m, integration, 256, 1e-25, 0.5123456789); });
    refused("factors with integration", [&] { Engine(m, integration, 256, 1e-25, -0.5, Engine::Lifted, 0); });
    refused("maturity zero", [&] { Engine(m, 16, 8).priceVanillaPayoff(call, 0.0); });
    refused("maturity negative", [&] { Engine(m, 16, 8).priceVanillaPayoff(call, -1.0); });
    refused("maturity today", [&] { Engine(m, 16, 8).priceVanillaPayoff(call, today); });
    refused("riccati maturity", [&] { Engine(m, 16, 8).riccatiSolution(Complex(1.0), 0.0); });
    refused("adams maturity", [&] { Engine(m, 16, 8).chF(Complex(1.0), -0.5); });
    refused("lifted maturity", [&] { Engine(m, 16, 8, Engine::Lifted).chF(Complex(1.0), -0.5); });
    refused("spot", [&] {
        Setup p = usual(0.15);
        p.spot = 0.0;
        Engine(model(p), 16, 8).priceVanillaPayoff(call, 1.0);
    });
    json moments = json::array();
    for (const auto& grid : std::vector<std::pair<Real, Size>>{{0.5, 5}, {0.15, 2}, {0.15, 4}, {0.15, 8}, {0.15, 32}}) {
        try {
            Engine(model({0.04, 50.0, 0.04, 5.0, -0.7, grid.first, 0.03, 0.0}), 16, grid.second)
                .priceVanillaPayoff(call, 100.0);
            moments.push_back({grid.first, grid.second, "no error"});
        } catch (const std::exception& e) {
            moments.push_back({grid.first, grid.second, e.what()});
        }
    }
    out.addCase("moment", json::object(), moments);
    refused("american", [&] {
        VanillaOption option(call, ext::make_shared<AmericanExercise>(today, today + 365));
        option.setPricingEngine(ext::make_shared<Engine>(m, 16, 8));
        option.NPV();
    });
    refused("payoff", [&] {
        VanillaOption option(ext::make_shared<CashOrNothingPayoff>(Option::Call, 100.0, 1.0),
                             ext::make_shared<EuropeanExercise>(today + 365));
        option.setPricingEngine(ext::make_shared<Engine>(m, 16, 8));
        option.NPV();
    });
    // z (z + i) + (kappa / sigma)^2 = 0 for rho = 0 and z = 0.5625 i
    refused("pade singular", [&] {
        Engine(model({0.04, 0.46875, 0.04, 0.5, 0.0, 0.15, 0.03, 0.0}), 16, 8, Engine::Pade).riccatiSolution(Complex(0.0, 0.5625), 1.0);
    });
    refused("pade denominator", [&] { Engine(m, 16, 8, Engine::Pade).chF(Complex(1.23456789e-7, 2e-9), 1.0); });

    const auto rough = model(usual(0.15));
    const Array params = rough->params();
    json tests = json::array();
    for (const auto& change : std::vector<std::pair<Size, Real>>{
             {0, 0.0}, {1, 0.0}, {2, 0.0}, {3, 1.0}, {3, 1.01}, {3, -1.01}, {4, 0.0}, {5, 0.0}, {5, 0.5}, {5, -0.01}, {5, 0.51}}) {
        Array p(params);
        p[change.first] = change.second;
        tests.push_back({change.first, change.second, rough->constraint()->test(p)});
    }
    out.addCase("model", json::object(),
                {{"params", std::vector<Real>(params.begin(), params.end())}, {"constraint", tests},
                 {"getters", {rough->theta(), rough->kappa(), rough->sigma(), rough->rho(), rough->v0(), rough->hurst()}}});
    refused("model hurst", [] { model(usual(0.51)); });
    refused("model params", [&] {
        Array p(params);
        p[5] = 0.51;
        model(usual(0.15))->setParams(p);
    });

    out.write();
    return 0;
}
