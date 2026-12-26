// Reference values for GJRGARCHProcess: drift, diffusion and one step of every discretization on curves that are not
// flat, from positive, zero and negative variances; steps that end after the curves; and AnalyticGJRGARCHEngine for a
// maturity of a number of days and a half.

#include <ql/exercise.hpp>
#include <ql/instruments/vanillaoption.hpp>
#include <ql/models/equity/gjrgarchmodel.hpp>
#include <ql/pricingengines/vanilla/analyticgjrgarchengine.hpp>
#include <ql/processes/gjrgarchprocess.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/termstructures/yield/zerocurve.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <ql/time/daycounters/thirty360.hpp>
#include <ql/version.hpp>
#include "common.hpp"

using namespace QuantLib;
using jqml_harness::ReferenceWriter;
using json = nlohmann::json;

namespace {
    template <class F>
    bool refused(const F& f) {
        try {
            f();
            return false;
        } catch (const Error&) {
            return true;
        }
    }
}

int main() {
    ReferenceWriter out("processes/gjr_garch_process", QL_VERSION, "gjr_garch_process_probe");
    const Date today(15, January, 2026);
    Settings::instance().evaluationDate() = today;
    const DayCounter dc = Actual365Fixed();
    const std::vector<Date> dates = {today, today + 365, today + 1095};
    const Handle<Quote> s0(ext::make_shared<SimpleQuote>(100.0));
    const Handle<YieldTermStructure> r(ext::make_shared<ZeroCurve>(dates, std::vector<Rate>{0.02, 0.04, 0.05}, dc));
    const Handle<YieldTermStructure> q(ext::make_shared<ZeroCurve>(dates, std::vector<Rate>{0.01, 0.02, 0.01}, dc));
    const Real omega = 2.0e-6, alpha = 0.024, beta = 0.93, gamma = 0.059, lambda = 0.2, v0 = 0.00016;

    const std::vector<std::pair<std::string, GJRGARCHProcess::Discretization>> schemes = {
        {"PartialTruncation", GJRGARCHProcess::PartialTruncation},
        {"FullTruncation", GJRGARCHProcess::FullTruncation},
        {"Reflection", GJRGARCHProcess::Reflection}};
    for (const auto& [name, scheme] : schemes) {
        const GJRGARCHProcess process(r, q, s0, v0, omega, alpha, beta, gamma, lambda, 252.0, scheme);
        json values = json::array();
        for (const Real v : {0.04, 0.0025, 0.0, -0.01}) {
            const Array x = {95.0, v};
            json drifts = json::array(), steps = json::array();
            for (const Time t : {0.0, 0.3, 1.0, 2.5}) {
                const Array drift = process.drift(t, x);
                drifts.push_back({drift[0], drift[1]});
            }
            const Matrix diffusion = process.diffusion(0.3, x);
            for (const auto& dw : std::vector<std::vector<Real>>{{0.3, -0.8}, {-1.2, 1.5}, {0.9, -2.2}}) {
                const Array y = process.evolve(0.3, x, 0.25, Array(dw.begin(), dw.end()));
                steps.push_back({y[0], y[1]});
            }
            values.push_back(json{{"variance", v},
                                  {"drift", drifts},
                                  {"diffusion", {diffusion[0][0], diffusion[0][1], diffusion[1][0], diffusion[1][1]}},
                                  {"steps", steps}});
        }
        const Array x = {95.0, 0.04}, dw = {0.3, -0.8};
        out.addCase(name, json{{"drift_times", {0.0, 0.3, 1.0, 2.5}}},
                    json{{"values", values},
                         {"drift_after_the_curves_refused", refused([&] { process.drift(3.1, x); })},
                         {"step_beyond_the_curves_refused", refused([&] { process.evolve(2.9, x, 0.25, dw); })}});
    }

    // half a year of 365 days are 182.5 days, which std::lround takes as 183
    const DayCounter thirty = Thirty360(Thirty360::BondBasis);
    const Handle<YieldTermStructure> flatR(ext::make_shared<FlatForward>(today, 0.05, thirty));
    const Handle<YieldTermStructure> flatQ(ext::make_shared<FlatForward>(today, 0.02, thirty));
    const auto process =
        ext::make_shared<GJRGARCHProcess>(flatR, flatQ, s0, v0, omega, alpha, beta, gamma, lambda, 365.0);
    const auto engine = ext::make_shared<AnalyticGJRGARCHEngine>(ext::make_shared<GJRGARCHModel>(process));
    json prices = json::array();
    for (const auto type : {Option::Call, Option::Put})
        for (const Real strike : {90.0, 100.0, 110.0}) {
            VanillaOption option(ext::make_shared<PlainVanillaPayoff>(type, strike),
                                 ext::make_shared<EuropeanExercise>(Date(15, July, 2026)));
            option.setPricingEngine(engine);
            prices.push_back(option.NPV());
        }
    out.addCase("half_a_day", json{{"strikes", {90.0, 100.0, 110.0}}, {"types", {"Call", "Put"}}}, prices);
    // Reprice on one engine. Only a new maturity (in rounded days) or
    // changed model parameters refresh the drift used in the expansion.
    const auto rate = ext::make_shared<SimpleQuote>(0.05);
    const auto dividend = ext::make_shared<SimpleQuote>(0.02);
    const Handle<YieldTermStructure> rf(ext::make_shared<FlatForward>(today, Handle<Quote>(rate), dc));
    const Handle<YieldTermStructure> div(ext::make_shared<FlatForward>(today, Handle<Quote>(dividend), dc));
    const auto model = ext::make_shared<GJRGARCHModel>(
        ext::make_shared<GJRGARCHProcess>(rf, div, s0, v0, omega, alpha, beta, gamma, lambda, 365.0));
    const auto shared = ext::make_shared<AnalyticGJRGARCHEngine>(model);
    json steps = json::array(), values = json::array();
    auto price = [&](Integer days) {
        steps.push_back({rate->value(), dividend->value(), days, model->omega()});
        json pair = json::array();
        for (auto type : {Option::Call, Option::Put}) {
            VanillaOption option(ext::make_shared<PlainVanillaPayoff>(type, 100.0),
                                 ext::make_shared<EuropeanExercise>(today + days));
            option.setPricingEngine(shared);
            pair.push_back(option.NPV());
        }
        values.push_back(pair);
    };
    price(30);
    rate->setValue(0.01);
    price(30);
    dividend->setValue(0.03);
    price(30);
    price(45);
    price(30);
    rate->setValue(0.05);
    dividend->setValue(0.02);
    price(30);
    Array params = model->params();
    params[0] *= 1.2;
    model->setParams(params);
    price(30);
    out.addCase("kept_moments", json{{"steps", steps}}, values);
    out.write();
    return 0;
}
