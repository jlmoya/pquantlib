// migration-harness/cpp/probes/model/shortrate/cir_feller_constraint_probe.cpp
// The Feller constraint sigma^2 < 2 k theta of the Cox-Ingersoll-Ross models: which parameters the constructors accept,
// which ones the model's constraint accepts, and calibrations to swaptions with and without it.

#include <ql/version.hpp>
#include <ql/indexes/ibor/euribor.hpp>
#include <ql/math/optimization/levenbergmarquardt.hpp>
#include <ql/models/shortrate/calibrationhelpers/swaptionhelper.hpp>
#include <ql/models/shortrate/onefactormodels/coxingersollross.hpp>
#include <ql/models/shortrate/onefactormodels/extendedcoxingersollross.hpp>
#include <ql/pricingengines/swaption/jamshidianswaptionengine.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/daycounters/actual360.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <ql/time/daycounters/thirty360.hpp>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {
    json toJson(const Array& a) { return json(std::vector<Real>(a.begin(), a.end())); }
}

int main() {
    ReferenceWriter out("model/shortrate/cir_feller_constraint", QL_VERSION, "cir_feller_constraint_probe");
    const Date today(15, February, 2027), settlement(19, February, 2027);
    Settings::instance().evaluationDate() = today;
    const Handle<YieldTermStructure> curve(ext::make_shared<FlatForward>(settlement, 0.04875825, Actual365Fixed()));

    // the parameters are r0, theta, k, sigma; the constraint tests theta, k, sigma, r0
    struct Start { std::string name; Real r0, theta, k, sigma; };
    const std::vector<Start> starts{
        {"inside", 0.05, 0.06, 0.5, 0.04},      {"above", 0.05, 0.06, 0.5, 0.25},
        {"on_the_limit", 0.05, 0.5, 1.0, 1.0},  {"zero_sigma", 0.05, 0.06, 0.5, 0.0},
        {"negative_theta", 0.05, -0.06, 0.5, 0.04}, {"negative_r0", -0.05, 0.06, 0.5, 0.04}};
    const std::vector<std::vector<Real>> trials{
        {0.06, 0.5, 0.04, 0.05},   // the start of the first case
        {0.06, 0.5, 0.2449, 0.05}, // just below the limit
        {0.06, 0.5, 0.2450, 0.05}, // just above it
        {0.01, 0.1, 0.2, 0.05},    // violates the condition for its own theta and k, not for the first ones
        {0.60, 5.0, 0.3, 0.05},    // the other way round
        {0.06, 0.5, 0.0, 0.05},  {0.06, 0.5, -0.1, 0.05}, {-0.06, 0.5, 0.04, 0.05},
        {0.06, 0.0, 0.04, 0.05}, {0.06, 0.5, 0.04, 0.0}};
    for (const auto& s : starts)
        for (const std::string flag : {"default", "true", "false"})
            for (bool extended : {false, true}) {
                std::string error;
                json accepted = json::array();
                try {
                    ext::shared_ptr<CoxIngersollRoss> m;
                    if (extended)
                        m = flag == "default"
                                ? ext::make_shared<ExtendedCoxIngersollRoss>(curve, s.theta, s.k, s.sigma, s.r0)
                                : ext::make_shared<ExtendedCoxIngersollRoss>(curve, s.theta, s.k, s.sigma, s.r0,
                                                                             flag == "true");
                    else
                        m = flag == "default"
                                ? ext::make_shared<CoxIngersollRoss>(s.r0, s.theta, s.k, s.sigma)
                                : ext::make_shared<CoxIngersollRoss>(s.r0, s.theta, s.k, s.sigma, flag == "true");
                    for (const auto& t : trials)
                        accepted.push_back(m->constraint()->test(Array(t.begin(), t.end())));
                } catch (const Error& e) {
                    error = e.what();
                }
                out.addCase("constructor/" + s.name + "/" + flag + (extended ? "/extended" : "/plain"),
                            json{{"r0", s.r0}, {"theta", s.theta}, {"k", s.k}, {"sigma", s.sigma}, {"flag", flag},
                                 {"extended", extended}, {"trials", trials}},
                            json{{"error", error}, {"accepted", accepted}});
            }
    out.addCase("constructor/no_arguments", json{{"trials", trials}}, [&] {
        const CoxIngersollRoss m;
        json accepted = json::array();
        for (const auto& t : trials)
            accepted.push_back(m.constraint()->test(Array(t.begin(), t.end())));
        return json{{"params", toJson(m.params())}, {"accepted", accepted}};
    }());

    // The constraint keeps sigma below 0.1 here. With volatilities of 10% that does not matter, with 90% the
    // unconstrained solution is above it.
    const auto index = ext::make_shared<Euribor6M>(curve);
    for (Real vol : {0.10, 0.90})
        for (bool feller : {true, false}) {
            const auto model = ext::make_shared<CoxIngersollRoss>(0.05, 0.05, 0.1, 0.05, feller);
            const auto engine = ext::make_shared<JamshidianSwaptionEngine>(model, curve);
            std::vector<ext::shared_ptr<CalibrationHelper>> helpers;
            std::vector<ext::shared_ptr<BlackCalibrationHelper>> swaptions;
            for (Integer start = 1; start <= 5; ++start) {
                const auto h = ext::make_shared<SwaptionHelper>(
                    start * Years, (6 - start) * Years,
                    Handle<Quote>(ext::make_shared<SimpleQuote>(vol * (1.0 - 0.03 * start))), index, 1 * Years,
                    Thirty360(Thirty360::BondBasis), Actual360(), curve);
                h->setPricingEngine(engine);
                swaptions.push_back(h);
                helpers.push_back(h);
            }
            json start_values = json::array();
            for (const auto& h : swaptions)
                start_values.push_back(h->modelValue());
            // a wide finite-difference step, so that the last digits of the prices hardly change the derivatives
            LevenbergMarquardt method(1.0e-6, 1.0e-13, 1.0e-13);
            // theta and sigma are free; with k free as well the problem is close to singular
            model->calibrate(helpers, method, EndCriteria(10000, 100, 1e-13, 1e-15, 1e-13), Constraint(), {},
                             {false, true, false, true});
            json values = json::array();
            for (const auto& h : swaptions)
                values.push_back(h->modelValue());
            const Array p = model->params();
            out.addCase(std::string("calibration/") + (vol < 0.3 ? "low" : "high") + (feller ? "/feller" : "/free"),
                        json{{"vol", vol}, {"feller", feller}},
                        json{{"params", toJson(p)},
                             {"end_criteria", Integer(model->endCriteria())},
                             {"error", model->value(p, helpers)},
                             {"start_values", start_values},
                             {"values", values}});
        }
    out.write();
    return 0;
}
