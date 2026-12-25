// migration-harness/cpp/probes/v143_math_sabrfit/probe.cpp
//
// Calibrations of SABRInterpolation and ZabrInterpolation (ql/math/interpolations/) on slices that the models cannot
// match exactly, so that the restarts, the accepted error, the choice between weighted and largest error and the
// point where a fit stops are visible.
//
// Every case prints its arguments next to its results. A null parameter is printed as null; "error" replaces the
// results if C++ throws.
//
// Emits JSON on stdout; redirect to references/v143/math/sabrfit.json.

#include <ql/math/interpolations/sabrinterpolation.hpp>
#include <ql/math/interpolations/zabrinterpolation.hpp>
#include <ql/math/optimization/levenbergmarquardt.hpp>
#include <ql/math/optimization/simplex.hpp>
#include <iostream>
#include <nlohmann/json.hpp>

using namespace QuantLib;
using json = nlohmann::json;

namespace {
    const Real null = Null<Real>();
    json cases = json::array();

    struct Fit {
        std::vector<Real> strikes{0.010, 0.015, 0.020, 0.025, 0.030, 0.040, 0.050, 0.060, 0.070};
        // no slice of either model goes through these points
        std::vector<Real> vols{0.45, 0.40, 0.33, 0.29, 0.235, 0.24, 0.26, 0.27, 0.30};
        Time t = 1.5;
        Real forward = 0.03;
        std::vector<Real> params;
        std::vector<bool> fixed;
        bool vegaWeighted = false;
        Real errorAccept = 0.0020;
        bool useMaxError = false;
        Size maxGuesses = 50;
        // "", "simplex", or "short" for 3 iterations at most
        std::string method;
        bool updateTwice = false;
        Real shift = 0.0;
        bool normal = false;
    };

    json numbers(const std::vector<Real>& v) {
        json r = json::array();
        for (Real x : v)
            r.push_back(x == null ? json(nullptr) : json(x));
        return r;
    }

    template <class F, class Make>
    void run(const std::string& kind, const std::string& name, const Fit& c, const Make& make) {
        ext::shared_ptr<EndCriteria> ec;
        ext::shared_ptr<OptimizationMethod> om;
        if (c.method == "simplex")
            om = ext::make_shared<Simplex>(0.01);
        if (c.method == "short")
            ec = ext::make_shared<EndCriteria>(3, 2, 1e-8, 1e-8, 1e-8);
        json r = {{"kind", kind}, {"name", name}, {"strikes", c.strikes}, {"vols", c.vols}, {"t", c.t},
                  {"forward", c.forward}, {"start", numbers(c.params)}, {"fixed", c.fixed},
                  {"vega_weighted", c.vegaWeighted}, {"error_accept", c.errorAccept},
                  {"use_max_error", c.useMaxError}, {"max_guesses", c.maxGuesses}, {"method", c.method},
                  {"update_twice", c.updateTwice}, {"shift", c.shift}, {"normal", c.normal}};
        try {
            F fit = make(c, ec, om);
            fit.update();
            if (c.updateTwice)
                fit.update();
            r["params"] = {fit.alpha(), fit.beta(), fit.nu(), fit.rho()};
            if constexpr (!std::is_same_v<F, SABRInterpolation>)
                r["params"].push_back(fit.gamma());
            r["rms_error"] = fit.rmsError();
            r["max_error"] = fit.maxError();
            r["end_criteria"] = int(fit.endCriteria());
            r["weights"] = fit.interpolationWeights();
            json curve = json::array();
            for (Real k : c.strikes)
                curve.push_back(fit(k));
            curve.push_back(fit(0.8 * c.strikes.front(), true));
            curve.push_back(fit(1.2 * c.strikes.back(), true));
            r["curve"] = curve;
        } catch (std::exception& e) {
            r["error"] = e.what();
        }
        cases.push_back(r);
    }

    template <class Change>
    void sabr(const std::string& name, const Change& change) {
        Fit c;
        c.params = std::vector<Real>(4, null);
        c.fixed = std::vector<bool>(4, false);
        change(c);
        run<SABRInterpolation>("sabr", name, c, [](const Fit& c, const auto& ec, const auto& om) {
            const auto& p = c.params;
            const auto& x = c.fixed;
            return SABRInterpolation(c.strikes.begin(), c.strikes.end(), c.vols.begin(), c.t, c.forward, p[0], p[1],
                                     p[2], p[3], x[0], x[1], x[2], x[3], c.vegaWeighted, ec, om, c.errorAccept,
                                     c.useMaxError, c.maxGuesses, c.shift, c.normal ? Normal : ShiftedLognormal);
        });
    }

    template <class Evaluation, class Change>
    void zabr(const std::string& kind, const std::string& name, const Change& change) {
        Fit c;
        c.params = std::vector<Real>(5, null);
        c.fixed = std::vector<bool>(5, false);
        change(c);
        run<ZabrInterpolation<Evaluation>>(kind, name, c, [](const Fit& c, const auto& ec, const auto& om) {
            const auto& p = c.params;
            const auto& x = c.fixed;
            return ZabrInterpolation<Evaluation>(c.strikes.begin(), c.strikes.end(), c.vols.begin(), c.t, c.forward,
                                                 p[0], p[1], p[2], p[3], p[4], x[0], x[1], x[2], x[3], x[4],
                                                 c.vegaWeighted, ec, om, c.errorAccept, c.useMaxError, c.maxGuesses);
        });
    }

    void sabrCases() {
        const std::vector<Real> start{0.04, 0.6, 0.5, -0.2};
        const std::vector<Real> flat{0.302, 0.299, 0.301, 0.298, 0.300, 0.301, 0.299, 0.302, 0.300};
        sabr("one start", [](Fit& c) { c.maxGuesses = 1; });
        sabr("vega, one start", [](Fit& c) { c.maxGuesses = 1; c.vegaWeighted = true; });
        sabr("restarts", [](Fit& c) { c.maxGuesses = 6; });
        sabr("fifty restarts", [](Fit&) {});
        sabr("vega, fifty restarts", [](Fit& c) { c.vegaWeighted = true; });
        sabr("largest error", [](Fit& c) { c.maxGuesses = 6; c.useMaxError = true; });
        sabr("error accepted", [](Fit& c) { c.errorAccept = 0.05; });
        sabr("flat slice", [&](Fit& c) { c.vols = flat; });
        sabr("flat slice, strict", [&](Fit& c) { c.vols = flat; c.errorAccept = 1e-6; c.maxGuesses = 4; });
        sabr("start given", [&](Fit& c) { c.params = start; c.maxGuesses = 1; });
        sabr("beta fixed", [&](Fit& c) {
            c.params = start; c.fixed = {false, true, false, false}; c.maxGuesses = 5; });
        sabr("alpha and nu fixed", [&](Fit& c) {
            c.params = start; c.fixed = {true, false, true, false}; c.maxGuesses = 5; });
        sabr("alpha free", [&](Fit& c) {
            c.params = start; c.fixed = {false, true, true, true}; c.maxGuesses = 5; });
        sabr("all fixed", [&](Fit& c) {
            c.params = start; c.fixed = {true, true, true, true}; c.vegaWeighted = true; });
        sabr("fixed but null", [&](Fit& c) {
            c.params = {null, 0.6, null, -0.2}; c.fixed = {true, true, true, true}; c.maxGuesses = 3; });
        sabr("beta fixed at one", [](Fit& c) {
            c.params = {null, 1.0, null, null}; c.fixed = {false, true, false, false}; c.maxGuesses = 3; });
        // outside the image of the parameter map, so the start is not a number there
        sabr("beta fixed at zero", [](Fit& c) {
            c.params = {null, 0.0, null, null}; c.fixed = {false, true, false, false}; c.maxGuesses = 3; });
        sabr("rho fixed near one", [](Fit& c) {
            c.params = {null, 0.6, null, -0.99995}; c.fixed = {false, true, false, true}; c.maxGuesses = 2; });
        sabr("nu fixed at zero", [](Fit& c) {
            c.params = {null, 0.6, 0.0, null}; c.fixed = {false, true, true, false}; c.maxGuesses = 2; });
        sabr("inadmissible start", [](Fit& c) { c.params = {-1.0, 0.6, 0.5, -0.2}; });
        sabr("inadmissible beta", [](Fit& c) { c.params = {0.04, 1.2, 0.5, -0.2}; });
        sabr("inadmissible nu", [](Fit& c) { c.params = {0.04, 0.6, -0.5, -0.2}; });
        sabr("no time", [](Fit& c) { c.t = 0.0; });
        sabr("negative forward", [](Fit& c) { c.forward = -0.01; });
        sabr("negative strike", [](Fit& c) { c.strikes[0] = -0.005; });
        sabr("shift", [](Fit& c) {
            c.shift = 0.02; c.strikes[0] = -0.005; c.vegaWeighted = true; c.maxGuesses = 4; });
        sabr("shift, negative forward", [](Fit& c) {
            c.shift = 0.04; c.forward = -0.005; c.maxGuesses = 4;
            for (Rate& k : c.strikes)
                k -= 0.035;
        });
        sabr("normal", [](Fit& c) {
            c.normal = true; c.maxGuesses = 4; c.errorAccept = 1e-5;
            for (Real& v : c.vols)
                v *= 0.03;
        });
        sabr("normal, shift, vega", [](Fit& c) {
            c.normal = true; c.shift = 0.02; c.vegaWeighted = true; c.maxGuesses = 4; c.errorAccept = 1e-5;
            for (Real& v : c.vols)
                v *= 0.03;
        });
        sabr("fewer strikes than parameters", [](Fit& c) {
            c.strikes = {0.02, 0.03, 0.04}; c.vols = {0.33, 0.235, 0.24}; c.maxGuesses = 3; });
        sabr("two strikes", [&](Fit& c) {
            c.strikes = {0.02, 0.03}; c.vols = {0.33, 0.235}; c.params = start;
            c.fixed = {false, true, true, false}; });
        sabr("one strike", [&](Fit& c) {
            c.strikes = {0.02}; c.vols = {0.33}; c.params = start; c.fixed = {false, true, true, true}; });
        sabr("short of iterations", [](Fit& c) { c.method = "short"; c.maxGuesses = 3; });
        sabr("simplex", [&](Fit& c) { c.method = "simplex"; c.params = start; c.maxGuesses = 3; });
        sabr("update twice", [](Fit& c) { c.maxGuesses = 1; c.updateTwice = true; });
        sabr("update twice, restarts", [](Fit& c) { c.maxGuesses = 3; c.updateTwice = true; });
    }

    void zabrCases() {
        typedef ZabrShortMaturityLognormal Lognormal;
        const std::vector<Real> start{0.04, 0.6, 0.5, -0.2, 0.8};
        const std::vector<Real> vols{0.265, 0.250, 0.235, 0.220, 0.215, 0.205, 0.210, 0.212, 0.220};
        const std::string kind = "zabr";
        zabr<Lognormal>(kind, "one start", [](Fit& c) { c.maxGuesses = 1; });
        zabr<Lognormal>(kind, "gamma fixed at one", [&](Fit& c) {
            c.params = start; c.params[4] = 1.0; c.fixed[4] = true; c.maxGuesses = 6; });
        zabr<Lognormal>(kind, "gamma fixed at one, vega", [&](Fit& c) {
            c.params = start; c.params[4] = 1.0; c.fixed[4] = true; c.maxGuesses = 6; c.vegaWeighted = true; });
        zabr<Lognormal>(kind, "beta and gamma fixed", [&](Fit& c) {
            c.vols = vols; c.params = start; c.fixed = {false, true, false, false, true}; c.maxGuesses = 4; });
        zabr<Lognormal>(kind, "gamma free", [&](Fit& c) {
            c.vols = vols; c.params = start; c.fixed[1] = true; c.maxGuesses = 2; });
        zabr<Lognormal>(kind, "largest error", [&](Fit& c) {
            c.vols = vols; c.params = start; c.fixed = {false, true, false, false, true}; c.maxGuesses = 4;
            c.useMaxError = true; });
        zabr<Lognormal>(kind, "all fixed", [&](Fit& c) {
            c.params = start; c.fixed = std::vector<bool>(5, true); c.vegaWeighted = true; });
        zabr<Lognormal>(kind, "inadmissible start", [&](Fit& c) { c.params = {-1.0, 0.6, 0.5, -0.2, 1.0}; });
        zabr<Lognormal>(kind, "no time", [](Fit& c) { c.t = 0.0; });
        zabr<Lognormal>(kind, "simplex", [&](Fit& c) {
            c.vols = vols; c.method = "simplex"; c.params = start; c.fixed = {false, true, false, false, true};
            c.maxGuesses = 2; });
        zabr<Lognormal>(kind, "update twice", [&](Fit& c) {
            c.vols = vols; c.params = start; c.fixed = {false, true, false, false, true}; c.maxGuesses = 1;
            c.updateTwice = true; });
        zabr<ZabrShortMaturityNormal>("zabr_normal", "alpha free", [&](Fit& c) {
            c.vols = vols; c.params = start; c.fixed = {false, true, true, true, true}; c.maxGuesses = 2; });
        zabr<ZabrShortMaturityNormal>("zabr_normal", "all fixed", [&](Fit& c) {
            c.vols = vols; c.params = start; c.fixed = std::vector<bool>(5, true); });
        zabr<ZabrLocalVolatility>("zabr_local", "all fixed", [&](Fit& c) {
            c.vols = vols; c.params = start; c.fixed = std::vector<bool>(5, true); });
    }
}

int main() {
    sabrCases();
    zabrCases();
    std::cout << json{{"cases", cases}}.dump(1) << "\n";
}
