// migration-harness/cpp/probes/v143_experimental_xabrfit/probe.cpp
//
// Calibrations of SviInterpolation and NoArbSabrInterpolation
// (ql/math/interpolations/xabrinterpolation.hpp with the two model policies)
// and of the two interpolated smile sections, on slices that the models cannot
// match exactly. That makes the restarts, the accepted error, the choice
// between weighted and largest error, and the point where a fit stops visible.
//
// Every case prints its arguments next to its results. A null parameter is
// printed as null; "error" replaces the results if C++ throws.
//
// Emits JSON on stdout; redirect to references/v143/experimental/xabrfit.json.

#include <ql/experimental/volatility/noarbsabrinterpolatedsmilesection.hpp>
#include <ql/experimental/volatility/noarbsabrinterpolation.hpp>
#include <ql/experimental/volatility/sviinterpolatedsmilesection.hpp>
#include <ql/experimental/volatility/sviinterpolation.hpp>
#include <ql/math/optimization/levenbergmarquardt.hpp>
#include <ql/math/optimization/simplex.hpp>
#include <ql/settings.hpp>

#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

using namespace QuantLib;

namespace {

    const Real null = Null<Real>();
    bool firstCase = true;

    void print(const std::vector<Real>& v) {
        std::cout << "[";
        for (Size i = 0; i < v.size(); ++i) {
            std::cout << (i == 0 ? "" : ", ");
            if (v[i] == null)
                std::cout << "null";
            else
                std::cout << v[i];
        }
        std::cout << "]";
    }

    void print(const std::vector<bool>& v) {
        std::cout << "[";
        for (Size i = 0; i < v.size(); ++i)
            std::cout << (i == 0 ? "" : ", ") << (v[i] ? "true" : "false");
        std::cout << "]";
    }

    struct Fit {
        std::string name;
        std::vector<Real> strikes, vols;
        Time t;
        Real forward;
        std::vector<Real> params;
        std::vector<bool> fixed;
        bool vegaWeighted = false;
        Real errorAccept = 0.0020;
        bool useMaxError = false;
        Size maxGuesses = 50;
        // "", "simplex", or "short" for 3 iterations at most
        std::string method = "";
        bool updateTwice = false;
    };

    std::vector<Real> valuesOf(SviInterpolation& f) {
        return {f.a(), f.b(), f.sigma(), f.rho(), f.m()};
    }
    std::vector<Real> valuesOf(NoArbSabrInterpolation& f) {
        return {f.alpha(), f.beta(), f.nu(), f.rho()};
    }

    ext::shared_ptr<SviInterpolation> make(const Fit& c, SviInterpolation*,
                                           const ext::shared_ptr<EndCriteria>& ec,
                                           const ext::shared_ptr<OptimizationMethod>& om) {
        const auto& p = c.params;
        const auto& x = c.fixed;
        return ext::make_shared<SviInterpolation>(
            c.strikes.begin(), c.strikes.end(), c.vols.begin(), c.t, c.forward, p[0], p[1], p[2],
            p[3], p[4], x[0], x[1], x[2], x[3], x[4], c.vegaWeighted, ec, om, c.errorAccept,
            c.useMaxError, c.maxGuesses);
    }
    ext::shared_ptr<NoArbSabrInterpolation> make(const Fit& c, NoArbSabrInterpolation*,
                                                 const ext::shared_ptr<EndCriteria>& ec,
                                                 const ext::shared_ptr<OptimizationMethod>& om) {
        const auto& p = c.params;
        const auto& x = c.fixed;
        return ext::make_shared<NoArbSabrInterpolation>(
            c.strikes.begin(), c.strikes.end(), c.vols.begin(), c.t, c.forward, p[0], p[1], p[2],
            p[3], x[0], x[1], x[2], x[3], c.vegaWeighted, ec, om, c.errorAccept, c.useMaxError,
            c.maxGuesses);
    }

    void open(const std::string& kind, const Fit& c) {
        std::cout << (firstCase ? "" : ",\n") << "    {\"kind\": \"" << kind << "\", \"name\": \""
                  << c.name << "\", \"t\": " << c.t << ", \"forward\": " << c.forward
                  << ",\n     \"strikes\": ";
        firstCase = false;
        print(c.strikes);
        std::cout << ", \"vols\": ";
        print(c.vols);
        std::cout << ",\n     \"start\": ";
        print(c.params);
        std::cout << ", \"fixed\": ";
        print(c.fixed);
        std::cout << ", \"vega_weighted\": " << (c.vegaWeighted ? "true" : "false")
                  << ", \"error_accept\": " << c.errorAccept
                  << ", \"use_max_error\": " << (c.useMaxError ? "true" : "false")
                  << ", \"max_guesses\": " << c.maxGuesses << ", \"method\": \"" << c.method
                  << "\", \"update_twice\": " << (c.updateTwice ? "true" : "false");
    }

    template <class F>
    void run(const std::string& kind, const Fit& c) {
        open(kind, c);
        ext::shared_ptr<EndCriteria> ec;
        ext::shared_ptr<OptimizationMethod> om;
        if (c.method == "simplex")
            om = ext::make_shared<Simplex>(0.01);
        if (c.method == "short")
            ec = ext::make_shared<EndCriteria>(3, 2, 1e-8, 1e-8, 1e-8);
        try {
            auto fit = make(c, (F*)nullptr, ec, om);
            fit->update();
            if (c.updateTwice)
                fit->update();
            std::cout << ",\n     \"params\": ";
            print(valuesOf(*fit));
            std::cout << ",\n     \"rms_error\": " << fit->rmsError()
                      << ", \"max_error\": " << fit->maxError()
                      << ", \"end_criteria\": " << int(fit->endCriteria()) << ",\n     \"curve\": ";
            std::vector<Real> curve;
            for (Real k : c.strikes)
                curve.push_back((*fit)(k));
            curve.push_back((*fit)(0.8 * c.strikes.front(), true));
            curve.push_back((*fit)(1.2 * c.strikes.back(), true));
            print(curve);
        } catch (std::exception& e) {
            std::cout << ",\n     \"error\": \"" << e.what() << "\"";
        }
        std::cout << "}";
    }

    void sviCases() {
        const std::vector<Real> strikes = {0.010, 0.015, 0.020, 0.025, 0.030,
                                           0.040, 0.050, 0.060, 0.070};
        // no SVI slice goes through these points
        const std::vector<Real> rough = {0.61, 0.52, 0.38, 0.30, 0.195, 0.24, 0.33, 0.35, 0.41};
        const std::vector<Real> flat = {0.302, 0.299, 0.301, 0.298, 0.300, 0.301, 0.299, 0.302, 0.300};
        const std::vector<Real> free(5, null);
        const std::vector<bool> none(5, false);
        const std::vector<Real> start = {0.004, 0.35, 0.10, -0.25, 0.01};
        Fit base;
        base.strikes = strikes;
        base.vols = rough;
        base.t = 1.5;
        base.forward = 0.03;
        base.params = free;
        base.fixed = none;

        auto with = [&](const std::string& name, auto change) {
            Fit c = base;
            c.name = name;
            change(c);
            run<SviInterpolation>("svi", c);
        };
        with("one start", [](Fit& c) { c.maxGuesses = 1; });
        with("vega, one start", [](Fit& c) { c.maxGuesses = 1; c.vegaWeighted = true; });
        with("all restarts", [](Fit& c) { c.maxGuesses = 6; });
        with("fifty restarts", [](Fit&) {});
        with("vega, all restarts", [](Fit& c) { c.maxGuesses = 6; c.vegaWeighted = true; });
        with("largest error", [](Fit& c) { c.maxGuesses = 6; c.useMaxError = true; });
        with("error accepted", [](Fit& c) { c.errorAccept = 0.05; });
        with("flat slice", [&](Fit& c) { c.vols = flat; });
        with("flat slice, strict", [&](Fit& c) {
            c.vols = flat; c.errorAccept = 1e-6; c.maxGuesses = 4; });
        with("start given", [&](Fit& c) { c.params = start; c.maxGuesses = 1; });
        with("a and b fixed", [&](Fit& c) {
            c.params = start; c.fixed = {true, true, false, false, false}; c.maxGuesses = 4; });
        with("sigma, rho and m fixed", [&](Fit& c) {
            c.params = start; c.fixed = {false, false, true, true, true}; c.maxGuesses = 4; });
        with("fixed but null", [&](Fit& c) {
            c.params = {null, 0.35, null, null, null};
            c.fixed = {true, true, true, true, true}; c.maxGuesses = 4; });
        // outside the image of the parameter map, so the start is not a number there
        with("fixed rho near one", [&](Fit& c) {
            c.params = {0.004, 0.35, 0.10, -0.9999995, 0.01};
            c.fixed = {false, false, false, true, false}; c.maxGuesses = 2; });
        with("fixed sigma too small", [&](Fit& c) {
            c.params = {0.004, 0.35, 5e-7, -0.25, 0.01};
            c.fixed = {false, false, true, false, false}; c.maxGuesses = 2; });
        with("inadmissible start", [&](Fit& c) { c.params = {-1.0, 0.35, 0.10, -0.25, 0.01}; });
        with("no time", [](Fit& c) { c.t = 0.0; });
        with("fewer strikes than parameters", [](Fit& c) {
            c.strikes = {0.02, 0.03, 0.04}; c.vols = {0.38, 0.195, 0.24}; });
        with("one strike", [&](Fit& c) {
            c.strikes = {0.02}; c.vols = {0.38}; c.params = start;
            c.fixed = std::vector<bool>(5, true); });
        with("short of iterations", [](Fit& c) { c.method = "short"; c.maxGuesses = 3; });
        with("simplex", [&](Fit& c) { c.method = "simplex"; c.params = start; c.maxGuesses = 3; });
        with("update twice", [](Fit& c) { c.maxGuesses = 1; c.updateTwice = true; });
        with("update twice, restarts", [](Fit& c) { c.maxGuesses = 3; c.updateTwice = true; });

        // the slice of the total-variance tests: eleven days, forward 123.35
        SviSmileSection section(11.0 / 365.0, 123.35, {-0.0410, 0.1331, 0.3586, 0.3060, 0.4153});
        Fit exact = base;
        exact.t = 11.0 / 365.0;
        exact.forward = 123.35;
        exact.strikes = {60.0, 80.0, 100.0, 123.35, 150.0, 180.0, 200.0};
        exact.vols.clear();
        for (Real k : exact.strikes)
            exact.vols.push_back(section.volatility(k));
        exact.name = "short expiry";
        run<SviInterpolation>("svi", exact);
        exact.name = "short expiry, strict";
        exact.errorAccept = 1e-10;
        run<SviInterpolation>("svi", exact);
        exact.name = "short expiry, vega";
        exact.vegaWeighted = true;
        run<SviInterpolation>("svi", exact);
    }

    void noArbSabrCases() {
        const std::vector<Real> strikes = {0.02, 0.025, 0.03, 0.035, 0.04};
        const std::vector<Real> rough = {0.225, 0.190, 0.178, 0.163, 0.166};
        const std::vector<Real> free(4, null);
        const std::vector<Real> start = {0.028, 0.55, 0.30, -0.10};
        Fit base;
        base.strikes = strikes;
        base.vols = rough;
        base.t = 1.0;
        base.forward = 0.03;
        base.params = start;
        base.fixed = std::vector<bool>(4, false);
        base.maxGuesses = 1;

        auto with = [&](const std::string& name, auto change) {
            Fit c = base;
            c.name = name;
            change(c);
            run<NoArbSabrInterpolation>("no_arb_sabr", c);
        };
        with("one start", [](Fit&) {});
        with("defaults", [&](Fit& c) { c.params = free; });
        with("vega", [](Fit& c) { c.vegaWeighted = true; });
        with("beta fixed", [](Fit& c) { c.fixed = {false, true, false, false}; });
        with("beta and rho fixed, restarts", [](Fit& c) {
            c.strikes = {0.025, 0.03, 0.035}; c.vols = {0.190, 0.178, 0.163};
            c.fixed = {false, true, false, true}; c.maxGuesses = 2; c.errorAccept = 1e-6; });
        with("alpha and nu fixed", [](Fit& c) { c.fixed = {true, false, true, false}; });
        with("fixed but null", [&](Fit& c) {
            c.params = {null, 0.55, null, -0.10}; c.fixed = std::vector<bool>(4, true); });
        with("fixed beta out of bounds", [](Fit& c) {
            c.params = {0.028, 1.2, 0.30, -0.10}; c.fixed = {false, true, false, false}; });
        with("no time", [](Fit& c) { c.t = 0.0; });

        // four parameters free on a slice of the model itself
        NoArbSabrSmileSection section(1.0, 0.05, {0.04, 0.6, 0.40, -0.20});
        Fit exact = base;
        exact.forward = 0.05;
        exact.strikes = {0.03, 0.04, 0.05, 0.06, 0.07};
        exact.vols.clear();
        for (Real k : exact.strikes)
            exact.vols.push_back(section.volatility(k));
        exact.params = {0.03, 0.6, 0.5, -0.20};
        exact.fixed = {false, true, false, true};
        exact.maxGuesses = 50;
        exact.name = "model slice";
        run<NoArbSabrInterpolation>("no_arb_sabr", exact);

        // the slice of test_no_arb_sabr_interpolation.py
        NoArbSabrSmileSection figure3(1.0, 0.0488, {0.026, 0.5, 0.4, -0.1});
        exact.forward = 0.0488;
        exact.strikes = {0.03, 0.0488, 0.07, 0.09};
        exact.vols.clear();
        for (Real k : exact.strikes)
            exact.vols.push_back(figure3.volatility(k));
        exact.params = {0.03, 0.5, 0.5, -0.1};
        exact.name = "slice of figure 3";
        run<NoArbSabrInterpolation>("no_arb_sabr", exact);
    }

    template <class S>
    void section(const std::string& kind, const std::string& name, const Date& expiry, bool floating,
                 Real forward, Real atm, const std::vector<Real>& strikes,
                 const std::vector<Real>& vols, S make, bool vegaWeighted) {
        std::cout << (firstCase ? "" : ",\n") << "    {\"kind\": \"" << kind << "\", \"name\": \""
                  << name << "\", \"expiry\": " << expiry.serialNumber()
                  << ", \"floating\": " << (floating ? "true" : "false")
                  << ", \"forward\": " << forward << ", \"atm\": " << atm << ",\n     \"strikes\": ";
        firstCase = false;
        print(strikes);
        std::cout << ", \"vols\": ";
        print(vols);
        std::cout << ", \"vega_weighted\": " << (vegaWeighted ? "true" : "false");
        auto s = make(vegaWeighted);
        std::cout << ",\n     \"min_strike\": " << s->minStrike()
                  << ", \"max_strike\": " << s->maxStrike() << ", \"atm_level\": " << s->atmLevel()
                  << ", \"rms_error\": " << s->rmsError() << ", \"max_error\": " << s->maxError()
                  << ", \"end_criteria\": " << int(s->endCriteria()) << ",\n     \"volatility\": ";
        std::vector<Real> v, w;
        for (Real k : {0.005, 0.01, 0.022, 0.03, 0.041, 0.08}) {
            v.push_back(s->volatility(k));
            w.push_back(s->variance(k));
        }
        print(v);
        std::cout << ",\n     \"variance\": ";
        print(w);
        std::cout << "}";
    }

    void sectionCases(const Date& today) {
        const Date expiry = today + 18 * Months;
        const Real forward = 0.03, atm = 0.2;
        const std::vector<Real> strikes = {0.010, 0.015, 0.020, 0.025, 0.030,
                                           0.040, 0.050, 0.060, 0.070};
        const std::vector<Real> vols = {0.61, 0.52, 0.38, 0.30, 0.195, 0.24, 0.33, 0.35, 0.41};
        const std::vector<Real> nasStrikes = {0.02, 0.025, 0.03, 0.035, 0.04};
        const std::vector<Real> nasVols = {0.225, 0.190, 0.178, 0.163, 0.166};
        for (bool floating : {false, true}) {
            auto moved = [&](std::vector<Real> v, Real by) {
                for (Real& x : v)
                    x = floating ? x - by : x;
                return v;
            };
            for (bool vega : {false, true}) {
                std::string name = std::string(floating ? "floating" : "absolute") + (vega ? ", vega" : "");
                const auto k = moved(strikes, forward), v = moved(vols, atm);
                section("svi_section", name, expiry, floating, forward, atm, k, v,
                        [&](bool w) {
                            return ext::make_shared<SviInterpolatedSmileSection>(
                                expiry, forward, k, floating, atm, v, null, null, null, null, null,
                                false, false, false, false, false, w);
                        }, vega);
            }
            const auto k = moved(nasStrikes, forward), v = moved(nasVols, atm);
            // beta and rho fixed, and the fit is good enough without a restart
            section("no_arb_sabr_section", floating ? "floating" : "absolute", expiry, floating,
                    forward, atm, k, v,
                    [&](bool w) {
                        return ext::make_shared<NoArbSabrInterpolatedSmileSection>(
                            expiry, forward, k, floating, atm, v, 0.028, 0.55, 0.30, -0.10, true,
                            true, true, true, w);
                    }, true);
        }
    }

}

int main() {
    const Date today(15, January, 2024);
    Settings::instance().evaluationDate() = today;
    std::cout << std::setprecision(17) << "{\n  \"today\": " << today.serialNumber()
              << ",\n  \"cases\": [\n";
    sviCases();
    noArbSabrCases();
    sectionCases(today);
    std::cout << "\n  ]\n}\n";
    return 0;
}
