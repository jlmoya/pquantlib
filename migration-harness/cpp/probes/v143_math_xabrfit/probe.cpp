// migration-harness/cpp/probes/v143_math_xabrfit/probe.cpp
//
// Calibrations of SABRInterpolation and ZabrInterpolation
// (ql/math/interpolations/xabrinterpolation.hpp with the two model policies),
// and of their interpolated smile sections, on slices that the models cannot
// match exactly. That makes the restarts, the accepted error, the choice
// between weighted and largest error, and the point where a fit stops visible.
// v143_experimental_xabrfit does the same for SVI and no-arbitrage SABR.
//
// Every case prints its arguments next to its results. A null parameter is
// printed as null, NaN as a string; "error" replaces the results if C++ throws.
//
// Emits JSON on stdout; redirect to references/v143/math/xabrfit.json.

#include <ql/math/interpolations/sabrinterpolation.hpp>
#include <ql/math/interpolations/zabrinterpolation.hpp>
#include <ql/math/optimization/simplex.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/volatility/sabrinterpolatedsmilesection.hpp>
#include <ql/termstructures/volatility/zabrinterpolatedsmilesection.hpp>

#include <cmath>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

using namespace QuantLib;

namespace {

    const Real null = Null<Real>();
    bool firstCase = true;

    void print(Real v) {
        if (v == null)
            std::cout << "null";
        else if (std::isfinite(v))
            std::cout << v;
        else
            std::cout << "\"" << (std::isnan(v) ? "nan" : v > 0 ? "inf" : "-inf") << "\"";
    }

    void print(const std::vector<Real>& v) {
        std::cout << "[";
        for (Size i = 0; i < v.size(); ++i) {
            std::cout << (i == 0 ? "" : ", ");
            print(v[i]);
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
        Time t = 2.0;
        Real forward = 0.03;
        std::vector<Real> params;
        std::vector<bool> fixed;
        bool vegaWeighted = false;
        Real errorAccept = 0.0020;
        bool useMaxError = false;
        Size maxGuesses = 50;
        // "", "simplex", or "short" for 3 iterations at most
        std::string method = "";
        bool updateTwice = false;
        Real shift = 0.0;
        VolatilityType type = ShiftedLognormal;
    };

    template <class I>
    std::vector<Real> valuesOf(I& f) {
        return {f.alpha(), f.beta(), f.nu(), f.rho()};
    }
    template <class E>
    std::vector<Real> valuesOf(ZabrInterpolation<E>& f) {
        return {f.alpha(), f.beta(), f.nu(), f.rho(), f.gamma()};
    }

    template <class E>
    std::vector<Real> valuesOf(const ZabrInterpolatedSmileSection<E>& s) {
        return {s.alpha(), s.beta(), s.nu(), s.rho(), s.gamma()};
    }

    ext::shared_ptr<SABRInterpolation> make(const Fit& c, SABRInterpolation*,
                                            const ext::shared_ptr<EndCriteria>& ec,
                                            const ext::shared_ptr<OptimizationMethod>& om) {
        const auto& p = c.params;
        const auto& x = c.fixed;
        return ext::make_shared<SABRInterpolation>(
            c.strikes.begin(), c.strikes.end(), c.vols.begin(), c.t, c.forward, p[0], p[1], p[2],
            p[3], x[0], x[1], x[2], x[3], c.vegaWeighted, ec, om, c.errorAccept, c.useMaxError,
            c.maxGuesses, c.shift, c.type);
    }
    template <class E>
    ext::shared_ptr<ZabrInterpolation<E>> make(const Fit& c, ZabrInterpolation<E>*,
                                               const ext::shared_ptr<EndCriteria>& ec,
                                               const ext::shared_ptr<OptimizationMethod>& om) {
        const auto& p = c.params;
        const auto& x = c.fixed;
        return ext::make_shared<ZabrInterpolation<E>>(
            c.strikes.begin(), c.strikes.end(), c.vols.begin(), c.t, c.forward, p[0], p[1], p[2],
            p[3], p[4], x[0], x[1], x[2], x[3], x[4], c.vegaWeighted, ec, om, c.errorAccept,
            c.useMaxError, c.maxGuesses);
    }

    template <class F>
    void run(const std::string& kind, const Fit& c) {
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
                  << "\", \"update_twice\": " << (c.updateTwice ? "true" : "false")
                  << ", \"shift\": " << c.shift
                  << ", \"normal\": " << (c.type == Normal ? "true" : "false");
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
            // all calls that can throw come before the first output
            std::vector<Real> curve;
            for (Real k : c.strikes)
                curve.push_back((*fit)(k));
            curve.push_back((*fit)(0.8 * c.strikes.front(), true));
            curve.push_back((*fit)(1.2 * c.strikes.back(), true));
            std::cout << ",\n     \"params\": ";
            print(valuesOf(*fit));
            std::cout << ",\n     \"rms_error\": ";
            print(fit->rmsError());
            std::cout << ", \"max_error\": ";
            print(fit->maxError());
            std::cout << ", \"end_criteria\": " << int(fit->endCriteria()) << ",\n     \"weights\": ";
            print(fit->interpolationWeights());
            std::cout << ",\n     \"curve\": ";
            print(curve);
        } catch (std::exception& e) {
            std::cout << ",\n     \"error\": \"" << e.what() << "\"";
        }
        std::cout << "}";
    }

    const std::vector<Real> strikes = {0.010, 0.015, 0.020, 0.025, 0.030, 0.040, 0.050, 0.070};
    // no slice of the models goes through these points
    const std::vector<Real> rough = {0.44, 0.35, 0.33, 0.265, 0.255, 0.225, 0.235, 0.245};
    const std::vector<Real> normal = {0.0072, 0.0070, 0.0076, 0.0071, 0.0078, 0.0083, 0.0099, 0.0121};

    // what SABR and ZABR share: the first four parameters are the same ones
    template <class F>
    void commonCases(const std::string& kind, Size n, Size guesses) {
        const std::vector<Real> start =
            n == 4 ? std::vector<Real>{0.04, 0.5, 0.4, -0.2} : std::vector<Real>{0.04, 0.5, 0.4, -0.2, 0.8};
        Fit base;
        base.strikes = strikes;
        base.vols = rough;
        base.params = std::vector<Real>(n, null);
        base.fixed = std::vector<bool>(n, false);
        auto with = [&](const std::string& name, auto change) {
            Fit c = base;
            c.name = name;
            change(c);
            run<F>(kind, c);
        };
        with("one start", [](Fit& c) { c.maxGuesses = 1; });
        with("vega, one start", [](Fit& c) { c.maxGuesses = 1; c.vegaWeighted = true; });
        with("restarts", [&](Fit& c) { c.maxGuesses = guesses; });
        with("vega, restarts", [&](Fit& c) { c.maxGuesses = guesses; c.vegaWeighted = true; });
        with("largest error", [&](Fit& c) { c.maxGuesses = guesses; c.useMaxError = true; });
        with("error accepted", [](Fit& c) { c.errorAccept = 0.05; });
        with("start given", [&](Fit& c) { c.params = start; c.maxGuesses = 1; });
        with("beta fixed", [&](Fit& c) {
            c.params = start; c.fixed[1] = true; c.maxGuesses = guesses; });
        with("alpha and nu fixed", [&](Fit& c) {
            c.params = start; c.fixed[0] = c.fixed[2] = true; c.maxGuesses = guesses; });
        with("all but rho fixed", [&](Fit& c) {
            c.params = start; c.fixed = std::vector<bool>(n, true); c.fixed[3] = false;
            c.maxGuesses = guesses; });
        with("all fixed", [&](Fit& c) {
            c.params = start; c.fixed = std::vector<bool>(n, true); c.vegaWeighted = true; });
        with("fixed but null", [&](Fit& c) {
            c.params = start; c.params[0] = c.params[3] = null;
            c.fixed = std::vector<bool>(n, true); c.maxGuesses = 2; });
        with("fixed beta one", [&](Fit& c) {
            c.params = start; c.params[0] = 0.25; c.params[1] = 1.0; c.fixed[1] = true;
            c.maxGuesses = 2; });
        with("fixed beta zero", [&](Fit& c) {
            c.params = start; c.params[0] = 0.008; c.params[1] = 0.0; c.fixed[1] = true;
            c.maxGuesses = 2; });
        with("inadmissible start", [&](Fit& c) { c.params = start; c.params[0] = -1.0; });
        with("beta too large", [&](Fit& c) { c.params = start; c.params[1] = 1.5; });
        with("rho too large", [&](Fit& c) { c.params = start; c.params[3] = 1.5; });
        with("no time", [](Fit& c) { c.t = 0.0; });
        with("fewer strikes than parameters", [](Fit& c) {
            c.strikes = {0.02, 0.03, 0.04}; c.vols = {0.33, 0.255, 0.225}; });
        with("three strikes, two parameters", [&](Fit& c) {
            c.strikes = {0.02, 0.03, 0.04}; c.vols = {0.33, 0.255, 0.225}; c.params = start;
            c.fixed = std::vector<bool>(n, true); c.fixed[0] = c.fixed[2] = false;
            c.maxGuesses = 2; });
        with("one strike", [&](Fit& c) {
            c.strikes = {0.02}; c.vols = {0.33}; c.params = start;
            c.fixed = std::vector<bool>(n, true); });
        with("strike of zero", [&](Fit& c) {
            c.strikes[0] = 0.0; c.params = start; c.fixed = std::vector<bool>(n, true); });
        with("zero volatility, vega", [&](Fit& c) {
            c.vols[2] = 0.0; c.params = start; c.vegaWeighted = true; c.maxGuesses = 1; });
        with("short of iterations", [](Fit& c) { c.method = "short"; c.maxGuesses = 3; });
        with("simplex", [&](Fit& c) { c.method = "simplex"; c.params = start; c.maxGuesses = 2; });
        with("update twice", [](Fit& c) { c.maxGuesses = 1; c.updateTwice = true; });
        with("update twice, restarts", [](Fit& c) { c.maxGuesses = 3; c.updateTwice = true; });
        with("long expiry", [](Fit& c) { c.t = 25.0; c.maxGuesses = 3; });
    }

    void sabrCases() {
        commonCases<SABRInterpolation>("sabr", 4, 6);
        Fit c;
        c.strikes = strikes;
        c.vols = rough;
        c.params = std::vector<Real>(4, null);
        c.fixed = std::vector<bool>(4, false);
        c.name = "fifty restarts";
        run<SABRInterpolation>("sabr", c);
        c.maxGuesses = 3;
        c.shift = 0.01;
        for (bool vega : {false, true}) {
            c.vegaWeighted = vega;
            c.name = vega ? "shifted, vega" : "shifted";
            run<SABRInterpolation>("sabr", c);
        }
        c.name = "shifted, negative strikes";
        c.forward = 0.002;
        c.strikes = {-0.008, -0.005, 0.0, 0.002, 0.005, 0.01, 0.02, 0.03};
        c.shift = 0.02;
        run<SABRInterpolation>("sabr", c);
        c.name = "forward not positive";
        c.shift = -0.002;
        run<SABRInterpolation>("sabr", c);
        c.forward = 0.03;
        c.strikes = strikes;
        c.vols = normal;
        c.type = Normal;
        c.params = {0.0078, 0.2, 0.3, 0.1};
        for (Real shift : {0.0, 0.01})
            for (bool vega : {false, true}) {
                c.shift = shift;
                c.vegaWeighted = vega;
                c.errorAccept = 1.0e-5;
                c.name = std::string("normal") + (shift > 0.0 ? ", shifted" : "") + (vega ? ", vega" : "");
                run<SABRInterpolation>("sabr", c);
            }
    }

    void zabrCases() {
        commonCases<ZabrInterpolation<ZabrShortMaturityLognormal>>("zabr_lognormal", 5, 3);
        Fit c;
        c.strikes = strikes;
        c.vols = rough;
        c.params = {0.04, 0.5, 0.4, -0.2, 0.8};
        c.fixed = std::vector<bool>(5, false);
        c.maxGuesses = 1;
        c.name = "one start";
        run<ZabrInterpolation<ZabrShortMaturityNormal>>("zabr_normal", c);
        c.name = "beta and gamma fixed, vega";
        c.fixed = {false, true, false, false, true};
        c.vegaWeighted = true;
        c.maxGuesses = 2;
        run<ZabrInterpolation<ZabrShortMaturityNormal>>("zabr_normal", c);
        c.fixed = std::vector<bool>(5, true);
        c.name = "all fixed";
        run<ZabrInterpolation<ZabrLocalVolatility>>("zabr_local", c);
        c.fixed[0] = false;
        c.maxGuesses = 1;
        c.name = "all but alpha fixed";
        run<ZabrInterpolation<ZabrLocalVolatility>>("zabr_local", c);
    }

    template <class S>
    void section(const std::string& kind, const Date& expiry, Real forward, Real atm,
                 const std::vector<Real>& k, const std::vector<Real>& v, bool floating,
                 bool vegaWeighted, Real shift, const S& s) {
        std::cout << ",\n    {\"kind\": \"" << kind << "\", \"name\": \""
                  << (floating ? "floating" : "absolute") << (vegaWeighted ? ", vega" : "")
                  << (shift > 0.0 ? ", shifted" : "") << "\", \"expiry\": " << expiry.serialNumber()
                  << ", \"forward\": " << forward << ", \"atm\": " << atm
                  << ", \"shift\": " << shift << ",\n     \"strikes\": ";
        print(k);
        std::cout << ", \"vols\": ";
        print(v);
        std::cout << ", \"floating\": " << (floating ? "true" : "false")
                  << ", \"vega_weighted\": " << (vegaWeighted ? "true" : "false");
        std::cout << ",\n     \"min_strike\": " << s.minStrike()
                  << ", \"max_strike\": " << s.maxStrike() << ", \"atm_level\": " << s.atmLevel()
                  << ", \"rms_error\": " << s.rmsError() << ", \"max_error\": " << s.maxError()
                  << ", \"end_criteria\": " << int(s.endCriteria()) << ",\n     \"params\": ";
        print(valuesOf(s));
        std::vector<Real> vol, var;
        for (Real x : {0.005, 0.01, 0.022, 0.03, 0.041, 0.08}) {
            vol.push_back(s.volatility(x));
            var.push_back(s.variance(x));
        }
        std::cout << ",\n     \"volatility\": ";
        print(vol);
        std::cout << ",\n     \"variance\": ";
        print(var);
        std::cout << "}";
    }

    void sectionCases(const Date& today) {
        const Date expiry = today + 18 * Months;
        const Real forward = 0.03, atm = 0.2;
        for (bool floating : {false, true}) {
            auto moved = [&](std::vector<Real> v, Real by) {
                for (Real& x : v)
                    x = floating ? x - by : x;
                return v;
            };
            const auto k = moved(strikes, forward), v = moved(rough, atm);
            for (bool vega : {false, true}) {
                for (Real shift : {0.0, 0.01}) {
                    SabrInterpolatedSmileSection s(expiry, forward, k, floating, atm, v, null, null,
                                                   null, null, false, false, false, false, vega, {},
                                                   {}, Actual365Fixed(), shift);
                    section("sabr_section", expiry, forward, atm, k, v, floating, vega, shift, s);
                }
                ZabrInterpolatedSmileSection<ZabrShortMaturityLognormal> z(
                    expiry, forward, k, floating, atm, v, null, 0.5, null, null, 1.0, false, true,
                    false, false, true, vega);
                section("zabr_section", expiry, forward, atm, k, v, floating, vega, 0.0, z);
            }
        }
    }

}

int main() {
    const Date today(15, January, 2024);
    Settings::instance().evaluationDate() = today;
    std::cout << std::setprecision(17) << "{\n  \"today\": " << today.serialNumber()
              << ",\n  \"cases\": [\n";
    sabrCases();
    zabrCases();
    sectionCases(today);
    std::cout << "\n  ]\n}\n";
    return 0;
}
