// migration-harness/cpp/probes/v143_ts_smilequotes/probe.cpp
//
// Smile sections built from quotes: InterpolatedSmileSection and the fitted SABR, no-arbitrage SABR, SVI and ZABR
// sections, after each change of a volatility, the forward, the at-the-money volatility and the evaluation date, and
// with a volatility that is missing.
//
// Emits JSON on stdout; regenerate.py redirects it to references/v143/ts/smilequotes.json.

#include <ql/experimental/volatility/noarbsabrinterpolatedsmilesection.hpp>
#include <ql/experimental/volatility/sviinterpolatedsmilesection.hpp>
#include <ql/math/interpolations/cubicinterpolation.hpp>
#include <ql/math/interpolations/linearinterpolation.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/volatility/interpolatedsmilesection.hpp>
#include <ql/termstructures/volatility/sabrinterpolatedsmilesection.hpp>
#include <ql/termstructures/volatility/zabrinterpolatedsmilesection.hpp>
#include <ql/time/daycounters/actual360.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <functional>
#include <iostream>
#include <nlohmann/json.hpp>

using namespace QuantLib;
using json = nlohmann::json;

namespace {
    const Date today(15, January, 2026), expiry(15, July, 2027);
    const std::vector<Rate> queried{0.004, 0.012, 0.027, 0.03, 0.044, 0.08};
    const Real null = Null<Real>();

    template <class F>
    json value(const F& f) {
        try {
            return f();
        } catch (const Error&) {
            return "throws";
        }
    }

    json smile(const SmileSection& s) {
        json vols = json::array(), variances = json::array();
        for (Rate k : queried) {
            vols.push_back(value([&] { return s.volatility(k); }));
            variances.push_back(value([&] { return s.variance(k); }));
        }
        return {{"exercise_time", s.exerciseTime()},
                {"min_strike", value([&] { return s.minStrike(); })},
                {"max_strike", value([&] { return s.maxStrike(); })},
                {"atm_level", value([&] { return s.atmLevel(); })},
                {"volatilities", vols},
                {"variances", variances}};
    }

    std::vector<Real> params(const SabrInterpolatedSmileSection& s) { return {s.alpha(), s.beta(), s.nu(), s.rho()}; }
    std::vector<Real> params(const NoArbSabrInterpolatedSmileSection& s) {
        return {s.alpha(), s.beta(), s.nu(), s.rho()};
    }
    std::vector<Real> params(const SviInterpolatedSmileSection& s) {
        return {s.a(), s.b(), s.sigma(), s.rho(), s.m()};
    }
    std::vector<Real> params(const ZabrInterpolatedSmileSection<ZabrShortMaturityLognormal>& s) {
        return {s.alpha(), s.beta(), s.nu(), s.rho(), s.gamma()};
    }

    struct Market {
        ext::shared_ptr<SimpleQuote> forward = ext::make_shared<SimpleQuote>(0.03);
        ext::shared_ptr<SimpleQuote> atm = ext::make_shared<SimpleQuote>(0.20);
        std::vector<Rate> strikes{0.01, 0.02, 0.025, 0.03, 0.04, 0.06};
        std::vector<ext::shared_ptr<SimpleQuote>> vols;
        bool floating;

        Market(bool floating, Real scale) : floating(floating) {
            for (Rate& k : strikes) {
                const Real x = k - 0.03;
                const Real v = 0.20 - 1.5 * x + 60.0 * x * x + (k == 0.025 ? 0.0008 : 0.0);
                vols.push_back(ext::make_shared<SimpleQuote>(scale * (floating ? v - 0.20 : v)));
                if (floating)
                    k -= 0.03;
            }
        }
        std::vector<Handle<Quote>> handles() const {
            return {vols.begin(), vols.end()};
        }
    };

    json states(Market& m, const std::function<json()>& record) {
        json result;
        result["start"] = record();
        const Real v = m.vols[4]->value();
        m.vols[4]->setValue(v + 0.001 * (m.vols[4]->value() > 0.0 ? 1.0 : -1.0));
        result["volatility"] = record();
        m.forward->setValue(0.0315);
        result["forward"] = record();
        m.atm->setValue(0.21);
        result["atm"] = record();
        m.vols[5]->setValue(null);
        result["missing"] = record();
        Settings::instance().evaluationDate() = today + 90;
        result["date"] = record();
        m.forward->setValue(null);
        result["no_forward"] = value(record);
        Settings::instance().evaluationDate() = today;
        return result;
    }

    template <class Section>
    json fitted(Market& m, const Section& s) {
        return states(m, [&] {
            const std::vector<Real> p = params(s);
            json r = smile(s);
            r["params"] = p;
            r["rms_error"] = s.rmsError();
            r["max_error"] = s.maxError();
            r["end_criteria"] = int(s.endCriteria());
            return r;
        });
    }
}

int main() {
    Settings::instance().evaluationDate() = today;
    json result;
    for (bool floating : {false, true}) {
        const std::string name = floating ? "floating" : "absolute";
        const auto quotes = [&](const Market& m) { return m.handles(); };
        {
            Market m(floating, 1.0);
            const SabrInterpolatedSmileSection s(expiry, Handle<Quote>(m.forward), m.strikes, floating,
                                                 Handle<Quote>(m.atm), quotes(m), null, 0.6, null, null, false, true);
            result["sabr"][name] = fitted(m, s);
        }
        {
            Market m(floating, 1.0);
            const SabrInterpolatedSmileSection s(expiry, Handle<Quote>(m.forward), m.strikes, floating,
                                                 Handle<Quote>(m.atm), quotes(m), 0.05, 0.5, 0.3, 0.1, false, false,
                                                 false, false, false, ext::shared_ptr<EndCriteria>(),
                                                 ext::shared_ptr<OptimizationMethod>(), Actual360(), 0.01);
            result["shifted_sabr"][name] = fitted(m, s);
        }
        {
            Market m(floating, 1.0);
            const NoArbSabrInterpolatedSmileSection s(expiry, Handle<Quote>(m.forward), m.strikes, floating,
                                                      Handle<Quote>(m.atm), quotes(m), 0.036, 0.5, 0.4, -0.1, true,
                                                      true, true, true);
            result["no_arb_sabr"][name] = fitted(m, s);
        }
        {
            Market m(floating, 1.0);
            const SviInterpolatedSmileSection s(expiry, Handle<Quote>(m.forward), m.strikes, floating,
                                                Handle<Quote>(m.atm), quotes(m), null, null, null, null, null, false,
                                                false, false, false, false);
            result["svi"][name] = fitted(m, s);
        }
        {
            Market m(floating, 1.0);
            const ZabrInterpolatedSmileSection<ZabrShortMaturityLognormal> s(
                expiry, Handle<Quote>(m.forward), m.strikes, floating, Handle<Quote>(m.atm), quotes(m), null, 0.6,
                null, null, 1.0, false, true, false, false, true);
            result["zabr"][name] = fitted(m, s);
        }
    }

    // the strikes and the at-the-money volatility play no part here, and the quotes are standard deviations
    for (bool flat : {false, true}) {
        const std::string name = flat ? "flat" : "extrapolated";
        Market linear(false, 0.4), spline(false, 0.4);
        const InterpolatedSmileSection<Linear> byTime(1.7, linear.strikes, linear.handles(),
                                                      Handle<Quote>(linear.forward), Linear(), Actual360(), Normal,
                                                      0.01, flat);
        const InterpolatedSmileSection<Cubic> byDate(
            expiry, spline.strikes, spline.handles(), Handle<Quote>(spline.forward), Actual365Fixed(),
            Cubic(CubicInterpolation::Spline, false, CubicInterpolation::SecondDerivative, 0.0,
                  CubicInterpolation::SecondDerivative, 0.0),
            Date(), ShiftedLognormal, 0.0, flat);
        result["interpolated_by_time"][name] = states(linear, [&] { return smile(byTime); });
        result["interpolated_by_date"][name] = states(spline, [&] { return smile(byDate); });
        // below zero at the last strike
        Market negative(false, 0.4);
        negative.vols[5]->setValue(-0.05);
        const InterpolatedSmileSection<Linear> below(1.7, negative.strikes, negative.handles(),
                                                     Handle<Quote>(negative.forward), Linear(), Actual360(), Normal,
                                                     0.01, flat);
        result["interpolated_below_zero"][name] = {{"start", smile(below)}};
    }
    std::cout.precision(17);
    std::cout << result.dump(1) << "\n";
}
