// migration-harness/cpp/probes/java/termstructures/overflow_corners_probe.cpp
// Curves, fitting methods, global bootstrap variables and local volatilities where a root, a logarithm or an
// exponential leaves the range of a double.

#include <ql/version.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/globalbootstrapvars.hpp>
#include <ql/termstructures/volatility/equityfx/blackconstantvol.hpp>
#include <ql/termstructures/volatility/equityfx/blackvariancecurve.hpp>
#include <ql/termstructures/volatility/equityfx/blackvariancesurface.hpp>
#include <ql/termstructures/volatility/equityfx/localvolcurve.hpp>
#include <ql/termstructures/volatility/equityfx/localvolsurface.hpp>
#include <ql/termstructures/volatility/equityfx/noexceptlocalvolsurface.hpp>
#include <ql/termstructures/yield/bootstraptraits.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/termstructures/yield/nonlinearfittingmethods.hpp>
#include <ql/termstructures/yield/zerocurve.hpp>
#include <ql/time/calendars/nullcalendar.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <functional>
#include "../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {
    json attempt(const std::function<Real()>& f) {
        try {
            return f();
        } catch (const std::exception& e) {
            return e.what();
        }
    }
}

int main() {
    ReferenceWriter out("termstructures/overflow_corners", QL_VERSION, "overflow_corners_probe");
    const Date today(16, September, 2015);
    Settings::instance().evaluationDate() = today;
    const Actual365Fixed dc;

    using Method = FittedBondDiscountCurve::FittingMethod;
    const auto fits = [&](const std::string& name, const Method& method, const std::vector<std::vector<Real>>& xs) {
        for (Size i = 0; i < xs.size(); ++i) {
            const Array x(xs[i].begin(), xs[i].end());
            json d = json::array();
            for (const Time t : {0.0, 1.0, 3.0, 10.0})
                d.push_back(attempt([&] { return method.discount(x, t); }));
            out.addCase(name + " " + std::to_string(i), {{"method", name}, {"x", xs[i]}}, d);
        }
    };
    fits("nelson siegel", NelsonSiegelFitting(),
         {{0.03, 0.01, 0.01, 0.5}, {-1000.0, 0.0, 0.0, 1.0}, {0.03, 0.01, 0.01, -2000.0}, {0.03, 0.01, 0.01, 0.0}});
    fits("svensson", SvenssonFitting(),
         {{0.03, 0.01, 0.01, 0.01, 0.5, 0.2},
          {-1000.0, 0.0, 0.0, 0.0, 1.0, 1.0},
          {0.03, 0.01, 0.01, 0.01, 0.5, -2000.0}});
    fits("exponential splines", ExponentialSplinesFitting(true, 4, Null<Real>()),
         {{0.1, 0.2, 0.3, 0.05}, {0.1, 0.2, 0.3, -2000.0}});
    fits("free exponential splines", ExponentialSplinesFitting(false, 3, Null<Real>()),
         {{0.1, 0.2, 0.3, 0.05}, {0.1, -0.2, 0.3, -2000.0}});
    const Method& polynomial = SimplePolynomialFitting(2, true, Array(), Array(), 2.0, 5.0);
    fits("polynomial with cutoffs", polynomial, {{-0.03, 0.001}, {-1.0, 0.0}, {-0.2, 0.0}});

    const auto flat = [&](Rate r) { return Handle<YieldTermStructure>(ext::make_shared<FlatForward>(today, r, dc)); };
    const LocalVolSurface surface(
        Handle<BlackVolTermStructure>(ext::make_shared<BlackConstantVol>(today, NullCalendar(), 0.2, dc)), flat(0.03),
        flat(0.01), 100.0);
    for (const Real level : {100.0, 0.0, -1.0})
        for (const Time t : {0.0, 1.0})
            out.addCase("local surface " + std::to_string(int(level)) + (t == 0.0 ? " now" : " later"),
                        {{"level", level}, {"t", t}}, attempt([&] { return surface.localVol(t, level, true); }));

    Matrix vols(3, 2);
    vols[0][0] = 0.25; vols[0][1] = 0.24;
    vols[1][0] = 0.20; vols[1][1] = 0.21;
    vols[2][0] = 0.22; vols[2][1] = 0.23;
    const Handle<BlackVolTermStructure> smile(ext::make_shared<BlackVarianceSurface>(
        today, NullCalendar(), std::vector<Date>{today + 365, today + 730}, std::vector<Real>{80.0, 100.0, 120.0}, vols,
        dc));
    for (const Real spot : {100.0, 0.0})
        for (const Real level : {100.0, 0.0}) {
            const std::string name = std::to_string(int(spot)) + " at " + std::to_string(int(level));
            const json inputs = {{"spot", spot}, {"level", level}};
            const LocalVolSurface plain(smile, flat(0.03), flat(0.01), spot);
            out.addCase("smile " + name, inputs, attempt([&] { return plain.localVol(1.5, level, true); }));
            const NoExceptLocalVolSurface safe(smile, flat(0.03), flat(0.01), spot, 0.123);
            out.addCase("safe smile " + name, inputs, attempt([&] { return safe.localVol(1.5, level, true); }));
        }

    const LocalVolCurve curve(Handle<BlackVarianceCurve>(ext::make_shared<BlackVarianceCurve>(
        today, std::vector<Date>{today + 365, today + 730}, std::vector<Volatility>{0.4, 0.1}, dc, false)));
    for (const Time t : {0.5, 1.5})
        out.addCase("local curve " + std::to_string(int(t)), {{"t", t}},
                    attempt([&] { return curve.localVol(t, 100.0, true); }));

    const ZeroCurve zeros({today, today + 365, today + 730}, {0.0, -300.0, -1000.0}, dc);
    for (const Time t : {1.0, 2.0})
        out.addCase("zero curve " + std::to_string(int(t)), {{"t", t}}, attempt([&] { return zeros.discount(t); }));

    const auto quote = ext::make_shared<SimpleQuote>(0.02);
    SimpleQuoteVariables variables({quote}, {0.01}, {0.05});
    out.addCase("guess below its bound", json::object(), attempt([&] { return variables.initialize(false)[0]; }));
    for (const Real x : {-1.0, 1000.0}) {
        out.addCase("variable " + std::to_string(int(x)), {{"x", x}}, attempt([&] {
                        variables.update(Array(1, x));
                        return quote->value();
                    }));
        out.addCase("discount " + std::to_string(int(x)), {{"x", x}},
                    attempt([&] { return Discount::transformDirect<int>(x, 1, nullptr); }));
        out.addCase("log discount " + std::to_string(int(x)), {{"x", x}},
                    attempt([&] { return Discount::transformInverse<int>(x, 1, nullptr); }));
    }
    out.write();
    return 0;
}
