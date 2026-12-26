// Reference values for HestonProcess: drift, diffusion and one step of every discretization, from positive, zero and
// negative variances.

#include <ql/processes/hestonprocess.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/yield/zerocurve.hpp>
#include <ql/time/calendars/nullcalendar.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <ql/version.hpp>
#include "common.hpp"

using namespace QuantLib;
using jqml_harness::ReferenceWriter;
using json = nlohmann::json;

int main() {
    ReferenceWriter out("processes/heston_process", QL_VERSION, "heston_process_probe");
    const Date today(15, January, 2026);
    Settings::instance().evaluationDate() = today;
    const DayCounter dc = Actual365Fixed();
    const std::vector<Date> dates = {today, today + 365, today + 1095};
    const Handle<Quote> s0(ext::make_shared<SimpleQuote>(100.0));
    const Handle<YieldTermStructure> r(ext::make_shared<ZeroCurve>(dates, std::vector<Rate>{0.02, 0.04, 0.05}, dc));
    const Handle<YieldTermStructure> q(ext::make_shared<ZeroCurve>(dates, std::vector<Rate>{0.01, 0.02, 0.01}, dc));

    const std::vector<std::pair<std::string, HestonProcess::Discretization>> schemes = {
        {"PartialTruncation", HestonProcess::PartialTruncation},
        {"FullTruncation", HestonProcess::FullTruncation},
        {"Reflection", HestonProcess::Reflection},
        {"NonCentralChiSquareVariance", HestonProcess::NonCentralChiSquareVariance},
        {"QuadraticExponential", HestonProcess::QuadraticExponential},
        {"QuadraticExponentialMartingale", HestonProcess::QuadraticExponentialMartingale},
        {"BroadieKayaExactSchemeLobatto", HestonProcess::BroadieKayaExactSchemeLobatto},
        {"BroadieKayaExactSchemeLaguerre", HestonProcess::BroadieKayaExactSchemeLaguerre},
        {"BroadieKayaExactSchemeTrapezoidal", HestonProcess::BroadieKayaExactSchemeTrapezoidal}};

    for (const auto& [name, scheme] : schemes) {
        const HestonProcess process(r, q, s0, 0.04, 1.2, 0.05, 0.3, -0.6, scheme);
        json states = json::array(), values = json::array();
        for (const Real v : {0.04, 0.0025, 0.0, -0.01}) {
            if (v <= 0.0 && scheme > HestonProcess::Reflection)
                continue; // these schemes never produce such a variance
            if (v < 0.04 && process.factors() == 3)
                continue; // the exact schemes cannot bracket their root there
            const Array x = {95.0, v};
            const Array drift = process.drift(0.3, x);
            const Matrix diffusion = process.diffusion(0.3, x);
            json steps = json::array();
            for (const auto& dw : std::vector<std::vector<Real>>{{0.3, -0.8, 0.4}, {-1.2, 1.5, -0.7}, {0.9, -2.2, 1.3}}) {
                const Array y = process.evolve(0.3, x, 0.25, Array(dw.begin(), dw.begin() + process.factors()));
                steps.push_back({y[0], y[1]});
            }
            states.push_back(v);
            values.push_back(json{{"drift", {drift[0], drift[1]}},
                                  {"diffusion", {diffusion[0][0], diffusion[0][1], diffusion[1][0], diffusion[1][1]}},
                                  {"steps", steps}});
        }
        out.addCase(name, json{{"variances", states}, {"factors", process.factors()}}, values);
    }

    // the curves end after three years
    json refused = json::object();
    for (const auto& [name, scheme] : schemes) {
        const HestonProcess process(r, q, s0, 0.04, 1.2, 0.05, 0.3, -0.6, scheme);
        const auto refuses = [](const auto& f) {
            try {
                f();
                return false;
            } catch (const Error&) {
                return true;
            }
        };
        const Array x = {95.0, 0.04}, dw = {0.3, -0.8, 0.4};
        refused[name] = {
            {"drift", refuses([&] { process.drift(3.1, x); })},
            {"step", refuses([&] { process.evolve(2.9, x, 0.25, Array(dw.begin(), dw.begin() + process.factors())); })}};
    }
    out.addCase("after the end of the curves", json::object(), refused);
    out.write();
    return 0;
}
