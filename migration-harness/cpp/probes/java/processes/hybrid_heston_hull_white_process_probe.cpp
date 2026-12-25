// HybridHestonHullWhiteProcess and the Monte Carlo engine built on it: drift, diffusion, evolve with both
// discretizations and numeraire on zero curves, then the price and the error estimate of MCHestonHullWhiteEngine.

#include <ql/version.hpp>
#include <ql/exercise.hpp>
#include <ql/instruments/vanillaoption.hpp>
#include <ql/pricingengines/vanilla/mchestonhullwhiteengine.hpp>
#include <ql/processes/hybridhestonhullwhiteprocess.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/yield/zerocurve.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include "../common.hpp"

#include <cmath>
#include <vector>

using namespace QuantLib;
using namespace jqml_harness;

namespace {

    json toJson(const Array& a) {
        return json(std::vector<Real>(a.begin(), a.end()));
    }

    json toJson(const Matrix& m) {
        json rows = json::array();
        for (Size i = 0; i < m.rows(); ++i)
            rows.push_back(std::vector<Real>(m.row_begin(i), m.row_end(i)));
        return rows;
    }

    struct Fixture {
        Date today{15, July, 2026};
        DayCounter dc = Actual365Fixed();
        Handle<YieldTermStructure> rTS, qTS;
        Handle<Quote> s0;

        Fixture() {
            Settings::instance().evaluationDate() = today;
            std::vector<Date> dates;
            std::vector<Rate> r, q;
            for (Size i = 0; i <= 31; ++i) {
                dates.push_back(today + Period(i, Years));
                r.push_back(0.04 + 0.0001 * std::exp(std::sin(double(i))));
                q.push_back(0.02 + 0.0001 * std::exp(std::sin(double(i))));
            }
            rTS = Handle<YieldTermStructure>(ext::make_shared<ZeroCurve>(dates, r, dc));
            qTS = Handle<YieldTermStructure>(ext::make_shared<ZeroCurve>(dates, q, dc));
            s0 = Handle<Quote>(ext::make_shared<SimpleQuote>(100.0));
        }

        ext::shared_ptr<HybridHestonHullWhiteProcess>
        process(Real hestonSigma, HybridHestonHullWhiteProcess::Discretization d) const {
            auto heston = ext::make_shared<HestonProcess>(rTS, qTS, s0, 0.04, 1.5, 0.06, hestonSigma, -0.7);
            auto hullWhite = ext::make_shared<HullWhiteForwardProcess>(rTS, 0.05, 0.02);
            hullWhite->setForwardMeasureTime(12.0);
            return ext::make_shared<HybridHestonHullWhiteProcess>(heston, hullWhite, 0.4, d);
        }
    };

    void emitProcess(ReferenceWriter& out, const Fixture& f, const std::string& name,
                     HybridHestonHullWhiteProcess::Discretization d) {
        const auto process = f.process(0.5, d);
        // The instantaneous forward divides a rounding of the discount factor by 1e-4, and the slope in the
        // Hull-White drift divides it by 1e-4 again. These are times without such a rounding.
        const std::vector<Real> times = {0.0, 1.3, 5.7};
        const std::vector<Array> states = {{100.0, 0.05, 0.04}, {83.0, 0.11, 0.02}, {120.0, -0.01, 0.07}};
        const Array dw = {0.3, -1.1, 0.8};
        const Time dt = 0.25;

        json cases = json::array();
        for (Real t : times) {
            for (const Array& x : states) {
                cases.push_back({{"t", t}, {"x", toJson(x)},
                                 {"drift", toJson(process->drift(t, x))},
                                 {"diffusion", toJson(process->diffusion(t, x))},
                                 {"evolve", toJson(process->evolve(t, x, dt, dw))},
                                 {"numeraire", process->numeraire(t, x)}});
            }
        }
        out.addCase(name, json{{"dt", dt}, {"dw", toJson(dw)}},
                    json{{"eta", process->eta()}, {"initialValues", toJson(process->initialValues())},
                         {"points", cases}});
    }

    void emitEngine(ReferenceWriter& out, const Fixture& f, const std::string& name,
                    bool antithetic, bool controlVariate, Size samples, Real tolerance) {
        const auto process = f.process(0.5, HybridHestonHullWhiteProcess::BSMHullWhite);
        const auto exercise = ext::make_shared<EuropeanExercise>(f.today + Period(5, Years));
        process->hullWhiteProcess()->setForwardMeasureTime(f.dc.yearFraction(f.today, exercise->lastDate()));
        VanillaOption option(ext::make_shared<PlainVanillaPayoff>(Option::Put, 95.0), exercise);

        MakeMCHestonHullWhiteEngine<PseudoRandom> maker(process);
        maker.withSteps(4).withAntitheticVariate(antithetic).withControlVariate(controlVariate).withSeed(42);
        if (samples != Null<Size>())
            maker.withSamples(samples);
        else
            maker.withAbsoluteTolerance(tolerance);
        option.setPricingEngine(maker);

        json inputs = {{"antithetic", antithetic}, {"controlVariate", controlVariate}};
        if (samples != Null<Size>())
            inputs["samples"] = samples;
        else
            inputs["tolerance"] = tolerance;
        const Real npv = option.NPV();
        out.addCase(name, inputs, json{{"npv", npv}, {"errorEstimate", option.errorEstimate()}});
    }
}

int main() {
    ReferenceWriter out("processes/hybrid_heston_hull_white_process", QL_VERSION,
                        "hybrid_heston_hull_white_process_probe");
    const Fixture f;

    emitProcess(out, f, "euler", HybridHestonHullWhiteProcess::Euler);
    emitProcess(out, f, "bsm_hull_white", HybridHestonHullWhiteProcess::BSMHullWhite);

    // Without volatility of volatility the last two entries are 0/0.
    {
        const Matrix m = f.process(0.0, HybridHestonHullWhiteProcess::Euler)->diffusion(1.0, {100.0, 0.04, 0.04});
        json isNaN = json::array();
        for (Size i = 0; i < 3; ++i)
            for (Size j = 0; j < 3; ++j)
                isNaN.push_back(std::isnan(m[i][j]));
        out.addCase("diffusion_without_vol_of_vol", json{{"t", 1.0}}, json{{"isNaN", isNaN}});
    }

    emitEngine(out, f, "engine_plain", false, false, 5000, Null<Real>());
    emitEngine(out, f, "engine_antithetic", true, false, 5000, Null<Real>());
    emitEngine(out, f, "engine_control_variate", true, true, 5000, Null<Real>());
    emitEngine(out, f, "engine_tolerance", true, true, Null<Size>(), 0.05);

    out.write();
    return 0;
}
