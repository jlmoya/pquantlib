// migration-harness/cpp/probes/java/pricingengines/mc_simulation_probe.cpp
// McSimulation: how many samples each way of asking takes, and what it refuses. The engine is MCEuropeanEngine,
// also with a control variate that lacks a part.

#include <ql/exercise.hpp>
#include <ql/instruments/europeanoption.hpp>
#include <ql/pricingengines/vanilla/mceuropeanengine.hpp>
#include <ql/processes/blackscholesprocess.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/volatility/equityfx/blackconstantvol.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/nullcalendar.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <ql/version.hpp>
#include <cmath>
#include <functional>
#include "../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {
    const Date today(16, September, 2015);
    const Size noSize = Null<Size>();
    const Real noReal = Null<Real>();
    typedef MCEuropeanEngine<PseudoRandom> Engine;

    ext::shared_ptr<GeneralizedBlackScholesProcess> process() {
        return ext::make_shared<BlackScholesMertonProcess>(
            makeQuoteHandle(100.0), Handle<YieldTermStructure>(ext::make_shared<FlatForward>(today, 0.01, Actual365Fixed())),
            Handle<YieldTermStructure>(ext::make_shared<FlatForward>(today, 0.03, Actual365Fixed())),
            Handle<BlackVolTermStructure>(ext::make_shared<BlackConstantVol>(today, NullCalendar(), 0.2, Actual365Fixed())));
    }

    // the control variate of MCVanillaEngine needs the engine of a control
    class WithControl : public MCEuropeanEngine<PseudoRandom> {
      public:
        WithControl() : MCEuropeanEngine<PseudoRandom>(process(), 1, noSize, false, false, 10, noReal, noSize, 42) {
            controlVariate_ = true;
        }
    };

    // a price for the control, but not how to price its paths
    class WithValue : public WithControl {
      protected:
        Real controlVariateValue() const override { return 5.0; }
    };

    // no price for the control
    class WithoutValue : public WithControl {
      protected:
        Real controlVariateValue() const override { return Null<Real>(); }
    };

    json state(const Engine& engine) {
        const Size samples = engine.sampleAccumulator().samples();
        json r = {{"samples", samples}};
        if (samples > 0)
            r["mean"] = engine.sampleAccumulator().mean();
        if (samples > 1)
            r["error"] = engine.errorEstimate();
        return r;
    }

    json attempt(const std::function<void()>& f) {
        try {
            f();
        } catch (const std::exception& e) {
            return e.what();
        }
        return nullptr;
    }

    json priced(const ext::shared_ptr<Engine>& engine) {
        EuropeanOption option(ext::make_shared<PlainVanillaPayoff>(Option::Call, 105.0),
                              ext::make_shared<EuropeanExercise>(today + 365));
        option.setPricingEngine(engine);
        json r;
        try {
            r["value"] = option.NPV();
            r["error estimate"] = option.errorEstimate();
        } catch (const std::exception& e) {
            r = json{{"message", e.what()}};
        }
        return r;
    }
}

int main() {
    Settings::instance().evaluationDate() = today;
    ReferenceWriter out("java/pricingengines/mc/simulation", QL_VERSION, "mc_simulation_probe");

    struct Limits {
        std::string name;
        Size samples;
        Real tolerance;
        Size maximum;
        bool antithetic;
    };
    const Real infinity = std::numeric_limits<Real>::infinity();
    const std::vector<Limits> limits = {
        {"nothing", noSize, noReal, noSize, false},
        {"only a maximum", noSize, noReal, 2000, false},
        {"no samples", 0, noReal, noSize, false},
        {"one sample", 1, noReal, noSize, false},
        {"two samples", 2, noReal, noSize, false},
        {"samples above the maximum", 1500, noReal, 1000, false},
        {"tolerance", noSize, 0.2, noSize, false},
        {"tolerance, antithetic", noSize, 0.2, noSize, true},
        {"tolerance before samples", 50, 0.3, noSize, false},
        {"wide tolerance", noSize, 5.0, noSize, false},
        {"wide tolerance, small maximum", noSize, 5.0, 10, false},
        {"tolerance, enough", noSize, 0.2, 5000, false},
        {"tolerance, maximum below the first batch", noSize, 0.2, 1000, false},
        {"tolerance, maximum of the first batch", noSize, 0.2, 1023, false},
        {"tolerance, small maximum", noSize, 0.2, 1500, false},
        {"tolerance, no maximum", noSize, 0.2, 0, false},
        {"tolerance 0", noSize, 0.0, 3000, false},
        {"tolerance below 0", noSize, -0.1, 3000, false},
        {"tolerance far below 0", noSize, -100.0, 3000, false},
        {"tiny tolerance", noSize, 1e-200, 3000, false},
        {"infinite tolerance", noSize, infinity, 3000, false},
    };
    for (const auto& l : limits) {
        const auto engine = ext::make_shared<Engine>(process(), 1, noSize, false, l.antithetic, l.samples, l.tolerance,
                                                     l.maximum, 42);
        json r = priced(engine);
        const bool ran = l.samples != noSize || l.tolerance != noReal;
        if (ran)
            r["state"] = state(*engine);
        out.addCase(l.name,
                    {{"kind", "limits"}, {"samples", l.samples == noSize ? json() : json(l.samples)},
                     {"tolerance", l.tolerance == noReal ? json() : l.tolerance == infinity ? json("infinity") : json(l.tolerance)},
                     {"maximum", l.maximum == noSize ? json() : json(l.maximum)}, {"antithetic", l.antithetic}},
                    r);
    }

    // the simulation goes on from where it is
    {
        const auto engine = ext::make_shared<Engine>(process(), 1, noSize, false, false, 100, noReal, noSize, 42);
        priced(engine);
        json steps = json::array({state(*engine)});
        const auto step = [&](const std::function<Real()>& f) {
            Real value = Null<Real>();
            const json message = attempt([&] { value = f(); });
            json r = state(*engine);
            if (message.is_null())
                r["value"] = value;
            else
                r["message"] = message;
            steps.push_back(r);
        };
        step([&] { return engine->valueWithSamples(250); });
        step([&] { return engine->valueWithSamples(250); });
        step([&] { return engine->valueWithSamples(249); });
        step([&] { return engine->value(1.0, 600, 300); });
        step([&] { return engine->value(0.5, 400, 200); });
        step([&] { return engine->value(0.5, 280, 200); });
        step([&] { return engine->value(0.5, 5000, 1); });
        step([&] { return engine->value(0.3); });
        out.addCase("steps", {{"kind", "steps"}}, steps);
    }

    const std::vector<std::pair<std::string, ext::shared_ptr<Engine>>> controls = {
        {"no engine", ext::make_shared<WithControl>()},
        {"no value", ext::make_shared<WithoutValue>()},
        {"no path pricer", ext::make_shared<WithValue>()}};
    for (const auto& [name, engine] : controls)
        out.addCase("control variate, " + name, {{"kind", "control"}, {"control", name}}, priced(engine));
    out.addCase("limits of the numbers", {{"kind", "numbers"}},
                {QL_MIN_INTEGER, QL_MAX_INTEGER, QL_MIN_REAL, QL_MAX_REAL, QL_MIN_POSITIVE_REAL, QL_EPSILON});
    out.write();
    return 0;
}
