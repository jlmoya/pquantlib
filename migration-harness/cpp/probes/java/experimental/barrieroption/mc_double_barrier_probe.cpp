// migration-harness/cpp/probes/java/experimental/barrieroption/mc_double_barrier_probe.cpp
// The Monte Carlo engine for double barriers with either kind of random numbers: values, error estimates, refusals.

#include <ql/version.hpp>
#include <ql/exercise.hpp>
#include <ql/experimental/barrieroption/mcdoublebarrierengine.hpp>
#include <ql/instruments/doublebarrieroption.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/volatility/equityfx/blackconstantvol.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <functional>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {
    json attempt(const std::function<json()>& f) {
        try {
            return f();
        } catch (std::exception& e) {
            return e.what();
        }
    }
}

int main() {
    ReferenceWriter out("experimental/barrieroption/mc_double_barrier", QL_VERSION, "mc_double_barrier_probe");
    const Date today(16, September, 2015);
    Settings::instance().evaluationDate() = today;
    const Actual365Fixed dc;
    const auto flat = [&](Rate r) { return Handle<YieldTermStructure>(ext::make_shared<FlatForward>(today, r, dc)); };
    const auto process = [&](Real spot) {
        return ext::make_shared<GeneralizedBlackScholesProcess>(
            Handle<Quote>(ext::make_shared<SimpleQuote>(spot)), flat(0.02), flat(0.05),
            Handle<BlackVolTermStructure>(ext::make_shared<BlackConstantVol>(today, TARGET(), 0.2, dc)));
    };
    const auto bs = process(100.0);
    typedef std::function<ext::shared_ptr<PricingEngine>()> MakeEngine;
    const auto run = [&](const std::string& name, const MakeEngine& engine, DoubleBarrier::Type type = DoubleBarrier::KnockOut) {
        DoubleBarrierOption option(type, 85.0, 115.0, 3.0, ext::make_shared<PlainVanillaPayoff>(Option::Call, 98.0),
                                   ext::make_shared<EuropeanExercise>(today + 180));
        out.addCase(name, json::object(),
                    {{"value", attempt([&]() -> json { option.setPricingEngine(engine()); return option.NPV(); })},
                     {"error estimate", attempt([&]() -> json { return option.errorEstimate(); })}});
    };
    typedef MakeMCDoubleBarrierEngine<PseudoRandom> Pseudo;
    typedef MakeMCDoubleBarrierEngine<LowDiscrepancy> Low;

    for (auto type : {DoubleBarrier::KnockOut, DoubleBarrier::KnockIn}) {
        const std::string in = type == DoubleBarrier::KnockIn ? ", in" : "";
        run("pseudo" + in, [&] { return Pseudo(bs).withSteps(8).withSamples(255).withSeed(42); }, type);
        run("low discrepancy" + in, [&] { return Low(bs).withSteps(8).withSamples(255).withSeed(42); }, type);
        run("low discrepancy, bridge" + in,
            [&] { return Low(bs).withStepsPerYear(20).withSamples(255).withSeed(42).withBrownianBridge(); }, type);
        run("low discrepancy, antithetic" + in,
            [&] { return Low(bs).withSteps(8).withSamples(255).withAntitheticVariate(); }, type);
    }
    run("one sample", [&] { return Pseudo(bs).withSteps(8).withSamples(1).withSeed(42); });
    run("one sample, low discrepancy", [&] { return Low(bs).withSteps(8).withSamples(1).withSeed(42); });
    run("tolerance", [&] { return Pseudo(bs).withSteps(4).withAbsoluteTolerance(0.05).withSeed(42); });
    run("tolerance, few samples", [&] { return Pseudo(bs).withSteps(4).withAbsoluteTolerance(0.01).withMaxSamples(1500).withSeed(42); });
    run("tolerance, low discrepancy", [&] { return Low(bs).withSteps(4).withAbsoluteTolerance(0.05); });
    run("tolerance and samples", [&] { return Pseudo(bs).withSteps(4).withAbsoluteTolerance(0.05).withSamples(10); });
    run("samples and tolerance", [&] { return Low(bs).withSteps(4).withSamples(10).withAbsoluteTolerance(0.05); });
    run("no samples", [&] { return Low(bs).withSteps(4); });
    run("no steps", [&] { return Low(bs).withSamples(10); });
    run("steps twice", [&] { return Low(bs).withSteps(4).withStepsPerYear(4).withSamples(10); });
    run("zero steps", [&] { return Low(bs).withSteps(0).withSamples(10); });
    run("zero steps per year", [&] { return Low(bs).withStepsPerYear(0).withSamples(10); });
    run("barrier touched", [&] { return Low(process(115.0)).withSteps(4).withSamples(10); });
    run("no underlying", [&] { return Low(process(0.0)).withSteps(4).withSamples(10); });
    run("in and out", [&] { return Low(bs).withSteps(4).withSamples(10); }, DoubleBarrier::KIKO);
    out.write();
    return 0;
}
