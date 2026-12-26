// migration-harness/cpp/probes/java/experimental/math/annealing_functors_probe.cpp
// The points, decisions and temperatures of the functors of HybridSimulatedAnnealing, and complete optimizations.
// The random numbers are those of std::normal_distribution and the like in libc++.

#include <ql/experimental/math/hybridsimulatedannealing.hpp>
#include <ql/experimental/math/hybridsimulatedannealingfunctors.hpp>
#include <ql/math/optimization/constraint.hpp>
#include <ql/math/optimization/costfunction.hpp>
#include <ql/math/optimization/problem.hpp>
#include <ql/version.hpp>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {
    const Array lower = {-1.0, -2.0, 0.0}, upper = {1.5, 0.5, 2.0};
    const std::vector<unsigned long> seeds = {0, 1, 42, 4294967301UL};

    json row(const Array& a) { return json(std::vector<Real>(a.begin(), a.end())); }

    template <class S>
    void sampler(ReferenceWriter& out, const std::string& name, const std::function<S(unsigned long)>& make) {
        for (unsigned long seed : seeds) {
            S s = make(seed);
            Array current = {0.5, -0.75, 1.0}, next(3);
            json points = json::array();
            for (Real t : {0.1, 0.5, 2.0, 0.01, 1.0}) {
                s(next, current, Array{t, 2.0 * t, 0.25 * t});
                points.push_back(row(next));
                current = next;
            }
            out.addCase(name + ", seed " + std::to_string(seed), {{"sampler", name}, {"seed", seed}}, points);
        }
    }

    template <class P>
    void probability(ReferenceWriter& out, const std::string& name) {
        for (unsigned long seed : seeds) {
            P p(seed);
            json decisions = json::array();
            // the third value is so high that the exponential is infinite, and the last temperatures are zero
            for (const auto& [value, t] : std::vector<std::pair<Real, Real>>{
                     {1.5, 1.0}, {1.1, 0.5}, {5000.0, 1.0}, {1.0, 1.0}, {0.5, 1.0}, {1.2, 0.3}, {1.0, 0.0}, {2.0, 0.0}, {1.1, 1.0}})
                decisions.push_back(p(1.0, value, Array{0.5 * t, t}));
            out.addCase(name + ", seed " + std::to_string(seed), {{"probability", name}, {"seed", seed}}, decisions);
        }
    }

    template <class T>
    void temperature(ReferenceWriter& out, const std::string& name, T t) {
        json temperatures = json::array();
        for (Real k : {1.0, 2.0, 10.0, 350.0}) {
            Array current(3, 5.0), next(3);
            t(next, current, Array{k, k + 1.0, 2.0 * k});
            temperatures.push_back(row(next));
        }
        out.addCase(name, {{"temperature", name}}, temperatures);
    }

    class Valley : public CostFunction {
      public:
        Real value(const Array& x) const override {
            Real sum = 0.0;
            for (Size i = 0; i < x.size(); ++i)
                sum += (i + 1.0) * (x[i] - 0.25) * (x[i] - 0.25) + 0.1 * std::sin(9.0 * x[i]);
            return sum;
        }
        Array values(const Array& x) const override { return Array(1, value(x)); }
    };

    class Sphere : public CostFunction {
      public:
        Real value(const Array& x) const override { return DotProduct(x, x); }
        Array values(const Array& x) const override { return x; }
    };

    template <class M>
    void optimization(ReferenceWriter& out, const std::string& name, M method) {
        Valley f;
        NoConstraint none;
        Problem p(f, none, Array{1.0, -1.5, 0.5});
        const auto type = method.minimize(p, EndCriteria(120, 60, 1e-8, 1e-8, 1e-8));
        out.addCase(name, {{"optimization", name}},
                    {{"point", row(p.currentValue())}, {"value", p.functionValue()}, {"type", Integer(type)}});
    }
}

int main() {
    ReferenceWriter out("experimental/math/annealing_functors", QL_VERSION, "annealing_functors_probe");
    for (unsigned long seed : seeds) {
        std::mt19937 engine(seed);
        json numbers = json::array();
        for (int i = 0; i < 5; ++i)
            numbers.push_back(engine());
        out.addCase("std::mt19937, seed " + std::to_string(seed), {{"engine", "std::mt19937"}, {"seed", seed}}, numbers);
    }
    sampler<SamplerLogNormal>(out, "SamplerLogNormal", [](unsigned long s) { return SamplerLogNormal(s); });
    sampler<SamplerGaussian>(out, "SamplerGaussian", [](unsigned long s) { return SamplerGaussian(s); });
    sampler<SamplerRingGaussian>(out, "SamplerRingGaussian",
                                 [](unsigned long s) { return SamplerRingGaussian(lower, upper, s); });
    sampler<SamplerMirrorGaussian>(out, "SamplerMirrorGaussian",
                                   [](unsigned long s) { return SamplerMirrorGaussian(lower, upper, s); });
    sampler<SamplerCauchy>(out, "SamplerCauchy", [](unsigned long s) { return SamplerCauchy(s); });
    sampler<SamplerVeryFastAnnealing>(out, "SamplerVeryFastAnnealing",
                                      [](unsigned long s) { return SamplerVeryFastAnnealing(lower, upper, s); });
    probability<ProbabilityBoltzmann>(out, "ProbabilityBoltzmann");
    probability<ProbabilityBoltzmannDownhill>(out, "ProbabilityBoltzmannDownhill");
    temperature(out, "TemperatureBoltzmann", TemperatureBoltzmann(5.0, 3));
    temperature(out, "TemperatureCauchy", TemperatureCauchy(5.0, 3));
    temperature(out, "TemperatureCauchy1D", TemperatureCauchy1D(5.0, 3));
    temperature(out, "TemperatureExponential", TemperatureExponential(5.0, 3));
    temperature(out, "TemperatureVeryFastAnnealing", TemperatureVeryFastAnnealing(5.0, 0.01, 100.0, 3));

    optimization(out, "GaussianSimulatedAnnealing",
                 GaussianSimulatedAnnealing(SamplerGaussian(3), ProbabilityBoltzmannDownhill(4), TemperatureExponential(2.0, 3),
                                            ReannealingTrivial(), 2.0, 0.01, 50, GaussianSimulatedAnnealing::ResetToBestPoint, 20,
                                            ext::shared_ptr<OptimizationMethod>()));
    optimization(out, "GaussianSimulatedReAnnealing",
                 GaussianSimulatedReAnnealing(SamplerGaussian(3), ProbabilityBoltzmannDownhill(4), TemperatureExponential(2.0, 3),
                                              ReannealingFiniteDifferences(2.0, 3), 2.0, 0.01, 10,
                                              GaussianSimulatedReAnnealing::ResetToOrigin, 25,
                                              ext::shared_ptr<OptimizationMethod>()));
    optimization(out, "VeryFastSimulatedReAnnealing",
                 VeryFastSimulatedReAnnealing(SamplerVeryFastAnnealing(lower, upper, 3), ProbabilityBoltzmannDownhill(4),
                                              TemperatureVeryFastAnnealing(2.0, 0.01, 100.0, 3),
                                              ReannealingFiniteDifferences(2.0, 3, lower, upper), 2.0, 0.01, 10,
                                              VeryFastSimulatedReAnnealing::NoResetScheme, 25,
                                              ext::shared_ptr<OptimizationMethod>()));

    // from T = 5 to 0.01 the exponential schedule takes 122 steps, so the temperature ends this search
    Sphere sphere;
    BoundaryConstraint box(-10.0, 10.0);
    Problem p(sphere, box, Array{3.0, -3.0});
    const auto type = GaussianSimulatedAnnealing(SamplerGaussian(5), ProbabilityBoltzmannDownhill(6), TemperatureExponential(5.0, 2),
                                                 ReannealingTrivial(), 5.0, 0.01, 50, GaussianSimulatedAnnealing::ResetToBestPoint,
                                                 150, ext::shared_ptr<OptimizationMethod>())
                          .minimize(p, EndCriteria(2000, 500, 1e-8, 1e-8, 1e-8));
    out.addCase("SphereUntilCold", {{"optimization", "SphereUntilCold"}},
                {{"type", static_cast<int>(type)},
                 {"point", {p.currentValue()[0], p.currentValue()[1]}},
                 {"value", p.functionValue()},
                 {"evaluations", p.functionEvaluation()}});
    out.write();
    return 0;
}
