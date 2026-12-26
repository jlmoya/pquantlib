// migration-harness/cpp/probes/math/optimization/cmaes_probe.cpp
// Cmaes: the runs of testCMAES (test-suite/optimizers.cpp) and some that reach the other branches, each stopped after
// 3, 10 and 40 generations and at its own end criteria. The best point, its value, the reason to stop and the number of
// evaluations are the reference.

#include <ql/version.hpp>
#include <ql/math/array.hpp>
#include <ql/math/matrix.hpp>
#include <ql/math/optimization/cmaes.hpp>
#include <ql/math/optimization/constraint.hpp>
#include <ql/math/optimization/costfunction.hpp>
#include <ql/math/optimization/endcriteria.hpp>
#include <ql/math/optimization/problem.hpp>
#include <cmath>
#include <functional>
#include <string>
#include <vector>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {

    json toJson(const Array& a) {
        json out = json::array();
        for (Real v : a)
            out.push_back(v);
        return out;
    }

    class Function : public CostFunction {
      public:
        explicit Function(std::function<Real(const Array&)> f) : f_(std::move(f)) {}
        Real value(const Array& x) const override { return f_(x); }
        Array values(const Array& x) const override { return Array(1, value(x)); }

      private:
        std::function<Real(const Array&)> f_;
    };

    Function weighted(Array center, Array weight) {
        return Function([=](const Array& x) {
            Real f = 0.0;
            for (Size i = 0; i < x.size(); ++i)
                f += weight[i] * std::pow(x[i] - center[i], 2);
            return f;
        });
    }

    Function quadraticForm(const Matrix& m) {
        return Function([=](const Array& x) { return DotProduct(x, m * x); });
    }

    Real rosenbrock(const Array& x) {
        Real f = 0.0;
        for (Size i = 0; i + 1 < x.size(); ++i)
            f += 100.0 * std::pow(x[i + 1] - x[i] * x[i], 2) + std::pow(1.0 - x[i], 2);
        return f;
    }

    Real rastrigin(const Array& x) {
        Real fx = 10.0 * x.size();
        for (Real xi : x)
            fx += xi * xi - 10.0 * std::cos(M_TWOPI * xi);
        return fx;
    }

    //! a disc, which has no bounds
    class DiscConstraint : public Constraint {
        class Impl final : public Constraint::Impl {
          public:
            bool test(const Array& x) const override { return DotProduct(x, x) <= 0.01; }
        };

      public:
        DiscConstraint() : Constraint(ext::make_shared<Impl>()) {}
    };

    ReferenceWriter out("math/optimization/cmaes", QL_VERSION, "cmaes_probe");

    void run(const std::string& name,
             const Function& f,
             const Constraint& constraint,
             const Array& x0,
             const Cmaes::Configuration& configuration,
             const EndCriteria& endCriteria) {
        json results = json::array();
        for (const Size generations : {Size(3), Size(10), Size(40), endCriteria.maxIterations()}) {
            const Size stationary = std::min(endCriteria.maxStationaryStateIterations(), generations - 1);
            const EndCriteria e(generations, stationary, endCriteria.rootEpsilon(), endCriteria.functionEpsilon(),
                                endCriteria.gradientNormEpsilon());
            // the second run goes on with the random numbers
            Cmaes optimizer(configuration);
            Constraint c(constraint);
            Function g(f);
            json runs = json::array();
            for (Size i = 0; i < 2; ++i) {
                Problem p(g, c, x0);
                const EndCriteria::Type end = optimizer.minimize(p, e);
                runs.push_back({{"x", toJson(p.currentValue())}, {"f", p.functionValue()}, {"end", int(end)},
                                {"evaluations", p.functionEvaluation()}});
            }
            results.push_back({{"generations", generations}, {"runs", runs}});
        }
        out.addCase(name, json::object(), results);
    }

    void refused(const std::string& name, const std::function<void()>& f) {
        try {
            f();
            out.addCase(name, json::object(), "no error");
        } catch (const std::exception& e) {
            out.addCase(name, json::object(), e.what());
        }
    }

    using Configuration = Cmaes::Configuration;
}

int main() {
    const NoConstraint none;
    const Real null = Null<Real>();

    for (Size n : {Size(2), Size(10)}) {
        Array center(n), weight(n);
        for (Size i = 0; i < n; ++i) {
            center[i] = 1.0 + 0.5 * i;
            weight[i] = std::pow(10.0, 2.0 * i / Real(n));
        }
        run("convex " + std::to_string(n), weighted(center, weight), none, Array(n, 0.0),
            Configuration().withSigma(1.0).withSeed(42), EndCriteria(5000, 100, 1e-14, 1e-14, null));
    }
    for (Size n : {Size(2), Size(10)}) {
        Configuration c = Configuration().withSigma(0.5).withSeed(123);
        if (n >= 10)
            c.withPopulationSize(20);
        run("rosenbrock " + std::to_string(n), Function(rosenbrock), none, Array(n, 0.0), c,
            EndCriteria(20000, 300, 1e-14, 1e-14, null));
    }
    run("rastrigin", Function(rastrigin), BoundaryConstraint(-5.12, 5.12), Array(5, 3.0),
        Configuration().withSigma(4.0).withPopulationSize(150).withSeed(1), EndCriteria(2000, 200, 1e-12, 1e-12, null));

    {
        Matrix A(2, 2, 0.0);
        A[0][0] = 1.0;
        A[1][1] = 30.0;
        Matrix Q(2, 2, 0.0);
        Q[0][0] = std::cos(0.7);
        Q[0][1] = -std::sin(0.7);
        Q[1][0] = std::sin(0.7);
        Q[1][1] = std::cos(0.7);
        const Array x0{2.0, 2.0};
        const EndCriteria e(5000, 100, 1e-14, 1e-14, null);
        const Configuration c = Configuration().withSigma(1.0).withSeed(99);
        run("quadratic form", quadraticForm(A), none, x0, c, e);
        run("rotated quadratic form", quadraticForm(transpose(Q) * A * Q), none, transpose(Q) * x0, c, e);
    }
    run("determinism", weighted(Array{1.0, -2.0, 0.5}, Array{1.0, 3.0, 7.0}), none, Array(3, 0.0),
        Configuration().withSigma(1.0).withSeed(2024), EndCriteria(500, 50, 1e-12, 1e-12, null));
    run("box", weighted(Array{3.0, -2.0}, Array{1.0, 1.0}), BoundaryConstraint(0.0, 1.0), Array(2, 0.5),
        Configuration().withSigma(0.3).withSeed(5), EndCriteria(3000, 100, 1e-14, 1e-14, null));
    {
        Array weight(6);
        for (Size i = 0; i < 6; ++i)
            weight[i] = std::pow(10.0, 12.0 * i / Real(5));
        run("ill-conditioned", weighted(Array(6, 0.0), weight), none, Array(6, 1.0),
            Configuration().withSigma(1.0).withSeed(11), EndCriteria(5000, 200, 1e-16, 1e-16, null));
    }
    {
        Array weight(5, 1.0);
        weight[4] = 0.0;
        run("rank-deficient", weighted(Array(5, 0.0), weight), none, Array(5, 1.0),
            Configuration().withSigma(0.5).withSeed(13), EndCriteria(5000, 200, 1e-16, 1e-16, null));
    }
    {
        const Size n = 4;
        Matrix Q(n, n, 0.0);
        for (Size i = 0; i < n; ++i)
            Q[i][i] = 1.0;
        const Size p[4] = {0, 1, 2, 0};
        const Size q[4] = {1, 2, 3, 3};
        const Real angle[4] = {0.7, 1.1, 0.4, 0.9};
        for (Size k = 0; k < 4; ++k) {
            Matrix G(n, n, 0.0);
            for (Size i = 0; i < n; ++i)
                G[i][i] = 1.0;
            G[p[k]][p[k]] = std::cos(angle[k]);
            G[p[k]][q[k]] = -std::sin(angle[k]);
            G[q[k]][p[k]] = std::sin(angle[k]);
            G[q[k]][q[k]] = std::cos(angle[k]);
            Q = G * Q;
        }
        Matrix D(n, n, 0.0);
        for (Size i = 0; i < n; ++i)
            D[i][i] = std::pow(1e12, Real(i) / Real(n - 1));
        run("rotated ill-conditioned", quadraticForm(transpose(Q) * D * Q), none, Array(n, 1.0),
            Configuration().withSigma(0.5).withSeed(17), EndCriteria(3000, 500, 1e-18, 1e-18, null));
    }

    // Branches that testCMAES does not reach: one dimension, the smallest populations, a start far away (hSigma = 0), a
    // start and bounds of the configuration, a constraint that is no box, a search that ends because it is too small.
    const EndCriteria few(200, 30, 1e-12, 1e-12, null);
    run("one dimension", weighted(Array(1, 2.0), Array(1, 3.0)), none, Array(1, 0.0),
        Configuration().withSigma(1.0).withSeed(3), few);
    for (Size lambda : {2, 3, 7})
        run("population " + std::to_string(lambda), weighted(Array{1.0, -1.0}, Array{1.0, 2.0}), none, Array(2, 0.0),
            Configuration().withPopulationSize(lambda).withSeed(4), few);
    run("far start", weighted(Array{0.0, 0.0, 0.0}, Array{1.0, 2.0, 3.0}), none, Array(3, 1000.0),
        Configuration().withSigma(0.1).withSeed(6), few);
    run("bounds of the configuration", weighted(Array{3.0, -2.0}, Array{1.0, 4.0}), BoundaryConstraint(-10.0, 10.0),
        Array(2, 0.0),
        Configuration().withSigma(2.0).withSeed(7).withBounds(Array{0.0, -1.0}, Array{2.0, 1.0})
            .withInitialMean(Array{1.0, 0.5}), few);
    run("disc", weighted(Array{1.0, 0.0}, Array{1.0, 1.0}), DiscConstraint(), Array(2, 0.0),
        Configuration().withSigma(5.0).withSeed(8), few);
    run("collapse", Function([](const Array& x) { return -std::exp(-1e24 * DotProduct(x, x)) + 1e-3 * DotProduct(x, x); }),
        none, Array(2, 0.0), Configuration().withSigma(1e-11).withSeed(9), EndCriteria(3000, 2000, 0.0, 0.0, null));

    const auto minimize = [&](const Configuration& c, const Array& x0) {
        Function f(rosenbrock);
        NoConstraint constraint;
        Problem p(f, constraint, x0);
        Cmaes(c).minimize(p, few);
    };
    refused("sigma", [] { Configuration().withSigma(0.0); });
    refused("no dimension", [&] { minimize(Configuration().withSeed(1).withPopulationSize(1), Array()); });
    refused("population", [&] {
        minimize(Configuration().withSeed(1).withPopulationSize(1).withInitialMean(Array(3, 0.0)), Array(2, 0.0));
    });
    refused("initial mean", [&] {
        minimize(Configuration().withSeed(1).withInitialMean(Array(3, 0.0)).withBounds(Array(1, 0.0), Array(1, 1.0)),
                 Array(2, 0.0));
    });
    refused("lower bound", [&] { minimize(Configuration().withSeed(1).withBounds(Array(1, 0.0), Array(2, 1.0)), Array(2, 0.0)); });
    refused("upper bound", [&] { minimize(Configuration().withSeed(1).withBounds(Array(), Array(1, 1.0)), Array(2, 0.0)); });

    const Configuration standard;
    out.addCase("configuration", json::object(),
                {{"populationSize", standard.populationSize}, {"sigma", standard.sigma}, {"seed", standard.seed},
                 {"sizes", {standard.lowerBound.size(), standard.upperBound.size(), standard.initialMean.size()}}});
    out.write();
    return 0;
}
