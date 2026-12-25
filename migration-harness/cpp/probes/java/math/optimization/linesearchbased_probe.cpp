// migration-harness/cpp/probes/math/optimization/linesearchbased_probe.cpp
// Reference values for LineSearchBasedMethod::minimize through its three
// subclasses (ConjugateGradient, SteepestDescent, BFGS), each with both line
// searches (Armijo, Goldstein).
//
// The evaluation counts are part of the reference: they show that the port
// follows the same path, not only that it ends near the same point.

#include <ql/version.hpp>
#include <ql/math/array.hpp>
#include <ql/math/optimization/armijo.hpp>
#include <ql/math/optimization/bfgs.hpp>
#include <ql/math/optimization/conjugategradient.hpp>
#include <ql/math/optimization/constraint.hpp>
#include <ql/math/optimization/costfunction.hpp>
#include <ql/math/optimization/endcriteria.hpp>
#include <ql/math/optimization/goldstein.hpp>
#include <ql/math/optimization/problem.hpp>
#include <ql/math/optimization/steepestdescent.hpp>
#include <string>
#include <vector>
#include "../../common.hpp"

#pragma STDC FP_CONTRACT OFF

using namespace QuantLib;
using namespace jqml_harness;

namespace {

json toJson(const Array& a) {
    json out = json::array();
    for (Real v : a)
        out.push_back(v);
    return out;
}

// 1 + x + x^2, with the default central-difference gradient
class Parabola : public CostFunction {
  public:
    Real value(const Array& x) const override { return 1.0 + x[0] + x[0] * x[0]; }
    Array values(const Array& x) const override { return Array(1, value(x)); }
};

// sum of w[i]*(x[i]-c[i])^2, analytic gradient
class Quadratic : public CostFunction {
  public:
    Quadratic(Array c, Array w) : c_(std::move(c)), w_(std::move(w)) {}
    Real value(const Array& x) const override {
        Real f = 0.0;
        for (Size i = 0; i < x.size(); ++i) {
            const Real d = x[i] - c_[i];
            f += w_[i] * d * d;
        }
        return f;
    }
    Array values(const Array& x) const override { return Array(1, value(x)); }
    void gradient(Array& g, const Array& x) const override {
        for (Size i = 0; i < x.size(); ++i)
            g[i] = 2.0 * w_[i] * (x[i] - c_[i]);
    }

  private:
    Array c_, w_;
};

// 2-d Rosenbrock, analytic gradient
class Rosenbrock : public CostFunction {
  public:
    Real value(const Array& x) const override {
        const Real a = x[1] - x[0] * x[0], b = 1.0 - x[0];
        return 100.0 * a * a + b * b;
    }
    Array values(const Array& x) const override { return Array(1, value(x)); }
    void gradient(Array& g, const Array& x) const override {
        const Real a = x[1] - x[0] * x[0];
        g[0] = -400.0 * x[0] * a - 2.0 * (1.0 - x[0]);
        g[1] = 200.0 * a;
    }
};

ext::shared_ptr<OptimizationMethod> make(const std::string& method, const std::string& search) {
    ext::shared_ptr<LineSearch> ls;
    if (search == "armijo")
        ls = ext::make_shared<ArmijoLineSearch>();
    else if (search == "goldstein")
        ls = ext::make_shared<GoldsteinLineSearch>();
    // "default" leaves it null, so the base class has to pick one
    if (method == "ConjugateGradient")
        return ext::make_shared<ConjugateGradient>(ls);
    if (method == "SteepestDescent")
        return ext::make_shared<SteepestDescent>(ls);
    return ext::make_shared<BFGS>(ls);
}

json run(OptimizationMethod& om, CostFunction& f, Constraint& c, const Array& x0, const EndCriteria& ec) {
    Problem p(f, c, x0);
    const EndCriteria::Type type = om.minimize(p, ec);
    return json{{"endCriteria", static_cast<int>(type)},
                {"x", toJson(p.currentValue())},
                {"functionValue", p.functionValue()},
                {"gradientNormValue", p.gradientNormValue()},
                {"functionEvaluation", p.functionEvaluation()},
                {"gradientEvaluation", p.gradientEvaluation()}};
}

} // namespace

int main() {
    ReferenceWriter out("math/optimization/linesearchbased", QL_VERSION, "linesearchbased_probe");

    Parabola parabola;
    Quadratic quadratic({1.0, -2.0, 3.0}, {1.0, 4.0, 0.5});
    Rosenbrock rosenbrock;
    NoConstraint none;
    PositiveConstraint positive;
    const EndCriteria full(10000, 100, 1e-8, 1e-8, 1e-8);
    const EndCriteria shortRun(6, 2, 1e-8, 1e-8, 1e-8);

    struct Setup {
        std::string name;
        CostFunction* f;
        Constraint* c;
        Array x0;
        const EndCriteria* ec;
    };
    const std::vector<Setup> setups = {
        {"parabola", &parabola, &none, {-100.0}, &full},
        {"quadratic", &quadratic, &none, {5.0, 5.0, 5.0}, &full},
        // the free minimum has x[1] < 0, so the constraint shortens the steps
        {"quadratic_positive", &quadratic, &positive, {5.0, 5.0, 5.0}, &full},
        {"rosenbrock", &rosenbrock, &none, {-1.2, 1.0}, &full},
        // too few iterations: ends on MaxIterations
        {"rosenbrock_short", &rosenbrock, &none, {-1.2, 1.0}, &shortRun},
    };

    for (const std::string method : {"ConjugateGradient", "SteepestDescent", "BFGS"}) {
        for (const std::string search : {"default", "armijo", "goldstein"}) {
            for (const auto& s : setups) {
                auto om = make(method, search);
                out.addCase(method + "/" + search + "/" + s.name,
                            json{{"method", method}, {"lineSearch", search}, {"problem", s.name},
                                 {"start", toJson(s.x0)}, {"maxIterations", s.ec->maxIterations()},
                                 {"maxStationary", s.ec->maxStationaryStateIterations()}},
                            run(*om, *s.f, *s.c, s.x0, *s.ec));
            }
            // One method object used twice: the line search keeps its last
            // gradient, and BFGS keeps its inverse Hessian.
            auto om = make(method, search);
            const Array first = {5.0, 5.0, 5.0}, second = {-3.0, 4.0, 0.5};
            run(*om, quadratic, none, first, full);
            out.addCase(method + "/" + search + "/quadratic_reused",
                        json{{"method", method}, {"lineSearch", search}, {"problem", "quadratic_reused"},
                             {"firstStart", toJson(first)}, {"start", toJson(second)},
                             {"maxIterations", full.maxIterations()},
                             {"maxStationary", full.maxStationaryStateIterations()}},
                        run(*om, quadratic, none, second, full));
        }
    }

    out.write();
    return 0;
}
