// migration-harness/cpp/probes/math/optimization/nested_optimization_probe.cpp
// nestedOptimizationTest of optimizers.cpp has no check. This records how both optimizations end.

#include <ql/version.hpp>
#include <ql/math/optimization/constraint.hpp>
#include <ql/math/optimization/costfunction.hpp>
#include <ql/math/optimization/endcriteria.hpp>
#include <ql/math/optimization/levenbergmarquardt.hpp>
#include <ql/math/optimization/problem.hpp>
#include <sstream>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {
    json outcome(const Problem& problem, EndCriteria::Type type) {
        std::ostringstream name;
        name << type;
        return json{{"end_criteria", name.str()},
                    {"x", problem.currentValue()[0]},
                    {"function_value", problem.functionValue()},
                    {"function_evaluations", problem.functionEvaluation()},
                    {"gradient_evaluations", problem.gradientEvaluation()}};
    }

    class Polynomial : public CostFunction {
      public:
        Real value(const Array& x) const override {
            Real y = 0;
            for (int i = 0; i <= 2; ++i)
                y += std::pow(x[0], i);
            return y;
        }
        Array values(const Array& x) const override { return Array(1, value(x)); }
    };

    class Nesting : public CostFunction {
      public:
        Real value(const Array&) const override { return 1.0; }
        Array values(const Array&) const override {
            Polynomial polynomial;
            NoConstraint constraint;
            Array initialValues(1, 100.0);
            Problem problem(polynomial, constraint, initialValues);
            LevenbergMarquardt method;
            const auto type = method.minimize(problem, EndCriteria(1000, 100, 1e-5, 1e-5, 1e-5));
            inner.push_back(outcome(problem, type));
            return Array(1, 0);
        }
        mutable json inner = json::array();
    };
}

int main() {
    ReferenceWriter out("math/optimization/nested_optimization", QL_VERSION, "nested_optimization_probe");
    Nesting nesting;
    NoConstraint constraint;
    Array initialValues(1, 0.0);
    Problem problem(nesting, constraint, initialValues);
    LevenbergMarquardt method;
    const auto type = method.minimize(problem, EndCriteria(1000, 100, 1e-5, 1e-5, 1e-5));
    json outer = outcome(problem, type);
    out.addCase("nested", json::object(), json{{"outer", outer}, {"inner", nesting.inner}});
    out.write();
    return 0;
}
