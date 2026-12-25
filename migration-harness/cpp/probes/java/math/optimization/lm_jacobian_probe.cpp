// migration-harness/cpp/probes/math/optimization/lm_jacobian_probe.cpp
// Levenberg-Marquardt with forward differences (its default), with the cost function's default Jacobian and with an
// analytic one: solution, value, reason to stop and number of evaluations.

#include <ql/version.hpp>
#include <ql/math/matrix.hpp>
#include <ql/math/optimization/constraint.hpp>
#include <ql/math/optimization/levenbergmarquardt.hpp>
#include <ql/math/optimization/problem.hpp>
#include <cmath>
#include <string>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {
    //! residuals and, if asked for, their exact derivatives; counts the calls it gets
    class Residuals : public CostFunction {
      public:
        Residuals(std::string f, bool analytic) : f_(std::move(f)), analytic_(analytic) {}

        Array values(const Array& x) const override {
            ++valueCalls;
            if (f_ == "rosenbrock")
                return Array{10.0 * (x[1] - x[0] * x[0]), 1.0 - x[0]};
            if (f_ == "powell")
                return Array{x[0] + 10.0 * x[1], std::sqrt(5.0) * (x[2] - x[3]),
                             (x[1] - 2.0 * x[2]) * (x[1] - 2.0 * x[2]),
                             std::sqrt(10.0) * (x[0] - x[3]) * (x[0] - x[3])};
            Array r(8);
            for (Size i = 0; i < r.size(); ++i) {
                const Real t = 0.5 * Real(i + 1);
                if (f_ == "rational")
                    r[i] = x[0] / (1.0 + x[1] * t) - (3.0 / (1.0 + 0.7 * t) + 0.01 * (Real(i % 3) - 1.0));
                else if (f_ == "root")  // not a number when x[1] < 0
                    r[i] = x[0] * t + std::sqrt(x[1]) - (0.3 * t + 0.1 + 0.01 * (Real(i % 3) - 1.0));
                else
                    QL_FAIL("unknown function");
            }
            return r;
        }

        void jacobian(Matrix& jac, const Array& x) const override {
            ++jacobianCalls;
            if (!analytic_) {
                CostFunction::jacobian(jac, x);
                return;
            }
            std::fill(jac.begin(), jac.end(), 0.0);
            if (f_ == "rosenbrock") {
                jac[0][0] = -20.0 * x[0];
                jac[0][1] = 10.0;
                jac[1][0] = -1.0;
            } else if (f_ == "powell") {
                jac[0][0] = 1.0;
                jac[0][1] = 10.0;
                jac[1][2] = std::sqrt(5.0);
                jac[1][3] = -std::sqrt(5.0);
                jac[2][1] = 2.0 * (x[1] - 2.0 * x[2]);
                jac[2][2] = -4.0 * (x[1] - 2.0 * x[2]);
                jac[3][0] = 2.0 * std::sqrt(10.0) * (x[0] - x[3]);
                jac[3][3] = -2.0 * std::sqrt(10.0) * (x[0] - x[3]);
            } else {
                for (Size i = 0; i < jac.rows(); ++i) {
                    const Real t = 0.5 * Real(i + 1);
                    if (f_ == "rational") {
                        jac[i][0] = 1.0 / (1.0 + x[1] * t);
                        jac[i][1] = -x[0] * t / ((1.0 + x[1] * t) * (1.0 + x[1] * t));
                    } else {
                        jac[i][0] = t;
                        jac[i][1] = 0.5 / std::sqrt(x[1]);
                    }
                }
            }
        }

        mutable int valueCalls = 0, jacobianCalls = 0;

      private:
        std::string f_;
        bool analytic_;
    };

    json toJson(const Array& a) { return std::vector<Real>(a.begin(), a.end()); }
}

int main() {
    ReferenceWriter out("math/optimization/lm_jacobian", QL_VERSION, "lm_jacobian_probe");

    struct Start {
        std::string label, f;
        Array x;
    };
    const std::vector<Start> starts = {{"rosenbrock", "rosenbrock", Array{-1.2, 1.0}},
                                       {"powell", "powell", Array{3.0, -1.0, 0.0, 1.0}},
                                       {"rational", "rational", Array{1.0, 0.1}},
                                       {"rational_far", "rational", Array{20.0, 5.0}},
                                       {"root", "root", Array{0.5, 1.0}},
                                       {"root_far", "root", Array{3.0, 0.01}}};

    for (const auto& s : starts) {
        for (const std::string jac : {"none", "default", "analytic"}) {
            for (const bool positive : {false, true}) {
                if (positive && (s.x[0] <= 0.0 || s.x[1] <= 0.0))
                    continue;
                for (const Size maxIterations : {3, 400}) {
                    Residuals f(s.f, jac == "analytic");
                    NoConstraint none;
                    PositiveConstraint pos;
                    Problem problem(f, positive ? static_cast<Constraint&>(pos) : none, s.x);
                    const EndCriteria ec(maxIterations, 2, 1e-10, 1e-10, 1e-10);
                    LevenbergMarquardt lm(1e-8, 1e-10, 1e-10, jac != "none");
                    json expected;
                    try {
                        const EndCriteria::Type type = lm.minimize(problem, ec);
                        expected = json{{"x", toJson(problem.currentValue())},
                                        {"value", problem.functionValue()},
                                        {"type", int(type)},
                                        {"evaluations", problem.functionEvaluation()},
                                        {"value_calls", f.valueCalls},
                                        {"jacobian_calls", f.jacobianCalls}};
                    } catch (const Error& e) {
                        expected = json{{"error", e.what()}};
                    }
                    out.addCase("minimize/" + s.label + "/" + jac + (positive ? "/positive/" : "/free/") +
                                    std::to_string(maxIterations),
                                json{{"function", s.f},
                                     {"start", toJson(s.x)},
                                     {"jacobian", jac},
                                     {"positive", positive},
                                     {"max_iterations", maxIterations}},
                                expected);
                }
            }
        }
        // the Jacobian itself
        for (const bool analytic : {false, true}) {
            const Residuals f(s.f, analytic);
            const Size m = f.values(s.x).size();
            Matrix jac(m, s.x.size());
            const Array v = f.valuesAndJacobian(jac, s.x);
            out.addCase("jacobian/" + s.label + (analytic ? "/analytic" : "/default"),
                        json{{"function", s.f}, {"start", toJson(s.x)}, {"jacobian", analytic ? "analytic" : "default"}},
                        json{{"values", toJson(v)}, {"matrix", std::vector<Real>(jac.begin(), jac.end())}});
        }
    }
    out.write();
    return 0;
}
