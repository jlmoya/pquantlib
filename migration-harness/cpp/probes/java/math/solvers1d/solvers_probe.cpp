// migration-harness/cpp/probes/math/solvers1d/solvers_probe.cpp
// All 1-D solvers: the root, the number of function evaluations and the argument of the last one.

#include <ql/version.hpp>
#include <ql/math/solvers1d/bisection.hpp>
#include <ql/math/solvers1d/brent.hpp>
#include <ql/math/solvers1d/falseposition.hpp>
#include <ql/math/solvers1d/finitedifferencenewtonsafe.hpp>
#include <ql/math/solvers1d/halley.hpp>
#include <ql/math/solvers1d/newton.hpp>
#include <ql/math/solvers1d/newtonsafe.hpp>
#include <ql/math/solvers1d/ridder.hpp>
#include <ql/math/solvers1d/secant.hpp>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {

    // scale * (x - root) * (x + other), which counts its evaluations
    struct Parabola {
        Real scale, root, other;
        mutable Size evaluations = 0;
        mutable Real last = 0.0;
        Parabola(Real scale, Real root, Real other) : scale(scale), root(root), other(other) {}
        Real operator()(Real x) const {
            ++evaluations;
            last = x;
            return scale * ((x - root) * (x + other));
        }
        Real derivative(Real x) const { return scale * ((x - root) + (x + other)); }
        Real secondDerivative(Real) const { return scale * 2.0; }
    };

    struct Case { std::string name; Real scale, root, other, xMin, xMax, step; Size maxEvaluations; };

    // Below about 8.7e-29 a value counts as zero. "tiny" is below that everywhere in the bracket, "small" only near
    // the root.
    const std::vector<Case> cases = {
        {"rising", 1.0, 1.0, 1.0, 0.0, 2.0, 0.1, 100},
        {"falling", -1.0, 1.0, 1.0, 0.0, 2.0, 0.1, 100},
        {"small", 1.0e-27, 1.0, 1.0, 0.0, 2.0, 0.1, 100},
        {"small_falling", -1.0e-27, 1.0, 1.0, 0.0, 2.0, 0.1, 100},
        {"tiny", 1.0e-30, 1.0, 1.0, 0.0, 2.0, 0.1, 100},
        {"root_at_zero", 1.0, 0.0, 3.0, -1.0, 2.0, 0.1, 100},
        {"few_evaluations", 1.0, 1.0, 1.0, 0.0, 2.0, 0.1, 4}};

    template <class Solver>
    void run(ReferenceWriter& out, const std::string& solverName) {
        for (const Case& c : cases) {
            json results = json::array();
            for (bool bracketed : {true, false})
                for (Real accuracy : {1.0e-4, 1.0e-8})
                    for (Real distance : {-0.5, 0.5}) {
                        const Real guess = c.root + distance;
                        const Parabola f(c.scale, c.root, c.other);
                        Solver solver;
                        solver.setMaxEvaluations(c.maxEvaluations);
                        json r{{"bracketed", bracketed}, {"accuracy", accuracy}, {"guess", guess}, {"error", false}};
                        try {
                            r["root"] = bracketed ? solver.solve(f, accuracy, guess, c.xMin, c.xMax) :
                                                    solver.solve(f, accuracy, guess, c.step);
                        } catch (const std::exception&) {
                            r["error"] = true;
                        }
                        r["evaluations"] = f.evaluations;
                        r["last"] = f.last;
                        results.push_back(r);
                    }
            out.addCase(solverName + "/" + c.name,
                        json{{"scale", c.scale}, {"root", c.root}, {"other", c.other}, {"x_min", c.xMin},
                             {"x_max", c.xMax}, {"step", c.step}, {"max_evaluations", c.maxEvaluations}},
                        json{{"results", results}});
        }
    }

}

int main() {
    ReferenceWriter out("math/solvers1d/solvers", QL_VERSION, "solvers_probe");
    run<Bisection>(out, "Bisection");
    run<Brent>(out, "Brent");
    run<FalsePosition>(out, "FalsePosition");
    run<FiniteDifferenceNewtonSafe>(out, "FiniteDifferenceNewtonSafe");
    run<Halley>(out, "Halley");
    run<Newton>(out, "Newton");
    run<NewtonSafe>(out, "NewtonSafe");
    run<Ridder>(out, "Ridder");
    run<Secant>(out, "Secant");
    out.write();
    return 0;
}
