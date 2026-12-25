// migration-harness/cpp/probes/java/math/solvers1d/flat_functions_probe.cpp
// Solvers on functions that are flat at the guess or everywhere but at the root.

#include <ql/version.hpp>
#include <functional>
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
    struct Function {
        int kind;
        Real operator()(Real x) const {
            switch (kind) {
              case 0:
                return x * x - 2.0;
              case 1:
                return x * x * x;
              case 2:
                return x < 0.75 ? -1.0 : 1.0;
              default:
                return x < 0.75 ? -1.0 : (x > 0.75 ? 2.0 : 0.0);
            }
        }
        Real derivative(Real x) const { return kind == 0 ? 2.0 * x : (kind == 1 ? 3.0 * x * x : 0.0); }
        Real secondDerivative(Real x) const { return kind == 0 ? 2.0 : (kind == 1 ? 6.0 * x : 0.0); }
    };

    template <class Solver>
    json solutions() {
        json result = json::array();
        for (int kind = 0; kind < 4; ++kind)
            for (const Real guess : {0.0, 0.5, 0.75, 1.0}) {
                json root;
                Solver solver;
                try {
                    root = solver.solve(Function{kind}, 1.0e-10, guess, -1.0, 3.0);
                } catch (const std::exception& e) {
                    root = std::string(e.what());
                }
                result.push_back({{"kind", kind}, {"guess", guess}, {"root", root}});
                try {
                    root = solver.solve(Function{kind}, 1.0e-10, guess, 0.1);
                } catch (const std::exception& e) {
                    root = std::string(e.what());
                }
                result.push_back({{"kind", kind}, {"guess", guess}, {"step", 0.1}, {"root", root}});
            }
        return result;
    }
}

int main() {
    ReferenceWriter out("java/math/solvers1d/flat/functions", QL_VERSION, "java/math/solvers1d/flat_functions_probe");
    out.addCase("Bisection", json::object(), solutions<Bisection>());
    out.addCase("Brent", json::object(), solutions<Brent>());
    out.addCase("FalsePosition", json::object(), solutions<FalsePosition>());
    out.addCase("FiniteDifferenceNewtonSafe", json::object(), solutions<FiniteDifferenceNewtonSafe>());
    out.addCase("Halley", json::object(), solutions<Halley>());
    out.addCase("Newton", json::object(), solutions<Newton>());
    out.addCase("NewtonSafe", json::object(), solutions<NewtonSafe>());
    out.addCase("Ridder", json::object(), solutions<Ridder>());
    out.addCase("Secant", json::object(), solutions<Secant>());
    out.write();
    return 0;
}
