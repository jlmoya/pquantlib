// Reference values for ExpSinhIntegral: value, error estimate and number of evaluations. The number of evaluations
// shows that both sides use the same nodes and stop at the same level.

#include <ql/math/integrals/expsinhintegral.hpp>
#include <ql/version.hpp>
#include <cmath>
#include <functional>
#include <limits>
#include "common.hpp"

using namespace QuantLib;
using jqml_harness::ReferenceWriter;
using json = nlohmann::json;

int main() {
    ReferenceWriter out("math/integrals/exp_sinh_integral", QL_VERSION, "exp_sinh_integral_probe");
    const Real inf = std::numeric_limits<Real>::max();
    const Real rootEps = std::sqrt(std::numeric_limits<Real>::epsilon());

    const std::vector<std::pair<std::string, std::function<Real(Real)>>> functions = {
        {"x_exp", [](Real x) { return x * std::exp(-x); }},
        {"rational", [](Real x) { return 1.0 / ((1.0 + x) * (1.0 + x)); }},
        {"singular", [](Real x) { return std::exp(-x) / std::sqrt(x); }},
        {"oscillating", [](Real x) { return std::cos(3.0 * x) * std::exp(-x); }},
        {"peak", [](Real x) { return std::exp(-(x - 5.0) * (x - 5.0)); }},
        // does not converge, so that every level is used
        {"step", [](Real x) { return x < 1.1 ? 1.0 : 0.0; }},
        {"zero", [](Real) { return 0.0; }}};

    for (const auto& f : functions)
        for (const Real tolerance : {rootEps, 1e-4, 1e-12})
            for (const Size refinements : {4, 9, 11}) {
                const ExpSinhIntegral integral(tolerance, refinements);
                const Real value = integral(f.second, 0.0, inf);
                out.addCase(f.first + "/" + std::to_string(tolerance == rootEps ? 0 : (tolerance == 1e-4 ? 1 : 2)) + "/" +
                                std::to_string(refinements),
                            json{{"function", f.first}, {"tolerance", tolerance}, {"refinements", refinements},
                                 {"a", 0.0}, {"b", inf}},
                            json{{"value", value}, {"error", integral.absoluteError()},
                                 {"evaluations", integral.numberOfEvaluations()}});
            }

    // shifted lower limit, and an interval that is infinite below
    const ExpSinhIntegral integral;
    const std::function<Real(Real)> gauss = [](Real x) { return std::exp(-x * x); };
    for (const auto& i : std::vector<std::pair<Real, Real>>{{1.5, inf}, {-1.5, inf}, {-inf, 0.7}}) {
        const Real value = integral(gauss, i.first, i.second);
        out.addCase("limits/" + std::string(i.first < -2.0 ? "below" : (i.first < 0.0 ? "negative" : "positive")), json{{"function", "gauss"}, {"tolerance", rootEps},
                    {"refinements", 9}, {"a", i.first}, {"b", i.second}},
                    json{{"value", value}, {"error", integral.absoluteError()},
                         {"evaluations", integral.numberOfEvaluations()}});
    }
    out.write();
}
