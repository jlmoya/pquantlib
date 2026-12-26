// migration-harness/cpp/probes/java/math/integrals/tanh_sinh_integral_probe.cpp
// Reference values for TanhSinhIntegral over finite, half-infinite and infinite intervals: value, error estimate and number of
// evaluations. The number of evaluations shows that both sides use the same nodes and stop at the same level.

#include <ql/math/integrals/tanhsinhintegral.hpp>
#include <ql/version.hpp>
#include <cmath>
#include <functional>
#include <limits>
#include "common.hpp"

using namespace QuantLib;
using jqml_harness::ReferenceWriter;
using json = nlohmann::json;

namespace {
    json number(Real x) {
        if (std::isnan(x))
            return "nan";
        if (std::isinf(x))
            return x > 0.0 ? "inf" : "-inf";
        return x;
    }

    struct Function {
        std::string name;
        std::function<Real(Real)> f;
    };

    void add(ReferenceWriter& out, const Function& f, Real a, Real b, Real tolerance, Size refinements, Real minComplement) {
        const TanhSinhIntegral integral(tolerance, refinements, minComplement);
        json expected;
        try {
            const Real value = integral(f.f, a, b);
            expected = {{"value", number(value)}, {"error", number(integral.absoluteError())}, {"evaluations", integral.numberOfEvaluations()}};
        } catch (const std::exception& e) {
            expected = {{"message", e.what()}};
        }
        static Size n = 0;
        out.addCase(std::to_string(++n) + " " + f.name,
                    {{"function", f.name}, {"a", a}, {"b", b}, {"tolerance", tolerance}, {"refinements", refinements},
                     {"min_complement", minComplement}},
                    expected);
    }
}

int main() {
    ReferenceWriter out("math/integrals/tanh_sinh_integral", QL_VERSION, "tanh_sinh_integral_probe");
    const Real inf = std::numeric_limits<Real>::max();
    const Real root = std::sqrt(std::numeric_limits<Real>::epsilon());
    const Real least = std::numeric_limits<Real>::min() * 4;

    const std::vector<Function> decaying = {
        {"x_exp", [](Real x) { return x * std::exp(-std::fabs(x)); }},
        {"rational", [](Real x) { return 1.0 / (1.0 + x * x); }},
        {"oscillating", [](Real x) { return std::cos(3.0 * x) * std::exp(-0.5 * x * x); }},
        {"peak", [](Real x) { return std::exp(-(x - 5.0) * (x - 5.0)); }},
        // does not converge fast, so that computed levels are used
        {"step", [](Real x) { return x > -1.0 && x < 1.1 ? 1.0 : 0.0; }},
        {"zero", [](Real) { return 0.0; }}};
    for (const Function& f : decaying)
        for (const auto& i : std::vector<std::pair<Real, Real>>{{0.0, inf}, {-1.5, inf}, {-inf, 0.7}, {-inf, inf}, {0.0, 1.0}, {-2.0, 5.0}, {3.0, -0.25}})
            for (const Real tolerance : {root, 1e-4, 1e-12})
                add(out, f, i.first, i.second, tolerance, tolerance == 1e-4 ? 9 : 15, least);
    const std::vector<Function> singular = {
        {"inverse_root", [](Real x) { return 1.0 / std::sqrt(x); }},
        {"logarithm", [](Real x) { return std::log(x); }},
        {"root_of_circle", [](Real x) { return std::sqrt(1.0 - x * x); }},
        {"inverse_root_of_circle", [](Real x) { return 1.0 / std::sqrt(1.0 - x * x); }},
        {"inverse", [](Real x) { return 1.0 / x; }},
        {"undefined", [](Real) { return std::numeric_limits<Real>::quiet_NaN(); }},
        {"undefined_in_the_middle", [](Real x) { return std::fabs(x - 0.3) < 0.01 ? std::numeric_limits<Real>::quiet_NaN() : 1.0; }},
        {"undefined_on_the_left", [](Real x) { return x < 0.001 ? std::numeric_limits<Real>::quiet_NaN() : x; }}};
    for (const Function& f : singular)
        for (const Real tolerance : {root, 1e-12})
            for (const Real minComplement : {least, 1e-6})
                add(out, f, 0.0, 1.0, tolerance, 15, minComplement);
    for (const Size refinements : {1, 4, 7, 8, 10})
        add(out, decaying[4], 0.0, 3.0, 1e-12, refinements, least);
    add(out, decaying[1], 1.0, 1.0 + 1e-9, root, 15, least);
    add(out, singular[5], 0.0, inf, root, 15, least);
    add(out, singular[5], -inf, inf, root, 15, least);
    add(out, singular[0], 0.0, inf, root, 15, least);
    add(out, decaying[1], 1e6, 1e6 + 1.0, root, 15, least);
    out.write();
}
