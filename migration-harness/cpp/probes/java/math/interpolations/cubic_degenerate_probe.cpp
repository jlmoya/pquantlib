// migration-harness/cpp/probes/java/math/interpolations/cubic_degenerate_probe.cpp
// Cubic interpolation of data whose formulas divide by zero: flat values, equal slopes, repeated abscissas.
// Some of the schemes then give NaN, and the others numbers.

#include <ql/math/interpolations/cubicinterpolation.hpp>
#include <ql/version.hpp>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

int main() {
    ReferenceWriter out("math/interpolations/cubic_degenerate", QL_VERSION, "cubic_degenerate_probe");
    using C = CubicInterpolation;
    const std::vector<std::pair<std::string, C::DerivativeApprox>> schemes = {
        {"Spline", C::Spline},       {"SplineOM1", C::SplineOM1},           {"SplineOM2", C::SplineOM2},
        {"Parabolic", C::Parabolic}, {"FritschButland", C::FritschButland}, {"Akima", C::Akima},
        {"Kruger", C::Kruger},       {"Harmonic", C::Harmonic}};
    const std::vector<std::pair<std::string, C::BoundaryCondition>> ends = {
        {"SecondDerivative", C::SecondDerivative}, {"NotAKnot", C::NotAKnot}, {"Lagrange", C::Lagrange}};
    struct Data {
        std::string name;
        std::vector<Real> x, y;
    };
    const std::vector<Data> data = {
        {"flat", {0.0, 1.0, 2.0, 3.5, 5.0}, {2.0, 2.0, 2.0, 2.0, 2.0}},
        {"flat at the start", {0.0, 1.0, 2.0, 3.5, 5.0, 6.0}, {2.0, 2.0, 2.0, 2.5, 4.0, 4.5}},
        {"flat at the end", {0.0, 1.0, 2.0, 3.5, 5.0, 6.0}, {1.0, 1.75, 2.0, 2.5, 2.5, 2.5}},
        {"slope of one half", {0.0, 1.0, 2.0, 3.0, 4.0, 5.0}, {0.0, 0.5, 1.0, 1.5, 2.0, 2.5}},
        {"slopes that cancel", {0.0, 1.0, 2.0, 3.0, 4.0, 5.0}, {0.0, 2.0, 1.0, 3.0, 2.0, 4.0}},
        {"repeated abscissa", {0.0, 1.0, 1.0, 2.0, 3.0, 4.0}, {0.0, 0.5, 0.75, 1.5, 1.0, 2.5}},
        {"repeated point", {0.0, 1.0, 2.0, 3.0, 4.0, 4.0}, {0.0, 0.5, 0.75, 1.5, 1.0, 1.0}},
        {"one abscissa three times", {0.0, 1.0, 1.0, 1.0, 3.0, 4.0}, {0.0, 0.5, 0.75, 1.5, 1.0, 2.5}},
    };
    for (const auto& d : data)
        for (const auto& [name, scheme] : schemes)
            for (const auto& [end, condition] : ends) {
                if (scheme != C::Spline && condition != C::SecondDerivative)
                    continue;
                for (bool monotonic : {false, true}) {
                    const json inputs = {{"x", d.x}, {"y", d.y}, {"scheme", name}, {"end", end}, {"monotonic", monotonic}};
                    json expected;
                    try {
                        const C f(d.x.begin(), d.x.end(), d.y.begin(), scheme, monotonic, condition, 0.0, condition, 0.0);
                        json values = json::array();
                        for (Real x : {0.0, 0.4, 1.0, 1.7, 2.3, 3.6, 4.0})
                            values.push_back({x, f(x), f.derivative(x), f.secondDerivative(x), f.primitive(x)});
                        expected = {{"values", values},
                                    {"a", f.aCoefficients()},
                                    {"b", f.bCoefficients()},
                                    {"c", f.cCoefficients()},
                                    {"adjusted", f.monotonicityAdjustments()}};
                    } catch (const std::exception& e) {
                        expected = e.what();
                    }
                    out.addCase(d.name + ", " + name + ", " + end + (monotonic ? ", monotonic" : ""), inputs, expected);
                }
            }
    out.write();
    return 0;
}
