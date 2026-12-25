// migration-harness/cpp/probes/math/interpolations/cubic_new_variants_probe.cpp
// Harmonic, SplineOM1 and SplineOM2 cubic interpolation, and the logarithmic Harmonic one: coefficients, values and
// derivatives on an increasing grid, one whose slope changes sign and a decreasing positive one.

#include <ql/version.hpp>
#include <ql/math/interpolations/cubicinterpolation.hpp>
#include <ql/math/interpolations/loginterpolation.hpp>
#include <vector>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {
    json evaluate(const Interpolation& f, const std::vector<Real>& at, bool primitive) {
        std::vector<Real> value, derivative, second, integral;
        for (const Real x : at) {
            value.push_back(f(x, true));
            derivative.push_back(f.derivative(x, true));
            second.push_back(f.secondDerivative(x, true));
            if (primitive)
                integral.push_back(f.primitive(x, true));
        }
        json j{{"value", value}, {"derivative", derivative}, {"second_derivative", second}};
        if (primitive)
            j["primitive"] = integral;
        return j;
    }
}

int main() {
    ReferenceWriter out("math/interpolations/cubic_new_variants", QL_VERSION, "cubic_new_variants_probe");

    struct Grid {
        std::string name;
        std::vector<Real> x, y, at;
    };
    const std::vector<Grid> grids = {
        {"increasing", {0.0, 1.0, 2.0, 3.0, 4.0}, {1.0, 1.5, 2.5, 4.0, 6.0}, {0.0, 0.25, 0.5, 1.5, 2.5, 3.5, 4.0}},
        {"sign_changes",
         {0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0},
         {0.5, 0.9, 1.3, 1.2, 1.0, 1.4, 1.7},
         {0.5, 1.5, 2.5, 3.0, 3.5, 4.5, 5.5}},
        {"uneven", {0.0, 0.3, 1.1, 2.0, 4.5}, {1.0, 0.95, 0.90, 0.80, 0.78}, {0.1, 0.25, 0.5, 1.5, 2.5, 3.5}}};
    const std::vector<std::pair<std::string, CubicInterpolation::DerivativeApprox>> schemes = {
        {"Harmonic", CubicInterpolation::Harmonic},
        {"SplineOM1", CubicInterpolation::SplineOM1},
        {"SplineOM2", CubicInterpolation::SplineOM2}};

    for (const auto& g : grids) {
        const json in{{"x", g.x}, {"y", g.y}, {"at", g.at}};
        for (const auto& [name, scheme] : schemes) {
            const CubicInterpolation f(g.x.begin(), g.x.end(), g.y.begin(), scheme, false,
                                       CubicInterpolation::SecondDerivative, 0.0,
                                       CubicInterpolation::SecondDerivative, 0.0);
            json expected = evaluate(f, g.at, true);
            expected["a"] = f.aCoefficients();
            expected["b"] = f.bCoefficients();
            expected["c"] = f.cCoefficients();
            json inputs = in;
            inputs["scheme"] = name;
            out.addCase(name + "/" + g.name, inputs, expected);
        }
        const LogCubicInterpolation f(g.x.begin(), g.x.end(), g.y.begin(), CubicInterpolation::Harmonic, false,
                                      CubicInterpolation::SecondDerivative, 0.0,
                                      CubicInterpolation::SecondDerivative, 0.0);
        json inputs = in;
        inputs["scheme"] = "HarmonicLog";
        out.addCase("HarmonicLog/" + g.name, inputs, evaluate(f, g.at, false));
    }
    out.write();
    return 0;
}
