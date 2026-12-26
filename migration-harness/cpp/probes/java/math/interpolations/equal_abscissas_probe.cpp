// migration-harness/cpp/probes/math/interpolations/equal_abscissas_probe.cpp
// Interpolations between points of which some have the same abscissa. C++ divides by zero and goes on.

#include <ql/version.hpp>
#include <ql/math/interpolations/backwardflatinterpolation.hpp>
#include <ql/math/interpolations/backwardflatlinearinterpolation.hpp>
#include <ql/math/interpolations/bilinearinterpolation.hpp>
#include <ql/math/interpolations/convexmonotoneinterpolation.hpp>
#include <ql/math/interpolations/forwardflatinterpolation.hpp>
#include <ql/math/interpolations/lagrangeinterpolation.hpp>
#include <ql/math/interpolations/linearinterpolation.hpp>
#include <ql/math/interpolations/loginterpolation.hpp>
#include <ql/math/interpolations/mixedinterpolation.hpp>
#include <functional>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

int main() {
    ReferenceWriter out("math/interpolations/equal_abscissas", QL_VERSION, "equal_abscissas_probe");
    struct Data {
        std::string name;
        std::vector<Real> x, y;
    };
    const std::vector<Data> data = {
        {"twice", {0.0, 1.0, 1.0, 2.0, 3.0}, {1.0, 1.5, 1.75, 2.5, 2.0}},
        {"twice the same point", {0.0, 1.0, 1.0, 2.0, 3.0}, {1.0, 1.5, 1.5, 2.5, 2.0}},
        {"three times", {0.0, 1.0, 1.0, 1.0, 3.0}, {1.0, 1.5, 1.75, 2.5, 2.0}},
        {"at the start", {1.0, 1.0, 2.0, 2.5, 3.0}, {1.0, 1.5, 1.75, 2.5, 2.0}},
        {"at the end", {0.0, 1.0, 2.0, 3.0, 3.0}, {1.0, 1.5, 1.75, 2.5, 2.0}},
        {"all", {1.0, 1.0, 1.0}, {1.0, 1.5, 1.75}},
    };
    const std::vector<Real> at = {-0.5, 0.0, 0.4, 1.0, 1.7, 2.0, 2.3, 3.0, 3.6};

    using Build = std::function<Interpolation(const std::vector<Real>&, const std::vector<Real>&)>;
    const std::vector<std::pair<std::string, Build>> kinds = {
        {"Linear", [](const auto& x, const auto& y) { return LinearInterpolation(x.begin(), x.end(), y.begin()); }},
        {"LogLinear", [](const auto& x, const auto& y) { return LogLinearInterpolation(x.begin(), x.end(), y.begin()); }},
        {"BackwardFlat", [](const auto& x, const auto& y) { return BackwardFlatInterpolation(x.begin(), x.end(), y.begin()); }},
        {"ForwardFlat", [](const auto& x, const auto& y) { return ForwardFlatInterpolation(x.begin(), x.end(), y.begin()); }},
        {"Lagrange", [](const auto& x, const auto& y) { return LagrangeInterpolation(x.begin(), x.end(), y.begin()); }},
        {"ConvexMonotone", [](const auto& x, const auto& y) { return ConvexMonotone().interpolate(x.begin(), x.end(), y.begin()); }},
        {"MixedLinearCubic", [](const auto& x, const auto& y) {
             return MixedLinearCubicNaturalSpline(x.begin(), x.end(), y.begin(), 1);
         }}};
    for (const auto& [kind, build] : kinds)
        for (const auto& d : data) {
            json expected = json::array();
            try {
                const Interpolation f = build(d.x, d.y);
                for (Real x : at) {
                    json row = {f(x, true)};
                    if (kind != "Lagrange" && kind != "ConvexMonotone")
                        row.push_back(f.derivative(x, true));
                    if (kind != "Lagrange" && kind != "LogLinear")
                        row.push_back(f.primitive(x, true));
                    expected.push_back(row);
                }
            } catch (const std::exception& e) {
                expected = e.what();
            }
            out.addCase(kind + ", " + d.name, {{"kind", kind}, {"x", d.x}, {"y", d.y}}, expected);
        }

    const std::vector<Real> across = {0.0, 1.0, 1.0, 2.0}, down = {0.0, 0.0, 1.0};
    Matrix z(3, 4);
    for (Size i = 0; i < 3; ++i)
        for (Size j = 0; j < 4; ++j)
            z[i][j] = 1.0 + Real(i * i) + 0.3 * Real(j * j);
    const BilinearInterpolation bilinear(across.begin(), across.end(), down.begin(), down.end(), z);
    const BackwardflatLinearInterpolation flat(across.begin(), across.end(), down.begin(), down.end(), z);
    for (const auto& [name, f] : std::vector<std::pair<std::string, Interpolation2D>>{{"Bilinear", bilinear}, {"BackwardflatLinear", flat}}) {
        json expected = json::array();
        for (Real x : {-1.0, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0})
            for (Real y : {-1.0, 0.0, 0.5, 1.0, 2.0})
                expected.push_back({x, y, f(x, y, true)});
        out.addCase("2D " + name, {{"kind", name}}, expected);
    }
    out.write();
    return 0;
}
