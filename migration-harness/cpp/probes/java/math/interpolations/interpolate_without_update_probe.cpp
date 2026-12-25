// migration-harness/cpp/probes/math/interpolations/interpolate_without_update_probe.cpp
// Every interpolation factory with an update flag: values before and after update() is called.

#include <ql/version.hpp>
#include <ql/math/interpolations/abcdinterpolation.hpp>
#include <ql/math/interpolations/backwardflatinterpolation.hpp>
#include <ql/math/interpolations/convexmonotoneinterpolation.hpp>
#include <ql/math/interpolations/cubicinterpolation.hpp>
#include <ql/math/interpolations/forwardflatinterpolation.hpp>
#include <ql/math/interpolations/linearinterpolation.hpp>
#include <ql/math/interpolations/loginterpolation.hpp>
#include <ql/math/interpolations/mixedinterpolation.hpp>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

int main() {
    ReferenceWriter out("math/interpolations/interpolate_without_update", QL_VERSION,
                        "interpolate_without_update_probe");
    const std::vector<Real> x{0.5, 1.0, 2.0, 3.0, 4.5, 6.0};
    const std::vector<Real> points{0.7, 1.0, 1.6, 2.9, 4.0, 5.5};
    std::vector<Real> y{0.95, 0.91, 0.80, 0.74, 0.77, 0.60};
    const auto add = [&](const std::string& name, const auto& factory, bool valueBeforeUpdate) {
        auto interpolation = detail::interpolateWithoutUpdate(factory, x.begin(), x.end(), y.begin());
        json before = json::array(), after = json::array();
        if (valueBeforeUpdate) // C++ reads a null pointer or an empty map otherwise
            for (Real p : points)
                before.push_back(interpolation(p));
        interpolation.update();
        for (Real p : points)
            after.push_back(interpolation(p));
        out.addCase(name, json{{"x", x}, {"y", y}, {"points", points}}, json{{"before", before}, {"after", after}});
    };
    add("Linear", Linear(), true);
    add("BackwardFlat", BackwardFlat(), true);
    add("ForwardFlat", ForwardFlat(), true);
    add("Cubic", Cubic(CubicInterpolation::Spline), true);
    add("LogLinear", LogLinear(), true);
    add("LogCubic", LogCubic(CubicInterpolation::Spline, false), true);
    add("MixedLinearCubic/ShareRanges",
        MixedLinearCubic(2, MixedInterpolation::ShareRanges, CubicInterpolation::Spline, false), true);
    add("MixedLinearCubic/SplitRanges",
        MixedLinearCubic(2, MixedInterpolation::SplitRanges, CubicInterpolation::Spline, false), true);
    add("LogMixedLinearCubic",
        LogMixedLinearCubic(2, MixedInterpolation::ShareRanges, CubicInterpolation::Spline, false), true);
    add("ConvexMonotone", ConvexMonotone(), false);
    y = {0.1412, 0.1487, 0.1561, 0.1539, 0.1452, 0.1371}; // volatilities
    add("Abcd", Abcd(-0.06, 0.17, 0.54, 0.17, false, false, false, false), false);
    out.write();
    return 0;
}
