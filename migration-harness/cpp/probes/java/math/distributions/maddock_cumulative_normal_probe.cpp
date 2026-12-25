// migration-harness/cpp/probes/math/distributions/maddock_cumulative_normal_probe.cpp
// MaddockCumulativeNormal from the far lower tail to one, and what it refuses.

#include <ql/version.hpp>
#include <ql/math/distributions/normaldistribution.hpp>
#include <limits>
#include <string>
#include <vector>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

int main() {
    ReferenceWriter out("math/distributions/maddock_cumulative_normal", QL_VERSION, "maddock_cumulative_normal_probe");

    std::vector<Real> x{-1.0e10, -50.0, -37.0, 0.0, 1.0e-300, -1.0e-10, 1.0e-10, 37.0, 1.0e10};
    for (int i = -185; i <= 45; ++i)
        x.push_back(i / 5.0 + 0.0173);
    int n = 0;
    for (const auto& s : {std::pair<Real, Real>(0.0, 1.0), std::pair<Real, Real>(2.0, 0.3)})
        for (Real v : x)
            out.addCase(std::to_string(++n), json{{"average", s.first}, {"sigma", s.second}, {"x", v}},
                        MaddockCumulativeNormal(s.first, s.second)(v));

    json expected;
    try {
        expected = MaddockCumulativeNormal()(std::numeric_limits<Real>::quiet_NaN());
    } catch (const std::exception&) {
        expected = "throws";
    }
    out.addCase("nan", json{{"average", 0.0}, {"sigma", 1.0}, {"x", "NaN"}}, expected);
    out.write();
    return 0;
}
