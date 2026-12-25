// migration-harness/cpp/probes/math/distributions/maddock_inverse_normal_probe.cpp
// MaddockInverseCumulativeNormal from the smallest probabilities to those next to one, and what it refuses.

#include <ql/version.hpp>
#include <ql/math/distributions/normaldistribution.hpp>
#include <limits>
#include <string>
#include <vector>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

int main() {
    ReferenceWriter out("math/distributions/maddock_inverse_normal", QL_VERSION, "maddock_inverse_normal_probe");

    std::vector<Real> x{std::numeric_limits<Real>::min(), 1e-300, 1e-250, 1e-200, 1e-150, 1e-141, 1e-140, 1e-100,
                        1e-60, 1e-30, 1e-20, 1e-17, 1e-16, 1e-15, 1e-12, 1e-9, 1e-6, 5e-5, 6.2e-5, 1e-4, 1e-3, 0.02425,
                        0.05, 0.124, 0.125, 0.126, 0.2, 0.249, 0.25, 0.251, 0.3, 0.4, 0.49, 0.4999999, 0.5, 0.5000001,
                        0.51, 0.6, 0.7, 0.749, 0.75, 0.751, 0.8, 0.874, 0.875, 0.876, 0.95, 0.97575, 0.99, 0.999,
                        0.9999, 1.0 - 1e-6, 1.0 - 1e-9, 1.0 - 1e-12, 1.0 - 1e-15, 1.0 - QL_EPSILON,
                        // refused
                        0.0, 1.0, -0.1, 1.1};
    for (int i = 1; i < 100; ++i)
        x.push_back(i / 100.0 + 0.0037);
    int n = 0;
    for (const auto& s : {std::pair<Real, Real>(0.0, 1.0), std::pair<Real, Real>(2.0, 0.3)})
        for (Real p : x) {
            json expected;
            try {
                expected = MaddockInverseCumulativeNormal(s.first, s.second)(p);
            } catch (const std::exception&) {
                expected = "throws";
            }
            out.addCase(std::to_string(++n), json{{"average", s.first}, {"sigma", s.second}, {"x", p}}, expected);
        }
    out.write();
    return 0;
}
