// migration-harness/cpp/probes/java/math/distributions/bivariate_normal_limits_probe.cpp
// The two bivariate normal distributions with correlations of plus and minus one, and at points so close to an axis that
// Drezner's formula arrives at such a correlation. Infinities and NaN are written as text.

#include <ql/version.hpp>
#include <ql/math/distributions/bivariatenormaldistribution.hpp>
#include <cmath>
#include <functional>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {
    json attempt(const std::function<Real()>& f) {
        try {
            const Real x = f();
            if (std::isnan(x))
                return "nan";
            if (std::isinf(x))
                return x > 0.0 ? "inf" : "-inf";
            return x;
        } catch (const std::exception& e) {
            return e.what();
        }
    }
}

int main() {
    ReferenceWriter out("java/math/distributions/bivariate/normal/limits", QL_VERSION, "bivariate_normal_limits_probe");
    const std::vector<Real> points = {-9.0, -1.5, -0.3, -1.0e-17, 0.0, 1.0e-17, 0.3, 1.5, 9.0};
    for (const Real rho : {-1.0, -0.999999999, -0.5, 0.0, 0.5, 0.999999999, 1.0}) {
        json drezner = json::array(), west = json::array();
        for (const Real a : points)
            for (const Real b : points) {
                drezner.push_back({a, b, attempt([&] { return BivariateCumulativeNormalDistributionDr78(rho)(a, b); })});
                west.push_back({a, b, attempt([&] { return BivariateCumulativeNormalDistributionWe04DP(rho)(a, b); })});
            }
        out.addCase("correlation " + json(rho).dump(), {{"rho", rho}}, {{"drezner", drezner}, {"west", west}});
    }
    for (const Real rho : {-1.0000001, 1.0000001})
        out.addCase("correlation " + json(rho).dump(), {{"rho", rho}},
                    {{"drezner", json::array({{0.0, 0.0, attempt([&] { return BivariateCumulativeNormalDistributionDr78(rho)(0.0, 0.0); })}})},
                     {"west", json::array({{0.0, 0.0, attempt([&] { return BivariateCumulativeNormalDistributionWe04DP(rho)(0.0, 0.0); })}})}});
    out.write();
    return 0;
}
