// Reference values for MaddockCumulativeNormal and MaddockInverseCumulativeNormal, which are Boost's normal distribution.
// The points cover every branch of Boost's erfc and erfc_inv.

#include <ql/version.hpp>
#include <ql/math/distributions/normaldistribution.hpp>
#include "../../common.hpp"

using namespace QuantLib;
using jqml_harness::ReferenceWriter;
using json = nlohmann::json;

int main() {
    ReferenceWriter out("math/distributions/maddock_normal", QL_VERSION, "maddock_normal_probe");

    std::vector<Real> x = {0.0, 1.0e-12, -1.0e-12, 1.0e-3, -1.0e-3};
    for (int i = 1; i <= 160; ++i) {
        x.push_back(0.25 * i);
        x.push_back(-0.25 * i);
    }
    std::vector<Real> p = {1.0e-300, 1.0e-200, 1.0e-150, 1.0e-100, 1.0e-50, 1.0e-30, 1.0e-20, 1.0e-16, 1.0e-12, 1.0e-8, 1.0e-5};
    for (int i = 1; i < 200; ++i)
        p.push_back(i / 200.0);
    for (Real q : {1.0e-5, 1.0e-8, 1.0e-12, 1.0e-15})
        p.push_back(1.0 - q);

    const std::vector<std::pair<Real, Real>> parameters = {{0.0, 1.0}, {0.3, 2.5}};
    for (const auto& [average, sigma] : parameters) {
        std::vector<Real> cumulative, inverse;
        for (Real v : x)
            cumulative.push_back(MaddockCumulativeNormal(average, sigma)(v));
        for (Real v : p)
            inverse.push_back(MaddockInverseCumulativeNormal(average, sigma)(v));
        out.addCase(average == 0.0 ? "standard" : "shifted",
                    json{{"average", average}, {"sigma", sigma}, {"x", x}, {"p", p}},
                    json{{"cumulative", cumulative}, {"inverse", inverse}});
    }

    out.write();
    return 0;
}
