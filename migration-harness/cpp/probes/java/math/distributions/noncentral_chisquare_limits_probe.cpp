// migration-harness/cpp/probes/java/math/distributions/noncentral_chisquare_limits_probe.cpp
// The cumulative non-central chi-square distribution where its terms underflow, where they take many steps, and at the last step.

#include "../../common.hpp"
#include <ql/math/distributions/chisquaredistribution.hpp>
#include <ql/version.hpp>
#include <sstream>

using namespace QuantLib;
using jqml_harness::json;

int main() {
    jqml_harness::ReferenceWriter out("math/distributions/noncentral/chisquare/limits", QL_VERSION,
                                      "noncentral_chisquare_limits_probe");
    const std::vector<std::vector<Real>> cases{
        {6.0, 1.0, 5.0},          {6.0, 1.0, 20004.0},     {6.0, 1.0, 20006.0},      {6.0, 1.0, 20008.0},
        {6.0, 1.0, 20010.0},      {6.0, 1.0, 50000.0},     {1000.0, 1000.0, 2050.0}, {1000.0, 1400.0, 2300.0},
        {10000.0, 1.0, 10100.0},  {10000.0, 1.0, 16000.0}, {10000.0, 1e4, 20000.0},  {10000.0, 9000.0, 12000.0},
        {10000.0, 1e4, 100000.0}, {3.0, 1500.0, 1500.0},   {1e-3, 0.5, 1e-300},      {500.0, 1.0, 1e-3}};
    for (const auto& c : cases) {
        json expected;
        try {
            expected = NonCentralCumulativeChiSquareDistribution(c[0], c[1])(c[2]);
        } catch (const std::exception& e) {
            expected = e.what();
        }
        std::ostringstream name;
        name << "df " << c[0] << ", ncp " << c[1] << ", x " << c[2];
        out.addCase(name.str(), {{"df", c[0]}, {"ncp", c[1]}, {"x", c[2]}}, expected);
    }
    out.write();
    return 0;
}
