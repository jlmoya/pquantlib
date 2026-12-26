// migration-harness/cpp/probes/java/experimental/math/isotropic_walk_probe.cpp
// Steps of the isotropic random walk with Levy flights. With compilers that take the sine and the cosine of an angle from one
// call, as Clang does on macOS, some steps differ in the last bit from those with two calls; for the seed here these are
// among the steps after the first ten.

#include <ql/version.hpp>
#include <ql/experimental/math/isotropicrandomwalk.hpp>
#include <ql/experimental/math/levyflightdistribution.hpp>
#include <random>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

int main() {
    ReferenceWriter out("java/experimental/math/isotropic_walk", QL_VERSION, "isotropic_walk_probe");
    const unsigned long seed = 127;
    for (const Size dimension : {1, 2, 5}) {
        std::vector<Size> steps = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
        for (const Size step : {31, 106, 138, 167, 186, 201, 433, 1651, 1654, 2358, 2479, 2922})
            steps.push_back(step);
        IsotropicRandomWalk<LevyFlightDistribution, std::mt19937> walk(std::mt19937(seed), LevyFlightDistribution(0.5, 1.5),
                                                                      dimension, Array(), seed);
        json rows = json::array();
        Size next = 0;
        for (Size step = 0; next < steps.size(); ++step) {
            Array x(dimension);
            walk.nextReal(x.begin());
            if (step == steps[next]) {
                rows.push_back(std::vector<Real>(x.begin(), x.end()));
                ++next;
            }
        }
        out.addCase("dimension " + std::to_string(dimension),
                    {{"seed", seed}, {"xm", 0.5}, {"alpha", 1.5}, {"dimension", dimension}, {"steps", steps}}, rows);
    }
    out.write();
    return 0;
}
