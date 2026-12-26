// The two standard distributions used in GlobalOptimizer that give different streams
// with libc++ and libstdc++. See fireflyalgorithm.cpp and hybridsimulatedannealingfunctors.hpp.
#include <ql/version.hpp>
#include <cstddef>
#include <random>
#include "../common.hpp"

int main() {
    using namespace jqml_harness;
    ReferenceWriter out("java/samples/optimizer/draws", QL_VERSION, "optimizer_draws_probe");
    const unsigned seed = 127;
    std::mt19937 indices(seed), gaussian(seed);
    std::uniform_int_distribution<std::size_t> population(110, 149), coordinate(0, 1);
    std::normal_distribution<double> normal;
    json pairs = json::array(), variates = json::array();
    for (int i = 0; i < 8; ++i) {
        pairs.push_back({population(indices), coordinate(indices)});
        variates.push_back(normal(gaussian));
    }
    out.addCase("FireflyAlgorithm", {{"seed", seed}}, pairs);
    out.addCase("SamplerGaussian", {{"seed", seed}}, variates);
    out.write();
}
