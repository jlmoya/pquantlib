// migration-harness/cpp/probes/math/distributions/stochastic_collocation_probe.cpp
// StochasticCollocationInvCDF for a lognormal and an exponential distribution, with and without a tail probability.

#include <ql/version.hpp>
#include <ql/math/distributions/normaldistribution.hpp>
#include <ql/math/randomnumbers/stochasticcollocationinvcdf.hpp>
#include <cmath>
#include <functional>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

int main() {
    ReferenceWriter out("math/distributions/stochastic_collocation", QL_VERSION, "stochastic_collocation_probe");

    const std::vector<std::pair<std::string, std::function<Real(Real)>>> targets = {
        {"lognormal", [](Real u) { return std::exp(0.1 + 0.25 * InverseCumulativeNormal()(u)); }},
        {"exponential", [](Real u) { return -std::log(1.0 - u); }}};
    const std::vector<Real> us = {0.0005, 0.01, 0.2, 0.5, 0.77, 0.95, 0.999};
    const std::vector<Real> xs = {-3.0, -1.5, -0.2, 0.0, 0.7, 2.0, 3.5};

    for (const auto& [name, invCDF] : targets)
        for (const Size order : {5, 10, 20})
            for (const std::string tail : {"none", "max", "min"}) {
                const Real pMax = tail == "max" ? 0.99999 : Null<Real>();
                const Real pMin = tail == "min" ? 0.0001 : Null<Real>();
                const StochasticCollocationInvCDF f(invCDF, order, pMax, pMin);
                std::vector<Real> byProbability, byValue;
                for (const Real u : us)
                    byProbability.push_back(f(u));
                for (const Real x : xs)
                    byValue.push_back(f.value(x));
                out.addCase(name + "/" + std::to_string(order) + "/" + tail,
                            json{{"target", name}, {"order", order}, {"tail", tail}, {"u", us}, {"x", xs}},
                            json{{"by_probability", byProbability}, {"by_value", byValue}});
            }
    out.write();
    return 0;
}
