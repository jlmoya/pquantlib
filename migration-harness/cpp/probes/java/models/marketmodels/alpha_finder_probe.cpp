// migration-harness/cpp/probes/models/marketmodels/alpha_finder_probe.cpp
//
// The alpha of AlphaFinder and the volatilities that go with it, for targets on every path of the algorithm.

#include <ql/version.hpp>
#include "../../common.hpp"

#include <ql/models/marketmodels/models/alphafinder.hpp>
#include <ql/models/marketmodels/models/alphaformconcrete.hpp>

#include <string>
#include <vector>

using namespace jqml_harness;
using namespace QuantLib;

int main() {
    ReferenceWriter out("models/marketmodels/alpha_finder", QL_VERSION, "alpha_finder_probe");

    const std::vector<Time> times = {0.5, 1.0, 1.5, 2.0};
    const std::vector<Volatility> rateOne = {0.20, 0.21, 0.19};
    const std::vector<Volatility> usual = {0.18, 0.16, 0.17, 0.15};
    // Zero volatilities make the turning point of the quadratic not a number.
    const std::vector<Volatility> none(4, 0.0);
    const std::vector<Real> correlations = {0.9, 0.85, 0.95};

    int k = 0;
    for (bool homogeneous : {false, true}) {
        for (bool hyperbolic : {true, false}) {
            for (Integer step : {0, 2}) {
                for (Real target : {0.001, 0.005, 0.015, 0.0236, 0.0245, 0.026, 0.03, 0.06, 0.12, 0.3, 0.05}) {
                    const std::vector<Volatility>& rateTwo = target == 0.05 ? none : usual;
                    // Without volatilities the bisection of solve() never ends.
                    if (!homogeneous && target == 0.05)
                        continue;
                    ext::shared_ptr<AlphaForm> form;
                    if (hyperbolic)
                        form = ext::make_shared<AlphaFormLinearHyperbolic>(times, 0.0);
                    else
                        form = ext::make_shared<AlphaFormInverseLinear>(times, 0.0);
                    AlphaFinder finder(form);
                    Real alpha = -1.0, a = -1.0, b = -1.0;
                    std::vector<Volatility> vols(4, -1.0);
                    const auto solve = homogeneous ? &AlphaFinder::solveWithMaxHomogeneity : &AlphaFinder::solve;
                    const bool found = (finder.*solve)(0.5, step, rateOne, rateTwo, correlations, 1.0, 1.0, target,
                                                       1e-10, 10.0, -0.4, 100, alpha, a, b, vols);
                    out.addCase("case_" + std::to_string(k++),
                                json{{"homogeneous", homogeneous}, {"hyperbolic", hyperbolic}, {"step", step},
                                     {"target", target}, {"rateTwo", rateTwo}},
                                json{{"found", found}, {"alpha", alpha}, {"a", a}, {"b", b}, {"vols", vols}});
                }
            }
        }
    }
    out.write();
    return 0;
}
