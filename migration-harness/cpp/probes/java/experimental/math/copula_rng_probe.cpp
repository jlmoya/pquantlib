// migration-harness/cpp/probes/java/experimental/math/copula_rng_probe.cpp
// The first draws of the copula random-number generators, at the ends of the range of theta too. NaN is written as text.

#include <ql/version.hpp>
#include <ql/experimental/math/claytoncopularng.hpp>
#include <ql/experimental/math/farliegumbelmorgensterncopularng.hpp>
#include <ql/experimental/math/frankcopularng.hpp>
#include <ql/math/randomnumbers/mt19937uniformrng.hpp>
#include <cmath>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {
    json number(Real x) {
        if (std::isnan(x))
            return "nan";
        if (std::isinf(x))
            return x > 0.0 ? "inf" : "-inf";
        return x;
    }

    template <class Generator>
    void draws(ReferenceWriter& out, const std::string& name, const std::vector<Real>& thetas) {
        json rows = json::array();
        for (const Real theta : thetas) {
            json values = json::array();
            try {
                const Generator generator(MersenneTwisterUniformRng(42), theta);
                for (Size i = 0; i < 12; ++i) {
                    const auto sample = generator.next();
                    values.push_back({number(sample.value[0]), number(sample.value[1]), sample.weight});
                }
            } catch (const Error& e) {
                values = std::string("error: ") + e.what();
            }
            rows.push_back({theta, values});
        }
        out.addCase(name, {{"seed", 42}}, rows);
    }
}

int main() {
    ReferenceWriter out("java/experimental/math/copula_rng", QL_VERSION, "copula_rng_probe");
    draws<FarlieGumbelMorgensternCopulaRng<MersenneTwisterUniformRng>>(out, "farlie gumbel morgenstern",
                                                                      {-1.0, -0.5, 0.0, 1.0e-9, 0.5, 1.0, 1.1, -1.5});
    draws<ClaytonCopulaRng<MersenneTwisterUniformRng>>(out, "clayton", {-1.0, -0.5, 0.0, 0.5, 2.0, 5.0, 400.0, -1.5});
    draws<FrankCopulaRng<MersenneTwisterUniformRng>>(out, "frank", {-800.0, -5.0, -1.0, 0.0, 1.0, 5.0, 40.0, 800.0});
    out.write();
    return 0;
}
