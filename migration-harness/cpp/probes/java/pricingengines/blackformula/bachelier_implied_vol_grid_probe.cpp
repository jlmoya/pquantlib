// migration-harness/cpp/probes/pricingengines/blackformula/bachelier_implied_vol_grid_probe.cpp
// Both Bachelier implied volatilities, Jaeckel's and Choi's, from the money to far outside it.

#include <ql/version.hpp>
#include <ql/pricingengines/blackformula.hpp>
#include <cmath>
#include <functional>
#include <string>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {

    ReferenceWriter out("pricingengines/blackformula/bachelier_implied_vol_grid", QL_VERSION,
                        "bachelier_implied_vol_grid_probe");
    int count = 0;

    json value(const std::function<Real()>& f) {
        try {
            const Real x = f();
            return std::isnan(x) ? json("NaN") : std::isinf(x) ? json(x > 0 ? "Infinity" : "-Infinity") : json(x);
        } catch (const std::exception&) {
            return "throws";
        }
    }

    void add(Option::Type type, Real strike, Real forward, Real tte, Real price, Real discount) {
        out.addCase(
            std::to_string(++count),
            json{{"call", type == Option::Call}, {"strike", strike}, {"forward", forward}, {"tte", tte},
                 {"price", price}, {"discount", discount}},
            json{{"exact", value([&] {
                      return bachelierBlackFormulaImpliedVol(type, strike, forward, tte, price, discount);
                  })},
                 {"choi", value([&] {
                      return bachelierBlackFormulaImpliedVolChoi(type, strike, forward, tte, price, discount);
                  })}});
    }

}

int main() {
    for (auto type : {Option::Call, Option::Put}) {
        for (Real forward : {-0.005, 0.03})
            for (Real tte : {0.25, 10.0})
                for (Real d : {-7.0, -6.2, -5.7, -5.0, -3.0, -1.0, -0.1, -1.0e-9, 0.0, 1.0e-9, 0.1, 1.0, 3.0, 5.0, 5.7,
                               6.2, 7.0}) {
                    const Real stdDev = 0.01 * std::sqrt(tte), strike = forward + d * stdDev;
                    add(type, strike, forward, tte, bachelierBlackFormula(type, strike, forward, stdDev, 0.95), 0.95);
                }
        // no time value, less than the exercise value, no price, and a price far above it
        for (Real price : {-0.001, 0.0, 0.005, 0.01, 0.5})
            for (Real strike : {0.02, 0.03, 0.04})
                add(type, strike, 0.03, 1.0, price, 1.0);
        // arguments that make no sense
        for (Real tte : {-1.0, 0.0, 1.0})
            for (Real discount : {-0.9, 0.0, 0.9})
                for (Real strike : {0.02, 0.03, 0.04})
                    add(type, strike, 0.03, tte, 0.02, discount);
    }
    out.write();
    return 0;
}
