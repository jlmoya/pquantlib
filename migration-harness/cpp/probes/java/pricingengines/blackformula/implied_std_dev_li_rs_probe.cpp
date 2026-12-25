// migration-harness/cpp/probes/pricingengines/blackformula/implied_std_dev_li_rs_probe.cpp
// blackFormulaImpliedStdDevLiRS over moneyness, volatility, displacement, guess, omega and accuracy.

#include <ql/version.hpp>
#include <ql/pricingengines/blackformula.hpp>
#include <cmath>
#include <string>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {

    ReferenceWriter out("pricingengines/blackformula/implied_std_dev_li_rs", QL_VERSION,
                        "implied_std_dev_li_rs_probe");
    int count = 0;

    void add(Option::Type type, Real strike, Real forward, Real price, Real discount, Real displacement, Real guess,
             Real omega, Real accuracy, Natural maxIterations) {
        json expected;
        try {
            const Real x = blackFormulaImpliedStdDevLiRS(type, strike, forward, price, discount, displacement, guess,
                                                         omega, accuracy, maxIterations);
            expected = std::isnan(x) ? json("NaN") : json(x);
        } catch (const std::exception&) {
            expected = "throws";
        }
        out.addCase(std::to_string(++count),
                    json{{"call", type == Option::Call},
                         {"strike", strike},
                         {"forward", forward},
                         {"price", price},
                         {"discount", discount},
                         {"displacement", displacement},
                         {"guess", guess == Null<Real>() ? json(nullptr) : json(guess)},
                         {"omega", omega},
                         {"accuracy", accuracy},
                         {"max_iterations", maxIterations}},
                    expected);
    }

}

int main() {
    const Real none = Null<Real>();
    for (auto type : {Option::Call, Option::Put}) {
        for (Real stdDev : {0.05, 0.25, 1.2})
            for (Real strike : {70.0, 95.0, 100.0, 104.0, 160.0})
                for (Real displacement : {0.0, 25.0}) {
                    const Real price = blackFormula(type, strike, 100.0, stdDev, 0.9, displacement);
                    // the default accuracy leaves the guess visible in the result
                    add(type, strike, 100.0, price, 0.9, displacement, none, 1.0, 1.0e-6, 100);
                    add(type, strike, 100.0, price, 0.9, displacement, none, 0.5, 1.0e-11, 100);
                    add(type, strike, 100.0, price, 0.9, displacement, 0.4, 1.0, 1.0e-6, 100);
                }
        // rates, with a strike and a forward below zero
        for (Real strike : {-0.012, -0.004, 0.0, 0.01})
            for (Real forward : {-0.004, 0.015}) {
                const Real price = blackFormula(type, strike, forward, 0.35, 1.0, 0.02);
                add(type, strike, forward, price, 1.0, 0.02, none, 1.0, 1.0e-6, 100);
                add(type, strike, forward, price, 1.0, 0.02, none, 1.0, 1.0e-10, 100);
            }
        const Real price = blackFormula(type, 110.0, 100.0, 0.3, 0.95);
        add(type, 110.0, 100.0, price, 0.95, 0.0, none, 1.0, 1.0e-12, 2);  // too few iterations
        add(type, 110.0, 100.0, price, 0.95, 0.0, -0.1, 1.0, 1.0e-6, 100); // refused arguments
        add(type, 110.0, 100.0, price, 0.0, 0.0, none, 1.0, 1.0e-6, 100);
        add(type, 110.0, 100.0, -0.1, 0.95, 0.0, none, 1.0, 1.0e-6, 100);
        add(type, 110.0, 100.0, price, 0.95, -1.0, none, 1.0, 1.0e-6, 100);
        add(type, 110.0, 100.0, price, 0.95, -1.0, 0.3, 1.0, 1.0e-6, 100); // a guess skips that check
        add(type, -5.0, 100.0, price, 0.95, 0.0, none, 1.0, 1.0e-6, 100);
        add(type, 110.0, 100.0, 120.0, 0.95, 0.0, none, 1.0, 1.0e-6, 100); // more than the option can be worth
        add(type, 110.0, 100.0, 0.0, 0.95, 0.0, none, 1.0, 1.0e-6, 100);
        // every argument that has a default left at it
        out.addCase(type == Option::Call ? "defaults/call" : "defaults/put",
                    json{{"call", type == Option::Call}, {"strike", 110.0}, {"forward", 100.0}, {"price", 12.0}},
                    json{{"4", blackFormulaImpliedStdDevLiRS(type, 110.0, 100.0, 12.0)},
                         {"5", blackFormulaImpliedStdDevLiRS(type, 110.0, 100.0, 12.0, 0.95)},
                         {"6", blackFormulaImpliedStdDevLiRS(type, 110.0, 100.0, 12.0, 0.95, 3.0)}});
    }
    out.write();
    return 0;
}
