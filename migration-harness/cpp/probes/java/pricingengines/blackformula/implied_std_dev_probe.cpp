// migration-harness/cpp/probes/pricingengines/blackformula/implied_std_dev_probe.cpp
// The implied standard deviations of the Black formula other than LiRS, exact and approximated, and the derivatives
// that Chambers' approximation uses.

#include <ql/version.hpp>
#include <ql/pricingengines/blackformula.hpp>
#include <cmath>
#include <functional>
#include <string>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {

    ReferenceWriter out("pricingengines/blackformula/implied_std_dev", QL_VERSION, "implied_std_dev_probe");
    int count = 0;

    void add(const std::string& function, const json& inputs, const std::function<Real()>& f) {
        json expected;
        try {
            const Real x = f();
            expected = std::isnan(x) ? json("NaN") : std::isinf(x) ? json(x > 0 ? "Infinity" : "-Infinity") : json(x);
        } catch (const std::exception&) {
            expected = "throws";
        }
        out.addCase(function + "/" + std::to_string(++count), inputs, expected);
    }

    void all(Option::Type type, Real strike, Real forward, Real price, Real atmPrice, Real discount,
             Real displacement) {
        const json in{{"call", type == Option::Call}, {"strike", strike},     {"forward", forward},
                      {"price", price},               {"discount", discount}, {"displacement", displacement}};
        add("approximation", in, [&] {
            return blackFormulaImpliedStdDevApproximation(type, strike, forward, price, discount, displacement);
        });
        add("rs", in, [&] {
            return blackFormulaImpliedStdDevApproximationRS(type, strike, forward, price, discount, displacement);
        });
        json chambers = in;
        chambers["atm_price"] = atmPrice;
        add("chambers", chambers, [&] {
            return blackFormulaImpliedStdDevChambers(type, strike, forward, price, atmPrice, discount, displacement);
        });
        for (Real guess : {Real(Null<Real>()), 0.3}) {
            json exact = in;
            exact["guess"] = guess == Null<Real>() ? json(nullptr) : json(guess);
            for (Real accuracy : {1.0e-6, 1.0e-12}) {
                exact["accuracy"] = accuracy;
                exact["max_iterations"] = 100;
                add("exact", exact, [&] {
                    return blackFormulaImpliedStdDev(type, strike, forward, price, discount, displacement, guess,
                                                     accuracy, 100);
                });
            }
        }
    }

}

int main() {
    for (auto type : {Option::Call, Option::Put}) {
        for (Real stdDev : {0.05, 0.25, 1.2})
            for (Real strike : {70.0, 95.0, 100.0, 104.0, 160.0})
                for (Real displacement : {0.0, 25.0})
                    all(type, strike, 100.0, blackFormula(type, strike, 100.0, stdDev, 0.9, displacement),
                        blackFormula(type, 100.0, 100.0, stdDev, 0.9, displacement), 0.9, displacement);
        // rates, with a strike and a forward below zero, and a displaced strike of zero
        for (Real strike : {-0.02, -0.012, -0.004, 0.0, 0.01})
            for (Real forward : {-0.004, 0.015})
                all(type, strike, forward, blackFormula(type, strike, forward, 0.35, 1.0, 0.02),
                    blackFormula(type, forward, forward, 0.35, 1.0, 0.02), 1.0, 0.02);
        // next to the forward, where only an equal strike takes the formula at the money
        const Real near = 100.0 * (1.0 + 4.0 * QL_EPSILON);
        all(type, near, 100.0, blackFormula(type, near, 100.0, 0.25), blackFormula(type, 100.0, 100.0, 0.25), 1.0, 0.0);
        // no value, no value at the money, and less than the exercise value
        for (Real strike : {90.0, 100.0, 110.0}) {
            all(type, strike, 100.0, 0.0, 9.0, 0.95, 0.0);
            all(type, strike, 100.0, std::max(type * (100.0 - strike), 0.0) * 0.95, 0.0, 0.95, 0.0);
            all(type, strike, 100.0, 12.0, 0.0, 0.95, 0.0);
        }
        // refused arguments
        all(type, 110.0, 100.0, -0.1, 9.0, 0.95, 0.0);
        all(type, 110.0, 100.0, 12.0, -9.0, 0.95, 0.0);
        all(type, 110.0, 100.0, 12.0, 9.0, 0.0, 0.0);
        all(type, 110.0, 100.0, 12.0, 9.0, 0.95, -1.0);
        all(type, -5.0, 100.0, 12.0, 9.0, 0.95, 0.0);
        all(type, 110.0, -100.0, 12.0, 9.0, 0.95, 0.0);
        const Real price = blackFormula(type, 110.0, 100.0, 0.3, 0.95);
        for (const auto& c : {std::pair<Real, Natural>(-0.1, 100), std::pair<Real, Natural>(2.0, 3)})
            add("exact",
                json{{"call", type == Option::Call}, {"strike", 110.0}, {"forward", 100.0}, {"price", price},
                     {"discount", 0.95}, {"displacement", 0.0}, {"guess", c.first}, {"accuracy", 1.0e-12},
                     {"max_iterations", c.second}},
                [&] {
                    return blackFormulaImpliedStdDev(type, 110.0, 100.0, price, 0.95, 0.0, c.first, 1.0e-12, c.second);
                });
    }

    for (const auto& c : {std::pair<Real, Real>(100.0, 0.0), std::pair<Real, Real>(-0.004, 0.02),
                          std::pair<Real, Real>(-0.03, 0.02)})
        for (Real strike : {0.8 * c.first, c.first, 1.3 * c.first, -c.second})
            for (Real stdDev : {-0.1, 0.0, 0.05, 0.9})
                for (Real discount : {0.0, 0.9}) {
                    const json in{{"strike", strike}, {"forward", c.first}, {"std_dev", stdDev},
                                  {"discount", discount}, {"displacement", c.second}};
                    add("derivative", in, [&] {
                        return blackFormulaStdDevDerivative(strike, c.first, stdDev, discount, c.second);
                    });
                    add("second-derivative", in, [&] {
                        return blackFormulaStdDevSecondDerivative(strike, c.first, stdDev, discount, c.second);
                    });
                }
    out.write();
    return 0;
}
