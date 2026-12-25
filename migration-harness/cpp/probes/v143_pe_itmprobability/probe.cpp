// migration-harness/cpp/probes/v143_pe_itmprobability/probe.cpp
//
// The probabilities of ending in the money of blackformula.cpp, also where the standard deviation or the displaced
// strike is zero.
//
// Emits JSON on stdout; regenerate.py redirects it to references/v143/pe/itmprobability.json.

#include <ql/pricingengines/blackformula.hpp>
#include <iostream>
#include <nlohmann/json.hpp>

using namespace QuantLib;
using json = nlohmann::json;

namespace {
    template <class F>
    json value(const F& f) {
        try {
            return f();
        } catch (const Error&) {
            return "throws";
        }
    }
}

int main() {
    json cases = json::array();
    for (Option::Type type : {Option::Call, Option::Put})
        for (Real strike : {-0.03, -0.01, 0.0, 0.02, 0.03, 0.05, 90.0})
            for (Real forward : {-0.02, 0.0, 0.03, 100.0})
                for (Real stdDev : {-0.1, 0.0, 0.004, 0.3, 2.5})
                    for (Real displacement : {0.0, 0.01, 0.03})
                        cases.push_back(
                            {{"call", type == Option::Call},
                             {"strike", strike},
                             {"forward", forward},
                             {"std_dev", stdDev},
                             {"displacement", displacement},
                             {"cash", value([&] {
                                  return blackFormulaCashItmProbability(type, strike, forward, stdDev, displacement);
                              })},
                             {"asset", value([&] {
                                  return blackFormulaAssetItmProbability(type, strike, forward, stdDev, displacement);
                              })},
                             {"bachelier", value([&] {
                                  return bachelierBlackFormulaAssetItmProbability(type, strike, forward, stdDev);
                              })}});

    std::cout.precision(17);
    std::cout << json{{"cases", cases}}.dump(1) << "\n";
}
