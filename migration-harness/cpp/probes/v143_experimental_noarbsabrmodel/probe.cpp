// migration-harness/cpp/probes/v143_experimental_noarbsabrmodel/probe.cpp
//
// NoArbSabrModel (ql/experimental/volatility/noarbsabr.cpp): forward,
// absorption, option prices, digitals and density. The density calls QuantLib's
// own Bessel function of order 1/(2(1-beta)), so beta close to one is where
// that function and an exact one part.
//
// Emits JSON on stdout; redirect to references/v143/experimental/noarbsabrmodel.json.

#include <ql/experimental/volatility/noarbsabr.hpp>

#include <cmath>
#include <iomanip>
#include <iostream>
#include <vector>

using namespace QuantLib;

int main() {
    struct Case { Time t; Real forward, sigmaI, beta, nu, rho; };
    const std::vector<Case> cases = {
        {1.0, 0.03, 0.15, 0.55, 0.30, -0.10}, {547.0 / 365.0, 0.03, 0.14, 0.01, 0.40, 0.30},
        {5.0, 0.05, 0.30, 0.50, 0.60, -0.70}, {10.0, 0.04, 0.60, 0.30, 0.50, 0.00},
        {2.0, 0.05, 0.40, 0.80, 0.30, -0.30}, {20.0, 0.04, 0.45, 0.90, 0.30, -0.20},
        {30.0, 0.05, 1.00, 0.95, 0.20, 0.10}, {15.0, 0.03, 0.80, 0.98, 0.10, -0.40},
        {25.0, 0.03, 0.90, 0.97, 0.05, 0.50}};
    std::cout << std::setprecision(17) << "{\n  \"cases\": [\n";
    bool first = true;
    for (const auto& c : cases) {
        const Real alpha = c.sigmaI * std::pow(c.forward, 1.0 - c.beta);
        NoArbSabrModel m(c.t, c.forward, alpha, c.beta, c.nu, c.rho);
        std::cout << (first ? "" : ",\n") << "    {\"t\": " << c.t << ", \"forward\": " << c.forward
                  << ", \"alpha\": " << alpha << ", \"beta\": " << c.beta << ", \"nu\": " << c.nu
                  << ", \"rho\": " << c.rho << ",\n     \"absorption\": "
                  << m.absorptionProbability() << ", \"numerical_forward\": "
                  << m.numericalForward() << ",\n     \"values\": [";
        first = false;
        bool firstStrike = true;
        for (Real k : {0.2, 0.7, 1.0, 1.4, 3.0}) {
            const Real strike = k * c.forward;
            std::cout << (firstStrike ? "" : ", ") << "[" << strike << ", " << m.optionPrice(strike)
                      << ", " << m.digitalOptionPrice(strike) << ", " << m.density(strike) << "]";
            firstStrike = false;
        }
        std::cout << "]}";
    }
    std::cout << "\n  ]\n}\n";
    return 0;
}
