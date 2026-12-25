// migration-harness/cpp/probes/v143_ts_sabrformula/probe.cpp
//
// The SABR formulas of ql/termstructures/volatility/sabr.cpp: strikes so close
// to the forward that the formula changes to an expansion (at z^2 = 10 epsilon,
// and in the logarithm where close() holds), parameters outside the domain, for
// which the unsafe versions give NaN or infinity, and sabrFlochKennedyVolatility.
//
// NaN and infinity are printed as strings.
//
// Emits JSON on stdout; redirect to references/v143/ts/sabrformula.json.

#include <ql/termstructures/volatility/sabr.hpp>

#include <cmath>
#include <iomanip>
#include <iostream>
#include <vector>

using namespace QuantLib;

namespace {

    void print(Real v) {
        if (std::isfinite(v))
            std::cout << v;
        else
            std::cout << "\"" << (std::isnan(v) ? "nan" : v > 0 ? "inf" : "-inf") << "\"";
    }

    struct Parameters {
        Real forward, expiry, alpha, beta, nu, rho;
    };

    template <class F>
    void printCases(const char* key,
                    const std::vector<Parameters>& parameters,
                    const std::vector<Real>& moneyness,
                    const F& volatilities) {
        std::cout << "  \"" << key << "\": [";
        bool first = true;
        for (const auto& p : parameters)
            for (Real m : moneyness) {
                const Real strike = p.forward * m;
                std::cout << (first ? "\n" : ",\n") << "    {\"strike\": " << strike
                          << ", \"forward\": " << p.forward << ", \"expiry\": " << p.expiry
                          << ", \"alpha\": " << p.alpha << ", \"beta\": " << p.beta
                          << ", \"nu\": " << p.nu << ", \"rho\": " << p.rho;
                first = false;
                volatilities(strike, p);
                std::cout << "}";
            }
        std::cout << "\n  ]";
    }

    void printBothTypes(Real strike, const Parameters& p) {
        for (auto type : {ShiftedLognormal, Normal}) {
            std::cout << (type == Normal ? ", \"normal\": " : ", \"lognormal\": ");
            print(unsafeSabrVolatility(strike, p.forward, p.expiry, p.alpha, p.beta, p.nu, p.rho,
                                       type));
            std::cout << (type == Normal ? ", \"normal_shifted\": " : ", \"lognormal_shifted\": ");
            print(unsafeShiftedSabrVolatility(strike, p.forward, p.expiry, p.alpha, p.beta, p.nu,
                                              p.rho, 0.01, type));
        }
    }

}

int main() {
    std::cout << std::setprecision(17) << "{\n";

    const std::vector<Parameters> smiles = {
        {0.03, 5.0, 0.04, 0.5, 0.4, -0.3}, {0.05, 10.0, 0.08, 0.7, 0.5, 0.5},
        {0.03, 5.0, 0.01, 0.0, 0.4, 0.2},  {100.0, 0.5, 0.2, 1.0, 1.0, -0.7},
        {2.0, 1.0, 0.3, 0.9, 0.0, 0.0}};
    std::vector<Real> near = {1.0};
    for (Real x : {1.0e-15, 5.0e-15, 1.0e-14, 1.0e-13, 1.0e-12, 1.0e-10, 1.0e-9, 5.0e-9, 1.0e-8,
                   2.0e-8, 3.0e-8, 5.0e-8, 7.0e-8, 1.0e-7, 1.0e-6, 1.0e-4, 1.0e-2, 0.5}) {
        near.push_back(1.0 - x);
        near.push_back(1.0 + x);
    }
    printCases("near_the_forward", smiles, near, printBothTypes);
    std::cout << ",\n";

    const std::vector<Parameters> outside = {
        {0.03, 5.0, 0.0, 0.5, 0.4, -0.3},   {0.03, 5.0, -0.04, 0.5, 0.4, -0.3},
        {0.03, 5.0, 0.04, 0.5, 0.4, 1.0},   {0.03, 5.0, 0.04, 0.5, 0.4, -1.0},
        {0.03, 5.0, 0.04, 0.5, 0.4, 1.5},   {0.03, 5.0, 0.04, 0.5, -0.4, 0.5},
        {0.03, 5.0, 0.04, 400.0, 0.4, 0.5}, {0.03, 5.0, 0.04, -400.0, 0.4, 0.5},
        {0.03, 5.0, 1.0e200, 0.5, 0.4, 0.5}, {0.03, 5.0, 0.04, 0.5, 1.0e200, 0.5},
        {-0.03, 5.0, 0.04, 0.5, 0.4, 0.5},  {0.0, 5.0, 0.04, 0.5, 0.4, 0.5}};
    printCases("outside_the_domain", outside, {-1.0, 0.0, 0.5, 1.0, 2.0}, printBothTypes);
    std::cout << ",\n";

    printCases("floch_kennedy",
               {{0.03, 5.0, 0.04, 0.5, 0.4, -0.3},
                {0.05, 10.0, 0.08, 0.7, 0.5, 0.5},
                {0.03, 5.0, 0.01, 0.0, 0.4, 0.2},
                {100.0, 0.5, 0.2, 1.0, 1.0, -0.7},
                {1.0, 1.0, 0.3, 0.9, 0.0, 0.0},
                {1.0, 1.0, 0.35, 0.25, 1.0, -0.1}},
               {0.0, 0.1, 0.5, 0.9, 0.997, 0.9976, 0.999, 1.0, 1.001, 1.0024, 1.0026, 1.1, 2.0, 8.0},
               [](Real strike, const Parameters& p) {
                   std::cout << ", \"volatility\": ";
                   print(sabrFlochKennedyVolatility(strike, p.forward, p.expiry, p.alpha, p.beta,
                                                    p.nu, p.rho));
               });
    std::cout << "\n}\n";
    return 0;
}
