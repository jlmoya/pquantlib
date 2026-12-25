// migration-harness/cpp/probes/termstructures/volatility/sabr_guess_probe.cpp
// Initial SABR parameters from three volatilities, and the cubic equation solver behind them.

#include <boost/math/tools/cubic_roots.hpp>
#include <ql/version.hpp>
#include <ql/termstructures/volatility/sabr.hpp>
#include <array>
#include <cmath>
#include <string>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

int main() {
    ReferenceWriter out("termstructures/volatility/sabr_guess", QL_VERSION, "sabr_guess_probe");

    const auto typeName = [](VolatilityType type) { return type == Normal ? "Normal" : "ShiftedLognormal"; };
    const auto guess = [&](const std::string& name, Real km, Real vm, Real k0, Real v0, Real kp, Real vp, Real forward,
                           Real expiry, Real beta, Real shift, VolatilityType type) {
        const auto g = sabrGuess(km, vm, k0, v0, kp, vp, forward, expiry, beta, shift, type);
        out.addCase("guess/" + name + "/" + typeName(type),
                    json{{"k_m", km}, {"vol_m", vm}, {"k_0", k0}, {"vol_0", v0}, {"k_p", kp}, {"vol_p", vp},
                         {"forward", forward}, {"expiry", expiry}, {"beta", beta}, {"shift", shift},
                         {"type", typeName(type)}},
                    json{{"alpha", g[0]}, {"beta", g[1]}, {"nu", g[2]}, {"rho", g[3]}});
    };

    // smiles made by SABR itself
    struct Smile { std::string name; Real expiry, forward, alpha, beta, nu, rho; };
    const std::vector<Smile> smiles{
        {"short", 0.058, 2016, 0.271, 1.0, 1.010, -0.345}, {"long", 4.239, 2016, 0.263, 1.0, 0.284, -0.452},
        {"beta0", 5.0, 0.03, 0.01, 0.0, 0.4, 0.2},         {"beta05", 5.0, 0.03, 0.04, 0.5, 0.4, -0.3},
        {"beta07", 10.0, 0.05, 0.08, 0.7, 0.5, 0.5}};
    for (const auto& s : smiles)
        for (auto type : {ShiftedLognormal, Normal})
            for (Real shift : {0.0, 0.01, 0.1}) {
                const Real km = 0.95 * s.forward, kp = 1.05 * s.forward;
                const auto vol = [&](Real k) {
                    return shiftedSabrVolatility(k, s.forward, s.expiry, s.alpha, s.beta, s.nu, s.rho, shift, type);
                };
                guess(s.name + "/shift=" + std::to_string(shift), km, vol(km), s.forward, vol(s.forward), kp, vol(kp),
                      s.forward, s.expiry, s.beta, shift, type);
            }

    // smiles that SABR cannot make: for the concave ones nu squared would be negative, and for a long expiry the cubic
    // equation then has no positive root
    for (auto type : {ShiftedLognormal, Normal})
        for (Real beta : {0.0, 0.5, 1.0}) {
            const Real unit = type == Normal ? 3.0 : 1.0;
            const std::string b = "/beta=" + std::to_string(beta);
            guess("concave" + b, 2.8, 0.20 * unit, 3.0, 0.30 * unit, 3.2, 0.19 * unit, 3.0, 2.0, beta, 0.0, type);
            guess("concave_long" + b, 2.8, 0.20 * unit, 3.0, 0.30 * unit, 3.2, 0.19 * unit, 3.0, 400.0, beta, 0.0,
                  type);
            guess("concave_up" + b, 2.8, 0.18 * unit, 3.0, 0.30 * unit, 3.2, 0.22 * unit, 3.0, 2.0, beta, 0.0, type);
            guess("skew" + b, 2.0, 0.40 * unit, 2.9, 0.30 * unit, 4.0, 0.25 * unit, 3.0, 3.0, beta, 0.5, type);
            guess("long" + b, 2.0, 0.90 * unit, 3.0, 0.80 * unit, 4.0, 0.85 * unit, 3.1, 30.0, beta, 0.0, type);
        }

    // no root, one, two and three; coefficients that vanish; equal roots
    const std::vector<std::array<Real, 4>> cubics{
        {1, -6, 11, -6}, {1, 0, 0, -8},   {1, 0, -3, -2},  {1, 0, -3, 2},  {2, -4, 3, 7},     {-1, 2, 5, -6},
        {1, 3, 3, 1},    {0, 1, -3, 2},   {0, 1, 2, 1},    {0, 1, 1, 1},   {0, 1, 0, -4},     {0, 1, 0, 4},
        {0, 0, 2, -5},   {0, 0, 0, 1},    {0, 0, 0, 0},    {1, -3, 2, 0},  {1, 1, 1, 0},      {1, 0, 0, 0},
        {1, -2, 0, 0},   {1e-3, 5, 1, -2}, {4, 0, -7, 3},  {1, 1e5, 1, -1}, {3, 1, 1e-6, -9}, {1, -3, 3, -1.0001}};
    for (Size i = 0; i < cubics.size(); ++i) {
        const auto& c = cubics[i];
        json roots = json::array();
        for (Real r : boost::math::tools::cubic_roots(c[0], c[1], c[2], c[3]))
            roots.push_back(std::isnan(r) ? json("NaN") : json(r));
        out.addCase("cubic/" + std::to_string(i), json{{"coefficients", c}}, roots);
    }
    out.write();
    return 0;
}
