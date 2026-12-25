// migration-harness/cpp/probes/java/methods/montecarlo/lsm_basis_probe.cpp
// The basis functions of the Longstaff-Schwartz regression for every family of polynomials, also outside of the
// interval of their weight, where some are not a number.

#include <ql/methods/montecarlo/lsmbasissystem.hpp>
#include <ql/version.hpp>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

int main() {
    ReferenceWriter out("methods/montecarlo/lsm_basis", QL_VERSION, "lsm_basis_probe");
    const std::vector<std::pair<std::string, LsmBasisSystem::PolynomialType>> types = {
        {"Monomial", LsmBasisSystem::Monomial},     {"Laguerre", LsmBasisSystem::Laguerre},
        {"Hermite", LsmBasisSystem::Hermite},       {"Hyperbolic", LsmBasisSystem::Hyperbolic},
        {"Legendre", LsmBasisSystem::Legendre},     {"Chebyshev", LsmBasisSystem::Chebyshev},
        {"Chebyshev2nd", LsmBasisSystem::Chebyshev2nd}};
    const std::vector<Real> xs = {-1.7, -1.0, -0.35, 0.0, 0.2, 0.75, 1.0, 1.3, 40.0};
    const Size order = 5;
    for (const auto& [name, type] : types) {
        json single = json::array();
        for (const auto& f : LsmBasisSystem::pathBasisSystem(order, type)) {
            json row = json::array();
            for (Real x : xs)
                row.push_back(f(x));
            single.push_back(row);
        }
        out.addCase("single " + name, {{"order", order}, {"x", xs}}, single);

        const std::vector<Real> point = {0.3, -0.45, 0.8};
        json multi = json::array();
        for (const auto& f : LsmBasisSystem::multiPathBasisSystem(3, 3, type))
            multi.push_back(f(Array(point.begin(), point.end())));
        out.addCase("multi " + name, {{"order", 3}, {"x", point}}, multi);
    }
    try {
        LsmBasisSystem::multiPathBasisSystem(0, 2, LsmBasisSystem::Monomial);
    } catch (const std::exception& e) {
        out.addCase("no dimension", json::object(), e.what());
    }
    out.write();
    return 0;
}
