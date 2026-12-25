// migration-harness/cpp/probes/java/math/copulas/copula_edges_probe.cpp
// Every copula inside the unit square and on its border, where some are infinite or not a number, and refused arguments.

#include <ql/math/copulas/alimikhailhaqcopula.hpp>
#include <ql/math/copulas/claytoncopula.hpp>
#include <ql/math/copulas/farliegumbelmorgensterncopula.hpp>
#include <ql/math/copulas/frankcopula.hpp>
#include <ql/math/copulas/galamboscopula.hpp>
#include <ql/math/copulas/gaussiancopula.hpp>
#include <ql/math/copulas/gumbelcopula.hpp>
#include <ql/math/copulas/huslerreisscopula.hpp>
#include <ql/math/copulas/independentcopula.hpp>
#include <ql/math/copulas/marshallolkincopula.hpp>
#include <ql/math/copulas/maxcopula.hpp>
#include <ql/math/copulas/mincopula.hpp>
#include <ql/math/copulas/plackettcopula.hpp>
#include <ql/version.hpp>
#include <functional>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {
    const std::vector<Real> xs = {0.0, 1e-200, 0.2, 0.7, 1.0};

    void values(ReferenceWriter& out, const std::string& name, const std::vector<Real>& parameters,
                const std::function<std::function<Real(Real, Real)>()>& make) {
        json expected;
        try {
            const auto copula = make();
            expected = json::array();
            for (Real x : xs)
                for (Real y : xs) {
                    try {
                        expected.push_back(copula(x, y));
                    } catch (const std::exception& e) {
                        expected.push_back(e.what());
                    }
                }
            try {
                copula(-0.125, 0.5);
            } catch (const std::exception& e) {
                expected.push_back(e.what());
            }
            try {
                copula(0.5, 1.123456789);
            } catch (const std::exception& e) {
                expected.push_back(e.what());
            }
        } catch (const std::exception& e) {
            expected = e.what();
        }
        out.addCase(name, {{"parameters", parameters}, {"x", xs}}, expected);
    }

    template <class C>
    void one(ReferenceWriter& out, const std::string& name, const std::vector<Real>& thetas) {
        for (Real theta : thetas)
            values(out, name, {theta}, [=] { return std::function<Real(Real, Real)>(C(theta)); });
    }
}

int main() {
    ReferenceWriter out("math/copulas/copula_edges", QL_VERSION, "copula_edges_probe");
    one<AliMikhailHaqCopula>(out, "AliMikhailHaqCopula", {-1.0, 0.5, 1.0, 1.123456789});
    one<ClaytonCopula>(out, "ClaytonCopula", {-1.0, -0.7, 0.5, 2.0, -1.123456789, 0.0});
    one<FarlieGumbelMorgensternCopula>(out, "FarlieGumbelMorgensternCopula", {-1.0, 0.5, 1.123456789});
    one<FrankCopula>(out, "FrankCopula", {-3.0, 2.0, 800.0, -800.0, 0.0});
    one<GalambosCopula>(out, "GalambosCopula", {0.0, 0.5, 2.0, -0.123456789});
    one<GaussianCopula>(out, "GaussianCopula", {-1.0, -0.4, 0.8, 1.0, 1.123456789});
    one<GumbelCopula>(out, "GumbelCopula", {1.0, 2.5, 0.123456789});
    one<HuslerReissCopula>(out, "HuslerReissCopula", {0.0, 0.5, 2.0, -0.123456789});
    one<PlackettCopula>(out, "PlackettCopula", {0.0, 0.5, 2.0, -0.123456789, 1.0});
    values(out, "IndependentCopula", {}, [] { return std::function<Real(Real, Real)>(IndependentCopula()); });
    values(out, "MaxCopula", {}, [] { return std::function<Real(Real, Real)>(MaxCopula()); });
    values(out, "MinCopula", {}, [] { return std::function<Real(Real, Real)>(MinCopula()); });
    for (const auto& [a, b] : {std::pair{0.3, 0.6}, std::pair{1.5, 2.0}, std::pair{-0.5, 0.2}, std::pair{0.5, -0.2}})
        values(out, "MarshallOlkinCopula", {a, b},
               [a = a, b = b] { return std::function<Real(Real, Real)>(MarshallOlkinCopula(a, b)); });
    out.write();
    return 0;
}
