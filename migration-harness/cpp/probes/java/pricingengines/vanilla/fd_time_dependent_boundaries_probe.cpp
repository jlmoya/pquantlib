// migration-harness/cpp/probes/pricingengines/vanilla/fd_time_dependent_boundaries_probe.cpp
// The CEV and SABR engines have boundaries whose value depends on the time. Every finite difference scheme, with and
// without damping steps. MethodOfLinesScheme never sets the time of the boundaries: they are zero, or stay at the
// value of the last damping step.

#include <ql/version.hpp>
#include <ql/exercise.hpp>
#include <ql/instruments/vanillaoption.hpp>
#include <ql/methods/finitedifferences/solvers/fdmbackwardsolver.hpp>
#include <ql/pricingengines/vanilla/fdcevvanillaengine.hpp>
#include <ql/pricingengines/vanilla/fdsabrvanillaengine.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

int main() {
    ReferenceWriter out("pricingengines/vanilla/fd_time_dependent_boundaries", QL_VERSION,
                        "fd_time_dependent_boundaries_probe");
    const Date today(16, September, 2015);
    Settings::instance().evaluationDate() = today;
    const Handle<YieldTermStructure> rate(ext::make_shared<FlatForward>(today, 0.05, Actual365Fixed()));
    const auto exercise = ext::make_shared<EuropeanExercise>(today + 365);

    const std::vector<std::pair<std::string, FdmSchemeDesc>> schemes = {
        {"MethodOfLines", FdmSchemeDesc::MethodOfLines()},
        {"Hundsdorfer", FdmSchemeDesc::Hundsdorfer()},
        {"CrankNicolson", FdmSchemeDesc::CrankNicolson()},
        {"Douglas", FdmSchemeDesc::Douglas()},
        {"CraigSneyd", FdmSchemeDesc::CraigSneyd()},
        {"ModifiedCraigSneyd", FdmSchemeDesc::ModifiedCraigSneyd()},
        {"ImplicitEuler", FdmSchemeDesc::ImplicitEuler()},
        {"TrBDF2", FdmSchemeDesc::TrBDF2()}};

    for (const auto& scheme : schemes) {
        for (const Size damping : {Size(0), Size(3)}) {
            for (const bool call : {true, false}) {
                VanillaOption option(
                    ext::make_shared<PlainVanillaPayoff>(call ? Option::Call : Option::Put, call ? 1.5 : 3.0),
                    exercise);
                const auto value = [&](const ext::shared_ptr<PricingEngine>& engine) {
                    option.setPricingEngine(engine);
                    return option.NPV();
                };
                const json inputs = {{"scheme", scheme.first}, {"damping", damping}, {"call", call}};
                const std::string name = "/" + scheme.first + "/" + std::to_string(damping) + (call ? "/call" : "/put");
                out.addCase("cev" + name, inputs,
                            value(ext::make_shared<FdCEVVanillaEngine>(2.0, 0.5, 0.6, rate, 10, 40, damping, 1.0, 1e-2,
                                                                       scheme.second)));
                out.addCase("sabr" + name, inputs,
                            value(ext::make_shared<FdSabrVanillaEngine>(2.0, 0.5, 0.6, 0.4, -0.3, rate, 10, 40, 11,
                                                                        damping, 1.0, 1e-2, scheme.second)));
            }
        }
    }
    out.write();
    return 0;
}
