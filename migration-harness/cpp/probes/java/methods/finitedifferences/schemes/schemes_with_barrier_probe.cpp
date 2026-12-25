// migration-harness/cpp/probes/java/methods/finitedifferences/schemes/schemes_with_barrier_probe.cpp
// Every time scheme on two dimensions: an American put, and a barrier option with its boundary conditions.
// Market and grids are those of testMethodOfLinesAndCN in test-suite/fdheston.cpp.

#include <ql/version.hpp>
#include <ql/exercise.hpp>
#include <ql/instruments/barrieroption.hpp>
#include <ql/instruments/vanillaoption.hpp>
#include <ql/models/equity/hestonmodel.hpp>
#include <ql/pricingengines/barrier/fdhestonbarrierengine.hpp>
#include <ql/pricingengines/vanilla/fdhestonvanillaengine.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include "../../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

int main() {
    ReferenceWriter out("methods/finitedifferences/schemes", QL_VERSION, "schemes_with_barrier_probe");
    const Date today(21, February, 2018), maturity = today + 3 * Months;
    Settings::instance().evaluationDate() = today;
    const Handle<YieldTermStructure> flat(ext::make_shared<FlatForward>(today, 0.0, Actual365Fixed()));
    const auto model = ext::make_shared<HestonModel>(
        ext::make_shared<HestonProcess>(flat, flat, Handle<Quote>(ext::make_shared<SimpleQuote>(100.0)), 0.09, 1.0, 0.09, 0.4, -0.75));
    const auto put = ext::make_shared<PlainVanillaPayoff>(Option::Put, 100.0);
    VanillaOption american(put, ext::make_shared<AmericanExercise>(maturity));
    BarrierOption barrier(Barrier::DownOut, 85.0, 10.0, put, ext::make_shared<EuropeanExercise>(maturity));

    const std::vector<std::pair<std::string, FdmSchemeDesc>> schemes = {{"Hundsdorfer", FdmSchemeDesc::Hundsdorfer()},
                                                                       {"modified Hundsdorfer", FdmSchemeDesc::ModifiedHundsdorfer()},
                                                                       {"Douglas", FdmSchemeDesc::Douglas()},
                                                                       {"Craig-Sneyd", FdmSchemeDesc::CraigSneyd()},
                                                                       {"modified Craig-Sneyd", FdmSchemeDesc::ModifiedCraigSneyd()},
                                                                       {"Crank-Nicolson", FdmSchemeDesc::CrankNicolson()},
                                                                       {"implicit Euler", FdmSchemeDesc::ImplicitEuler()},
                                                                       {"TR-BDF2", FdmSchemeDesc::TrBDF2()},
                                                                       {"method of lines", FdmSchemeDesc::MethodOfLines()}};
    for (const auto& scheme : schemes)
        for (Size damping : {0, 2}) {
            american.setPricingEngine(ext::make_shared<FdHestonVanillaEngine>(model, 10, 21, 7, damping, scheme.second));
            barrier.setPricingEngine(ext::make_shared<FdHestonBarrierEngine>(model, 100, 31, 11, damping, scheme.second));
            out.addCase(scheme.first + ", " + std::to_string(damping) + " damping steps", {{"scheme", scheme.first}, {"damping", damping}},
                        {{"american", {american.NPV(), american.delta(), american.gamma()}}, {"barrier", {barrier.NPV(), barrier.delta(), barrier.gamma()}}});
        }
    out.write();
    return 0;
}
