// migration-harness/cpp/probes/pricingengines/swaption/g2_swaption_engine_probe.cpp
// Swaptions under the G2 model, with and without a spread on the floating leg.

#include <ql/version.hpp>
#include <ql/exercise.hpp>
#include <ql/indexes/ibor/euribor.hpp>
#include <ql/instruments/swaption.hpp>
#include <ql/instruments/vanillaswap.hpp>
#include <ql/models/shortrate/twofactormodels/g2.hpp>
#include <ql/pricingengines/swaption/g2swaptionengine.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <ql/time/daycounters/thirty360.hpp>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

int main() {
    ReferenceWriter out("pricingengines/swaption/g2_swaption_engine", QL_VERSION, "g2_swaption_engine_probe");
    const Date today(16, September, 2015);
    Settings::instance().evaluationDate() = today;
    const Handle<YieldTermStructure> curve(ext::make_shared<FlatForward>(today, 0.031, Actual365Fixed()));
    const Handle<YieldTermStructure> forecast(ext::make_shared<FlatForward>(today, 0.035, Actual365Fixed()));
    const Calendar cal = TARGET();
    const auto model = ext::make_shared<G2>(curve, 0.05, 0.008, 0.2, 0.01, -0.6);
    const Date expiry = cal.advance(today, 2 * Years), start = cal.advance(expiry, 2 * Days);
    const auto index = ext::make_shared<Euribor6M>(forecast);
    for (Swap::Type type : {Swap::Payer, Swap::Receiver})
        for (Rate strike : {0.02, 0.034, 0.05})
            for (Spread spread : {0.0, 0.004})
                for (Size intervals : {16, 33})
                    for (Settlement::Type settlement : {Settlement::Physical, Settlement::Cash}) {
                        if (settlement == Settlement::Cash && intervals == 33)
                            continue;
                        const Schedule fixed(start, start + 5 * Years, 1 * Years, cal, ModifiedFollowing,
                                             ModifiedFollowing, DateGeneration::Forward, false);
                        const Schedule floating(start, start + 5 * Years, 6 * Months, cal, ModifiedFollowing,
                                                ModifiedFollowing, DateGeneration::Forward, false);
                        const auto swap = ext::make_shared<VanillaSwap>(
                            type, 100.0, fixed, strike, Thirty360(Thirty360::BondBasis), floating, index, spread,
                            Actual365Fixed());
                        Swaption swaption(swap, ext::make_shared<EuropeanExercise>(expiry), settlement,
                                          settlement == Settlement::Cash ? Settlement::ParYieldCurve
                                                                         : Settlement::PhysicalOTC);
                        swaption.setPricingEngine(ext::make_shared<G2SwaptionEngine>(model, 5.0, intervals));
                        json result;
                        try {
                            result = swaption.NPV();
                        } catch (const std::exception& e) {
                            result = e.what();
                        }
                        out.addCase("swaption",
                                    {{"type", int(type)}, {"strike", strike}, {"spread", spread},
                                     {"intervals", intervals}, {"cash", settlement == Settlement::Cash}},
                                    result);
                    }
    out.write();
    return 0;
}
