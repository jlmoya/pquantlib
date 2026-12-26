// migration-harness/cpp/probes/java/legacy/libormarketmodels/lfm_swaption_engine_probe.cpp
// Swaptions on vanilla and overnight-indexed swaps with the Black formula and the volatilities of a Libor forward
// model.

#include <ql/version.hpp>
#include <ql/exercise.hpp>
#include <ql/indexes/ibor/eonia.hpp>
#include <ql/indexes/ibor/euribor.hpp>
#include <ql/instruments/overnightindexedswap.hpp>
#include <ql/instruments/swaption.hpp>
#include <ql/instruments/vanillaswap.hpp>
#include <ql/legacy/libormarketmodels/lfmswaptionengine.hpp>
#include <ql/legacy/libormarketmodels/lmexpcorrmodel.hpp>
#include <ql/legacy/libormarketmodels/lmlinexpvolmodel.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

int main() {
    ReferenceWriter out("java/legacy/libormarketmodels/lfm/swaption/engine", QL_VERSION, "lfm_swaption_engine_probe");
    const Date today(16, September, 2015);
    Settings::instance().evaluationDate() = today;
    const Handle<YieldTermStructure> curve(ext::make_shared<FlatForward>(today + 2, 0.04, Actual365Fixed()));
    const auto euribor = ext::make_shared<Euribor6M>(curve);
    const auto eonia = ext::make_shared<Eonia>(curve);

    const Size size = 10;
    const auto process = ext::make_shared<LiborForwardModelProcess>(size, euribor);
    const auto correlation = ext::make_shared<LmExponentialCorrelationModel>(size, 0.5);
    const auto volatility = ext::make_shared<LmLinearExponentialVolatilityModel>(process->fixingTimes(), 0.291, 1.483,
                                                                                 0.116, 0.00001);
    process->setCovarParam(ext::make_shared<LfmCovarianceProxy>(volatility, correlation));
    const auto model = ext::make_shared<LiborForwardModel>(process, volatility, correlation);
    const auto engine = ext::make_shared<LfmSwaptionEngine>(model, curve);

    const Date start = today + 2 + 12 * Months;
    const Schedule schedule(start, start + 24 * Months, 6 * Months, euribor->fixingCalendar(), ModifiedFollowing,
                            ModifiedFollowing, DateGeneration::Forward, false);
    const auto exercise = ext::make_shared<EuropeanExercise>(process->fixingDates()[2]);
    const auto price = [&](const std::string& name, const ext::shared_ptr<FixedVsFloatingSwap>& swap,
                           Settlement::Type type, Settlement::Method method) {
        Swaption swaption(swap, exercise, type, method);
        swaption.setPricingEngine(engine);
        try {
            out.addCase(name, json::object(), swaption.NPV());
        } catch (const std::exception& e) {
            out.addCase(name, json::object(), e.what());
        }
    };
    for (const Swap::Type type : {Swap::Payer, Swap::Receiver}) {
        const std::string side = type == Swap::Payer ? "payer/" : "receiver/";
        for (const Spread spread : {0.0, 0.002}) {
            const std::string end = spread == 0.0 ? "" : " with spread";
            price(side + "vanilla" + end,
                  ext::make_shared<VanillaSwap>(type, 1.0e6, schedule, 0.041, Actual365Fixed(), schedule, euribor,
                                                spread, euribor->dayCounter()),
                  Settlement::Physical, Settlement::PhysicalOTC);
            // paid some days after the end of the coupons
            price(side + "overnight" + end,
                  ext::make_shared<OvernightIndexedSwap>(type, 1.0e6, schedule, 0.041, Actual365Fixed(), schedule,
                                                         eonia, spread, 5),
                  Settlement::Physical, Settlement::PhysicalOTC);
        }
        price(side + "overnight, par yield curve",
              ext::make_shared<OvernightIndexedSwap>(type, 1.0e6, schedule, 0.041, Actual365Fixed(), schedule, eonia),
              Settlement::Cash, Settlement::ParYieldCurve);
    }
    out.write();
    return 0;
}
