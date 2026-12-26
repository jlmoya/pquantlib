// migration-harness/cpp/probes/java/pricingengines/swaption/overnight_swaptions_probe.cpp
// Engines for swaptions on vanilla swaps that also take an overnight-indexed swap, and the refusal of nominals that
// are not constant.

#include <ql/version.hpp>
#include <ql/exercise.hpp>
#include <ql/indexes/ibor/eonia.hpp>
#include <ql/indexes/ibor/euribor.hpp>
#include <ql/instruments/overnightindexedswap.hpp>
#include <ql/instruments/swaption.hpp>
#include <ql/instruments/vanillaswap.hpp>
#include <ql/models/shortrate/onefactormodels/gsr.hpp>
#include <ql/models/shortrate/onefactormodels/hullwhite.hpp>
#include <ql/models/shortrate/twofactormodels/g2.hpp>
#include <ql/pricingengines/swap/discretizedswap.hpp>
#include <ql/pricingengines/swaption/g2swaptionengine.hpp>
#include <ql/pricingengines/swaption/gaussian1djamshidianswaptionengine.hpp>
#include <ql/pricingengines/swaption/gaussian1dswaptionengine.hpp>
#include <ql/pricingengines/swaption/jamshidianswaptionengine.hpp>
#include <ql/pricingengines/swaption/treeswaptionengine.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/daycounters/actual360.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <ql/time/daycounters/thirty360.hpp>
#include <functional>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

int main() {
    ReferenceWriter out("java/pricingengines/swaption/overnight/swaptions", QL_VERSION, "overnight_swaptions_probe");
    const Date today(16, September, 2015);
    Settings::instance().evaluationDate() = today;
    const Handle<YieldTermStructure> curve(ext::make_shared<FlatForward>(today, 0.03, Actual365Fixed()));
    const auto eonia = ext::make_shared<Eonia>(curve);
    const TARGET calendar;
    const Date expiry = calendar.advance(today, 1 * Years), start = calendar.advance(expiry, 2 * Days);
    const auto schedule = [&](const Period& tenor) {
        return Schedule(start, calendar.advance(start, 5 * Years), tenor, calendar, ModifiedFollowing,
                        ModifiedFollowing, DateGeneration::Forward, false);
    };
    const Schedule annual = schedule(1 * Years), semiannual = schedule(6 * Months);
    const Thirty360 thirty360(Thirty360::BondBasis);
    const auto swap = [&](Swap::Type type, Spread spread, const std::vector<Real>& nominals) {
        return ext::make_shared<OvernightIndexedSwap>(type, nominals, annual, 0.031, thirty360, nominals, semiannual,
                                                      eonia, spread, 2);
    };
    const auto add = [&](const std::string& name, const std::function<Real()>& f) {
        try {
            out.addCase(name, json::object(), f());
        } catch (const std::exception& e) {
            out.addCase(name, json::object(), e.what());
        }
    };
    const ext::shared_ptr<Exercise> european = ext::make_shared<EuropeanExercise>(expiry);
    // some days before the coupons, so that they are moved to the exercise dates
    const ext::shared_ptr<Exercise> bermudan = ext::make_shared<BermudanExercise>(
        std::vector<Date>{expiry, annual.date(1) - 3, annual.date(2) - 2, annual.date(3) + 2});
    const auto hullWhite = ext::make_shared<HullWhite>(curve, 0.05, 0.008);
    const auto gsr = ext::make_shared<Gsr>(curve, std::vector<Date>(), std::vector<Real>{0.008}, 0.05);

    const std::vector<Real> constant{1.0e6}, sameForAll(5, 1.0e6), amortizing{1.0e6, 9.0e5, 8.0e5};
    for (const Swap::Type type : {Swap::Payer, Swap::Receiver}) {
        const std::string side = type == Swap::Payer ? "payer/" : "receiver/";
        const auto price = [&](Spread spread, const std::vector<Real>& nominals, const ext::shared_ptr<Exercise>& e,
                               const ext::shared_ptr<PricingEngine>& engine) {
            Swaption swaption(swap(type, spread, nominals), e);
            swaption.setPricingEngine(engine);
            return swaption.NPV();
        };
        const auto tree = ext::make_shared<TreeSwaptionEngine>(hullWhite, 40);
        const auto jamshidian = ext::make_shared<JamshidianSwaptionEngine>(hullWhite);
        const auto gaussian = ext::make_shared<Gaussian1dJamshidianSwaptionEngine>(gsr);
        const auto integral = ext::make_shared<Gaussian1dSwaptionEngine>(gsr, 32, 5.0);
        add(side + "tree european", [&] { return price(0.002, constant, european, tree); });
        add(side + "tree bermudan", [&] { return price(0.002, constant, bermudan, tree); });
        add(side + "tree with the same nominals", [&] { return price(0.0, sameForAll, bermudan, tree); });
        add(side + "tree amortizing", [&] { return price(0.0, amortizing, bermudan, tree); });
        add(side + "jamshidian", [&] { return price(0.0, constant, european, jamshidian); });
        add(side + "jamshidian with spread", [&] { return price(0.002, constant, european, jamshidian); });
        add(side + "jamshidian amortizing", [&] { return price(0.0, amortizing, european, jamshidian); });
        add(side + "gaussian jamshidian", [&] { return price(0.0, constant, european, gaussian); });
        add(side + "gaussian jamshidian with spread", [&] { return price(0.002, constant, european, gaussian); });
        add(side + "gaussian jamshidian amortizing", [&] { return price(0.0, amortizing, european, gaussian); });
        add(side + "gaussian integral", [&] { return price(0.002, constant, bermudan, integral); });
        add(side + "gaussian integral with the same nominals",
            [&] { return price(0.0, sameForAll, bermudan, integral); });
        add(side + "gaussian integral amortizing", [&] { return price(0.0, amortizing, bermudan, integral); });
        add(side + "g2", [&] {
            return price(0.002, constant, european,
                         ext::make_shared<G2SwaptionEngine>(
                             ext::make_shared<G2>(curve, 0.05, 0.008, 0.1, 0.006, -0.5), 6.0, 64));
        });
        add(side + "g2 amortizing", [&] {
            return price(0.0, amortizing, european,
                         ext::make_shared<G2SwaptionEngine>(
                             ext::make_shared<G2>(curve, 0.05, 0.008, 0.1, 0.006, -0.5), 6.0, 64));
        });
    }
    const auto g2 = [&](const ext::shared_ptr<G2>& model, Real range, Size intervals) {
        Swaption swaption(swap(Swap::Payer, 0.0, constant), european);
        swaption.setPricingEngine(ext::make_shared<G2SwaptionEngine>(model, range, intervals));
        return swaption.NPV();
    };
    const auto model = ext::make_shared<G2>(curve, 0.05, 0.008, 0.1, 0.006, -0.5);
    add("g2 without model", [&] { return g2(ext::shared_ptr<G2>(), 6.0, 64); });
    add("g2 with a negative range", [&] { return g2(model, -6.0, 64); });
    add("g2 without intervals", [&] { return g2(model, 6.0, 0); });
    add("discretized swap without nominal", [&] {
        VanillaSwap s(Swap::Payer, 1.0e6, annual, 0.031, thirty360, semiannual,
                      ext::make_shared<Euribor6M>(curve), 0.0, Actual360());
        VanillaSwap::arguments arguments;
        s.setupArguments(&arguments);
        arguments.nominal = Null<Real>();
        DiscretizedSwap asset(arguments, today, Actual365Fixed());
        const std::vector<Time> times = asset.mandatoryTimes();
        asset.initialize(hullWhite->tree(TimeGrid(times.begin(), times.end(), 20)), times.back());
        asset.rollback(0.0);
        return asset.presentValue();
    });
    out.write();
    return 0;
}
