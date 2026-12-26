// migration-harness/cpp/probes/models/shortrate/g2_swaption_probe.cpp
// G2::swaption with the arguments of a swaption.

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
    ReferenceWriter out("models/shortrate/g2_swaption", QL_VERSION, "g2_swaption_probe");
    const Date today(16, September, 2015);
    Settings::instance().evaluationDate() = today;
    const Handle<YieldTermStructure> curve(ext::make_shared<FlatForward>(today, 0.03, Actual365Fixed()));
    const auto index = ext::make_shared<Euribor6M>(curve);
    const auto model = ext::make_shared<G2>(curve, 0.05, 0.01, 0.07, 0.012, -0.6);
    const Date expiry(16, September, 2016), start(20, September, 2016), end(20, September, 2021);
    const Schedule fixed(start, end, 1 * Years, TARGET(), ModifiedFollowing, ModifiedFollowing, DateGeneration::Forward, false);
    const Schedule floating(start, end, 6 * Months, TARGET(), ModifiedFollowing, ModifiedFollowing, DateGeneration::Forward, false);

    const auto add = [&](const std::string& name, const ext::shared_ptr<VanillaSwap>& swap, Rate rate, Real range, Size intervals) {
        json expected;
        try {
            const Swaption swaption(swap, ext::make_shared<EuropeanExercise>(expiry));
            Swaption::arguments arguments;
            swaption.setupArguments(&arguments);
            expected = {model->swaption(arguments, rate, range, intervals)};
            Swaption priced(swap, ext::make_shared<EuropeanExercise>(expiry));
            priced.setPricingEngine(ext::make_shared<G2SwaptionEngine>(model, range, intervals));
            expected.push_back(priced.NPV());
        } catch (const std::exception& e) {
            expected = e.what();
        }
        out.addCase(name, {{"rate", rate}, {"range", range}, {"intervals", intervals}}, expected);
    };
    const auto swap = [&](Swap::Type type, Real nominal) {
        return ext::make_shared<VanillaSwap>(type, nominal, fixed, 0.03, Thirty360(Thirty360::BondBasis), floating, index, 0.0,
                                             index->dayCounter());
    };
    add("payer", swap(Swap::Payer, 100.0), 0.03, 6.0, 16);
    add("receiver", swap(Swap::Receiver, 1000.0), 0.03, 6.0, 16);
    add("another rate", swap(Swap::Payer, 100.0), 0.035, 5.0, 100);
    std::vector<Real> fixedNominals(fixed.size() - 1, 100.0), floatingNominals(floating.size() - 1, 100.0);
    fixedNominals.back() = floatingNominals.back() = floatingNominals[floatingNominals.size() - 2] = 50.0;
    class Amortizing : public VanillaSwap {
      public:
        using VanillaSwap::VanillaSwap;
        void setupArguments(PricingEngine::arguments* a) const override {
            VanillaSwap::setupArguments(a);
            dynamic_cast<FixedVsFloatingSwap::arguments&>(*a).nominal = Null<Real>();
        }
    };
    add("no single nominal",
        ext::make_shared<Amortizing>(Swap::Payer, 100.0, fixed, 0.03, Thirty360(Thirty360::BondBasis), floating, index, 0.0,
                                     index->dayCounter()),
        0.03, 6.0, 16);
    out.write();
    return 0;
}
