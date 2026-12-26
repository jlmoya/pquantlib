// migration-harness/cpp/probes/instruments/cat_bond_probe.cpp
// A floating-rate cat bond whose years are in the catalogue of events ten times, once, and not at all.

#include <ql/version.hpp>
#include <ql/settings.hpp>
#include <ql/experimental/catbonds/catbond.hpp>
#include <ql/experimental/catbonds/catrisk.hpp>
#include <ql/experimental/catbonds/montecarlocatbondengine.hpp>
#include <ql/experimental/catbonds/riskynotional.hpp>
#include <ql/indexes/ibor/usdlibor.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/unitedstates.hpp>
#include <ql/time/daycounters/actual360.hpp>
#include <ql/time/daycounters/actualactual.hpp>
#include "../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

int main() {
    ReferenceWriter out("instruments/cat_bond", QL_VERSION, "cat_bond_probe");
    const Date today(22, November, 2004);
    Settings::instance().evaluationDate() = today;
    const Handle<YieldTermStructure> forecast(ext::make_shared<FlatForward>(today, 0.025, Actual360()));
    const Handle<YieldTermStructure> discount(ext::make_shared<FlatForward>(today, 0.03, Actual360()));
    const auto index = ext::make_shared<USDLibor>(6 * Months, forecast);
    const Date start(30, November, 2004), maturity(30, November, 2008);
    const Schedule schedule(start, maturity, Period(Semiannual), UnitedStates(UnitedStates::GovernmentBond),
                            ModifiedFollowing, ModifiedFollowing, DateGeneration::Backward, false);
    // the last payment is on 28 November 2008, a Friday
    for (const Date& end : {Date(30, November, 2044), Date(28, November, 2008), Date(27, November, 2008)}) {
        const auto events = ext::make_shared<std::vector<std::pair<Date, Real>>>(1, std::make_pair(maturity, 1000.0));
        const auto risk = ext::make_shared<ProportionalNotionalRisk>(ext::make_shared<NoOffset>(), 500.0, 1500.0);
        FloatingCatBond bond(1, 100.0, schedule, index, ActualActual(ActualActual::ISMA), risk, ModifiedFollowing, 1,
                             {}, {}, {}, {}, false, 100.0, start);
        bond.setPricingEngine(ext::make_shared<MonteCarloCatBondEngine>(ext::make_shared<EventSet>(events, start, end), discount));
        const Real value = bond.NPV();
        out.addCase("events until", {{"end", end.serialNumber()}},
                    {{"value", value}, {"settlement_value", bond.settlementValue()}, {"loss_probability", bond.lossProbability()},
                     {"exhaustion_probability", bond.exhaustionProbability()}, {"expected_loss", bond.expectedLoss()}});
    }
    out.write();
    return 0;
}
