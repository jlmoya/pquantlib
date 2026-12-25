// migration-harness/cpp/probes/pricingengines/vanilla/discretized_vanilla_option_probe.cpp
// DiscretizedVanillaOption on a binomial lattice: the times at which it can be exercised and its values on the way
// back, with exercise dates on and between the nodes of the time grid.

#include <ql/version.hpp>
#include <ql/exercise.hpp>
#include <ql/instruments/vanillaoption.hpp>
#include <ql/methods/lattices/binomialtree.hpp>
#include <ql/methods/lattices/bsmlattice.hpp>
#include <ql/pricingengines/vanilla/discretizedvanillaoption.hpp>
#include <ql/processes/blackscholesprocess.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/volatility/equityfx/blackconstantvol.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/nullcalendar.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <string>
#include <utility>
#include <vector>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

int main() {
    ReferenceWriter out("pricingengines/vanilla/discretized_vanilla_option", QL_VERSION,
                        "discretized_vanilla_option_probe");
    const Date today(15, June, 2026);
    Settings::instance().evaluationDate() = today;
    const Rate r = 0.06;
    const Size steps = 5; // one step takes 73 days
    const auto process = ext::make_shared<BlackScholesMertonProcess>(
        Handle<Quote>(ext::make_shared<SimpleQuote>(100.0)),
        Handle<YieldTermStructure>(ext::make_shared<FlatForward>(today, 0.02, Actual365Fixed())),
        Handle<YieldTermStructure>(ext::make_shared<FlatForward>(today, r, Actual365Fixed())),
        Handle<BlackVolTermStructure>(
            ext::make_shared<BlackConstantVol>(today, NullCalendar(), 0.25, Actual365Fixed())));

    const std::vector<std::pair<std::string, std::vector<int>>> exercises = {
        {"european", {365}},
        {"american", {0, 365}},
        {"american/late", {100, 365}},
        {"bermudan/on", {146, 219, 365}},
        {"bermudan/between", {80, 170, 300, 365}},
        {"bermudan/same", {140, 150, 365}},
    };
    for (const auto& e : exercises)
        for (bool snap : {true, false}) {
            std::vector<Date> dates;
            for (int d : e.second)
                dates.push_back(today + d);
            VanillaOption::arguments args;
            args.payoff = ext::make_shared<PlainVanillaPayoff>(Option::Put, 105.0);
            if (e.first == "european")
                args.exercise = ext::make_shared<EuropeanExercise>(dates[0]);
            else if (e.first.rfind("american", 0) == 0)
                args.exercise = ext::make_shared<AmericanExercise>(dates[0], dates[1]);
            else
                args.exercise = ext::make_shared<BermudanExercise>(dates);

            const TimeGrid grid(1.0, steps);
            json expected;
            DiscretizedVanillaOption option(args, *process, snap ? grid : TimeGrid());
            expected["times"] = option.mandatoryTimes();
            if (snap) {
                const auto tree = ext::make_shared<CoxRossRubinstein>(process, 1.0, steps, 105.0);
                const auto lattice = ext::make_shared<BlackScholesLattice<CoxRossRubinstein>>(tree, r, 1.0, steps);
                option.initialize(lattice, 1.0);
                json values = json::array();
                for (int i = steps; i >= 0; --i) {
                    option.rollback(grid[i]);
                    for (Real v : option.values())
                        values.push_back(v);
                }
                expected["values"] = values;
            }
            out.addCase(e.first + (snap ? "/grid" : "/no-grid"), json{{"days", e.second}, {"grid", snap}}, expected);
        }
    out.write();
    return 0;
}
