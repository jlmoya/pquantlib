// Callable bonds and cat bonds.
//
// Read by pquantlib/tests/experimental/callablebonds/test_callable_bonds.py and
// pquantlib/tests/experimental/catbonds/test_cat_bonds.py, which build the same instruments.

#include <ql/experimental/callablebonds/blackcallablebondengine.hpp>
#include <ql/experimental/callablebonds/callablebond.hpp>
#include <ql/experimental/callablebonds/callablebondconstantvol.hpp>
#include <ql/experimental/callablebonds/treecallablebondengine.hpp>
#include <ql/experimental/catbonds/catbond.hpp>
#include <ql/experimental/catbonds/catrisk.hpp>
#include <ql/experimental/catbonds/montecarlocatbondengine.hpp>
#include <ql/experimental/catbonds/riskynotional.hpp>
#include <ql/indexes/ibor/usdlibor.hpp>
#include <ql/models/shortrate/onefactormodels/hullwhite.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/nullcalendar.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <ql/time/daycounters/thirty360.hpp>
#include <ql/time/schedule.hpp>

#include <iomanip>
#include <iostream>

using namespace QuantLib;

namespace {

    typedef std::vector<std::pair<Date, Real>> Events;

    bool first = true;

    void out(const std::string& key, Real value) {
        std::cout << (first ? "{\n" : ",\n") << "  \"" << key << "\": " << value;
        first = false;
    }

    Date june(Year y) { return Date(15, June, y); }

    CallableFixedRateBond bond(Callability::Type type) {
        const Date issue(15, February, 2007), maturity(15, February, 2012), call(15, February, 2010);
        const Schedule schedule(issue, maturity, 1 * Years, NullCalendar(), Unadjusted, Unadjusted,
                                DateGeneration::Backward, false);
        CallabilitySchedule calls(1, ext::make_shared<Callability>(Bond::Price(100.0, Bond::Price::Clean), type, call));
        return CallableFixedRateBond(0, 100.0, schedule, std::vector<Rate>(1, 0.06), Thirty360(Thirty360::BondBasis),
                                     Following, 100.0, issue, calls);
    }

}

int main() {
    std::cout << std::setprecision(17);

    const Date today(15, February, 2007);
    Settings::instance().evaluationDate() = today;
    const DayCounter dc = Actual365Fixed();
    const Handle<YieldTermStructure> curve(ext::make_shared<FlatForward>(today, 0.055, dc, Continuous, Annual));

    {
        CallableFixedRateBond b = bond(Callability::Call);
        b.setPricingEngine(ext::make_shared<BlackCallableFixedRateBondEngine>(
            Handle<Quote>(ext::make_shared<SimpleQuote>(0.20)), curve));
        out("black_npv", b.NPV());
        out("black_settlement_value", b.settlementValue());
        out("black_clean_price", b.cleanPrice());
    }

    {
        const Real a = 0.03, sigma = 0.012;
        const Size steps = 40;
        const auto model = ext::make_shared<HullWhite>(curve, a, sigma);
        const auto engine = ext::make_shared<TreeCallableFixedRateBondEngine>(model, steps, curve);
        out("tree_hw_a", a);
        out("tree_hw_sigma", sigma);
        out("tree_steps", steps);
        CallableFixedRateBond b = bond(Callability::Call);
        b.setPricingEngine(engine);
        const Real clean = b.cleanPrice();
        out("tree_npv", b.NPV());
        out("tree_settlement_value", b.settlementValue());
        out("tree_clean_price", clean);
        out("tree_oas_at_model_price", b.OAS(clean, curve, dc, Continuous, NoFrequency));
        out("tree_clean_at_zero_oas", b.cleanPriceOAS(0.0, curve, dc, Continuous, NoFrequency));
        out("tree_effective_duration", b.effectiveDuration(0.0, curve, dc, Continuous, NoFrequency));
        CallableFixedRateBond p = bond(Callability::Put);
        p.setPricingEngine(engine);
        out("tree_put_npv", p.NPV());
    }

    {
        const CallableBondConstantVolatility v(today, 0.20, dc);
        out("constvol_vol", v.volatility(1.0, 4.0, 100.0));
        out("constvol_black_variance", v.blackVariance(2.0, 3.0, 100.0));
    }

    {
        const auto events = ext::make_shared<Events>();
        for (Year y = 2000; y < 2005; ++y)
            events->emplace_back(june(y), 10.0);
        const EventSet set(events, Date(1, January, 2000), Date(31, December, 2004));
        const auto simulation = set.newSimulation(Date(1, January, 2010), Date(31, December, 2010));
        Events path;
        Size paths = 0, nonempty = 0;
        Real loss = 0.0;
        while (simulation->nextPath(path)) {
            ++paths;
            nonempty += path.empty() ? 0 : 1;
            for (const auto& event : path)
                loss += event.second;
        }
        out("eventset_path_count", paths);
        out("eventset_total_loss", loss);
        out("eventset_nonempty_paths", nonempty);
    }

    {
        const Events events = {{june(2010), 30.0}, {june(2011), 50.0}};
        const auto offset = ext::make_shared<NoOffset>();
        NotionalPath path;
        DigitalNotionalRisk(offset, 40.0).updatePath(events, path);
        out("digital_loss", path.loss());
        out("digital_notional_after", path.notionalRate(june(2011)));
        ProportionalNotionalRisk(offset, 20.0, 100.0).updatePath(events, path);
        out("proportional_notional_after_first", path.notionalRate(june(2010)));
        out("proportional_notional_after_second", path.notionalRate(june(2011)));
        out("proportional_loss", path.loss());
    }

    {
        const auto events = ext::make_shared<Events>(Events{{june(2001), 1000.0}, {june(2004), 1000.0}, {june(2007), 1000.0}});
        const auto risk = ext::make_shared<EventSet>(events, Date(1, January, 2000), Date(31, December, 2010));
        const auto notional = ext::make_shared<DigitalNotionalRisk>(ext::make_shared<NoOffset>(), 500.0);
        const Date maturity(15, February, 2008);
        const auto index = ext::make_shared<USDLibor>(3 * Months, curve);
        index->addFixing(index->fixingDate(today), 0.055);
        const Schedule schedule(today, maturity, Period(Quarterly), TARGET(), Following, Following,
                                DateGeneration::Backward, false);
        FloatingCatBond b(0, 1000000.0, schedule, index, dc, notional, Following);
        b.setPricingEngine(ext::make_shared<MonteCarloCatBondEngine>(risk, curve));
        out("catbond_npv", b.NPV());
        out("catbond_loss_probability", b.lossProbability());
        out("catbond_exhaustion_probability", b.exhaustionProbability());
        out("catbond_expected_loss", b.expectedLoss());
    }

    std::cout << "\n}\n";
    return 0;
}
