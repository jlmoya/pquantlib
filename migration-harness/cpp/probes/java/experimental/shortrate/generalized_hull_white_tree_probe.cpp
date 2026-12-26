// migration-harness/cpp/probes/java/experimental/shortrate/generalized_hull_white_tree_probe.cpp
// The tree of the generalized Hull-White model, which is fitted to the curve with a solver: constant and piecewise
// parameters, a rate that is a function of the state, other interpolations, and what is priced on it.

#include <ql/version.hpp>
#include <ql/discretizedasset.hpp>
#include <ql/exercise.hpp>
#include <ql/experimental/shortrate/generalizedhullwhite.hpp>
#include <ql/indexes/ibor/euribor.hpp>
#include <ql/instruments/swaption.hpp>
#include <ql/instruments/vanillaswap.hpp>
#include <ql/math/interpolations/backwardflatinterpolation.hpp>
#include <ql/math/interpolations/linearinterpolation.hpp>
#include <ql/pricingengines/swaption/treeswaptionengine.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/termstructures/yield/zerocurve.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <ql/time/daycounters/thirty360.hpp>
#include <cmath>
#include <functional>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

int main() {
    ReferenceWriter out("java/experimental/shortrate/generalized/hull/white/tree", QL_VERSION,
                        "generalized_hull_white_tree_probe");
    const Date today(16, September, 2015);
    Settings::instance().evaluationDate() = today;
    const DayCounter dc = Actual365Fixed();
    const Handle<YieldTermStructure> curve(ext::make_shared<ZeroCurve>(
        std::vector<Date>{today, today + 1 * Years, today + 5 * Years, today + 10 * Years, today + 30 * Years},
        std::vector<Rate>{0.01, 0.015, 0.025, 0.03, 0.028}, dc));
    const Handle<YieldTermStructure> negative(ext::make_shared<FlatForward>(today, -0.01, dc));

    typedef std::vector<Date> Dates;
    typedef std::vector<Real> Reals;
    const Dates one = {today}, two = {today, today + 2 * Years}, three = {today + 1 * Years, today + 2 * Years,
                                                                          today + 4 * Years};
    const std::function<Real(Real)> log = [](Real x) { return std::log(x); };
    const std::function<Real(Real)> exp = [](Real x) { return std::exp(x); };
    typedef GeneralizedHullWhite Model;
    const std::vector<std::pair<std::string, ext::shared_ptr<Model>>> models = {
        {"constant", ext::make_shared<Model>(curve, 0.1, 0.012)},
        {"piecewise", ext::make_shared<Model>(curve, two, three, Reals{0.1, 0.2}, Reals{0.010, 0.015, 0.008})},
        {"exponential", ext::make_shared<Model>(curve, one, two, Reals{0.1}, Reals{0.2, 0.3}, log, exp)},
        {"backward flat", ext::make_shared<Model>(curve, two, three, Reals{0.1, 0.2}, Reals{0.010, 0.015, 0.008},
                                                  BackwardFlat(), Linear())}};
    const std::vector<Time> mandatory = {0.3, 1.0, 2.5, 5.0};
    const std::vector<std::pair<std::string, TimeGrid>> grids = {
        {"regular", TimeGrid(5.0, 20)}, {"mandatory", TimeGrid(mandatory.begin(), mandatory.end(), 12)}};

    const TARGET calendar;
    const auto euribor = ext::make_shared<Euribor6M>(curve);
    const Date expiry = calendar.advance(today, 1 * Years), start = calendar.advance(expiry, 2 * Days);
    const auto schedule = [&](const Period& tenor) {
        return Schedule(start, calendar.advance(start, 4 * Years), tenor, calendar, ModifiedFollowing,
                        ModifiedFollowing, DateGeneration::Forward, false);
    };
    const Schedule annual = schedule(1 * Years), semiannual = schedule(6 * Months);
    const auto swap = ext::make_shared<VanillaSwap>(Swap::Payer, 1.0e6, annual, 0.03, Thirty360(Thirty360::BondBasis),
                                                    semiannual, euribor, 0.0, euribor->dayCounter());
    const auto bermudan = ext::make_shared<BermudanExercise>(Dates{expiry, annual[1] - 3, annual[2] - 2});

    for (const auto& [name, model] : models) {
        for (const auto& [kind, grid] : grids) {
            const auto tree = ext::dynamic_pointer_cast<OneFactorModel::ShortRateTree>(model->tree(grid));
            json nodes = json::array();
            for (const Size i : {Size(0), Size(1), Size(4), grid.size() - 2}) {
                const Size last = tree->size(i) - 1;
                nodes.push_back({{"size", tree->size(i)},
                                 {"underlying", {tree->underlying(i, 0), tree->underlying(i, last)}},
                                 {"discount", {tree->discount(i, 0), tree->discount(i, last)}},
                                 {"state price", {tree->statePrices(i)[0], tree->statePrices(i)[last / 2]}}});
            }
            json bonds = json::array();
            for (const Time t : {1.0, 2.5, 5.0}) {
                DiscretizedDiscountBond bond;
                bond.initialize(tree, t);
                bond.rollback(0.0);
                bonds.push_back(bond.presentValue());
            }
            out.addCase(name + "/" + kind, {{"times", std::vector<Time>(grid.begin(), grid.end())}},
                        {{"nodes", nodes}, {"bonds", bonds}});
        }
        Swaption swaption(swap, bermudan);
        swaption.setPricingEngine(ext::make_shared<TreeSwaptionEngine>(model, 25));
        out.addCase(name + "/swaption", json::object(), swaption.NPV());
        out.addCase(name + "/bond option", json::object(),
                    {model->discountBondOption(Option::Call, 0.9, 1.5, 4.0), model->discountBond(1.5, 4.0, 0.02)});
    }

    // the exponential of nothing is a negative rate
    try {
        Model(negative, one, one, Reals{0.1}, Reals{0.2}, log, exp).tree(TimeGrid(1.0, 4));
        out.addCase("negative rates", json::object(), "no error");
    } catch (const std::exception& e) {
        out.addCase("negative rates", json::object(), e.what());
    }
    out.write();
    return 0;
}
