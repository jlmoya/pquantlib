// migration-harness/cpp/probes/v143_pe_treeswaption/probe.cpp
//
// Swaptions, swaps and calibration helpers on a Hull-White tree: exercise dates near, on and away from the coupon
// dates, swaps that have already started, the grid that the helpers ask for, and coupons paid on the reference date.

#include <ql/exercise.hpp>
#include <ql/indexes/ibor/euribor.hpp>
#include <ql/instruments/swaption.hpp>
#include <ql/instruments/vanillaswap.hpp>
#include <ql/models/shortrate/calibrationhelpers/swaptionhelper.hpp>
#include <ql/models/shortrate/onefactormodels/hullwhite.hpp>
#include <ql/pricingengines/swap/treeswapengine.hpp>
#include <ql/pricingengines/swaption/jamshidianswaptionengine.hpp>
#include <ql/pricingengines/swaption/treeswaptionengine.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/yield/zerocurve.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/daycounters/actual360.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <ql/time/daycounters/thirty360.hpp>

#include <iostream>
#include <list>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

using namespace QuantLib;
using json = nlohmann::json;

namespace {

const Date today(16, February, 2027);

json serials(const std::vector<Date>& dates) {
    json a = json::array();
    for (const Date& d : dates)
        a.push_back(d.serialNumber());
    return a;
}

ext::shared_ptr<VanillaSwap> makeSwap(Swap::Type type, const Date& start, Integer years, Rate rate, Spread spread,
                                      BusinessDayConvention convention, const ext::shared_ptr<IborIndex>& index) {
    const Date end = start + years * Years;
    const Schedule fixed(start, end, 1 * Years, TARGET(), convention, convention, DateGeneration::Forward, false);
    const Schedule floating(start, end, 6 * Months, TARGET(), convention, convention, DateGeneration::Forward, false);
    return ext::make_shared<VanillaSwap>(type, 1000.0, fixed, rate, Thirty360(Thirty360::BondBasis), floating, index,
                                         spread, Actual360(), ModifiedFollowing);
}

}

int main() {
    Settings::instance().evaluationDate() = today;
    const Handle<YieldTermStructure> curve(ext::make_shared<ZeroCurve>(
        std::vector<Date>{today, today + 3 * Years, today + 20 * Years}, std::vector<Rate>{0.02, 0.03, 0.04},
        Actual365Fixed()));
    const auto index = ext::make_shared<Euribor6M>(curve);
    index->addFixing(Date(6, August, 2026), 0.021);
    index->addFixing(Date(14, August, 2026), 0.022);
    index->addFixing(Date(18, November, 2026), 0.023);
    json out;

    json helpers = json::array();
    for (const auto& p : std::vector<std::vector<Real>>{{0.1, 0.01}, {0.03, 0.006}, {0.4, 0.02}}) {
        const auto model = ext::make_shared<HullWhite>(curve, p[0], p[1]);
        std::vector<ext::shared_ptr<SwaptionHelper>> instruments;
        std::list<Time> times;
        for (Integer i = 1; i <= 5; ++i) {
            instruments.push_back(ext::make_shared<SwaptionHelper>(
                i * Years, (6 - i) * Years, Handle<Quote>(ext::make_shared<SimpleQuote>(0.20 - 0.01 * i)), index,
                1 * Years, index->dayCounter(), index->dayCounter(), curve));
            instruments.back()->addTimesTo(times);
        }
        const std::vector<Time> needed(times.begin(), times.end());
        const TimeGrid grid(times.begin(), times.end(), 30);
        const auto steps = ext::make_shared<TreeSwaptionEngine>(model, 50, curve);
        const auto onGrid = ext::make_shared<TreeSwaptionEngine>(model, grid);
        const auto analytic = ext::make_shared<JamshidianSwaptionEngine>(model);
        json rows = json::array();
        for (const auto& h : instruments) {
            json row{{"market", h->marketValue()}};
            h->setPricingEngine(steps);
            row["steps"] = h->modelValue();
            row["error"] = h->calibrationError();
            h->setPricingEngine(onGrid);
            row["grid"] = h->modelValue();
            h->setPricingEngine(analytic);
            row["jamshidian"] = h->modelValue();
            rows.push_back(row);
        }
        json gridTimes = json::array();
        for (Size i = 0; i < grid.size(); ++i)
            gridTimes.push_back(grid[i]);
        // an engine built on a grid follows the model
        model->setParams(Array{p[0] * 1.5, p[1] * 0.8});
        json moved = json::array();
        for (const auto& h : instruments) {
            h->setPricingEngine(onGrid);
            moved.push_back(h->modelValue());
        }
        helpers.push_back({{"a", p[0]}, {"sigma", p[1]}, {"times", needed}, {"grid", gridTimes}, {"values", rows},
                           {"grid_after_model_moved", moved}});
    }
    out["helpers"] = helpers;

    const auto model = ext::make_shared<HullWhite>(curve, 0.05, 0.01);
    json swaptions = json::array();
    struct Start { std::string name; Date date; };
    for (const Start& s : std::vector<Start>{{"forward", Date(20, February, 2028)}, {"started", Date(18, August, 2026)}})
        for (const BusinessDayConvention convention : {ModifiedFollowing, Unadjusted})
            for (const Integer offset : {-9, -7, -3, 0, 2, 7, 8, 90})
                for (const std::string style : {"european", "bermudan", "american"})
                    for (const Swap::Type type : {Swap::Payer, Swap::Receiver}) {
                        const auto swap = makeSwap(type, s.date, 4, 0.035, offset == 2 ? 0.002 : 0.0, convention, index);
                        std::vector<Date> exercises;
                        for (Size i = s.name == "started" ? 1 : 0; i + 1 < swap->fixedSchedule().size(); ++i)
                            exercises.push_back(swap->fixedSchedule().date(i) + offset);
                        ext::shared_ptr<Exercise> exercise;
                        if (style == "european")
                            exercise = ext::make_shared<EuropeanExercise>(exercises[0]);
                        else if (style == "bermudan")
                            exercise = ext::make_shared<BermudanExercise>(exercises);
                        else
                            exercise = ext::make_shared<AmericanExercise>(exercises.front(), exercises.back());
                        Swaption swaption(swap, exercise);
                        swaption.setPricingEngine(ext::make_shared<TreeSwaptionEngine>(model, 40));
                        swaptions.push_back({{"start", s.date.serialNumber()},
                                             {"unadjusted", convention == Unadjusted},
                                             {"spread", offset == 2 ? 0.002 : 0.0},
                                             {"payer", type == Swap::Payer},
                                             {"style", style},
                                             {"exercises", serials(exercise->dates())},
                                             {"value", swaption.NPV()}});
                    }
    out["swaptions"] = swaptions;

    // coupons of the running swap are paid on the reference date
    json swaps = json::array();
    index->addFixing(TARGET().advance(Date(16, August, 2026), -2, Days), 0.022);
    index->addFixing(TARGET().advance(Date(17, August, 2026), -2, Days), 0.022);
    index->addFixing(TARGET().advance(today, -2, Days), 0.024);
    for (const std::string flag : {"unset", "false", "true"}) {
        if (flag == "unset")
            Settings::instance().includeTodaysCashFlows() = ext::nullopt;
        else
            Settings::instance().includeTodaysCashFlows() = flag == "true";
        const auto swap = makeSwap(Swap::Payer, Date(16, February, 2026), 4, 0.035, 0.0, ModifiedFollowing, index);
        const TimeGrid grid(4.0, 8);
        swap->setPricingEngine(ext::make_shared<TreeVanillaSwapEngine>(model, 40));
        const Real value = swap->NPV();
        Swaption swaption(swap, ext::make_shared<EuropeanExercise>(Date(16, August, 2027)));
        swaption.setPricingEngine(ext::make_shared<TreeSwaptionEngine>(model, 40));
        swaps.push_back({{"include_todays_cash_flows", flag}, {"swap", value}, {"swaption", swaption.NPV()}});
    }
    Settings::instance().includeTodaysCashFlows() = ext::nullopt;
    out["paid_today"] = swaps;

    std::cout << out.dump(1) << '\n';
    return 0;
}
