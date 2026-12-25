// migration-harness/cpp/probes/instruments/perpetual_futures_probe.cpp
// Values of PerpetualFutures from DiscountingPerpetualFuturesEngine for every payoff, funding type and funding unit, with
// curves and funding rates that change over time.

#include <ql/version.hpp>
#include <ql/instruments/perpetualfutures.hpp>
#include <ql/pricingengines/futures/discountingperpetualfuturesengine.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/yield/zerocurve.hpp>
#include <ql/time/calendars/nullcalendar.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <ql/time/daycounters/actualactual.hpp>
#include <string>
#include "../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

int main() {
    ReferenceWriter out("instruments/perpetual_futures", QL_VERSION, "perpetual_futures_probe");
    const Date today(15, January, 2027); // the first leap day comes a year later
    Settings::instance().evaluationDate() = today;
    const DayCounter curveDc = Actual365Fixed();
    const auto curve = [&](Rate r1, Rate r2) {
        return Handle<YieldTermStructure>(ext::make_shared<ZeroCurve>(
            std::vector<Date>{today, today + 80 * Years}, std::vector<Rate>{r1, r2}, curveDc));
    };
    const Handle<YieldTermStructure> domestic = curve(0.03, 0.04), foreign = curve(0.01, 0.02);
    const Handle<Quote> spot(ext::make_shared<SimpleQuote>(10000.0));

    struct Funding { std::string name; Period period; Real maxT; Real rate; };
    const std::vector<Funding> fundings{
        {"continuous", 0 * Months, 20.0, 0.25},  {"2Y", 2 * Years, 60.0, 0.30},
        {"3M", 3 * Months, 60.0, 0.05},          {"2W", 2 * Weeks, 10.0, 0.02},
        {"5D", 5 * Days, 4.0, 0.01},             {"8H", Period(8, Hours), 1.5, 0.001},
        {"90min", Period(90, Minutes), 0.2, 0.0005}, {"3600s", Period(3600, Seconds), 0.1, 0.0005},
        {"7200000ms", Period(7200000, Milliseconds), 0.1, 0.0005}};
    for (const auto& f : fundings)
        for (auto payoff : {PerpetualFutures::Linear, PerpetualFutures::Inverse})
            for (auto funding : {PerpetualFutures::FundingWithPreviousSpot, PerpetualFutures::FundingWithCurrentSpot})
                for (bool business : {false, true}) {
                    if (business && f.period.units() != Days && f.period.units() != Weeks)
                        continue; // the calendar only matters for days and weeks
                    std::vector<Time> times{0.0};
                    std::vector<Rate> rates{f.rate};
                    std::vector<Spread> diffs{0.1 * f.rate};
                    if (f.period.length() > 0) { // the continuous case integrates numerically, too slowly over jumps
                        times = {0.0, f.maxT / 3.0, f.maxT / 2.0};
                        rates = {f.rate, 1.2 * f.rate, 0.9 * f.rate};
                        diffs = {0.1 * f.rate, 0.2 * f.rate, 0.15 * f.rate};
                    }
                    PerpetualFutures trade(payoff, funding, f.period, business ? Calendar(TARGET()) : NullCalendar(),
                                           ActualActual(ActualActual::ISDA));
                    trade.setPricingEngine(ext::make_shared<DiscountingPerpetualFuturesEngine>(
                        domestic, foreign, spot, times, rates, diffs,
                        DiscountingPerpetualFuturesEngine::PiecewiseConstant, f.maxT));
                    const std::string payoffName = payoff == PerpetualFutures::Linear ? "Linear" : "Inverse";
                    const std::string fundingName = funding == PerpetualFutures::FundingWithPreviousSpot
                                                        ? "FundingWithPreviousSpot"
                                                        : "FundingWithCurrentSpot";
                    out.addCase(f.name + "/" + payoffName + "/" + fundingName + (business ? "/TARGET" : ""),
                                json{{"length", f.period.length()},
                                     {"unit", int(f.period.units())},
                                     {"max_t", f.maxT},
                                     {"rate", f.rate},
                                     {"payoff", payoffName},
                                     {"funding", fundingName},
                                     {"target", business}},
                                json{{"npv", trade.NPV()}});
                }

    // the defaults: funding every 8 hours with the current spot
    PerpetualFutures standard(PerpetualFutures::Linear);
    standard.setPricingEngine(ext::make_shared<DiscountingPerpetualFuturesEngine>(
        domestic, foreign, spot, std::vector<Time>{0.0}, std::vector<Rate>{0.001}, std::vector<Spread>{0.0001},
        DiscountingPerpetualFuturesEngine::PiecewiseConstant, 1.0));
    out.addCase("defaults", json::object(), json{{"npv", standard.NPV()}});
    out.write();
    return 0;
}
