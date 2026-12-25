// migration-harness/cpp/probes/v143_pe_floatfloatswaption/probe.cpp
//
// Gaussian1dFloatFloatSwaptionEngine (ql/pricingengines/swaption/
// gaussian1dfloatfloatswaptionengine.cpp) for swaps of Euribor 6M against
// Euribor 3M: payer and receiver, European and Bermudan, the three ways to
// extrapolate the payoff and several grids.
//
// Emits JSON on stdout; redirect to references/v143/pe/floatfloatswaption.json.

#include <ql/exercise.hpp>
#include <ql/indexes/ibor/euribor.hpp>
#include <ql/instruments/floatfloatswap.hpp>
#include <ql/instruments/floatfloatswaption.hpp>
#include <ql/models/shortrate/onefactormodels/gsr.hpp>
#include <ql/pricingengines/swaption/gaussian1dfloatfloatswaptionengine.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/daycounters/actual360.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <ql/time/schedule.hpp>

#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

using namespace QuantLib;

namespace {

    struct Case {
        std::string name;
        Swap::Type type;
        Integer startYears, lengthYears;
        Real gearing1, spread1, gearing2, spread2;
        Size exercises; // one a year, from the start of the swap on
        Real volatility, reversion;
        Integer points;
        Real stddevs;
        bool extrapolate, flat, includeToday;
        Rate discountRate; // of a curve of its own if positive
    };

    Schedule schedule(const Date& start, const Date& end, const Period& tenor) {
        return Schedule(start, end, tenor, TARGET(), ModifiedFollowing, ModifiedFollowing, DateGeneration::Backward,
                        false);
    }
}

int main() {
    const Date today(15, May, 2026);
    Settings::instance().evaluationDate() = today;
    const Handle<YieldTermStructure> curve(
        ext::make_shared<FlatForward>(today, 0.03, Actual365Fixed(), Continuous, Annual));
    const auto euribor3m = ext::make_shared<Euribor3M>(curve);
    const auto euribor6m = ext::make_shared<Euribor6M>(curve);

    const Swap::Type payer = Swap::Payer, receiver = Swap::Receiver;
    const std::vector<Case> cases = {
        {"payer", payer, 5, 5, 1.0, 0.0, 1.0, -0.0050, 1, 0.01, 0.05, 32, 5.0, true, false, false, 0.0},
        {"receiver", receiver, 5, 5, 1.0, 0.0, 1.0, -0.0050, 1, 0.01, 0.05, 16, 5.0, true, false, false, 0.0},
        {"payer with gearing", payer, 2, 3, 0.8, 0.0080, 1.0, 0.0, 1, 0.01, 0.05, 16, 7.0, true, false, false, 0.0},
        {"receiver with gearing", receiver, 2, 3, 0.8, 0.0080, 1.0, 0.0, 1, 0.01, 0.05, 16, 7.0, true, false, false,
         0.0},
        {"flat extrapolation", payer, 2, 3, 0.5, 0.0160, 1.0, 0.0, 1, 0.01, 0.05, 16, 3.0, true, true, false, 0.0},
        {"no extrapolation", payer, 2, 3, 0.5, 0.0160, 1.0, 0.0, 1, 0.01, 0.05, 16, 3.0, false, false, false, 0.0},
        {"cubic extrapolation", payer, 2, 3, 0.5, 0.0160, 1.0, 0.0, 1, 0.01, 0.05, 16, 3.0, true, false, false, 0.0},
        {"payer, Bermudan", payer, 1, 4, 0.5, 0.0160, 1.0, 0.0, 4, 0.01, 0.05, 16, 7.0, true, false, false, 0.0},
        {"receiver, Bermudan", receiver, 1, 4, 0.5, 0.0160, 1.0, 0.0, 4, 0.01, 0.05, 16, 7.0, true, false, false, 0.0},
        {"no reversion", receiver, 1, 4, 0.5, 0.0160, 1.0, 0.0, 4, 0.015, 0.0, 16, 7.0, true, false, false, 0.0},
        {"coarse grid", payer, 1, 4, 0.5, 0.0160, 1.0, 0.0, 4, 0.01, 0.05, 4, 4.0, true, false, false, 0.0},
        {"exercise today", receiver, 0, 3, 0.5, 0.0300, 1.0, 0.0, 3, 0.01, 0.05, 8, 5.0, true, false, true, 0.0},
        {"no exercise today", receiver, 0, 3, 0.5, 0.0300, 1.0, 0.0, 3, 0.01, 0.05, 8, 5.0, true, false, false, 0.0},
        {"discount curve", payer, 1, 4, 0.5, 0.0160, 1.0, 0.0, 4, 0.01, 0.05, 8, 7.0, true, false, false, 0.02},
    };

    std::cout << std::setprecision(17) << "{\n  \"evaluation_date\": " << today.serialNumber()
              << ",\n  \"rate\": 0.03,\n  \"cases\": [";
    bool first = true;
    for (const auto& c : cases) {
        const auto gsr = ext::make_shared<Gsr>(curve, std::vector<Date>(), std::vector<Real>(1, c.volatility),
                                               c.reversion, 60.0);
        // a swap that starts today has its first fixing behind it, so it starts a
        // week later while its first exercise is today
        const Date start = c.startYears == 0 ? TARGET().advance(today, 1, Weeks) :
                                               TARGET().advance(today, c.startYears, Years);
        const Date end = TARGET().advance(start, c.lengthYears, Years);
        const auto swap = ext::make_shared<FloatFloatSwap>(
            c.type, 1.0e6, 1.0e6, schedule(start, end, 6 * Months), euribor6m, Actual360(),
            schedule(start, end, 3 * Months), euribor3m, Actual360(), false, false, c.gearing1, c.spread1, Null<Real>(),
            Null<Real>(), c.gearing2, c.spread2, Null<Real>(), Null<Real>());
        std::vector<Date> dates;
        for (Size i = 0; i < c.exercises; ++i)
            dates.push_back(c.startYears == 0 && i == 0 ? today : TARGET().advance(start, i, Years));
        const auto swaption = ext::make_shared<FloatFloatSwaption>(swap, ext::make_shared<BermudanExercise>(dates));
        Handle<YieldTermStructure> discount;
        if (c.discountRate > 0.0)
            discount = Handle<YieldTermStructure>(
                ext::make_shared<FlatForward>(today, c.discountRate, Actual365Fixed(), Continuous, Annual));
        swaption->setPricingEngine(ext::make_shared<Gaussian1dFloatFloatSwaptionEngine>(
            gsr, c.points, c.stddevs, c.extrapolate, c.flat, Handle<Quote>(), discount, c.includeToday));
        std::cout << (first ? "" : ",") << "\n    {\"name\": \"" << c.name << "\", \"payer\": "
                  << (c.type == payer ? "true" : "false") << ", \"start\": " << start.serialNumber()
                  << ", \"end\": " << end.serialNumber() << ", \"gearing1\": " << c.gearing1
                  << ", \"spread1\": " << c.spread1 << ", \"gearing2\": " << c.gearing2 << ", \"spread2\": " << c.spread2
                  << ", \"exercises\": [";
        first = false;
        for (Size i = 0; i < dates.size(); ++i)
            std::cout << (i == 0 ? "" : ", ") << dates[i].serialNumber();
        std::cout << "],\n     \"volatility\": " << c.volatility << ", \"reversion\": " << c.reversion
                  << ", \"points\": " << c.points << ", \"stddevs\": " << c.stddevs << ", \"extrapolate\": "
                  << (c.extrapolate ? "true" : "false") << ", \"flat\": " << (c.flat ? "true" : "false")
                  << ", \"include_today\": " << (c.includeToday ? "true" : "false")
                  << ", \"discount_rate\": " << c.discountRate << ",\n     \"npv\": " << swaption->NPV()
                  << ", \"underlying\": " << swaption->result<Real>("underlyingValue") << "}";
    }
    std::cout << "\n  ]\n}\n";
    return 0;
}
