// migration-harness/cpp/probes/pricingengines/swaption/gaussian1d_overnight_probe.cpp
// The Gaussian engines for swaptions on swaps with an overnight leg, for every way to observe the fixings, with and
// without a payment lag; and the decomposition of Jamshidian for swaps whose last payment is late.

#include <ql/version.hpp>
#include <ql/exercise.hpp>
#include <ql/indexes/ibor/euribor.hpp>
#include <ql/indexes/ibor/sofr.hpp>
#include <ql/instruments/nonstandardswaption.hpp>
#include <ql/instruments/overnightindexedswap.hpp>
#include <ql/instruments/vanillaswap.hpp>
#include <ql/models/shortrate/onefactormodels/gsr.hpp>
#include <ql/pricingengines/swaption/gaussian1djamshidianswaptionengine.hpp>
#include <ql/pricingengines/swaption/gaussian1dnonstandardswaptionengine.hpp>
#include <ql/pricingengines/swaption/gaussian1dswaptionengine.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/rebatedexercise.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/yield/zerocurve.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/daycounters/actual360.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <ql/time/daycounters/thirty360.hpp>
#include <functional>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {

    using Reals = std::vector<Real>;

    //! what is said about the overnight leg
    struct Terms {
        std::string name;
        ext::shared_ptr<OvernightIndex> index;
        Spread spread = 0.0;
        Integer lag = 0;
        Natural lookback = Null<Natural>(), lockout = 0;
        bool shift = false, telescopic = false;
        RateAveraging::Type averaging = RateAveraging::Compound;
    };

    struct OpenEngine : Gaussian1dNonstandardSwaptionEngine {
        using Gaussian1dNonstandardSwaptionEngine::Gaussian1dNonstandardSwaptionEngine;
        using Gaussian1dNonstandardSwaptionEngine::underlyingNpv;
    };

    json results(const Instrument& option) {
        json r = {{"npv", option.NPV()}};
        const auto& more = option.additionalResults();
        const auto probabilities = more.find("probabilities");
        if (probabilities != more.end())
            r["probabilities"] = ext::any_cast<Reals>(probabilities->second);
        return r;
    }

}

int main() {
    ReferenceWriter out("pricingengines/swaption/gaussian1d_overnight", QL_VERSION, "gaussian1d_overnight_probe");
    const Date today(16, September, 2015);
    Settings::instance().evaluationDate() = today;
    const auto given = [&](const std::string& name, const std::function<json()>& f) {
        try {
            out.addCase(name, json::object(), f());
        } catch (const std::exception& e) {
            out.addCase(name, json::object(), json{{"error", e.what()}});
        }
    };
    const auto zeros = [&](Rate first, Rate last) {
        return Handle<YieldTermStructure>(ext::make_shared<ZeroCurve>(
            std::vector<Date>{today, today + 2 * Years, today + 10 * Years}, Reals{first, 0.5 * (first + last), last},
            Actual365Fixed()));
    };
    const Handle<YieldTermStructure> curve = zeros(0.02, 0.04), other = zeros(0.015, 0.03), noCurve;
    const Handle<Quote> noQuote, spread(ext::make_shared<SimpleQuote>(0.02));
    const auto model = ext::make_shared<Gsr>(curve, std::vector<Date>{Date(16, September, 2017)}, Reals{0.012, 0.009},
                                             0.02, 9.0);
    const auto sofr = ext::make_shared<Sofr>(curve), away = ext::make_shared<Sofr>(other),
               blind = ext::make_shared<Sofr>();
    const Calendar calendar = sofr->fixingCalendar();
    const auto schedule = [&](const Period& tenor) {
        return Schedule(Date(20, September, 2016), Date(20, September, 2019), tenor, calendar, ModifiedFollowing,
                        ModifiedFollowing, DateGeneration::Forward, false);
    };
    const Schedule year = schedule(1 * Years), half = schedule(6 * Months), quarter = schedule(3 * Months);
    const std::vector<std::pair<std::string, Swap::Type>> types{{"payer", Swap::Payer}, {"receiver", Swap::Receiver}};

    // With a lookback the fixings of the first period begin before the first of these dates.
    const std::vector<Date> dates{Date(16, September, 2016), Date(18, September, 2017), Date(18, September, 2018)};
    const auto european = ext::make_shared<EuropeanExercise>(dates[0]);
    const auto bermudan = ext::make_shared<BermudanExercise>(dates);
    const auto rebated = ext::make_shared<RebatedExercise>(*bermudan, Reals{0.01, -0.005, 0.0075}, 5, calendar, Following);

    const Natural own = Null<Natural>();
    const std::vector<Terms> terms{
        {"plain", sofr},
        {"spread", sofr, 0.002},
        {"lag", sofr, 0.0, 2},
        {"lookback", sofr, 0.0, 0, 5},
        {"lookback, shift", sofr, 0.0, 0, 5, 0, true},
        {"lookback, shift, lockout, lag", sofr, 0.0, 2, 5, 2, true},
        {"telescopic", sofr, 0.0, 0, own, 0, false, true},
        {"averaged", sofr, 0.0, 0, own, 0, false, false, RateAveraging::Simple},
        {"other curve", away, 0.0, 2},
        {"no curve", blind, 0.0, 2},
    };
    const auto overnight = [&](const Terms& t, Swap::Type type) {
        return ext::make_shared<OvernightIndexedSwap>(type, 100.0, year, 0.032, Actual360(), half, t.index, t.spread,
                                                      t.lag, Following, calendar, t.telescopic, t.averaging, t.lookback,
                                                      t.lockout, t.shift);
    };

    // the engine for standard swaps
    for (const auto& type : types)
        for (const auto& t : terms) {
            const std::string name = "/" + type.first + "/" + t.name;
            const auto swap = overnight(t, type.second);
            given("standard/european" + name, [&] {
                Swaption option(swap, european);
                option.setPricingEngine(ext::make_shared<Gaussian1dSwaptionEngine>(model, 8, 5.0));
                return results(option);
            });
            given("standard/bermudan" + name, [&] {
                Swaption option(swap, bermudan);
                option.setPricingEngine(ext::make_shared<Gaussian1dSwaptionEngine>(
                    model, 8, 5.0, true, false, other, Gaussian1dSwaptionEngine::Digital));
                return results(option);
            });
            given("converted" + name, [&] {
                NonstandardSwaption option(ext::make_shared<NonstandardSwap>(*swap), bermudan);
                option.setPricingEngine(ext::make_shared<Gaussian1dNonstandardSwaptionEngine>(model, 8, 5.0));
                return results(option);
            });
        }

    // steps, gearings and exchanges of capital, which come between the coupons
    const auto stepped = [&](Swap::Type type, bool exchange, Integer lag) {
        return ext::make_shared<NonstandardSwap>(type, Reals{100.0, 80.0, 60.0}, Reals{100.0, 100.0, 80.0, 80.0, 60.0, 60.0},
                                                 year, Reals{0.025, 0.03, 0.035}, Thirty360(Thirty360::BondBasis), half,
                                                 sofr, Reals{1.0, 1.0, 0.9, 0.9, 1.1, 1.1}, Reals(6, 0.001), Actual360(),
                                                 exchange, exchange, Following, lag, calendar);
    };
    for (const auto& type : types)
        for (const Integer lag : {0, 2})
            for (const bool exchange : {false, true})
                given("stepped/" + type.first + (exchange ? "/exchanges/" : "/simple/") + std::to_string(lag), [&] {
                    NonstandardSwaption option(stepped(type.second, exchange, lag),
                                               exchange ? ext::shared_ptr<Exercise>(rebated) : bermudan);
                    option.setPricingEngine(ext::make_shared<Gaussian1dNonstandardSwaptionEngine>(
                        model, 8, 5.0, true, true, exchange ? spread : noQuote, exchange ? other : noCurve,
                        Gaussian1dNonstandardSwaptionEngine::Naive));
                    return results(option);
                });

    // what is exercised into; the calibration baskets are fitted to it
    for (const auto& type : types)
        for (const bool exchange : {false, true})
            given("underlying/" + type.first + (exchange ? "/exchanges" : "/simple"), [&] {
                NonstandardSwaption option(stepped(type.second, exchange, 2), bermudan);
                const auto engine = ext::make_shared<OpenEngine>(model, 8, 5.0, true, false, exchange ? spread : noQuote,
                                                                 exchange ? other : noCurve);
                option.setPricingEngine(engine);
                option.NPV();
                json r = json::array();
                for (const Date& d : dates)
                    for (const Real y : {-1.5, 0.0, 2.0})
                        r.push_back(engine->underlyingNpv(d, y));
                return r;
            });

    // the decomposition of Jamshidian
    const auto jamshidian = [&](const std::string& name, const ext::shared_ptr<FixedVsFloatingSwap>& swap, const Date& d) {
        given("jamshidian/" + name, [&] {
            Swaption option(swap, ext::make_shared<EuropeanExercise>(d));
            option.setPricingEngine(ext::make_shared<Gaussian1dJamshidianSwaptionEngine>(model));
            return results(option);
        });
    };
    const auto euribor = ext::make_shared<Euribor6M>(curve);
    for (const auto& type : types) {
        for (const auto& t : terms)
            jamshidian(type.first + "/" + t.name, overnight(t, type.second), dates[0]);
        jamshidian(type.first + "/on a start", overnight(terms[2], type.second), Date(20, September, 2016));
        jamshidian(type.first + "/in the first period", overnight(terms[2], type.second), Date(21, September, 2016));
        jamshidian(type.first + "/in the second period", overnight(terms[2], type.second), dates[2]);
        for (const Integer lag : {0, 3})
            jamshidian(type.first + "/quarterly/" + std::to_string(lag),
                       ext::make_shared<OvernightIndexedSwap>(type.second, 100.0, half, 0.032, Actual360(), quarter, sofr,
                                                              0.0, lag, Following, calendar),
                       dates[1]);
        // Two periods end on a weekend; without adjusted dates they are paid after their end.
        for (const auto convention : {Unadjusted, Following}) {
            const auto period = [&](const Period& tenor) {
                return Schedule(Date(18, September, 2016), Date(18, September, 2019), tenor, TARGET(), convention,
                                convention, DateGeneration::Forward, false);
            };
            jamshidian(type.first + "/ibor/" + (convention == Unadjusted ? "unadjusted" : "following"),
                       ext::make_shared<VanillaSwap>(type.second, 100.0, period(1 * Years), 0.032,
                                                     Thirty360(Thirty360::BondBasis), period(6 * Months), euribor, 0.0,
                                                     Actual360(), Following),
                       dates[0]);
        }
    }
    out.write();
    return 0;
}
