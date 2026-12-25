// migration-harness/cpp/probes/pricingengines/swaption/exotic_gaussian1d_engines_probe.cpp
// The Gaussian engines for swaptions on float-float and nonstandard swaps: every way to extrapolate,
// with a spread, rebates, probabilities and a discount curve, and the baskets they generate.

#include <ql/version.hpp>
#include <ql/exercise.hpp>
#include <ql/experimental/coupons/swapspreadindex.hpp>
#include <ql/indexes/ibor/euribor.hpp>
#include <ql/indexes/swap/euriborswap.hpp>
#include <ql/instruments/floatfloatswaption.hpp>
#include <ql/instruments/nonstandardswaption.hpp>
#include <ql/models/shortrate/calibrationhelpers/swaptionhelper.hpp>
#include <ql/models/shortrate/onefactormodels/gsr.hpp>
#include <ql/pricingengines/swaption/gaussian1dfloatfloatswaptionengine.hpp>
#include <ql/pricingengines/swaption/gaussian1dnonstandardswaptionengine.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/rebatedexercise.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/volatility/swaption/swaptionconstantvol.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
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
    using FloatEngine = Gaussian1dFloatFloatSwaptionEngine;
    using StepEngine = Gaussian1dNonstandardSwaptionEngine;

    //! what an engine is made of
    struct Setting {
        std::string name;
        bool extrapolate = true, flat = false, spread = false, curve = false, today = false;
        int probabilities = 0;
    };

    json results(const Instrument& option) {
        json r = {{"npv", option.NPV()}};
        const auto& more = option.additionalResults();
        const auto underlying = more.find("underlyingValue");
        if (underlying != more.end())
            r["underlying"] = ext::any_cast<Real>(underlying->second);
        const auto probabilities = more.find("probabilities");
        if (probabilities != more.end())
            r["probabilities"] = ext::any_cast<Reals>(probabilities->second);
        return r;
    }

    json basket(const std::vector<ext::shared_ptr<BlackCalibrationHelper>>& helpers) {
        json r = json::array();
        for (const auto& h : helpers) {
            const auto helper = ext::dynamic_pointer_cast<SwaptionHelper>(h);
            const auto& swap = helper->underlying();
            r.push_back({{"type", int(swap->type())},
                         {"nominal", swap->nominal()},
                         {"rate", swap->fixedRate()},
                         {"expiry", helper->swaption()->exercise()->lastDate().serialNumber()},
                         {"maturity", swap->maturityDate().serialNumber()},
                         {"volatility", helper->volatility()->value()}});
        }
        return r;
    }

}

int main() {
    ReferenceWriter out("pricingengines/swaption/exotic_gaussian1d_engines", QL_VERSION,
                        "exotic_gaussian1d_engines_probe");
    const Date today(16, September, 2015);
    Settings::instance().evaluationDate() = today;
    const auto given = [&](const std::string& name, const std::function<json()>& f) {
        try {
            out.addCase(name, json::object(), f());
        } catch (const std::exception& e) {
            out.addCase(name, json::object(), json{{"error", e.what()}});
        }
    };
    const Handle<YieldTermStructure> curve(ext::make_shared<FlatForward>(today, 0.03, Actual365Fixed()));
    const Handle<YieldTermStructure> other(ext::make_shared<FlatForward>(today, 0.025, Actual365Fixed()));
    const Handle<Quote> spread(ext::make_shared<SimpleQuote>(0.02));
    const auto model = ext::make_shared<Gsr>(curve, std::vector<Date>{Date(16, September, 2017)},
                                             Reals{0.012, 0.009}, 0.02, 60.0);
    const auto euribor = ext::make_shared<Euribor6M>(curve);
    const auto cms10 = ext::make_shared<EuriborSwapIsdaFixA>(10 * Years, curve);
    const auto cms2 = ext::make_shared<EuriborSwapIsdaFixA>(2 * Years, curve);
    const auto cmsSpread = ext::make_shared<SwapSpreadIndex>("spread", cms10, cms2, 1.5, -1.25);
    const Date start(18, September, 2016), end(18, September, 2019);
    const auto schedule = [&](const Period& tenor) {
        return Schedule(start, end, tenor, TARGET(), ModifiedFollowing, ModifiedFollowing, DateGeneration::Forward,
                        false);
    };
    const Schedule half = schedule(6 * Months), year = schedule(1 * Years);
    const std::vector<Date> dates{Date(15, September, 2016), Date(15, September, 2017), Date(13, September, 2018)};
    const auto bermudan = ext::make_shared<BermudanExercise>(dates);
    const auto rebated = ext::make_shared<RebatedExercise>(*bermudan, Reals{1.0, -0.5, 0.75}, 5, TARGET(), Following);
    std::vector<Date> fromToday = dates;
    fromToday.insert(fromToday.begin(), today);
    const auto early = ext::make_shared<BermudanExercise>(fromToday);

    const std::vector<Setting> settings = {
        {"plain"},
        {"flat", true, true},
        {"cut", false},
        {"spread", true, false, true},
        {"curve", true, false, false, true},
        {"today", true, false, false, false, true},
        {"naive", true, false, false, false, false, 1},
        {"digital", true, true, true, true, true, 2},
    };
    const Handle<Quote> noQuote;
    const Handle<YieldTermStructure> noCurve;
    const auto floatEngine = [&](const Setting& s) {
        return ext::make_shared<FloatEngine>(model, 8, 5.0, s.extrapolate, s.flat, s.spread ? spread : noQuote,
                                             s.curve ? other : noCurve, s.today,
                                             FloatEngine::Probabilities(s.probabilities));
    };
    const auto stepEngine = [&](const Setting& s) {
        return ext::make_shared<StepEngine>(model, 8, 5.0, s.extrapolate, s.flat, s.spread ? spread : noQuote,
                                            s.curve ? other : noCurve, StepEngine::Probabilities(s.probabilities));
    };

    // float against float: Ibor, a capped CMS rate and a floored spread of two of them, with steps
    const Reals steps1{100.0, 100.0, 80.0, 80.0, 60.0, 60.0}, steps2{100.0, 80.0, 60.0}, none;
    const auto floatSwap = [&](Swap::Type type, const std::string& kind) {
        if (kind == "ibor")
            return ext::make_shared<FloatFloatSwap>(type, steps1, steps2, half, euribor, Actual360(), year, euribor,
                                                    Actual365Fixed(), true, true, none, Reals(6, 0.001), none, none,
                                                    Reals{1.0, 0.9, 1.1}, none, none, none);
        if (kind == "cms")
            return ext::make_shared<FloatFloatSwap>(type, 100.0, 100.0, half, euribor, Actual360(), year, cms10,
                                                    Actual365Fixed(), false, false, 1.0, 0.0, 0.035, 0.02, 1.0, -0.001,
                                                    0.034, 0.025);
        if (kind == "fixed") // a gearing of zero leaves the spread
            return ext::make_shared<FloatFloatSwap>(type, 100.0, 90.0, year, euribor, Actual360(), half, euribor,
                                                    Actual360(), false, false, 0.0, 0.028);
        return ext::make_shared<FloatFloatSwap>(type, 100.0, 100.0, half, cmsSpread, Actual360(), year, cms2,
                                                Actual365Fixed(), false, false, 2.0, 0.015, Null<Real>(), 0.02, 1.0,
                                                0.0, 0.04, Null<Real>());
    };
    const auto fixedSwap = [&](Swap::Type type, bool exchange) {
        return ext::make_shared<NonstandardSwap>(type, Reals{100.0, 80.0, 60.0}, steps1, year,
                                                 Reals{0.025, 0.03, 0.035}, Thirty360(Thirty360::BondBasis), half,
                                                 euribor, Reals{1.0, 1.0, 0.9, 0.9, 1.1, 1.1}, Reals(6, 0.001),
                                                 Actual360(), exchange, exchange);
    };
    const std::vector<std::pair<std::string, Swap::Type>> types = {{"payer", Swap::Payer},
                                                                   {"receiver", Swap::Receiver}};
    for (const auto& type : types)
        for (const auto& s : settings) {
            for (const std::string kind : {"ibor", "cms", "cms spread"})
                for (bool rebate : {false, true}) {
                    if (rebate && kind != "ibor")
                        continue;
                    given("float/" + kind + "/" + type.first + "/" + s.name + (rebate ? "/rebated" : "/simple"), [&] {
                        FloatFloatSwaption option(floatSwap(type.second, kind),
                                                  rebate     ? ext::shared_ptr<Exercise>(rebated)
                                                  : s.today ? ext::shared_ptr<Exercise>(early)
                                                            : ext::shared_ptr<Exercise>(bermudan));
                        option.setPricingEngine(floatEngine(s));
                        return results(option);
                    });
                }
            if (s.today && s.probabilities == 0)
                continue;
            for (bool rebate : {false, true})
                given("step/" + type.first + "/" + s.name + (rebate ? "/rebated" : "/simple"), [&] {
                    NonstandardSwaption option(fixedSwap(type.second, rebate),
                                               rebate ? ext::shared_ptr<Exercise>(rebated)
                                                      : ext::shared_ptr<Exercise>(bermudan));
                    option.setPricingEngine(stepEngine(s));
                    return results(option);
                });
        }

    // refused by the engines
    const auto european = ext::make_shared<EuropeanExercise>(dates[0]);
    given("refused/float/par yield", [&]() -> json {
        FloatFloatSwaption option(floatSwap(Swap::Payer, "ibor"), european, Settlement::Cash,
                                  Settlement::ParYieldCurve);
        option.setPricingEngine(floatEngine(settings[0]));
        return option.NPV();
    });
    given("refused/step/par yield", [&]() -> json {
        NonstandardSwaption option(fixedSwap(Swap::Payer, false), european, Settlement::Cash,
                                   Settlement::ParYieldCurve);
        option.setPricingEngine(stepEngine(settings[0]));
        return option.NPV();
    });

    // calibration baskets
    const auto volatility = ext::make_shared<ConstantSwaptionVolatility>(today, TARGET(), Following, 0.2,
                                                                         Actual365Fixed());
    const std::vector<std::pair<std::string, BasketGeneratingEngine::CalibrationBasketType>> baskets = {
        {"naive", BasketGeneratingEngine::Naive},
        {"delta gamma", BasketGeneratingEngine::MaturityStrikeByDeltaGamma}};
    for (const auto& b : baskets)
        for (const auto& type : types)
            for (bool rebate : {false, true}) {
                const std::string name = b.first + "/" + type.first + (rebate ? "/rebated" : "/simple");
                const auto exercise = rebate ? ext::shared_ptr<Exercise>(rebated) : ext::shared_ptr<Exercise>(bermudan);
                const Setting& s = settings[rebate ? 3 : 0];
                given("basket/float/" + name, [&] {
                    FloatFloatSwaption option(floatSwap(type.second, "fixed"), exercise);
                    option.setPricingEngine(floatEngine(s));
                    return basket(option.calibrationBasket(cms10, volatility, b.second));
                });
                given("basket/step/" + name, [&] {
                    NonstandardSwaption option(fixedSwap(type.second, false), exercise);
                    option.setPricingEngine(stepEngine(s));
                    return basket(option.calibrationBasket(cms10, volatility, b.second));
                });
            }
    const auto blind = ext::make_shared<EuriborSwapIsdaFixA>(10 * Years, noCurve);
    const auto halfBlind = ext::make_shared<EuriborSwapIsdaFixA>(10 * Years, curve, noCurve);
    given("basket/no forward curve", [&]() -> json {
        NonstandardSwaption option(fixedSwap(Swap::Payer, false), bermudan);
        option.setPricingEngine(stepEngine(settings[0]));
        return basket(option.calibrationBasket(blind, volatility));
    });
    given("basket/no discount curve", [&]() -> json {
        NonstandardSwaption option(fixedSwap(Swap::Payer, false), bermudan);
        option.setPricingEngine(stepEngine(settings[0]));
        return basket(option.calibrationBasket(halfBlind, volatility));
    });
    for (const Date& late : {Date(1, December, 2018), Date(1, May, 2019)}) {
        std::ostringstream name;
        name << "basket/step/exercised on " << io::iso_date(late);
        given(name.str(), [&]() -> json {
            NonstandardSwaption option(fixedSwap(Swap::Payer, false), ext::make_shared<EuropeanExercise>(late));
            option.setPricingEngine(stepEngine(settings[0]));
            return basket(option.calibrationBasket(cms10, volatility));
        });
    }
    out.write();
    return 0;
}
