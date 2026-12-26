// migration-harness/cpp/probes/java/pricingengines/swaption/black_style_swaptions_probe.cpp
// The Black and Bachelier swaption engines: every settlement and cash annuity on vanilla and overnight swaps with and
// without spread, the refusals, implied volatilities, and which notifications reach a swaption.

#include <ql/version.hpp>
#include <ql/exercise.hpp>
#include <ql/indexes/ibor/eonia.hpp>
#include <ql/indexes/ibor/euribor.hpp>
#include <ql/instruments/overnightindexedswap.hpp>
#include <ql/instruments/swaption.hpp>
#include <ql/instruments/vanillaswap.hpp>
#include <ql/pricingengines/swap/discountingswapengine.hpp>
#include <ql/pricingengines/swaption/blackswaptionengine.hpp>
#include <ql/quotes/simplequote.hpp>
#include <ql/settings.hpp>
#include <ql/termstructures/volatility/smilesection.hpp>
#include <ql/termstructures/volatility/swaption/swaptionconstantvol.hpp>
#include <ql/termstructures/volatility/swaption/swaptionvolmatrix.hpp>
#include <ql/termstructures/yield/flatforward.hpp>
#include <ql/time/calendars/nullcalendar.hpp>
#include <ql/time/calendars/target.hpp>
#include <ql/time/daycounters/actualactual.hpp>
#include <ql/time/daycounters/actual365fixed.hpp>
#include <ql/time/daycounters/thirty360.hpp>
#include <functional>
#include "../../common.hpp"

using namespace QuantLib;
using namespace jqml_harness;

namespace {

    class Counter : public Observer {
      public:
        int count = 0;
        void update() override { ++count; }
        int next() {
            const int result = count;
            count = 0;
            return result;
        }
    };

    json results(const Instrument& i) {
        json out;
        out["NPV"] = i.NPV();
        out["valuationDate"] = i.valuationDate().serialNumber();
        for (const auto& [name, value] : i.additionalResults())
            out["additional"][name] = ext::any_cast<Real>(value);
        return out;
    }

}

int main() {
    ReferenceWriter out("java/pricingengines/swaption/black/style/swaptions", QL_VERSION, "black_style_swaptions_probe");
    const Date today(16, September, 2015);
    Settings::instance().evaluationDate() = today;
    const auto rate = ext::make_shared<SimpleQuote>(0.03);
    const Handle<YieldTermStructure> forward(
        ext::make_shared<FlatForward>(today, Handle<Quote>(rate), Actual365Fixed()));
    const Handle<YieldTermStructure> discount(ext::make_shared<FlatForward>(today + 2, 0.02, Actual365Fixed()));
    const auto euribor = ext::make_shared<Euribor6M>(forward);
    const auto eonia = ext::make_shared<Eonia>(forward);
    const TARGET calendar;
    const Date expiry = calendar.advance(today, 1 * Years), start = calendar.advance(expiry, 2 * Days);
    const auto schedule = [&](const Period& tenor) {
        return Schedule(start, calendar.advance(start, 5 * Years), tenor, calendar, ModifiedFollowing,
                        ModifiedFollowing, DateGeneration::Forward, false);
    };
    const Schedule annual = schedule(1 * Years), semiannual = schedule(6 * Months);
    const Thirty360 thirty360(Thirty360::BondBasis);
    const auto swap = [&](bool overnight, Swap::Type type, Rate fixedRate,
                          Spread spread) -> ext::shared_ptr<FixedVsFloatingSwap> {
        if (overnight)
            return ext::make_shared<OvernightIndexedSwap>(type, 1.0e6, annual, fixedRate, thirty360, eonia, spread);
        return ext::make_shared<VanillaSwap>(type, 1.0e6, annual, fixedRate, thirty360, semiannual, euribor, spread,
                                             euribor->dayCounter());
    };
    const auto european = ext::make_shared<EuropeanExercise>(expiry);

    const auto surface = [&](VolatilityType type) {
        const Real unit = type == Normal ? 0.01 : 0.3;
        return Handle<SwaptionVolatilityStructure>(ext::make_shared<SwaptionVolatilityMatrix>(
            calendar, Following, std::vector<Period>{6 * Months, 2 * Years}, std::vector<Period>{2 * Years, 7 * Years},
            Matrix{{unit, 0.9 * unit}, {0.8 * unit, 0.7 * unit}}, Actual365Fixed(), false, type,
            type == Normal ? Matrix() : Matrix{{0.01, 0.02}, {0.015, 0.025}}));
    };
    typedef BlackSwaptionEngine Black;
    typedef BachelierSwaptionEngine Bachelier;
    const Handle<Quote> vol(ext::make_shared<SimpleQuote>(0.25)), normal(ext::make_shared<SimpleQuote>(0.008));
    const std::vector<std::pair<std::string, ext::shared_ptr<PricingEngine>>> engines = {
        {"black", ext::make_shared<Black>(discount, 0.25)},
        {"black shifted", ext::make_shared<Black>(discount, vol, Actual365Fixed(), 0.01, Black::SwapRate)},
        {"black surface", ext::make_shared<Black>(discount, surface(ShiftedLognormal), Black::SwapRate)},
        {"bachelier", ext::make_shared<Bachelier>(discount, 0.008)},
        // the annuity model given with a constant volatility has no effect
        {"bachelier swap rate", ext::make_shared<Bachelier>(discount, normal, Actual365Fixed(), Bachelier::SwapRate)},
        {"bachelier surface", ext::make_shared<Bachelier>(discount, surface(Normal), Bachelier::SwapRate)}};
    const std::vector<std::pair<Settlement::Type, Settlement::Method>> settlements = {
        {Settlement::Physical, Settlement::PhysicalOTC},
        {Settlement::Physical, Settlement::PhysicalCleared},
        {Settlement::Cash, Settlement::CollateralizedCashPrice},
        {Settlement::Cash, Settlement::ParYieldCurve}};
    for (const auto& [name, engine] : engines) {
        for (const bool overnight : {false, true}) {
            for (const Spread spread : {0.0, 0.002}) {
                for (Size i = 0; i < settlements.size(); ++i) {
                    const Swap::Type type = i % 2 == 0 ? Swap::Payer : Swap::Receiver;
                    Swaption swaption(swap(overnight, type, 0.031, spread), european, settlements[i].first,
                                      settlements[i].second);
                    swaption.setPricingEngine(engine);
                    out.addCase("price/" + name + "/" + std::to_string(overnight) + "/" + std::to_string(i) +
                                    (spread == 0.0 ? "" : "/spread"),
                                json{{"overnight", overnight}, {"settlement", i}, {"spread", spread}},
                                results(swaption));
                }
            }
        }
    }

    // the cash annuity compounds the par yield from coupon to coupon, which matters for irregular periods
    for (const std::string rule : {"front", "back"}) {
        const Schedule fixed(start, calendar.advance(start, 58 * Months), 6 * Months, calendar, ModifiedFollowing,
                             ModifiedFollowing, rule == "front" ? DateGeneration::Backward : DateGeneration::Forward,
                             false);
        const std::vector<std::pair<std::string, DayCounter>> dayCounters = {
            {"ISMA", ActualActual(ActualActual::ISMA)}, {"ISDA", ActualActual(ActualActual::ISDA)}};
        for (const auto& [dayCounter, dc] : dayCounters) {
            const auto underlying = ext::make_shared<VanillaSwap>(Swap::Payer, 1.0e6, fixed, 0.031, dc, fixed, euribor,
                                                                  0.0, euribor->dayCounter());
            for (const auto model : {Black::DiscountCurve, Black::SwapRate}) {
                Swaption swaption(underlying, european, Settlement::Cash, Settlement::ParYieldCurve);
                swaption.setPricingEngine(ext::make_shared<Black>(discount, 0.25, Actual365Fixed(), 0.0, model));
                out.addCase("irregular/" + rule + "/" + dayCounter + "/" + std::to_string(model),
                            json{{"rule", rule}, {"dayCounter", dayCounter}, {"model", int(model)}}, results(swaption));
            }
        }
    }

    const auto refused = [&](const std::string& name, const std::function<void()>& f) {
        try {
            f();
            out.addCase("error/" + name, json::object(), "no error");
        } catch (const std::exception& e) {
            out.addCase("error/" + name, json::object(), e.what());
        }
    };
    const auto price = [&](const ext::shared_ptr<PricingEngine>& engine, const ext::shared_ptr<Exercise>& exercise) {
        Swaption swaption(swap(false, Swap::Payer, 0.031, 0.0), exercise);
        swaption.setPricingEngine(engine);
        swaption.NPV();
    };
    const ext::shared_ptr<PricingEngine> black = engines[0].second;
    refused("exercise after start", [&] { price(black, ext::make_shared<EuropeanExercise>(start + 1)); });
    refused("bermudan", [&] { price(black, ext::make_shared<BermudanExercise>(std::vector<Date>{expiry})); });
    refused("beyond the surface", [&] {
        Swap::Type payer = Swap::Payer;
        const Date later = calendar.advance(today, 3 * Years), from = calendar.advance(later, 2 * Days);
        const Schedule s(from, from + 5 * Years, 6 * Months, calendar, Following, Following, DateGeneration::Forward,
                         false);
        Swaption swaption(ext::make_shared<VanillaSwap>(payer, 1.0e6, s, 0.03, thirty360, s, euribor, 0.0,
                                                        euribor->dayCounter()),
                          ext::make_shared<EuropeanExercise>(later));
        swaption.setPricingEngine(ext::make_shared<Black>(discount, surface(ShiftedLognormal)));
        swaption.NPV();
    });
    refused("lognormal for bachelier", [&] { Bachelier(discount, surface(ShiftedLognormal)); });
    refused("normal for black", [&] { Black(discount, surface(Normal)); });
    refused("cash without method", [&] {
        Swaption swaption(swap(false, Swap::Payer, 0.031, 0.0), european, Settlement::Cash);
        swaption.setPricingEngine(black);
        swaption.NPV();
    });
    refused("physical with par yield", [&] {
        Swaption swaption(swap(false, Swap::Payer, 0.031, 0.0), european, Settlement::Physical,
                          Settlement::ParYieldCurve);
        swaption.setPricingEngine(black);
        swaption.NPV();
    });

    for (const bool overnight : {false, true}) {
        const Swaption swaption(swap(overnight, Swap::Payer, 0.031, 0.0), european);
        const std::string name = "implied/" + std::to_string(overnight) + "/";
        out.addCase(name + "lognormal", json::object(),
                    swaption.impliedVolatility(12000.0, discount, 0.2, 1.0e-12, 100, 1.0e-7, 4.0));
        out.addCase(name + "shifted", json::object(),
                    swaption.impliedVolatility(12000.0, discount, 0.2, 1.0e-12, 100, 1.0e-7, 4.0, ShiftedLognormal,
                                               0.02, Swaption::Forward));
        out.addCase(name + "normal", json::object(),
                    swaption.impliedVolatility(12000.0, discount, 0.01, 1.0e-12, 100, 1.0e-7, 4.0, Normal));
        out.addCase(name + "normal forward", json::object(),
                    swaption.impliedVolatility(12000.0, discount, 0.01, 1.0e-12, 100, 1.0e-7, 4.0, Normal, 0.0,
                                               Swaption::Forward));
    }

    // the annuity model given to a Bachelier engine with a number or a quote becomes the shift of its volatility
    {
        json shifts = json::array();
        for (const auto& engine :
             {ext::make_shared<Bachelier>(discount, 0.008), ext::make_shared<Bachelier>(discount, normal),
              ext::make_shared<Bachelier>(discount, 0.008, Actual365Fixed(), Bachelier::SwapRate),
              ext::make_shared<Bachelier>(discount, normal, Actual365Fixed(), Bachelier::SwapRate)})
            shifts.push_back(engine->volatility()->smileSection(1.0, 5.0)->shift());
        out.addCase("shifts", json::object(), shifts);
    }

    // an engine does not observe the volatility that it makes of a number
    {
        json seen = json::array();
        for (const auto& engine : {ext::make_shared<Black>(discount, 0.25), ext::make_shared<Black>(discount, vol)}) {
            Counter counter;
            counter.registerWith(engine);
            Settings::instance().evaluationDate() = today + 1;
            seen.push_back(counter.next());
            Settings::instance().evaluationDate() = today;
        }
        out.addCase("the evaluation date moves", json::object(), seen);
    }

    // the swap passes everything on, also when nobody asks for its value
    {
        const auto underlying = swap(false, Swap::Payer, 0.031, 0.0);
        const auto swaption = ext::make_shared<Swaption>(underlying, european);
        const auto volatility = ext::make_shared<SimpleQuote>(0.25);
        swaption->setPricingEngine(ext::make_shared<Black>(discount, Handle<Quote>(volatility)));
        Counter counter;
        counter.registerWith(swaption);
        json seen = json::array();
        seen.push_back(swaption->NPV());
        seen.push_back(counter.next());  // the calculation itself is not heard
        rate->setValue(0.031);
        seen.push_back(counter.next() > 0);
        seen.push_back(swaption->NPV());
        volatility->setValue(0.26);
        seen.push_back(counter.next() > 0);
        seen.push_back(swaption->NPV());
        Settings::instance().evaluationDate() = expiry + 1;
        seen.push_back(counter.next() > 0);
        seen.push_back(swaption->NPV());
        underlying->setPricingEngine(ext::make_shared<DiscountingSwapEngine>(discount));
        seen.push_back(counter.next() > 0);
        Settings::instance().evaluationDate() = today;
        seen.push_back(swaption->NPV());
        out.addCase("notifications", json::object(), seen);
    }
    out.write();
    return 0;
}
